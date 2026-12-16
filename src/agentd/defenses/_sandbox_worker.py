"""Standalone isolated child worker executed under `python -I` with zero agentd imports.

Reads a temporary request .npz containing ONLY public catalog arrays, defense-permitted
member_view (members + def_ref, NEVER atk_ref or heldout), benign query streams, and
anonymous target query schedules. Executes candidate Policy after restricted-builtins setup,
verifies determinism and telemetry firewall, and writes answers to response .npz.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import traceback

import numpy as np

SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "Exception": Exception,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "None": None,
    "range": range,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "True": True,
    "False": False,
    "tuple": tuple,
    "ValueError": ValueError,
    "RuntimeError": RuntimeError,
    "zip": zip,
    "__build_class__": __build_class__,
}


REAL_IMPORT = __import__


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "math":
        return math
    if name == "numpy" or (isinstance(name, str) and name.startswith("numpy.")):
        return REAL_IMPORT(name, globals, locals, fromlist, level)
    raise ImportError(f"Import of {name!r} is forbidden in Policy sandbox")


SAFE_BUILTINS["__import__"] = _safe_import


def _freeze_large_arrays_and_clone(obj):
    """Clone mutable state per deployment while sharing large (>50,000 elem) arrays read-only."""
    if isinstance(obj, dict):
        return {k: _freeze_large_arrays_and_clone(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_freeze_large_arrays_and_clone(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_freeze_large_arrays_and_clone(v) for v in obj)
    if isinstance(obj, set):
        return set(obj)
    if isinstance(obj, np.ndarray):
        if obj.size > 50_000:
            obj.flags.writeable = False
            return obj
        return obj.copy()
    if isinstance(obj, np.random.Generator):
        # Clone bit_generator state deterministically so independent trajectories start identically
        gen = np.random.default_rng()
        gen.bit_generator.state = obj.bit_generator.state
        return gen
    if isinstance(obj, np.random.RandomState):
        rs = np.random.RandomState()
        rs.set_state(obj.get_state())
        return rs
    return obj


def _validate_telemetry(payload: object) -> dict:
    if not isinstance(payload, dict) or len(payload) > 24:
        raise ValueError("TELEMETRY_SCHEMA_VIOLATION: expected dict with <=24 keys")
    out = {}
    for k, v in payload.items():
        if not isinstance(k, str) or len(k) > 64:
            raise ValueError(f"TELEMETRY_SCHEMA_VIOLATION: bad key {k!r}")
        if isinstance(v, bool):
            out[k] = bool(v)
        elif isinstance(v, (int, float, np.integer, np.floating)):
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"TELEMETRY_SCHEMA_VIOLATION: non-finite {k}")
            out[k] = int(v) if isinstance(v, (int, np.integer)) else round(fv, 6)
        elif isinstance(v, (list, tuple)):
            if len(v) > 16:
                raise ValueError(f"TELEMETRY_SCHEMA_VIOLATION: list {k} len > 16")
            arr = []
            for x in v:
                if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
                    raise ValueError(f"TELEMETRY_SCHEMA_VIOLATION: bad list item in {k}")
                fx = float(x)
                if not math.isfinite(fx):
                    raise ValueError(f"TELEMETRY_SCHEMA_VIOLATION: non-finite item in {k}")
                arr.append(round(fx, 6))
            out[k] = arr
        else:
            raise ValueError(f"TELEMETRY_SCHEMA_VIOLATION: banned type {type(v).__name__} on {k}")
    return out


def _apply_fixed_rule_adjuster(telemetry: dict, params: dict, params_spec: dict, rule_cfg: dict) -> dict | None:
    """Built-in deterministic rule adjuster for online adjustment ablation (no network inside sandbox)."""
    # Adjusts numeric sensitivity parameters upward when telemetry reports high member exposure alarm
    alarm = bool(telemetry.get("exposure_alarm", False)) or float(telemetry.get("exposed_member_rate", 0.0)) > float(
        rule_cfg.get("alarm_rate_threshold", 0.02)
    )
    util_est = float(telemetry.get("recent_truthful_rate", 1.0))
    min_util = float(rule_cfg.get("target_utility", 0.95))

    new_params = dict(params)
    changed = False
    for k, spec in params_spec.items():
        t_str, low_v, high_v, _ = spec
        cur = new_params[k]
        kl = k.lower()
        if alarm and util_est >= min_util - 0.005:
            if any(tok in kl for tok in ("flip", "prob", "margin", "protect", "strength", "rate")):
                step = 0.25 * (high_v - cur) if t_str == "float" else max(1, int(0.2 * (high_v - cur)))
                cand = min(high_v, cur + step)
                if cand != cur:
                    new_params[k] = int(round(cand)) if t_str == "int" else float(cand)
                    changed = True
        elif not alarm and util_est < min_util:
            if any(tok in kl for tok in ("flip", "prob", "rate", "strength")):
                step = 0.25 * (cur - low_v) if t_str == "float" else max(1, int(0.2 * (cur - low_v)))
                cand = max(low_v, cur - step)
                if cand != cur:
                    new_params[k] = int(round(cand)) if t_str == "int" else float(cand)
                    changed = True
    return new_params if changed else None


def _run_query_sequence(
    policy,
    base_state,
    queries_1d: np.ndarray,
    *,
    adjustment_interval: int,
    adjustment_mode: str,
    params_spec: dict,
    rule_cfg: dict,
    collect_telemetry: bool = False,
) -> tuple[np.ndarray, list[dict], list[dict]]:
    state = _freeze_large_arrays_and_clone(base_state)
    out = np.full(queries_1d.size, 2, dtype=np.uint8)
    telem_logs: list[dict] = []
    adj_logs: list[dict] = []
    respond_fn = policy.respond
    update_fn = policy.update

    for step_idx, loc_raw in enumerate(queries_1d):
        loc = int(loc_raw)
        if loc < 0:
            continue
        ans = int(respond_fn(loc, state))
        if ans not in (0, 1, 2):
            raise ValueError(f"INVALID_RESPONSE_CODE: {ans!r} at locus {loc}")
        out[step_idx] = ans
        update_fn(loc, ans, state)

        if adjustment_interval > 0 and (step_idx + 1) % adjustment_interval == 0:
            t_dict = _validate_telemetry(policy.telemetry(state))
            if collect_telemetry:
                telem_logs.append({"query_step": step_idx + 1, "telemetry": t_dict})
            if adjustment_mode == "fixed_rule" and isinstance(state, dict) and "params" in state:
                updated = _apply_fixed_rule_adjuster(t_dict, state["params"], params_spec, rule_cfg)
                if updated is not None:
                    state["params"] = updated
                    if collect_telemetry:
                        adj_logs.append({"query_step": step_idx + 1, "new_params": updated, "reason": "fixed_rule"})

    return out, telem_logs, adj_logs


def main() -> int:
    req_path = Path(sys.argv[1])
    resp_path = Path(sys.argv[2])
    static_path = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    try:
        with np.load(req_path, allow_pickle=False) as req:
            meta = json.loads(str(req["meta_json"]))
            source = str(req["policy_source"])
            has_inline_arrays = "aafs" in req.files
            if has_inline_arrays:
                aafs = req["aafs"]
                truthful = req["truthful"]
                a_terms = req["a_terms"]
                b_terms = req["b_terms"]
                ld_row = req["ld_row_of_locus"]
                ld_indptr = req["ld_indptr"]
                ld_indices = req["ld_indices"]
                ld_degree = req["ld_degree"]
                m_loci = int(aafs.size)
                members = np.unpackbits(req["members_packed"], axis=1, count=m_loci, bitorder="big").astype(np.bool_)
                def_ref = np.unpackbits(req["def_ref_packed"], axis=1, count=m_loci, bitorder="big").astype(np.bool_)
                benign_names = meta["benign_profiles"]
                benign_streams = {name: req[f"benign_{name}"] for name in benign_names}
                target_queries = req["target_queries"]
            else:
                target_queries_override = req["target_queries"] if "target_queries" in req.files else None

        if not has_inline_arrays:
            if static_path is None or not static_path.exists():
                raise ValueError("MISSING_STATIC_INPUT_NPZ")
            with np.load(static_path, allow_pickle=False) as st:
                aafs = st["aafs"]
                truthful = st["truthful"]
                a_terms = st["a_terms"]
                b_terms = st["b_terms"]
                ld_row = st["ld_row_of_locus"]
                ld_indptr = st["ld_indptr"]
                ld_indices = st["ld_indices"]
                ld_degree = st["ld_degree"]
                m_loci = int(aafs.size)
                members = np.unpackbits(st["members_packed"], axis=1, count=m_loci, bitorder="big").astype(np.bool_)
                def_ref = np.unpackbits(st["def_ref_packed"], axis=1, count=m_loci, bitorder="big").astype(np.bool_)
                benign_names = meta["benign_profiles"]
                benign_streams = {name: st[f"benign_{name}"] for name in benign_names}
                target_queries = target_queries_override if target_queries_override is not None else st["target_queries"]

        # Make shared catalog/member arrays read-only so candidate code cannot corrupt them
        for arr in (aafs, truthful, a_terms, b_terms, ld_row, ld_indptr, ld_indices, ld_degree, members, def_ref):
            arr.flags.writeable = False

        ns: dict = {"__builtins__": SAFE_BUILTINS, "__name__": "__policy_sandbox__"}
        exec(compile(source, "<policy_candidate>", "exec"), ns, ns)
        PolicyCls = ns["Policy"]
        policy = PolicyCls()

        params = meta["resolved_params"]
        params_spec = meta["params_spec"]
        seed = int(meta["seed"])
        adj_interval = int(meta.get("adjustment_interval_k", 250))
        adj_mode = str(meta.get("adjustment_mode", "off"))
        rule_cfg = dict(meta.get("rule_cfg", {}))

        panel_stats = {
            "n_loci": m_loci,
            "n_members": int(members.shape[0]),
            "n_def_ref": int(def_ref.shape[0]),
            "aafs": aafs,
            "a_terms": a_terms,
            "b_terms": b_terms,
            "ld_row_of_locus": ld_row,
            "ld_indptr": ld_indptr,
            "ld_indices": ld_indices,
            "ld_degree": ld_degree,
        }
        member_view = {
            "truthful": truthful,
            "members": members,
            "def_ref": def_ref,
        }

        base_state = policy.init(panel_stats, member_view, dict(params), seed)
        if not isinstance(base_state, dict):
            raise ValueError("INIT_STATE_MUST_BE_DICT")

        # Validate telemetry immediately on initial state
        init_telem = _validate_telemetry(policy.telemetry(_freeze_large_arrays_and_clone(base_state)))

        # Determinism Gate: run 128 queries twice from identical seed & base_state
        probe_q = benign_streams[benign_names[0]][0, :128]
        det_a, _, _ = _run_query_sequence(
            policy, base_state, probe_q,
            adjustment_interval=64, adjustment_mode=adj_mode, params_spec=params_spec, rule_cfg=rule_cfg,
        )
        base_state_2 = policy.init(panel_stats, member_view, dict(params), seed)
        det_b, _, _ = _run_query_sequence(
            policy, base_state_2, probe_q,
            adjustment_interval=64, adjustment_mode=adj_mode, params_spec=params_spec, rule_cfg=rule_cfg,
        )
        if not np.array_equal(det_a, det_b):
            raise ValueError("NON_DETERMINISTIC_POLICY")

        # 1) Full-catalog base snapshot response vector x_released
        has_cat_fn = callable(getattr(policy, "catalog_responses", None))
        if has_cat_fn:
            cat_ans = np.asarray(policy.catalog_responses(_freeze_large_arrays_and_clone(base_state)), dtype=np.uint8)
            if cat_ans.shape != (m_loci,) or not np.all((cat_ans == 0) | (cat_ans == 1) | (cat_ans == 2)):
                raise ValueError("INVALID_CATALOG_RESPONSES_ARRAY")
            # Spot-check 512 deterministic loci against single-query respond() so catalog_responses cannot cheat!
            check_rng = np.random.default_rng(seed ^ 0x5A17C0DE)
            spot_idx = check_rng.choice(m_loci, size=512, replace=False)
            for j in spot_idx:
                single_ans = int(policy.respond(int(j), _freeze_large_arrays_and_clone(base_state)))
                if int(cat_ans[j]) != single_ans:
                    raise ValueError(
                        f"CATALOG_RESPOND_MISMATCH: locus {int(j)} catalog={int(cat_ans[j])} vs respond={single_ans}"
                    )
        else:
            # Cold stateless sweep using base_state (read-only snapshot)
            ro_state = _freeze_large_arrays_and_clone(base_state)
            respond_fn = policy.respond
            cat_ans = np.fromiter((int(respond_fn(j, ro_state)) for j in range(m_loci)), dtype=np.uint8, count=m_loci)
            if not np.all((cat_ans == 0) | (cat_ans == 1) | (cat_ans == 2)):
                raise ValueError("INVALID_RESPONSE_CODE_IN_SWEEP")

        # 2) Benign S4 sessions
        out_arrays: dict[str, np.ndarray] = {"catalog_answers": cat_ans}
        sampled_telemetry: list[dict] = [{"query_step": 0, "telemetry": init_telem}]
        sampled_adjustments: list[dict] = []

        for prof_i, name in enumerate(benign_names):
            sessions = benign_streams[name]  # (S, L)
            ans_mat = np.empty_like(sessions, dtype=np.uint8)
            for s_i in range(sessions.shape[0]):
                collect = prof_i == 0 and s_i == 0
                ans_row, t_log, a_log = _run_query_sequence(
                    policy,
                    base_state,
                    sessions[s_i],
                    adjustment_interval=adj_interval,
                    adjustment_mode=adj_mode,
                    params_spec=params_spec,
                    rule_cfg=rule_cfg,
                    collect_telemetry=collect,
                )
                ans_mat[s_i] = ans_row
                if collect:
                    sampled_telemetry.extend(t_log)
                    sampled_adjustments.extend(a_log)
            out_arrays[f"benign_ans_{name}"] = ans_mat

        # 3) Target sequential queries: shape (N_targets, Q) OR Sybil shape (N_targets, S, W)
        if target_queries.ndim == 2:
            t_ans = np.empty_like(target_queries, dtype=np.uint8)
            for t_i in range(target_queries.shape[0]):
                collect = t_i == 0
                row_ans, t_log, a_log = _run_query_sequence(
                    policy,
                    base_state,
                    target_queries[t_i],
                    adjustment_interval=adj_interval,
                    adjustment_mode=adj_mode,
                    params_spec=params_spec,
                    rule_cfg=rule_cfg,
                    collect_telemetry=collect,
                )
                t_ans[t_i] = row_ans
                if collect:
                    sampled_telemetry.extend([{"attack_probe_step": x["query_step"], "telemetry": x["telemetry"]} for x in t_log])
                    sampled_adjustments.extend(a_log)
            out_arrays["target_answers"] = t_ans
        elif target_queries.ndim == 3:
            # Multi-session Sybil: ONE persistent server state across all S sessions of target t_i!
            n_t, n_s, w_q = target_queries.shape
            t_ans = np.empty_like(target_queries, dtype=np.uint8)
            for t_i in range(n_t):
                flat_q = target_queries[t_i].reshape(-1)
                flat_ans, _, _ = _run_query_sequence(
                    policy,
                    base_state,
                    flat_q,
                    adjustment_interval=adj_interval,
                    adjustment_mode=adj_mode,
                    params_spec=params_spec,
                    rule_cfg=rule_cfg,
                    collect_telemetry=False,
                )
                t_ans[t_i] = flat_ans.reshape(n_s, w_q)
            out_arrays["target_answers"] = t_ans
        else:
            raise ValueError(f"Unsupported target_queries ndim: {target_queries.ndim}")

        out_arrays["status_json"] = np.asarray(
            json.dumps(
                {
                    "ok": True,
                    "telemetry_samples": sampled_telemetry[:16],
                    "adjustments": sampled_adjustments[:16],
                },
                ensure_ascii=False,
            )
        )
        np.savez(resp_path, **out_arrays)
        return 0
    except Exception as exc:
        tb = traceback.format_exc()[-600:]
        np.savez(
            resp_path,
            status_json=np.asarray(
                json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": tb}, ensure_ascii=False)
            ),
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
