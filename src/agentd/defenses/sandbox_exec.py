"""Host-side isolated subprocess Policy runner with wall-clock and RSS memory watchdogs."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import psutil

from agentd.data.panel2023 import SubBeaconPanel
from .contract import (
    PolicyContractError,
    coerce_and_validate_params,
    validate_params_spec,
    validate_policy_source,
)

WORKER_PATH = Path(__file__).resolve().parent / "_sandbox_worker.py"
_STATIC_CACHE_PATHS: dict[tuple[str, str], Path] = {}


def _get_or_build_static_npz(panel: SubBeaconPanel, benign_profiles: list[str]) -> Path | None:
    """Cache read-only defense-permitted arrays once per real Sub-Beacon split (excludes atk_ref)."""
    if panel.aafs.size < 100_000:
        return None  # Tiny synthetic unit-test panels stay inline in temp dir
    key = (panel.split, panel.split_sha256.get("members", ""))
    cached = _STATIC_CACHE_PATHS.get(key)
    if cached is not None and cached.exists():
        return cached
    cache_dir = Path(__file__).resolve().parents[3] / "artifacts" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"worker_static_{panel.split}_{key[1][:12]}.npz"
    if not out_path.exists():
        packed_view = panel.defense_member_view_packed()
        combined_queries = np.concatenate([panel.member_rare_queries, panel.atk_ref_rare_queries], axis=0)
        static_payload = {
            "aafs": panel.aafs,
            "truthful": panel.truthful,
            "a_terms": panel.a_terms,
            "b_terms": panel.b_terms,
            "ld_row_of_locus": panel.ld.row_of_locus,
            "ld_indptr": panel.ld.indptr,
            "ld_indices": panel.ld.indices,
            "ld_degree": panel.ld.degree,
            "members_packed": packed_view["members_packed"],
            "def_ref_packed": packed_view["def_ref_packed"],
            "target_queries": combined_queries,
        }
        for name in benign_profiles:
            static_payload[f"benign_{name}"] = panel.benign_streams[name]
        np.savez(out_path, **static_payload)
    _STATIC_CACHE_PATHS[key] = out_path
    return out_path


def extract_and_validate_params_spec(source: str) -> dict[str, tuple[str, float | int, float | int, float | int]]:
    """Safely extract literal Policy.PARAMS dict via ast.literal_eval without executing candidate code."""
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise PolicyContractError("SYNTAX_ERROR", str(exc)) from exc
    pcls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Policy"), None)
    if pcls is None:
        raise PolicyContractError("MISSING_POLICY_CLASS")
    raw_node = None
    for item in pcls.body:
        if isinstance(item, ast.Assign):
            for tgt in item.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "PARAMS":
                    raw_node = item.value
        elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.target.id == "PARAMS":
            raw_node = item.value
    if raw_node is None:
        raise PolicyContractError("MISSING_PARAMS_DECLARATION")
    try:
        raw_val = ast.literal_eval(raw_node)
    except Exception as exc:
        raise PolicyContractError("PARAMS_NOT_LITERAL", str(exc)) from exc
    return validate_params_spec(raw_val)


def execute_policy_in_sandbox(
    policy_source: str,
    panel: SubBeaconPanel,
    *,
    params: dict[str, Any] | None = None,
    seed: int = 0,
    target_queries_override: np.ndarray | None = None,
    adjustment_interval_k: int = 250,
    adjustment_mode: str = "off",
    rule_cfg: dict[str, Any] | None = None,
    timeout_seconds: float = 45.0,
    max_memory_mb: int = 3072,
) -> dict[str, Any]:
    """Validate and run candidate Policy inside an isolated `python -I` subprocess.

    Note: ``panel.atk_ref`` is NEVER serialized into the worker's input file. Only anonymous
    ``target_queries`` (shuffled/concatenated locus query schedules) are sent for response collection.
    """
    t0 = time.time()
    try:
        syntax_info = validate_policy_source(policy_source)
        params_spec = extract_and_validate_params_spec(policy_source)
        resolved_params = coerce_and_validate_params(params_spec, params)
    except PolicyContractError as exc:
        return {
            "admitted": False,
            "admission_errors": [f"{exc.code}: {exc.detail}" if exc.detail else exc.code],
            "elapsed_seconds": round(time.time() - t0, 4),
        }

    # Combine member and atk_ref sequential query schedules WITHOUT labels so worker cannot tell who is who
    if target_queries_override is not None:
        combined_queries = np.asarray(target_queries_override, dtype=np.int32)
        n_mem_q = panel.n_members
    else:
        combined_queries = np.concatenate([panel.member_rare_queries, panel.atk_ref_rare_queries], axis=0)
        n_mem_q = panel.member_rare_queries.shape[0]

    benign_profiles = sorted(panel.benign_streams.keys())
    static_npz = _get_or_build_static_npz(panel, benign_profiles)

    with tempfile.TemporaryDirectory(prefix="agentd_sbx_") as tmp_dir:
        tmp = Path(tmp_dir)
        run_cwd = tmp / "empty_cwd"
        run_cwd.mkdir()
        req_npz = tmp / "req.npz"
        resp_npz = tmp / "resp.npz"

        meta = {
            "resolved_params": resolved_params,
            "params_spec": {k: list(v) for k, v in params_spec.items()},
            "seed": int(seed),
            "benign_profiles": benign_profiles,
            "adjustment_interval_k": int(adjustment_interval_k),
            "adjustment_mode": adjustment_mode,
            "rule_cfg": rule_cfg or {},
        }
        if static_npz is not None:
            payload: dict[str, Any] = {
                "meta_json": np.asarray(json.dumps(meta, ensure_ascii=False)),
                "policy_source": np.asarray(policy_source),
            }
            if target_queries_override is not None:
                payload["target_queries"] = combined_queries
            np.savez(req_npz, **payload)
            cmd = [sys.executable, "-I", str(WORKER_PATH), str(req_npz), str(resp_npz), str(static_npz)]
        else:
            packed_view = panel.defense_member_view_packed()
            payload = {
                "meta_json": np.asarray(json.dumps(meta, ensure_ascii=False)),
                "policy_source": np.asarray(policy_source),
                "aafs": panel.aafs,
                "truthful": panel.truthful,
                "a_terms": panel.a_terms,
                "b_terms": panel.b_terms,
                "ld_row_of_locus": panel.ld.row_of_locus,
                "ld_indptr": panel.ld.indptr,
                "ld_indices": panel.ld.indices,
                "ld_degree": panel.ld.degree,
                "members_packed": packed_view["members_packed"],
                "def_ref_packed": packed_view["def_ref_packed"],
                "target_queries": combined_queries,
            }
            for name in benign_profiles:
                payload[f"benign_{name}"] = panel.benign_streams[name]
            np.savez(req_npz, **payload)
            cmd = [sys.executable, "-I", str(WORKER_PATH), str(req_npz), str(resp_npz)]

        clean_env = {
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
            "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
            "TEMP": str(run_cwd),
            "TMP": str(run_cwd),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }

        proc = subprocess.Popen(
            cmd,
            cwd=str(run_cwd),
            env=clean_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )

        max_rss_bytes = int(max_memory_mb) * 1024 * 1024
        peak_rss = 0
        timed_out = False
        mem_exceeded = False
        deadline = time.monotonic() + float(timeout_seconds)

        try:
            ps_proc = psutil.Process(proc.pid)
        except psutil.NoSuchProcess:
            ps_proc = None

        while proc.poll() is None:
            if time.monotonic() > deadline:
                timed_out = True
                proc.kill()
                break
            if ps_proc is not None:
                try:
                    rss = ps_proc.memory_info().rss
                    if rss > peak_rss:
                        peak_rss = rss
                    if rss > max_rss_bytes:
                        mem_exceeded = True
                        proc.kill()
                        break
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    ps_proc = None
            time.sleep(0.03)

        stdout_s, stderr_s = proc.communicate(timeout=5)

        if timed_out:
            return {
                "admitted": False,
                "admission_errors": [f"SANDBOX_TIMEOUT: exceeded {timeout_seconds}s"],
                "elapsed_seconds": round(time.time() - t0, 4),
            }
        if mem_exceeded:
            return {
                "admitted": False,
                "admission_errors": [f"SANDBOX_MEMORY_EXCEEDED: peak {peak_rss // (1024*1024)} MB > {max_memory_mb} MB"],
                "elapsed_seconds": round(time.time() - t0, 4),
            }
        if not resp_npz.exists():
            err_tail = (stderr_s or stdout_s or "").strip()[-400:]
            return {
                "admitted": False,
                "admission_errors": [f"SANDBOX_CRASH_EXIT_{proc.returncode}: {err_tail}"],
                "elapsed_seconds": round(time.time() - t0, 4),
            }

        with np.load(resp_npz, allow_pickle=False) as resp:
            status = json.loads(str(resp["status_json"]))
            if not status.get("ok"):
                return {
                    "admitted": False,
                    "admission_errors": [f"RUNTIME_ERROR: {status.get('error', 'unknown')}"],
                    "elapsed_seconds": round(time.time() - t0, 4),
                }
            cat_answers = resp["catalog_answers"].copy()
            benign_answers = {name: resp[f"benign_ans_{name}"].copy() for name in benign_profiles}
            all_target_ans = resp["target_answers"].copy()

    n_atk_q = panel.atk_ref.shape[0]
    return {
        "admitted": True,
        "admission_errors": [],
        "syntax_info": syntax_info,
        "params_spec": params_spec,
        "resolved_params": resolved_params,
        "catalog_answers": cat_answers,
        "benign_answers": benign_answers,
        "member_target_answers": all_target_ans[:n_mem_q],
        "atk_ref_target_answers": all_target_ans[n_mem_q : n_mem_q + n_atk_q],
        "extra_target_answers": all_target_ans[n_mem_q + n_atk_q :],
        "telemetry_samples": status.get("telemetry_samples", []),
        "adjustments": status.get("adjustments", []),
        "peak_rss_mb": round(peak_rss / (1024.0 * 1024.0), 2),
        "elapsed_seconds": round(time.time() - t0, 4),
    }
