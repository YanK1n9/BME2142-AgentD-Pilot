"""AgentD-Hybrid: Outer-Loop Reflective LLM Program Synthesis + Inner-Loop Utility-Aware Calibration.

Resolves the hard-utility-gate calibration bottleneck of pure LLM synthesis under an STRICTLY EQUAL
evaluation budget B (default B=20 = 5 outer structural LLM rounds x 4 inner calibration evaluations).
Every single evaluation (admitted, rejected, or inner-calibrated) consumes 1 unit from EvaluationJournal.
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from agentd.data.summary import build_panel_summary
from agentd.defenses.baselines import REFERENCE_EXPOSURE_POLICY_SOURCE
from agentd.defenses.sandbox_exec import extract_and_validate_params_spec
from agentd.evaluator.harness import EvaluatorHarness
from agentd.evaluator.logger import EvaluationJournal
from agentd.transport.client import ChatClient
from .defense_library import DefenseLibrary
from .llm_code_agent import CONTRACT_PROMPT_SPEC, build_llm_telemetry_adjuster
from .search_baselines import _scalar_loss


def _classify_param_direction(name: str) -> int:
    """Heuristic monotone impact on flip intensity (+1 = more flips/lower utility; -1 = fewer flips/higher utility; 0 = structural)."""
    kl = name.lower()
    if any(tok in kl for tok in ("cap", "threshold", "floor", "vote", "patience")):
        return -1
    if any(tok in kl for tok in ("share", "fraction", "budget", "prob", "rate", "flip", "noise", "mask", "override")):
        return +1
    return 0


def _propose_inner_calibration_params(
    params_spec: dict[str, tuple[str, float | int, float | int, float | int]],
    trial_history: list[tuple[dict[str, float | int], dict[str, Any]]],
    *,
    utility_threshold: float,
    rng: np.random.Generator,
) -> dict[str, float | int]:
    """Propose next inner-loop parameter vector targeting feasible boundary U in [tau + 0.0008, tau + 0.0035]."""
    keys = list(params_spec.keys())
    directions = {k: _classify_param_direction(k) for k in keys}
    has_rate_knobs = any(d != 0 for d in directions.values())

    def clip_cast(k: str, val: float) -> float | int:
        t_str, low, high, _ = params_spec[k]
        v = float(np.clip(val, float(low), float(high)))
        if t_str == "int":
            return int(np.clip(round(v), int(low), int(high)))
        return v

    last_p, last_res = trial_history[-1]
    u_last = float(last_res["utility"]["mean"])
    target_u = min(0.9985, utility_threshold + 0.0018)

    # If we have >=2 points with differing utilities, try 1D secant interpolation along their connecting segment
    if len(trial_history) >= 2:
        # Check if we bracket target_u or have clear slope
        u_vals = [float(r["utility"]["mean"]) for _, r in trial_history]
        p_vals = [p for p, _ in trial_history]
        best_feasible_idx = [
            i for i, u in enumerate(u_vals) if u >= utility_threshold
        ]
        infeasible_idx = [
            i for i, u in enumerate(u_vals) if u < utility_threshold
        ]
        if best_feasible_idx and infeasible_idx:
            # Exact bracket between best feasible and closest infeasible!
            i_f = min(
                best_feasible_idx,
                key=lambda i: (
                    float(trial_history[i][1]["risk"]["tpr_at_5fpr"]),
                    float(trial_history[i][1]["risk"]["advantage"]),
                ),
            )
            i_inf = max(infeasible_idx, key=lambda i: u_vals[i])
            u_f, u_inf = u_vals[i_f], u_vals[i_inf]
            # Aim safely inside feasible side (alpha=1 -> feasible point, alpha=0 -> infeasible point)
            denom = max(1e-6, u_f - u_inf)
            w_f = float(np.clip((target_u - u_inf) / denom, 0.35, 0.90))
            out: dict[str, float | int] = {}
            for k in keys:
                pf, pinf = float(p_vals[i_f][k]), float(p_vals[i_inf][k])
                base_v = w_f * pf + (1.0 - w_f) * pinf
                # Add tiny structural jitter on neutral parameters to explore risk reduction simultaneously
                if directions[k] == 0:
                    _, low, high, _ = params_spec[k]
                    base_v += float(rng.normal(0.0, 0.08 * (float(high) - float(low))))
                out[k] = clip_cast(k, base_v)
            return out

    # Proportional utility-deficit / utility-slack scaling + local TPE-style structural exploration
    loss_now = max(1e-4, 1.0 - u_last)
    loss_goal = max(1e-4, 1.0 - target_u)
    ratio = float(np.clip(loss_goal / loss_now, 0.15, 3.8))

    # Pick anchor: best point so far by scalarized constrained loss
    best_p, best_r = min(trial_history, key=lambda pr: _scalar_loss(pr[1], utility_threshold))
    u_anchor = float(best_r["utility"]["mean"])
    ratio_anchor = float(np.clip(loss_goal / max(1e-4, 1.0 - u_anchor), 0.15, 3.8))

    # If anchor is already nicely positioned near target_u (within 0.0025), explore structural knobs around anchor!
    near_boundary = (u_anchor >= utility_threshold) and (u_anchor <= utility_threshold + 0.0035)

    out = {}
    for k in keys:
        _, low, high, _ = params_spec[k]
        lo, hi = float(low), float(high)
        cur = float(best_p[k])
        d = directions[k]
        if near_boundary:
            sigma = 0.06 if d != 0 else 0.18
            out[k] = clip_cast(k, cur + float(rng.normal(0.0, sigma * (hi - lo))))
        elif d == +1:
            # Scale distance above `lo` by ratio_anchor (shrink flips if U < tau; expand flips if U >> tau)
            scaled = lo + (cur - lo) * ratio_anchor
            if abs(scaled - cur) < 1e-6 * (hi - lo) and ratio_anchor > 1.05:
                scaled = lo + 0.20 * (hi - lo)
            out[k] = clip_cast(k, scaled)
        elif d == -1:
            # Inverse direction (e.g., leak_cap: if U < tau, increase cap toward hi; if U >> tau, tighten toward lo)
            inv = float(np.clip(1.0 / max(ratio_anchor, 0.1), 0.25, 3.5))
            scaled = lo + (cur - lo) * inv
            out[k] = clip_cast(k, scaled)
        else:
            sigma = 0.14 if has_rate_knobs else 0.25
            out[k] = clip_cast(k, cur + float(rng.normal(0.0, sigma * (hi - lo))))
    return out


def run_hybrid_design_loop(
    harness: EvaluatorHarness,
    client: ChatClient,
    *,
    journal: EvaluationJournal,
    utility_threshold: float,
    inner_evals_per_round: int = 4,
    seed: int = 0,
    adjustment_mode: str = "off",
    extra_attack_context: str | None = None,
) -> dict[str, Any]:
    """Execute AgentD-Hybrid (outer reflective LLM synthesis + inner utility-boundary calibration)."""
    panel_summary = build_panel_summary(harness.panel, target_utility=utility_threshold)
    library = DefenseLibrary(target_utility=utility_threshold)
    llm_adjuster = build_llm_telemetry_adjuster(client) if adjustment_mode == "llm" else None
    rng = np.random.default_rng(np.random.SeedSequence([20261211, 500, seed]))

    last_code: str | None = None
    last_best_result: dict[str, Any] | None = None
    last_reflection: dict[str, Any] | None = None
    source_by_step: dict[int, str] = {}
    outer_round = 0

    while journal.remaining > 0:
        outer_round += 1
        k_budget = min(inner_evals_per_round, journal.remaining)
        obj_text = (
            f"Minimize worst-case privacy risk (TPR@5%FPR, then Membership Advantage) "
            f"subject to S4 benign stream utility >= {utility_threshold:.4f}. "
            f"Note: after your proposed Policy is validated, an inner calibrator will automatically test up to "
            f"{k_budget} parameter settings of your Policy.PARAMS to align utility near {utility_threshold:.4f}, "
            f"so expose clean continuous budget/threshold knobs in PARAMS!"
        )
        if extra_attack_context:
            obj_text += " " + extra_attack_context

        user_payload: dict[str, Any] = {
            "seed": int(seed),
            "outer_round": outer_round,
            "remaining_total_evals": journal.remaining,
            "inner_calibration_evals": k_budget,
            "objective": obj_text,
            "panel_summary": panel_summary,
            "reference_implementation": REFERENCE_EXPOSURE_POLICY_SOURCE.strip(),
            "defense_library_digest": library.summarize_for_prompt(),
        }
        if last_best_result is not None:
            user_payload["previous_round_best_calibrated"] = {
                "admitted": last_best_result["admitted"],
                "admission_errors": last_best_result["admission_errors"],
                "resolved_params": last_best_result.get("resolved_params"),
                "utility": last_best_result["utility"],
                "risk": last_best_result["risk"],
                "per_attack": last_best_result["per_attack"],
                "previous_code": last_code,
            }
        if last_reflection is not None:
            user_payload["latest_reflection"] = last_reflection

        gen_tokens = 0
        try:
            proposal, gen_meta = client.complete_json(
                role_tag="generator",
                system_prompt=CONTRACT_PROMPT_SPEC,
                user_prompt=json.dumps(user_payload, ensure_ascii=False, indent=2),
            )
            gen_tokens += int(gen_meta.get("tokens", 0))
            cand_source = str(proposal.get("policy_source", ""))
            cand_params = proposal.get("params") if isinstance(proposal.get("params"), dict) else None
            rationale = str(proposal.get("rationale", ""))
        except Exception as exc:
            if "TOKEN_CAP_EXCEEDED" in str(exc):
                print(f"[hybrid_loop] Stopping cleanly at outer round {outer_round}: {exc}", flush=True)
                break
            cand_source = ""
            cand_params = None
            rationale = f"Generator output parse error: {exc}"

        # Inner Eval 1: evaluate LLM's proposed code + initial params
        step_idx_1 = journal.used + 1
        res1 = harness.evaluate(
            cand_source,
            params=cand_params,
            seed=seed,
            adjustment_mode=adjustment_mode,
            target_utility_hint=utility_threshold,
            journal=journal,
            llm_adjuster=llm_adjuster,
            tokens_used=gen_tokens,
            metadata={
                "arm": "hybrid_llm_tpe",
                "outer_round": outer_round,
                "inner_step": 1,
                "rationale": rationale,
                "model": client.model_name,
            },
        )
        source_by_step[step_idx_1] = cand_source

        round_trials: list[tuple[dict[str, float | int], dict[str, Any]]] = []
        if res1["admitted"]:
            params_spec = extract_and_validate_params_spec(cand_source)
            round_trials.append((dict(res1["resolved_params"]), res1))

            # Inner Evals 2..k_budget: utility-boundary secant + local structural calibration
            for inner_k in range(2, k_budget + 1):
                if journal.remaining <= 0 or len(params_spec) == 0:
                    break
                next_p = _propose_inner_calibration_params(
                    params_spec,
                    round_trials,
                    utility_threshold=utility_threshold,
                    rng=rng,
                )
                step_idx_k = journal.used + 1
                res_k = harness.evaluate(
                    cand_source,
                    params=next_p,
                    seed=seed,
                    adjustment_mode=adjustment_mode,
                    target_utility_hint=utility_threshold,
                    journal=journal,
                    llm_adjuster=llm_adjuster,
                    tokens_used=0,
                    metadata={
                        "arm": "hybrid_llm_tpe",
                        "outer_round": outer_round,
                        "inner_step": inner_k,
                        "rationale": f"[Inner cal {inner_k}/{k_budget}] {rationale}",
                        "model": client.model_name,
                    },
                )
                source_by_step[step_idx_k] = cand_source
                if res_k["admitted"]:
                    round_trials.append((dict(res_k["resolved_params"]), res_k))

        # Select best trial of this outer round (preferring feasible U >= tau with lowest risk)
        if round_trials:
            best_p_round, best_res_round = min(
                round_trials, key=lambda pr: _scalar_loss(pr[1], utility_threshold)
            )
            traj_digest = [
                {
                    "inner_step": idx + 1,
                    "params": p,
                    "utility_mean": r["utility"]["mean"],
                    "worst_tpr5": r["risk"]["tpr_at_5fpr"],
                    "worst_attack": r["risk"]["worst_attack"],
                }
                for idx, (p, r) in enumerate(round_trials)
            ]
        else:
            best_p_round = cand_params or {}
            best_res_round = res1
            traj_digest = []

        reflection: dict[str, Any] | None = None
        if journal.remaining > 0:
            refl_sys = (
                "You are a genomic privacy reflection analyst for a hybrid LLM-synthesis + inner-parameter-calibration agent. "
                "Analyze the inner-calibrated trajectory of the latest Beacon Policy architecture and return JSON with keys: "
                "'strongest_attack', 'diagnosis', 'next_action'. Distinguish true algorithmic/structural bottlenecks from "
                "mere parameter scaling, and propose a concrete code-level improvement for the next outer round."
            )
            refl_usr = json.dumps(
                {
                    "target_utility": utility_threshold,
                    "outer_round": outer_round,
                    "rationale": rationale,
                    "admitted": best_res_round["admitted"],
                    "admission_errors": best_res_round["admission_errors"],
                    "best_calibrated_utility": best_res_round["utility"],
                    "best_calibrated_risk": best_res_round["risk"],
                    "best_calibrated_per_attack": best_res_round["per_attack"],
                    "inner_calibration_trajectory": traj_digest,
                },
                ensure_ascii=False,
            )
            try:
                reflection, _ = client.complete_json(
                    role_tag="reflector",
                    system_prompt=refl_sys,
                    user_prompt=refl_usr,
                )
            except Exception:
                reflection = {
                    "strongest_attack": "unknown",
                    "diagnosis": "reflection_parse_error",
                    "next_action": "refine scoring and online guard",
                }

        library.add_entry(
            step=outer_round,
            rationale=rationale,
            params=best_p_round,
            result=best_res_round,
            reflection=reflection,
        )
        last_code = cand_source
        last_best_result = best_res_round
        last_reflection = reflection

    best_rec = journal.select_best(utility_threshold)
    winning_source = source_by_step.get(int(best_rec["round"])) if best_rec is not None else None
    return {
        "arm": "hybrid_llm_tpe",
        "model": client.model_name,
        "seed": seed,
        "target_utility": utility_threshold,
        "inner_evals_per_round": inner_evals_per_round,
        "adjustment_mode": adjustment_mode,
        "evaluations_used": journal.used,
        "outer_rounds_completed": outer_round,
        "total_tokens_used": client.total_tokens_used,
        "best_selected": best_rec,
        "winning_policy_source": winning_source,
        "library_summary": library.summarize_for_prompt(max_top=5, max_recent=5),
    }
