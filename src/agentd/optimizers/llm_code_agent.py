"""Three-arm LLM Defense Design Layer and Online Telemetry LLM Monitor."""
from __future__ import annotations

import json
from typing import Any

from agentd.data.summary import build_panel_summary
from agentd.defenses.baselines import REFERENCE_EXPOSURE_POLICY_SOURCE
from agentd.defenses.contract import PolicyContractError, coerce_and_validate_params
from agentd.evaluator.harness import EvaluatorHarness
from agentd.evaluator.logger import EvaluationJournal
from agentd.transport.client import ChatClient
from .defense_library import DefenseLibrary

VALID_ARMS = ("no_feedback", "feedback", "feedback_library_reflection")

CONTRACT_PROMPT_SPEC = """You are designing a deterministic genomic Beacon defense program in Python.
Return ONLY a single JSON object with keys:
  - "rationale": concise 1-3 sentence mechanistic hypothesis
  - "policy_source": complete valid Python source string defining `class Policy:`
  - "params": optional dict overriding declared Policy.PARAMS defaults

Strict Sandbox & Contract Rules (violations fail admission and still consume 1 budget evaluation):
1. Imports: ONLY `import math` and `import numpy as np` are permitted. No `from ... import`, no I/O, no `open`, `print`, `os`, `sys`, `getattr`, or `__dunder__` attributes.
2. Randomness: NEVER call global `np.random.rand` / `choice` / `permutation`. Always construct `rng = np.random.default_rng(seed)` inside `init` using the `seed` integer argument, and derive per-locus deterministic PRF coins so repeated multi-session queries to the same locus are consistent.
3. Required class layout:
   - `PARAMS = {"name": ("float"|"int", low, high, default), ...}` (literal dict, <=16 numeric params)
   - `def init(self, panel_stats, member_view, params, seed) -> dict:`
       * `panel_stats` keys: `n_loci`, `n_members`, `n_def_ref`, `aafs`, `a_terms`, `b_terms`, `ld_row_of_locus`, `ld_indptr`, `ld_indices`, `ld_degree`.
       * `member_view` keys: `truthful` (uint8[M]), `members` (bool[n_members, M]), `def_ref` (bool[n_def_ref, M]).
       * Convention: in LRT (`a_terms < 0` for 'yes', `b_terms > 0` for 'no'), LOWER member score = MORE EXPOSED. Flipping `1 -> 0` increases a carrier's score by `(b_terms - a_terms) > 0`, but if `def_ref` carriers also rise, the adaptive threshold rises too! Use differential gain against low-scoring `def_ref` individuals and consider LD neighbors.
   - `def catalog_responses(self, state) -> np.ndarray:` (optional fast uint8[M] vector for initial state; MUST match `respond(j, initial_state)` on every locus!)
   - `def respond(self, locus, state) -> int:` returns `1` ('yes'), `0` ('no'), or `2` ('refuse'). Keep `respond` and `update` O(1) using precomputed arrays or CSR carrier indices for rare loci (`aafs <= 0.05`)!
   - `def update(self, locus, answer, state) -> None:` updates running state in-place.
   - `def telemetry(self, state) -> dict:` returns ONLY aggregate scalar numbers/booleans or <=16-element quantile lists (NEVER individual vectors).
"""


def build_llm_telemetry_adjuster(client: ChatClient):
    """Create host-mediated online telemetry monitor callback for adjustment_mode='llm'."""
    sys_msg = (
        "You are an online privacy-utility monitor for a genomic Beacon. "
        "Given aggregate telemetry checkpoints and declared parameter bounds, output JSON: "
        '{"adjust": true|false, "new_params": {...}, "reason": "..."}. '
        "Keep parameters strictly within [low, high] and protect benign utility >= target_utility."
    )

    def _adjust(
        *,
        telemetry_samples: list[dict[str, Any]],
        current_params: dict[str, float | int],
        params_spec: dict[str, tuple[str, float | int, float | int, float | int]],
        target_utility: float,
    ) -> tuple[dict[str, float | int] | None, dict[str, Any]]:
        usr_msg = json.dumps(
            {
                "target_utility": target_utility,
                "current_params": current_params,
                "params_bounds": {k: {"type": v[0], "low": v[1], "high": v[2]} for k, v in params_spec.items()},
                "telemetry_checkpoints": telemetry_samples,
            },
            ensure_ascii=False,
        )
        parsed, meta = client.complete_json(role_tag="monitor", system_prompt=sys_msg, user_prompt=usr_msg)
        if not parsed.get("adjust"):
            return None, {"tokens": meta.get("tokens", 0), "reason": str(parsed.get("reason", "no_change"))}
        raw_new = parsed.get("new_params")
        if not isinstance(raw_new, dict):
            return None, {"tokens": meta.get("tokens", 0), "reason": "invalid_new_params"}
        # Host enforces strict bounds; out-of-range proposals are rejected cleanly per v3 §3.4
        merged = dict(current_params)
        merged.update(raw_new)
        try:
            validated = coerce_and_validate_params(params_spec, merged)
        except PolicyContractError:
            return None, {"tokens": meta.get("tokens", 0), "reason": "rejected_out_of_bounds"}
        return validated, {"tokens": meta.get("tokens", 0), "reason": str(parsed.get("reason", "adjusted"))}

    return _adjust


def run_design_loop(
    harness: EvaluatorHarness,
    client: ChatClient,
    *,
    journal: EvaluationJournal,
    utility_threshold: float,
    arm: str = "feedback_library_reflection",
    seed: int = 0,
    adjustment_mode: str = "off",
) -> dict[str, Any]:
    """Execute the LLM Defense Design Layer for up to journal.budget evaluations."""
    if arm not in VALID_ARMS:
        raise ValueError(f"Unknown design arm {arm!r}; expected one of {VALID_ARMS}")

    panel_summary = build_panel_summary(harness.panel, target_utility=utility_threshold)
    library = DefenseLibrary(target_utility=utility_threshold)
    llm_adjuster = build_llm_telemetry_adjuster(client) if adjustment_mode == "llm" else None

    last_code: str | None = None
    last_result: dict[str, Any] | None = None
    last_reflection: dict[str, Any] | None = None
    source_by_round: dict[int, str] = {}

    while journal.remaining > 0:
        round_num = journal.used + 1
        user_payload: dict[str, Any] = {
            "round": round_num,
            "total_budget": journal.budget,
            "objective": (
                f"Minimize worst-case privacy risk (TPR@5%FPR, then Membership Advantage) "
                f"subject to S4 benign stream utility >= {utility_threshold:.4f}."
            ),
            "panel_summary": panel_summary,
            "reference_implementation": REFERENCE_EXPOSURE_POLICY_SOURCE.strip(),
        }

        if arm in ("feedback", "feedback_library_reflection") and last_result is not None:
            feedback_block: dict[str, Any] = {
                "previous_admitted": last_result["admitted"],
                "previous_errors": last_result["admission_errors"],
                "previous_utility": last_result["utility"],
                "previous_risk": last_result["risk"],
                "previous_per_attack": last_result["per_attack"],
                "previous_code": last_code,
            }
            user_payload["previous_round_feedback"] = feedback_block

        if arm == "feedback_library_reflection":
            user_payload["defense_library_digest"] = library.summarize_for_prompt()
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
                print(f"[design_loop] Stopping cleanly at round {round_num}: {exc}", flush=True)
                break
            cand_source = ""
            cand_params = None
            rationale = f"Generator output parse error: {exc}"

        res = harness.evaluate(
            cand_source,
            params=cand_params,
            seed=seed,
            adjustment_mode=adjustment_mode,
            target_utility_hint=utility_threshold,
            journal=journal,
            llm_adjuster=llm_adjuster,
            tokens_used=gen_tokens,
            metadata={"arm": arm, "rationale": rationale, "model": client.model_name},
        )

        reflection: dict[str, Any] | None = None
        if arm == "feedback_library_reflection" and journal.remaining > 0:
            refl_sys = (
                "You are a genomic privacy reflection analyst. Analyze the latest Beacon defense evaluation "
                "and return JSON with keys: 'strongest_attack', 'diagnosis', 'next_action'. "
                "Be quantitative about utility slack/deficit and why the worst attack succeeded."
            )
            refl_usr = json.dumps(
                {
                    "target_utility": utility_threshold,
                    "round": round_num,
                    "rationale": rationale,
                    "admitted": res["admitted"],
                    "admission_errors": res["admission_errors"],
                    "utility": res["utility"],
                    "risk": res["risk"],
                    "per_attack": res["per_attack"],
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
                reflection = {"strongest_attack": "unknown", "diagnosis": "reflection_parse_error", "next_action": "retry"}

        library.add_entry(
            step=round_num,
            rationale=rationale,
            params=res.get("resolved_params", cand_params or {}),
            result=res,
            reflection=reflection,
        )
        source_by_round[round_num] = cand_source
        last_code = cand_source
        last_result = res
        last_reflection = reflection

    best_rec = journal.select_best(utility_threshold)
    winning_source = source_by_round.get(int(best_rec["round"])) if best_rec is not None else None
    return {
        "arm": arm,
        "model": client.model_name,
        "seed": seed,
        "target_utility": utility_threshold,
        "adjustment_mode": adjustment_mode,
        "evaluations_used": journal.used,
        "total_tokens_used": client.total_tokens_used,
        "best_selected": best_rec,
        "winning_policy_source": winning_source,
        "library_summary": library.summarize_for_prompt(max_top=5, max_recent=5),
    }
