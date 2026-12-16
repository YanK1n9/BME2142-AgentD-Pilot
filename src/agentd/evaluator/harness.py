"""Main Evaluator Harness: runs sandboxed Policy, scores utility & attacks, and logs JSONL."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentd.attacks.lrt import (
    BaseLrtCache,
    evaluate_catalog_attacks,
    evaluate_sequential_lrt,
)
from agentd.attacks.whitebox import (
    build_maf_evasion_queries,
    detect_policy_aaf_cliff,
    evaluate_wb_maf_window_evasion,
    evaluate_wb_prefix_stopping_lrt,
)
from agentd.data.panel2023 import AGENTD_ROOT, SubBeaconPanel, load_subbeacon
from agentd.defenses.contract import PolicyContractError, coerce_and_validate_params
from agentd.defenses.sandbox_exec import execute_policy_in_sandbox, extract_and_validate_params_spec
from agentd.evaluator.logger import EvaluationJournal
from agentd.evaluator.metrics import compute_benign_utility


class EvaluatorHarness:
    """Trusted host evaluator for tuning/design runs on the ``tune`` Sub-Beacon."""

    def __init__(
        self,
        panel: SubBeaconPanel | None = None,
        *,
        protocol_version: str = "v1",
        root: Path = AGENTD_ROOT,
        include_correl_round1: bool = False,
        include_whitebox_round2: bool = False,
        min_admission_utility: float | None = None,
    ) -> None:
        self.root = Path(root)
        self.protocol_version = protocol_version
        self.protocol = json.loads((self.root / "configs" / f"protocol_{protocol_version}.json").read_text(encoding="utf-8"))
        self.panel = panel if panel is not None else load_subbeacon("tune", protocol_version=protocol_version, root=self.root)
        if self.panel.split != "tune":
            raise PermissionError("EvaluatorHarness is strictly restricted to split='tune'.")
        self.base_cache = BaseLrtCache.build(self.panel)
        self.include_correl_round1 = bool(include_correl_round1)
        self.include_whitebox_round2 = bool(include_whitebox_round2)
        self.min_admission_utility = min_admission_utility
        self._evasion_query_cache: dict[float, tuple[Any, Any]] = {}

    def evaluate(
        self,
        policy_source: str,
        params: dict[str, Any] | None = None,
        *,
        seed: int = 0,
        adjustment_mode: str = "off",
        target_utility_hint: float = 0.95,
        journal: EvaluationJournal | None = None,
        llm_adjuster: Any | None = None,
        tokens_used: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute one candidate evaluation, deduct budget if journaled, and return structured result."""
        step = journal.reserve_step() if journal is not None else 0

        target_override = None
        wb_evade_pair = None
        detected_cliff = 0.035
        if self.include_whitebox_round2:
            try:
                p_spec = extract_and_validate_params_spec(policy_source)
                res_p = coerce_and_validate_params(p_spec, params)
                detected_cliff = detect_policy_aaf_cliff(policy_source, res_p)
            except PolicyContractError:
                detected_cliff = 0.035
            mem_ev, atk_ev = build_maf_evasion_queries(
                self.panel,
                detected_cliff,
                budget=int(self.panel.member_rare_queries.shape[1]),
                cache=self._evasion_query_cache,
            )
            wb_evade_pair = (mem_ev, atk_ev)
            import numpy as np
            target_override = np.concatenate(
                [self.panel.member_rare_queries, self.panel.atk_ref_rare_queries, mem_ev, atk_ev],
                axis=0,
            )

        sbx = execute_policy_in_sandbox(
            policy_source,
            self.panel,
            params=params,
            seed=seed,
            target_queries_override=target_override,
            adjustment_interval_k=int(self.protocol["attacks"]["adjustment_interval_k"]),
            adjustment_mode="fixed_rule" if adjustment_mode == "fixed_rule" else "off",
            rule_cfg={"target_utility": target_utility_hint},
            timeout_seconds=float(self.protocol["sandbox_and_budget"]["timeout_seconds"]),
            max_memory_mb=int(self.protocol["sandbox_and_budget"]["max_memory_mb"]),
        )

        # Optional online LLM monitor pass (host-mediated, reading ONLY validated aggregate telemetry!)
        llm_adj_tokens = 0
        adjustments = list(sbx.get("adjustments", []))
        if sbx["admitted"] and adjustment_mode == "llm" and llm_adjuster is not None:
            new_p, adj_meta = llm_adjuster(
                telemetry_samples=sbx.get("telemetry_samples", []),
                current_params=sbx["resolved_params"],
                params_spec=sbx["params_spec"],
                target_utility=target_utility_hint,
            )
            llm_adj_tokens += int(adj_meta.get("tokens", 0))
            if new_p is not None and new_p != sbx["resolved_params"]:
                adjustments.append({"mode": "llm_monitor", "new_params": new_p, "reason": adj_meta.get("reason", "")})
                sbx2 = execute_policy_in_sandbox(
                    policy_source,
                    self.panel,
                    params=new_p,
                    seed=seed,
                    target_queries_override=target_override,
                    adjustment_interval_k=int(self.protocol["attacks"]["adjustment_interval_k"]),
                    adjustment_mode="off",
                    timeout_seconds=float(self.protocol["sandbox_and_budget"]["timeout_seconds"]),
                    max_memory_mb=int(self.protocol["sandbox_and_budget"]["max_memory_mb"]),
                )
                if sbx2["admitted"]:
                    sbx = sbx2

        if not sbx["admitted"]:
            result = {
                "admitted": False,
                "admission_errors": sbx["admission_errors"],
                "utility": None,
                "risk": None,
                "per_attack": None,
                "adjustments": [],
                "telemetry_samples": [],
                "cost": {"evals": 1, "tokens": int(tokens_used + llm_adj_tokens)},
                "elapsed_seconds": sbx["elapsed_seconds"],
                "error": "; ".join(sbx["admission_errors"]),
            }
            if journal is not None:
                journal.append(step, policy_source=policy_source, params=params or {}, result=result, metadata=metadata)
            return result

        util = compute_benign_utility(
            sbx["benign_answers"], self.panel.truthful, self.panel.benign_streams
        )

        # Optional hard utility admission floor
        if self.min_admission_utility is not None and util["mean"] < self.min_admission_utility:
            err = f"UTILITY_BELOW_ADMISSION_FLOOR: {util['mean']:.4f} < {self.min_admission_utility:.4f}"
            result = {
                "admitted": False,
                "admission_errors": [err],
                "utility": util,
                "risk": None,
                "per_attack": None,
                "adjustments": adjustments,
                "telemetry_samples": sbx["telemetry_samples"],
                "cost": {"evals": 1, "tokens": int(tokens_used + llm_adj_tokens)},
                "elapsed_seconds": sbx["elapsed_seconds"],
                "error": err,
            }
            if journal is not None:
                journal.append(
                    step,
                    policy_source=policy_source,
                    params=sbx["resolved_params"],
                    result=result,
                    metadata=metadata,
                )
            return result

        per_attack = evaluate_catalog_attacks(
            self.panel,
            sbx["catalog_answers"],
            base_cache=self.base_cache,
            fixed_theta=float(self.protocol["attacks"]["fixed_lrt_threshold_n100"]),
            k_percentile=float(self.protocol["attacks"]["adaptive_k_percentile"]),
            include_correl_round1=self.include_correl_round1,
        )
        per_attack["lrt_sequential_rare"] = evaluate_sequential_lrt(
            self.panel,
            sbx["member_target_answers"],
            sbx["atk_ref_target_answers"],
            k_percentile=float(self.protocol["attacks"]["adaptive_k_percentile"]),
        )
        if self.include_whitebox_round2:
            per_attack["wb_prefix_stopping_lrt"] = evaluate_wb_prefix_stopping_lrt(
                self.panel,
                sbx["member_target_answers"],
                sbx["atk_ref_target_answers"],
                k_percentile=float(self.protocol["attacks"]["adaptive_k_percentile"]),
            )
            extra_ans = sbx.get("extra_target_answers")
            if wb_evade_pair is not None and extra_ans is not None and extra_ans.shape[0] == (
                self.panel.n_members + self.panel.atk_ref.shape[0]
            ):
                n_m = self.panel.n_members
                per_attack["wb_maf_window_evasion"] = evaluate_wb_maf_window_evasion(
                    self.panel,
                    wb_evade_pair[0],
                    wb_evade_pair[1],
                    extra_ans[:n_m],
                    extra_ans[n_m:],
                    detected_aaf_cliff=detected_cliff,
                    k_percentile=float(self.protocol["attacks"]["adaptive_k_percentile"]),
                )

        worst_tpr5 = max(m["tpr_at_5fpr"] for m in per_attack.values())
        worst_adv = max(m["advantage"] for m in per_attack.values())
        worst_adv_ks = max(m["advantage_ks"] for m in per_attack.values())
        worst_exposed = max(m["exposed_strict"] for m in per_attack.values())
        worst_attack_name = max(per_attack.items(), key=lambda kv: (kv[1]["tpr_at_5fpr"], kv[1]["advantage"]))[0]

        result = {
            "admitted": True,
            "admission_errors": [],
            "resolved_params": sbx["resolved_params"],
            "utility": util,
            "risk": {
                "tpr_at_5fpr": round(worst_tpr5, 6),
                "advantage": round(worst_adv, 6),
                "advantage_ks": round(worst_adv_ks, 6),
                "exposed_strict": round(worst_exposed, 6),
                "privacy_strict": round(1.0 - worst_exposed, 6),
                "worst_attack": worst_attack_name,
            },
            "per_attack": per_attack,
            "adjustments": adjustments,
            "telemetry_samples": sbx["telemetry_samples"],
            "cost": {"evals": 1, "tokens": int(tokens_used + llm_adj_tokens)},
            "peak_rss_mb": sbx["peak_rss_mb"],
            "elapsed_seconds": sbx["elapsed_seconds"],
            "error": None,
        }
        if journal is not None:
            journal.append(
                step,
                policy_source=policy_source,
                params=sbx["resolved_params"],
                result=result,
                metadata=metadata,
            )
        return result
