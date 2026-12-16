"""Structured Defense Library storing design hypotheses, outcomes, and reflection lessons."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DefenseLibrary:
    """In-memory and serializable memory of tested defense mechanisms for the Design Layer."""

    target_utility: float
    entries: list[dict[str, Any]] = field(default_factory=list)

    def add_entry(
        self,
        *,
        step: int,
        rationale: str,
        params: dict[str, Any],
        result: dict[str, Any],
        reflection: dict[str, Any] | None = None,
    ) -> None:
        if not result.get("admitted"):
            self.entries.append(
                {
                    "round": step,
                    "admitted": False,
                    "errors": result.get("admission_errors", []),
                    "rationale": rationale[:240],
                    "lesson": (reflection or {}).get("next_action", "Fix contract/AST admission error."),
                }
            )
            return

        self.entries.append(
            {
                "round": step,
                "admitted": True,
                "utility_mean": result["utility"]["mean"],
                "feasible": bool(result["utility"]["mean"] >= self.target_utility),
                "worst_tpr_at_5fpr": result["risk"]["tpr_at_5fpr"],
                "worst_advantage": result["risk"]["advantage"],
                "worst_attack": result["risk"]["worst_attack"],
                "per_attack_tpr5": {k: v["tpr_at_5fpr"] for k, v in result["per_attack"].items()},
                "params": params,
                "rationale": rationale[:240],
                "diagnosis": (reflection or {}).get("diagnosis", ""),
                "next_action": (reflection or {}).get("next_action", ""),
            }
        )

    def summarize_for_prompt(self, max_top: int = 3, max_recent: int = 3) -> dict[str, Any]:
        admitted = [e for e in self.entries if e.get("admitted")]
        feasible = sorted(
            [e for e in admitted if e.get("feasible")],
            key=lambda x: (x["worst_tpr_at_5fpr"], x["worst_advantage"], -x["utility_mean"]),
        )
        infeasible = sorted(
            [e for e in admitted if not e.get("feasible")],
            key=lambda x: abs(x["utility_mean"] - self.target_utility),
        )
        failures = [e for e in self.entries if not e.get("admitted")]
        return {
            "total_evaluated": len(self.entries),
            "feasible_count": len(feasible),
            "rejected_count": len(failures),
            "top_feasible_defenses": feasible[:max_top],
            "closest_infeasible_defenses": infeasible[:2],
            "recent_entries": self.entries[-max_recent:],
        }
