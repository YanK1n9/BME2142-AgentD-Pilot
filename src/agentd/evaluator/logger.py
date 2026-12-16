"""Append-only JSONL evaluation logger and strict evaluation budget accountant."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class BudgetExhaustedError(RuntimeError):
    """Raised when an optimizer attempts more evaluations than its allocated budget B."""


class EvaluationJournal:
    """Append-only fsynced JSONL record of every evaluation step (admitted or rejected)."""

    def __init__(self, log_path: Path, *, budget: int, arm: str, seed: int) -> None:
        if budget < 1:
            raise ValueError(f"Budget must be >= 1, got {budget}")
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.budget = int(budget)
        self.arm = str(arm)
        self.seed = int(seed)
        self.used = 0
        self.records: list[dict] = []

        if self.log_path.exists():
            with self.log_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        self.records.append(rec)
                        self.used += 1

    @property
    def remaining(self) -> int:
        return max(0, self.budget - self.used)

    def reserve_step(self) -> int:
        if self.used >= self.budget:
            raise BudgetExhaustedError(
                f"Evaluation budget exhausted for arm={self.arm!r}, seed={self.seed}: "
                f"used {self.used}/{self.budget}"
            )
        self.used += 1
        return self.used

    def append(self, step: int, *, policy_source: str, params: dict, result: dict, metadata: dict | None = None) -> dict:
        record = {
            "schema": "agentd-eval-record/1",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "arm": self.arm,
            "seed": self.seed,
            "round": int(step),
            "budget": self.budget,
            "policy_sha256": sha256_text(policy_source),
            "params": params,
            "result": result,
            "metadata": metadata or {},
        }
        line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        self.records.append(record)
        return record

    def select_best(self, utility_threshold: float) -> dict | None:
        """Select best admitted candidate meeting U >= tau by min worst tpr_at_5fpr, then min advantage, then max U."""
        feasible = [
            rec
            for rec in self.records
            if rec["result"].get("admitted") is True
            and float(rec["result"]["utility"]["mean"]) >= utility_threshold
        ]
        if not feasible:
            return None
        return min(
            feasible,
            key=lambda r: (
                float(r["result"]["risk"]["tpr_at_5fpr"]),
                float(r["result"]["risk"]["advantage"]),
                -float(r["result"]["utility"]["mean"]),
                int(r["round"]),
            ),
        )
