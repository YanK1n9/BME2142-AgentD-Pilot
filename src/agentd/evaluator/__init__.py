"""Evaluation metrics, harness, and append-only audit logger."""
from .logger import BudgetExhaustedError, EvaluationJournal, sha256_text
from .metrics import (
    ANSWER_NO,
    ANSWER_REFUSE,
    ANSWER_YES,
    compute_attack_metrics,
    compute_benign_utility,
)

__all__ = [
    "ANSWER_NO",
    "ANSWER_REFUSE",
    "ANSWER_YES",
    "BudgetExhaustedError",
    "EvaluationJournal",
    "compute_attack_metrics",
    "compute_benign_utility",
    "sha256_text",
]
