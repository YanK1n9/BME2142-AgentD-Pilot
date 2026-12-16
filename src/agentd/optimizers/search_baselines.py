"""Parameter search baselines: Default, Random Search, Grid Search, and Bayesian Optimization (TPE).

Operates under the exact same EvaluationJournal budget B as the LLM Defense Agent.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from agentd.defenses.sandbox_exec import extract_and_validate_params_spec
from agentd.evaluator.harness import EvaluatorHarness
from agentd.evaluator.logger import EvaluationJournal


def _sample_uniform_param(rng: np.random.Generator, spec: tuple[str, float | int, float | int, float | int]) -> float | int:
    t_str, low, high, _ = spec
    if t_str == "int":
        return int(rng.integers(int(low), int(high) + 1))
    return float(rng.uniform(float(low), float(high)))


def _scalar_loss(result: dict[str, Any], utility_threshold: float) -> float:
    """Scalarize constrained privacy-utility objective for TPE split (lower is better)."""
    if not result.get("admitted"):
        return 1000.0
    u = float(result["utility"]["mean"])
    if u < utility_threshold:
        # Smooth infeasibility penalty guiding TPE toward feasible utility region U >= tau
        return 10.0 + 200.0 * (utility_threshold - u) + float(result["risk"]["tpr_at_5fpr"])
    return float(result["risk"]["tpr_at_5fpr"]) + 0.02 * float(result["risk"]["advantage"]) - 0.01 * (u - utility_threshold)


def run_random_search(
    harness: EvaluatorHarness,
    policy_source: str,
    *,
    journal: EvaluationJournal,
    utility_threshold: float,
    seed: int = 0,
    include_default_first: bool = True,
) -> dict[str, Any] | None:
    """Evaluate random parameter configurations within Policy.PARAMS under budget B."""
    params_spec = extract_and_validate_params_spec(policy_source)
    rng = np.random.default_rng(np.random.SeedSequence([20261209, 200, seed]))

    while journal.remaining > 0:
        if include_default_first and journal.used == 0:
            cand_params = {k: spec[3] for k, spec in params_spec.items()}
        else:
            cand_params = {k: _sample_uniform_param(rng, spec) for k, spec in params_spec.items()}
        harness.evaluate(
            policy_source,
            params=cand_params,
            seed=seed,
            target_utility_hint=utility_threshold,
            journal=journal,
            metadata={"optimizer": "random_search", "target_utility": utility_threshold},
        )
    return journal.select_best(utility_threshold)


def run_tpe_search(
    harness: EvaluatorHarness,
    policy_source: str,
    *,
    journal: EvaluationJournal,
    utility_threshold: float,
    seed: int = 0,
    n_startup: int = 5,
    gamma: float = 0.30,
    n_ei_candidates: int = 64,
) -> dict[str, Any] | None:
    """Tree-structured Parzen Estimator (TPE, Bergstra et al. 2011) over Policy.PARAMS."""
    params_spec = extract_and_validate_params_spec(policy_source)
    keys = list(params_spec.keys())
    rng = np.random.default_rng(np.random.SeedSequence([20261209, 300, seed]))

    history_x: list[np.ndarray] = []
    history_loss: list[float] = []

    def to_unit(p_dict: dict[str, float | int]) -> np.ndarray:
        vec = np.zeros(len(keys), dtype=np.float64)
        for idx, k in enumerate(keys):
            _, low, high, _ = params_spec[k]
            span = float(high) - float(low)
            vec[idx] = 0.5 if span <= 0 else (float(p_dict[k]) - float(low)) / span
        return vec

    def from_unit(vec: np.ndarray) -> dict[str, float | int]:
        out: dict[str, float | int] = {}
        for idx, k in enumerate(keys):
            t_str, low, high, _ = params_spec[k]
            val = float(low) + float(np.clip(vec[idx], 0.0, 1.0)) * (float(high) - float(low))
            if t_str == "int":
                out[k] = int(np.clip(round(val), int(low), int(high)))
            else:
                out[k] = float(np.clip(val, float(low), float(high)))
        return out

    while journal.remaining > 0:
        if len(history_x) == 0:
            # Step 1: start from default configuration
            cand_params = {k: spec[3] for k, spec in params_spec.items()}
        elif len(history_x) < max(3, n_startup):
            # Startup exploration via stratified Latin-like random draws
            cand_params = {k: _sample_uniform_param(rng, params_spec[k]) for k in keys}
        else:
            x_mat = np.stack(history_x, axis=0)  # (N, D)
            losses = np.asarray(history_loss, dtype=np.float64)
            order = np.argsort(losses)
            n_good = max(2, int(math.ceil(gamma * len(losses))))
            n_good = min(n_good, len(losses) - 1)
            good_x = x_mat[order[:n_good]]
            bad_x = x_mat[order[n_good:]]

            # Adaptive bandwidth Scott-style in unit hypercube
            bw_good = max(0.06, 0.45 * (good_x.shape[0] ** (-1.0 / (len(keys) + 4))))
            bw_bad = max(0.10, 0.55 * (bad_x.shape[0] ** (-1.0 / (len(keys) + 4))))

            # Propose candidate pool from mixture of good-KDE + uniform prior
            pool: list[np.ndarray] = []
            for _ in range(n_ei_candidates):
                if rng.random() < 0.85:
                    center = good_x[int(rng.integers(0, good_x.shape[0]))]
                    prop = np.clip(center + rng.normal(0.0, bw_good, size=len(keys)), 0.0, 1.0)
                else:
                    prop = rng.uniform(0.0, 1.0, size=len(keys))
                pool.append(prop)
            pool_mat = np.stack(pool, axis=0)  # (C, D)

            # Evaluate log l(x) - log g(x)
            diff_g = (pool_mat[:, None, :] - good_x[None, :, :]) / bw_good
            log_l = np.log(np.mean(np.exp(-0.5 * np.sum(diff_g ** 2, axis=2)), axis=1) + 1e-12)
            diff_b = (pool_mat[:, None, :] - bad_x[None, :, :]) / bw_bad
            log_g = np.log(np.mean(np.exp(-0.5 * np.sum(diff_b ** 2, axis=2)), axis=1) + 1e-12)
            best_idx = int(np.argmax(log_l - log_g))
            cand_params = from_unit(pool_mat[best_idx])

        res = harness.evaluate(
            policy_source,
            params=cand_params,
            seed=seed,
            target_utility_hint=utility_threshold,
            journal=journal,
            metadata={"optimizer": "tpe_bayesian_opt", "target_utility": utility_threshold},
        )
        history_x.append(to_unit(cand_params))
        history_loss.append(_scalar_loss(res, utility_threshold))

    return journal.select_best(utility_threshold)
