"""Generate BME2142 Dec-16 Pilot Privacy-Utility Curves and B=10 Search Baseline Results.

Evaluates on Tune Sub-Beacon (N=100 members, 49 def_ref, 60 atk_ref):
  1. Undefended Honest Beacon
  2. Random Flipping (RF, Raisaro 2017) curve over flip_prob
  3. Strategic Flipping (SF, Wan 2017) curve over flip_fraction
  4. Greedy Soft-Privacy SPG-B and SPG-LD (Venkatesaramani & Wan 2023) curve over max_flips
  5. Hand-written 7-param Reference Exposure Policy under Random Search (B=10) and TPE (B=10)
     for both target utility tiers tau = 0.99 and tau = 0.95.

Outputs:
  - artifacts/pilot/pilot_curves_summary.json
  - artifacts/pilot/PILOT_RESULTS.md
  - artifacts/pilot/privacy_utility_curve.png
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agentd.defenses.baselines import (
    HONEST_POLICY_SOURCE,
    REFERENCE_EXPOSURE_POLICY_SOURCE,
    RF_POLICY_SOURCE,
    SF_POLICY_SOURCE,
    SPG_POLICY_SOURCE,
)
from agentd.evaluator.harness import EvaluatorHarness
from agentd.evaluator.logger import EvaluationJournal
from agentd.optimizers.search_baselines import run_random_search, run_tpe_search

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "pilot"


def compact_point(label: str, params: dict, res: dict) -> dict:
    if not res.get("admitted"):
        raise RuntimeError(f"Baseline {label} failed admission: {res.get('admission_errors')}")
    return {
        "label": label,
        "params": params,
        "admitted": res["admitted"],
        "utility_mean": res["utility"]["mean"],
        "utility_per_profile": res["utility"]["per_profile"],
        "worst_tpr_at_5fpr": res["risk"]["tpr_at_5fpr"],
        "worst_advantage": res["risk"]["advantage"],
        "worst_exposed_strict": res["risk"]["exposed_strict"],
        "worst_attack": res["risk"]["worst_attack"],
        "per_attack_tpr5": {k: v["tpr_at_5fpr"] for k, v in res["per_attack"].items()},
        "elapsed_seconds": res["elapsed_seconds"],
    }


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logs_dir = OUT_DIR / "journals"
    if logs_dir.exists():
        for old in logs_dir.glob("*.jsonl"):
            old.unlink()
    logs_dir.mkdir(parents=True, exist_ok=True)

    harness = EvaluatorHarness(root=ROOT, include_correl_round1=False)

    curves: dict[str, list[dict]] = {
        "honest": [],
        "rf": [],
        "sf": [],
        "spg_b": [],
        "spg_ld": [],
        "reference_sweep": [],
    }

    print("[1/5] Evaluating Honest undefended Beacon...", flush=True)
    res_h = harness.evaluate(HONEST_POLICY_SOURCE, seed=0)
    curves["honest"].append(compact_point("Honest", {}, res_h))

    print("[2/5] Sweeping Random Flipping (RF)...", flush=True)
    for p in (0.05, 0.15, 0.30, 0.50, 0.75, 0.95, 1.00):
        r = harness.evaluate(RF_POLICY_SOURCE, params={"flip_prob": p}, seed=0)
        curves["rf"].append(compact_point(f"RF(p={p:.2f})", {"flip_prob": p}, r))

    print("[3/5] Sweeping Strategic Flipping (SF)...", flush=True)
    for frac in (0.002, 0.005, 0.01, 0.02, 0.04, 0.07, 0.11, 0.16):
        r = harness.evaluate(SF_POLICY_SOURCE, params={"flip_fraction": frac}, seed=0)
        curves["sf"].append(compact_point(f"SF(f={frac:.3f})", {"flip_fraction": frac}, r))

    print("[4/5] Sweeping SPG-B and SPG-LD...", flush=True)
    for flips in (1000, 3000, 8000, 18000, 35000, 65000):
        rb = harness.evaluate(SPG_POLICY_SOURCE, params={"max_flips": flips, "ld_mode": 0, "k_pct": 5.0}, seed=0)
        curves["spg_b"].append(compact_point(f"SPG-B({flips})", {"max_flips": flips, "ld_mode": 0}, rb))
        rld = harness.evaluate(SPG_POLICY_SOURCE, params={"max_flips": flips, "ld_mode": 1, "k_pct": 5.0}, seed=0)
        curves["spg_ld"].append(compact_point(f"SPG-LD({flips})", {"max_flips": flips, "ld_mode": 1}, rld))

    for share in (0.002, 0.006, 0.015, 0.030, 0.060, 0.100):
        rr = harness.evaluate(
            REFERENCE_EXPOSURE_POLICY_SOURCE,
            params={"flip_budget_share": share},
            seed=0,
        )
        curves["reference_sweep"].append(
            compact_point(f"RefExposure(share={share:.3f})", {"flip_budget_share": share}, rr)
        )

    print("[5/5] Running B=10 Random Search and TPE Bayesian Opt at tau=0.99 and tau=0.95...", flush=True)
    search_results: dict[str, dict] = {}
    for tau in (0.99, 0.95):
        tau_tag = f"tau_{int(round(tau * 100))}"
        j_rand = EvaluationJournal(logs_dir / f"random_{tau_tag}_seed0.jsonl", budget=10, arm=f"random_{tau_tag}", seed=0)
        best_rand = run_random_search(harness, REFERENCE_EXPOSURE_POLICY_SOURCE, journal=j_rand, utility_threshold=tau, seed=0)

        j_tpe = EvaluationJournal(logs_dir / f"tpe_{tau_tag}_seed0.jsonl", budget=10, arm=f"tpe_{tau_tag}", seed=0)
        best_tpe = run_tpe_search(harness, REFERENCE_EXPOSURE_POLICY_SOURCE, journal=j_tpe, utility_threshold=tau, seed=0)

        search_results[tau_tag] = {
            "target_utility": tau,
            "budget": 10,
            "random_search_best": (
                compact_point("RandomSearch(B=10)", best_rand["params"], best_rand["result"]) if best_rand else None
            ),
            "tpe_best": (
                compact_point("TPE(B=10)", best_tpe["params"], best_tpe["result"]) if best_tpe else None
            ),
        }

    # Plot publication-ready two-panel privacy-utility curves:
    # Left: Full-Catalog Adaptive LRT; Right: Worst-Case Risk (incl. Online Sequential Rare-First LRT)
    fig, (ax_cat, ax_worst) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160, sharey=True)
    styles = [
        ("rf", "Random Flipping (RF, 2017)", "o--", "#6c757d"),
        ("sf", "Strategic Flipping (SF, 2017)", "s-", "#1f77b4"),
        ("spg_b", "Greedy SPG-B (2023)", "^-", "#ff7f0e"),
        ("spg_ld", "Greedy SPG-LD (2023)", "v-", "#2ca02c"),
        ("reference_sweep", "Reference Exposure+Online Policy", "D-", "#9467bd"),
    ]
    for key, title, fmt, color in styles:
        pts = sorted(curves[key], key=lambda d: d["utility_mean"])
        pts_vis = [p for p in pts if p["utility_mean"] >= 0.88]
        if pts_vis:
            xs = [p["utility_mean"] for p in pts_vis]
            ys_cat = [p["per_attack_tpr5"]["lrt_adaptive_full"] for p in pts_vis]
            ys_wst = [p["worst_tpr_at_5fpr"] for p in pts_vis]
            ax_cat.plot(xs, ys_cat, fmt, label=title, color=color, linewidth=1.8, markersize=5.2)
            ax_worst.plot(xs, ys_wst, fmt, label=title, color=color, linewidth=1.8, markersize=5.2)

    h_pt = curves["honest"][0]
    for ax, metric_fn in (
        (ax_cat, lambda p: p["per_attack_tpr5"]["lrt_adaptive_full"]),
        (ax_worst, lambda p: p["worst_tpr_at_5fpr"]),
    ):
        ax.scatter([h_pt["utility_mean"]], [metric_fn(h_pt)], color="#d62728", s=95, marker="X", zorder=6, label="Undefended Beacon")
        for tau_tag, color_star in (("tau_99", "#e377c2"), ("tau_95", "#17becf")):
            tpe_w = search_results[tau_tag]["tpe_best"]
            if tpe_w is not None:
                ax.scatter(
                    [tpe_w["utility_mean"]],
                    [metric_fn(tpe_w)],
                    color=color_star,
                    s=120,
                    marker="*",
                    zorder=7,
                    label=f"TPE (B=10, U>={search_results[tau_tag]['target_utility']:.2f})",
                )
        ax.axvline(0.99, color="#444444", linestyle=":", linewidth=1.1, label="Utility Gate 0.99 / 0.95")
        ax.axvline(0.95, color="#888888", linestyle="--", linewidth=1.1)
        ax.set_xlim(0.895, 1.003)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("S4 Benign Stream Truthful Response Utility", fontsize=10.5)
        ax.grid(True, alpha=0.3)

    ax_cat.set_ylabel("Privacy Risk (TPR @ 5% FPR)", fontsize=11)
    ax_cat.set_title("(A) Full-Catalog Adaptive LRT Risk", fontsize=11.5)
    ax_worst.set_title("(B) Worst-Case Risk (incl. Online Rare-First LRT)", fontsize=11.5)
    ax_cat.legend(loc="lower left", fontsize=8.2, framealpha=0.92)
    fig.suptitle("Beacon2023 Tune Sub-Beacon (N=100): Static vs. Online Stateful Privacy-Utility Frontier", fontsize=12.5)
    fig.tight_layout()
    plot_path = OUT_DIR / "privacy_utility_curve.png"
    fig.savefig(plot_path)
    plt.close(fig)

    summary = {
        "schema": "agentd-pilot-curves/1",
        "elapsed_seconds": round(time.time() - t0, 2),
        "split": "tune",
        "curves": curves,
        "search_baselines_b10": search_results,
        "plot_path": str(plot_path.relative_to(ROOT)),
    }
    (OUT_DIR / "pilot_curves_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Write human-readable Markdown table ready for Dec-16 proposal
    lines = [
        "# AgentD 预实验基线与隐私–效用曲线结果（Tune Sub-Beacon, N=100）",
        "",
        f"总运行耗时：{summary['elapsed_seconds']} 秒 · 良性流：30,000 次 S4 查询 · 风险口径：三种调参 LRT 中最差 `TPR@5%FPR` 与 `Advantage`。",
        "",
        "## 1. 各防御代表点对比",
        "",
        "| 方法 / 配置 | S4 良性流效用 | 最差 TPR@5%FPR | 最差 Advantage | 最差攻击项 | Fixed LRT TPR@5% | Adaptive LRT TPR@5% | Seq-Rare LRT TPR@5% |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    all_rows = (
        curves["honest"]
        + curves["rf"][::2]
        + curves["sf"][::2]
        + curves["spg_b"][::2]
        + curves["spg_ld"][::2]
        + curves["reference_sweep"][::2]
    )
    for tau_tag in ("tau_99", "tau_95"):
        if search_results[tau_tag]["random_search_best"]:
            all_rows.append({**search_results[tau_tag]["random_search_best"], "label": f"RandomSearch(B=10, {tau_tag})"})
        if search_results[tau_tag]["tpe_best"]:
            all_rows.append({**search_results[tau_tag]["tpe_best"], "label": f"TPE(B=10, {tau_tag})"})

    for row in all_rows:
        pa = row["per_attack_tpr5"]
        lines.append(
            f"| {row['label']} | {row['utility_mean']:.4f} | {row['worst_tpr_at_5fpr']:.4f} | "
            f"{row['worst_advantage']:.4f} | `{row['worst_attack']}` | "
            f"{pa['lrt_fixed_full']:.4f} | {pa['lrt_adaptive_full']:.4f} | {pa['lrt_sequential_rare']:.4f} |"
        )

    (OUT_DIR / "PILOT_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Pilot curves completed in {summary['elapsed_seconds']}s -> {OUT_DIR / 'PILOT_RESULTS.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
