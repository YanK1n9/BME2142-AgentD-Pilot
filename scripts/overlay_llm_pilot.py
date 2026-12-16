"""Overlay one or more live LLM Design-Agent runs onto the Pilot Privacy-Utility Curves."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = ROOT / "artifacts" / "pilot"


def main() -> int:
    parser = argparse.ArgumentParser(description="Overlay live LLM runs onto pilot curves")
    parser.add_argument("--run-dir", type=Path, action="append", required=True, help="Repeatable run directory")
    parser.add_argument("--label", action="append", default=[], help="Matching labels for each --run-dir")
    args = parser.parse_args()

    pilot = json.loads((PILOT_DIR / "pilot_curves_summary.json").read_text(encoding="utf-8"))
    curves = pilot["curves"]
    search_results = pilot["search_baselines_b10"]

    runs_data = []
    winner_colors = ["#e6194b", "#008080", "#f58231", "#4363d8"]
    for idx, rdir in enumerate(args.run_dir):
        run_sum = json.loads((rdir / "run_summary.json").read_text(encoding="utf-8"))
        j_lines = [
            json.loads(line)
            for line in (rdir / "eval_journal.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        admitted_pts = [
            {
                "round": r["round"],
                "utility_mean": r["result"]["utility"]["mean"],
                "worst_tpr_at_5fpr": r["result"]["risk"]["tpr_at_5fpr"],
                "adaptive_tpr5": r["result"]["per_attack"]["lrt_adaptive_full"]["tpr_at_5fpr"],
            }
            for r in j_lines
            if r["result"].get("admitted")
        ]
        lbl = args.label[idx] if idx < len(args.label) else f"AgentD (tau={run_sum.get('target_utility')})"
        runs_data.append(
            {
                "label": lbl,
                "color": winner_colors[idx % len(winner_colors)],
                "admitted": admitted_pts,
                "winner": run_sum.get("frozen_winner_summary"),
            }
        )

    fig, (ax_cat, ax_worst) = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=160, sharey=True)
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
            ax_cat.plot(xs, [p["per_attack_tpr5"]["lrt_adaptive_full"] for p in pts_vis], fmt, label=title, color=color, linewidth=1.6, markersize=4.6, alpha=0.82)
            ax_worst.plot(xs, [p["worst_tpr_at_5fpr"] for p in pts_vis], fmt, label=title, color=color, linewidth=1.6, markersize=4.6, alpha=0.82)

    h_pt = curves["honest"][0]
    for ax, cat_mode in ((ax_cat, True), (ax_worst, False)):
        h_y = h_pt["per_attack_tpr5"]["lrt_adaptive_full"] if cat_mode else h_pt["worst_tpr_at_5fpr"]
        ax.scatter([h_pt["utility_mean"]], [h_y], color="#d62728", s=90, marker="X", zorder=6, label="Undefended Beacon")
        for tau_tag, color_star in (("tau_99", "#e377c2"), ("tau_95", "#17becf")):
            tpe_w = search_results[tau_tag]["tpe_best"]
            if tpe_w is not None:
                ty = tpe_w["per_attack_tpr5"]["lrt_adaptive_full"] if cat_mode else tpe_w["worst_tpr_at_5fpr"]
                ax.scatter([tpe_w["utility_mean"]], [ty], color=color_star, s=110, marker="*", zorder=7,
                           label=f"TPE (B=10, U>={search_results[tau_tag]['target_utility']:.2f})")

        for rdata in runs_data:
            pts = [p for p in rdata["admitted"] if p["utility_mean"] >= 0.88]
            if pts:
                ax.scatter(
                    [p["utility_mean"] for p in pts],
                    [p["adaptive_tpr5"] if cat_mode else p["worst_tpr_at_5fpr"] for p in pts],
                    color=rdata["color"],
                    s=36,
                    alpha=0.45,
                    marker="o",
                    zorder=8,
                )
            w = rdata["winner"]
            if w is not None:
                wx = w["utility"]["mean"]
                wy = w["per_attack"]["lrt_adaptive_full"]["tpr_at_5fpr"] if cat_mode else w["risk"]["tpr_at_5fpr"]
                ax.scatter(
                    [wx], [wy],
                    color=rdata["color"],
                    edgecolor="#000000",
                    linewidth=1.1,
                    s=200,
                    marker="P",
                    zorder=10,
                    label=rdata["label"],
                )

        ax.axvline(0.99, color="#444444", linestyle=":", linewidth=1.1)
        ax.axvline(0.95, color="#888888", linestyle="--", linewidth=1.1)
        ax.set_xlim(0.895, 1.003)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("S4 Benign Stream Truthful Response Utility", fontsize=10.5)
        ax.grid(True, alpha=0.3)

    ax_cat.set_ylabel("Privacy Risk (TPR @ 5% FPR)", fontsize=11)
    ax_cat.set_title("(A) Full-Catalog Adaptive LRT Risk", fontsize=11.5)
    ax_worst.set_title("(B) Worst-Case Risk (incl. Online Rare-First LRT)", fontsize=11.5)
    ax_cat.legend(loc="lower left", fontsize=7.6, framealpha=0.92)
    fig.suptitle("Beacon2023 Tune Sub-Beacon (N=100): Baselines vs. Live LLM Defense Agent (tau=0.99 & 0.95)", fontsize=12.5)
    fig.tight_layout()
    out_png = PILOT_DIR / "privacy_utility_curve_with_llm.png"
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Saved multi-run overlay figure -> {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
