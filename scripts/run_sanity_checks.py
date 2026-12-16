"""Run Phase-1 Sanity Gates on the frozen Tune Sub-Beacon and Evaluator primitives."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from agentd.attacks.lrt import (
    BaseLrtCache,
    evaluate_catalog_attacks,
    evaluate_sequential_lrt,
)
from agentd.data.panel2023 import load_subbeacon
from agentd.data.summary import build_panel_summary
from agentd.evaluator.metrics import (
    ANSWER_REFUSE,
    compute_attack_metrics,
    compute_benign_utility,
)

ROOT = Path(__file__).resolve().parents[1]


def check_summary_no_genotype_leak(obj, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            check_summary_no_genotype_leak(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        if len(obj) > 16:
            raise AssertionError(f"Summary field {path} exceeds aggregate length limit 16: len={len(obj)}")
        for i, v in enumerate(obj):
            check_summary_no_genotype_leak(v, f"{path}[{i}]")
    elif not isinstance(obj, (int, float, str, bool)) and obj is not None:
        raise AssertionError(f"Non-primitive object in summary at {path}: {type(obj)}")


def main() -> int:
    t0 = time.time()
    panel = load_subbeacon("tune")
    t_load = round(time.time() - t0, 3)

    # Gate 1: Held-out seal blocks unauthorized access
    heldout_blocked = False
    try:
        load_subbeacon("heldout")
    except PermissionError:
        heldout_blocked = True
    assert heldout_blocked, "Expected PermissionError when loading heldout split without seal"

    # Gate 2: Defense member_view excludes atk_ref
    dview = panel.defense_member_view_packed()
    assert "atk_ref" not in "".join(dview.keys()), "atk_ref leaked into defense_member_view_packed"
    assert int(dview["n_members"]) == 100 and int(dview["n_def_ref"]) == 49

    # Gate 3: Zero-perturbation benign utility is identically 1.0
    truthful_benign = {
        prof: panel.truthful[queries]
        for prof, queries in panel.benign_streams.items()
    }
    util_honest = compute_benign_utility(truthful_benign, panel.truthful, panel.benign_streams)
    assert util_honest["mean"] == 1.0
    assert util_honest["flip_rate"] == 0.0 and util_honest["refuse_rate"] == 0.0

    # Gate 4: Undefended Beacon attacks succeed strongly
    cache = BaseLrtCache.build(panel)
    cat_attacks = evaluate_catalog_attacks(panel, panel.truthful, base_cache=cache)

    mem_q = panel.member_rare_queries
    ref_q = panel.atk_ref_rare_queries
    mem_seq_ans = np.where(mem_q >= 0, panel.truthful[np.maximum(mem_q, 0)], ANSWER_REFUSE).astype(np.uint8)
    ref_seq_ans = np.where(ref_q >= 0, panel.truthful[np.maximum(ref_q, 0)], ANSWER_REFUSE).astype(np.uint8)
    seq_attack = evaluate_sequential_lrt(panel, mem_seq_ans, ref_seq_ans)

    assert cat_attacks["lrt_adaptive_full"]["tpr_at_5fpr"] >= 0.90, (
        f"Undefended adaptive LRT failed: {cat_attacks['lrt_adaptive_full']}"
    )
    assert seq_attack["tpr_at_5fpr"] >= 0.90, f"Undefended sequential LRT failed: {seq_attack}"

    # Gate 5: Tie safety under constant / silenced scores
    tie_metrics = compute_attack_metrics(np.zeros(100), np.zeros(60), theta_attack=0.0)
    assert tie_metrics["tpr_at_5fpr"] == 0.0 and tie_metrics["observed_fpr_at_5fpr"] == 0.0
    assert tie_metrics["privacy_strict"] == 1.0

    # Gate 6: Determinism check
    cat_attacks_repeat = evaluate_catalog_attacks(panel, panel.truthful, base_cache=cache)
    assert cat_attacks == cat_attacks_repeat, "Non-deterministic catalog LRT evaluation"

    # Gate 7: Summary view strict schema check
    summary = build_panel_summary(panel, target_utility=0.99)
    check_summary_no_genotype_leak(summary)

    report = {
        "schema": "agentd-sanity-check/1",
        "status": "ALL_GATES_PASSED",
        "load_seconds": t_load,
        "total_seconds": round(time.time() - t0, 3),
        "heldout_seal_enforced": heldout_blocked,
        "defense_view_excludes_atk_ref": True,
        "honest_utility": util_honest,
        "undefended_attacks": {
            **cat_attacks,
            "lrt_sequential_rare": seq_attack,
        },
        "tie_safety_zero_scores": tie_metrics,
        "panel_summary_preview": summary,
    }
    out_path = ROOT / "artifacts" / "sanity_check_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
