"""Run the AgentD LLM Defense Design Loop (offline Mock mode or gated Live API mode)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from agentd.evaluator.harness import EvaluatorHarness
from agentd.evaluator.logger import EvaluationJournal
from agentd.optimizers.llm_code_agent import VALID_ARMS, run_design_loop
from agentd.transport.client import MockScriptedClient, OpenAICompatibleLiveClient

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AgentD LLM Defense Design Loop")
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--allow-live", action="store_true", help="Explicit user gate required for live API calls")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--reasoning-effort", default="AUTO", help="AUTO | low | high | max | none")
    parser.add_argument("--max-tokens", type=int, default=120_000)
    parser.add_argument("--credential-json", type=Path, default=None)
    parser.add_argument("--arm", choices=VALID_ARMS, default="feedback_library_reflection")
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--target-utility", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--adjustment-mode", choices=("off", "fixed_rule", "llm"), default="off")
    parser.add_argument("--round1-correl", action="store_true", help="Include Round-1 visible-LD correl attack")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.time()
    tau_tag = f"tau{int(round(args.target_utility * 100))}"
    re_tag = f"_re-{args.reasoning_effort}" if args.mode == "live" and args.reasoning_effort != "AUTO" else ""
    run_tag = f"{args.mode}_{args.model}{re_tag}_{args.arm}_{tau_tag}_adj-{args.adjustment_mode}_s{args.seed}"
    out_dir = args.out_dir or (ROOT / "artifacts" / "runs" / run_tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "mock":
        client = MockScriptedClient(seed=args.seed)
    else:
        client = OpenAICompatibleLiveClient(
            model_name=args.model,
            allow_live=args.allow_live,
            max_total_tokens=args.max_tokens,
            journal_path=out_dir / "call_journal.jsonl",
            cache_dir=ROOT / "artifacts" / "live_cache",
            credential_json_path=args.credential_json,
            reasoning_effort=args.reasoning_effort,
        )

    harness = EvaluatorHarness(root=ROOT, include_correl_round1=args.round1_correl)
    journal_path = out_dir / "eval_journal.jsonl"
    if journal_path.exists():
        journal_path.unlink()
    journal = EvaluationJournal(journal_path, budget=args.budget, arm=args.arm, seed=args.seed)

    summary = run_design_loop(
        harness,
        client,
        journal=journal,
        utility_threshold=args.target_utility,
        arm=args.arm,
        seed=args.seed,
        adjustment_mode=args.adjustment_mode,
    )
    summary["elapsed_seconds"] = round(time.time() - t0, 2)

    # Freeze winning candidate source if found
    best = summary.pop("winning_policy_source", None), summary.get("best_selected")
    win_src, best_rec = best
    if best_rec is not None:
        if win_src:
            (out_dir / "frozen_policy.py").write_text(win_src, encoding="utf-8")
        summary["frozen_winner_summary"] = {
            "round": best_rec["round"],
            "policy_sha256": best_rec["policy_sha256"],
            "params": best_rec["params"],
            "utility": best_rec["result"]["utility"],
            "risk": best_rec["result"]["risk"],
            "per_attack": best_rec["result"]["per_attack"],
        }

    (out_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(
        {
            "run_dir": str(out_dir),
            "mode": args.mode,
            "arm": args.arm,
            "budget_used": summary["evaluations_used"],
            "tokens_used": summary["total_tokens_used"],
            "elapsed_seconds": summary["elapsed_seconds"],
            "winner": summary.get("frozen_winner_summary"),
        },
        indent=2,
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
