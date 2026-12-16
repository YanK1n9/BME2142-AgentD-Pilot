"""End-to-end offline tests for Design Loop arms, Online Adjuster, Live Gate, and Split Leakage Firewall."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from agentd.evaluator.harness import EvaluatorHarness
from agentd.evaluator.logger import EvaluationJournal
from agentd.optimizers.llm_code_agent import run_design_loop
from agentd.transport.client import (
    MockScriptedClient,
    ModelTransportError,
    OpenAICompatibleLiveClient,
)
from test_sandbox_admission import make_toy_panel

AGENTD_ROOT = Path(__file__).resolve().parents[1]


class TestAgentLoopAndLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.toy_panel = make_toy_panel()
        cls.harness = EvaluatorHarness(panel=cls.toy_panel, root=AGENTD_ROOT)

    def test_static_no_heldout_leakage_in_tuning_packages(self) -> None:
        """Verify tuning modules never import heldout_attacks or read heldout_split_v1.json."""
        checked_dirs = [
            AGENTD_ROOT / "src" / "agentd" / "evaluator",
            AGENTD_ROOT / "src" / "agentd" / "defenses",
            AGENTD_ROOT / "src" / "agentd" / "optimizers",
            AGENTD_ROOT / "src" / "agentd" / "transport",
            AGENTD_ROOT / "src" / "agentd" / "data" / "summary.py",
        ]
        for entry in checked_dirs:
            files = [entry] if entry.is_file() else list(entry.rglob("*.py"))
            for py_file in files:
                src = py_file.read_text(encoding="utf-8")
                self.assertNotIn("heldout_attacks", src, f"Forbidden heldout_attacks ref in {py_file}")
                self.assertNotIn("heldout_split_v1.json", src, f"Forbidden heldout_split_v1 ref in {py_file}")
                self.assertNotIn("heldout_split_v2.json", src, f"Forbidden heldout_split_v2 ref in {py_file}")
                self.assertNotIn("external_chr22_split_v2.json", src, f"Forbidden external_chr22 ref in {py_file}")

    def test_live_client_blocked_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ModelTransportError) as ctx:
                OpenAICompatibleLiveClient(
                    "deepseek-flash",
                    allow_live=False,
                    journal_path=Path(tmp) / "j.jsonl",
                    cache_dir=Path(tmp) / "c",
                )
            self.assertIn("LIVE_API_DISABLED_BY_DEFAULT", str(ctx.exception))

    def test_design_loop_three_arms_and_online_adjustment_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # Test full arm with B=5 (includes round-2 intentional AST failure + recovery!)
            client = MockScriptedClient(seed=0)
            journal = EvaluationJournal(tmp_p / "full.jsonl", budget=5, arm="feedback_library_reflection", seed=0)
            summary = run_design_loop(
                self.harness,
                client,
                journal=journal,
                utility_threshold=0.90,
                arm="feedback_library_reflection",
                seed=0,
                adjustment_mode="llm",
            )
            self.assertEqual(summary["evaluations_used"], 5)
            self.assertEqual(summary["library_summary"]["rejected_count"], 1)
            self.assertIsNotNone(summary["best_selected"])

            # Test no_feedback + fixed_rule adjustment
            client2 = MockScriptedClient(seed=1)
            j2 = EvaluationJournal(tmp_p / "nofb.jsonl", budget=3, arm="no_feedback", seed=1)
            s2 = run_design_loop(
                self.harness,
                client2,
                journal=j2,
                utility_threshold=0.90,
                arm="no_feedback",
                seed=1,
                adjustment_mode="fixed_rule",
            )
            self.assertEqual(s2["evaluations_used"], 3)


if __name__ == "__main__":
    unittest.main()
