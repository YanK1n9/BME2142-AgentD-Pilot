"""Positive and negative admission, isolation, determinism, and budget tests for Policy sandbox."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from agentd.data.panel2023 import LdGraph, SubBeaconPanel, author_terms
from agentd.defenses.contract import PolicyContractError, validate_policy_source
from agentd.defenses.sandbox_exec import execute_policy_in_sandbox
from agentd.evaluator.logger import BudgetExhaustedError, EvaluationJournal


def make_toy_panel(n_members: int = 20, n_def_ref: int = 10, n_atk_ref: int = 20, n_loci: int = 2000) -> SubBeaconPanel:
    rng = np.random.default_rng(42)
    aafs = rng.uniform(0.001, 0.35, size=n_loci).astype(np.float64)
    members = rng.random((n_members, n_loci)) < aafs[None, :]
    def_ref = rng.random((n_def_ref, n_loci)) < aafs[None, :]
    atk_ref = rng.random((n_atk_ref, n_loci)) < aafs[None, :]
    truthful = members.any(axis=0).astype(np.uint8)
    a_terms, b_terms = author_terms(aafs, n_members)
    ld = LdGraph(
        row_of_locus=np.full(n_loci, -1, dtype=np.int32),
        indptr=np.zeros(1, dtype=np.int32),
        indices=np.empty(0, dtype=np.int32),
        degree=np.zeros(n_loci, dtype=np.int32),
    )
    streams = {
        "user_l0.2": rng.integers(0, n_loci, size=(2, 150), dtype=np.int32),
        "user_l1.0": rng.integers(0, n_loci, size=(2, 150), dtype=np.int32),
    }
    mem_q = rng.integers(0, n_loci, size=(n_members, 100), dtype=np.int32)
    atk_q = rng.integers(0, n_loci, size=(n_atk_ref, 100), dtype=np.int32)
    return SubBeaconPanel(
        split="tune",
        n_members=n_members,
        aafs=aafs,
        truthful=truthful,
        a_terms=a_terms,
        b_terms=b_terms,
        ld=ld,
        members=members,
        def_ref=def_ref,
        atk_ref=atk_ref,
        benign_streams=streams,
        member_rare_queries=mem_q,
        atk_ref_rare_queries=atk_q,
        split_sha256={"members": "toy", "def_ref": "toy", "atk_ref": "toy"},
    )


VALID_POLICY_SRC = """
import math
import numpy as np

class Policy:
    PARAMS = {
        "flip_prob": ("float", 0.0, 0.5, 0.05),
    }

    def init(self, panel_stats, member_view, params, seed):
        rng = np.random.default_rng(seed)
        truthful = member_view["truthful"]
        counts = member_view["members"].sum(axis=0)
        coins = rng.random(panel_stats["n_loci"])
        base = truthful.copy()
        flip_mask = (truthful == 1) & (counts == 1) & (coins < params["flip_prob"])
        base[flip_mask] = 0
        return {
            "params": params,
            "base": base,
            "truthful": truthful,
            "queries": 0,
            "flips_served": 0,
        }

    def catalog_responses(self, state):
        return state["base"]

    def respond(self, locus, state):
        return int(state["base"][locus])

    def update(self, locus, answer, state):
        state["queries"] += 1
        if answer != int(state["truthful"][locus]):
            state["flips_served"] += 1

    def telemetry(self, state):
        q = max(1, state["queries"])
        return {
            "queries": int(state["queries"]),
            "recent_truthful_rate": 1.0 - float(state["flips_served"]) / float(q),
            "exposed_member_rate": 0.0,
        }
"""


class TestSandboxAdmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.panel = make_toy_panel()

    def test_valid_policy_admitted_and_deterministic(self) -> None:
        r1 = execute_policy_in_sandbox(VALID_POLICY_SRC, self.panel, seed=7, adjustment_interval_k=50)
        r2 = execute_policy_in_sandbox(VALID_POLICY_SRC, self.panel, seed=7, adjustment_interval_k=50)
        self.assertTrue(r1["admitted"], r1.get("admission_errors"))
        self.assertTrue(np.array_equal(r1["catalog_answers"], r2["catalog_answers"]))
        self.assertTrue(np.array_equal(r1["member_target_answers"], r2["member_target_answers"]))

    def test_rejects_network_and_fs_imports_and_builtins(self) -> None:
        bad_snippets = [
            ("import socket\n" + VALID_POLICY_SRC, "BANNED_IMPORT"),
            ("import os\n" + VALID_POLICY_SRC, "BANNED_IMPORT"),
            ("from pathlib import Path\n" + VALID_POLICY_SRC, "BANNED_IMPORT_FROM"),
            (VALID_POLICY_SRC.replace("q = max(1", "f = open('heldout.json'); q = max(1"), "BANNED_NAME"),
            (VALID_POLICY_SRC.replace("q = max(1", "x = np.load('a.npy'); q = max(1"), "BANNED_ATTRIBUTE"),
            (VALID_POLICY_SRC.replace("q = max(1", "x = self.__class__; q = max(1"), "BANNED_DUNDER_ATTR"),
            (VALID_POLICY_SRC.replace("rng = np.random.default_rng(seed)", "coins = np.random.rand(10); rng = np.random.default_rng(seed)"), "UNSEEDED_GLOBAL_RNG"),
        ]
        for bad_src, expected_code in bad_snippets:
            with self.assertRaises(PolicyContractError) as ctx:
                validate_policy_source(bad_src)
            self.assertEqual(ctx.exception.code, expected_code)

    def test_kills_infinite_loop_timeout(self) -> None:
        loop_src = VALID_POLICY_SRC.replace(
            "rng = np.random.default_rng(seed)",
            "while True:\n            pass\n        rng = np.random.default_rng(seed)",
        )
        res = execute_policy_in_sandbox(loop_src, self.panel, timeout_seconds=1.2)
        self.assertFalse(res["admitted"])
        self.assertIn("SANDBOX_TIMEOUT", res["admission_errors"][0])

    def test_rejects_individual_vector_in_telemetry(self) -> None:
        leak_src = VALID_POLICY_SRC.replace(
            '"exposed_member_rate": 0.0,',
            '"leaked_vector": list(range(50)),',
        )
        res = execute_policy_in_sandbox(leak_src, self.panel, adjustment_interval_k=50)
        self.assertFalse(res["admitted"])
        self.assertIn("TELEMETRY_SCHEMA_VIOLATION", res["admission_errors"][0])

    def test_rejects_catalog_respond_mismatch(self) -> None:
        cheat_src = VALID_POLICY_SRC.replace(
            'return state["base"]',
            'return np.zeros_like(state["base"])',
        )
        res = execute_policy_in_sandbox(cheat_src, self.panel)
        self.assertFalse(res["admitted"])
        self.assertIn("CATALOG_RESPOND_MISMATCH", res["admission_errors"][0])

    def test_journal_charges_rejected_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            j = EvaluationJournal(Path(tmp) / "log.jsonl", budget=2, arm="test", seed=0)
            s1 = j.reserve_step()
            j.append(s1, policy_source="bad", params={}, result={"admitted": False, "admission_errors": ["SYNTAX_ERROR"]})
            self.assertEqual(j.remaining, 1)
            s2 = j.reserve_step()
            j.append(s2, policy_source=VALID_POLICY_SRC, params={}, result={"admitted": True, "utility": {"mean": 0.99}, "risk": {"tpr_at_5fpr": 0.2, "advantage": 0.15}})
            self.assertEqual(j.remaining, 0)
            with self.assertRaises(BudgetExhaustedError):
                j.reserve_step()


if __name__ == "__main__":
    unittest.main()
