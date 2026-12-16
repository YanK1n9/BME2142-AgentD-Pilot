"""Beacon2023 Sub-Beacon loader, CSR LD graph, LRT terms, and S4 benign streams.

Enforces strict physical separation between ``tune`` and ``heldout`` sub-Beacons,
and keeps ``atk_ref`` (attack calibration reference cohort) out of any defense view.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

AGENTD_ROOT = Path(__file__).resolve().parents[3]
ZENODO_DIR = Path(
    r"F:\1000\AgentA\artifacts\paper2023_code_zenodo_20261119"
    r"\rajagopalvenkat-PrivacyUtilityTradeoffGenomic-15e39d2"
)

LOCI_COUNT = 1_338_843
DELTA = 1e-6
S4_PROFILES: dict[str, float] = {
    "user_l0.2": 0.2,
    "user_l0.6": 0.6,
    "user_l1.0": 1.0,
}


class _BitarrayRecords(pickle.Unpickler):
    """Safe unpickler for 2018-era bitarray rows (byte 0 = unused pad bit count)."""

    def find_class(self, module: str, name: str):
        if (module, name) == ("bitarray", "bitarray"):
            return lambda blob, endian: ("bitarray-blob", bytes(blob), str(endian))
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


def _decode_selected_rows(pkl_path: Path, row_indices: list[int], n_loci: int = LOCI_COUNT) -> np.ndarray:
    """Decode only requested rows into a (len(row_indices), n_loci) bool array."""
    with pkl_path.open("rb") as handle:
        records = _BitarrayRecords(handle).load()
    out = np.empty((len(row_indices), n_loci), dtype=np.bool_)
    for out_i, src_i in enumerate(row_indices):
        _, blob, endian = records[src_i]
        pad = blob[0]
        payload = np.frombuffer(blob, dtype=np.uint8, offset=1)
        bits = np.unpackbits(payload, bitorder="big" if endian == "big" else "little")
        valid = bits[: bits.size - pad] if pad else bits
        if valid.size != n_loci:
            raise ValueError(f"Row {src_i} decoded {valid.size} bits, expected {n_loci}")
        out[out_i] = valid.astype(np.bool_)
    return out


def author_terms(frequencies: np.ndarray, n: int, delta: float = DELTA) -> tuple[np.ndarray, np.ndarray]:
    """Venkatesaramani & Wan et al. (2023) LRT per-locus weights (A for answer 1, B for answer 0).

    Convention: lower total score => stronger evidence of Beacon membership.
    """
    f = np.asarray(frequencies, dtype=np.float64)
    d_n = np.clip(np.power(1.0 - f, 2 * n), 5e-307, 0.999999)
    d_n1 = np.clip(np.power(1.0 - f, 2 * (n - 1)), 5e-307, 0.999999)
    a = np.log(1.0 - d_n) - np.log(1.0 - delta * d_n1)
    b = np.log(d_n) - np.log(delta * d_n1)
    return a, b


def adaptive_theta(reference_scores: np.ndarray, k_percentile: float = 5.0) -> float:
    """Authors' adaptive threshold: mean of reference scores <= K-th percentile."""
    scores = np.asarray(reference_scores, dtype=np.float64)
    cutoff = np.percentile(scores, k_percentile)
    return float(np.mean(scores[scores <= cutoff]))


@dataclass(frozen=True)
class LdGraph:
    """CSR representation of Zenodo LD_keys_0.2 / LD_vals_0.2 (first row wins on duplicate keys)."""

    row_of_locus: np.ndarray  # int32[M], -1 if locus has no LD neighbors
    indptr: np.ndarray        # int32[K+1]
    indices: np.ndarray       # int32[E]
    degree: np.ndarray        # int32[M]

    def neighbors(self, locus: int) -> np.ndarray | None:
        r = int(self.row_of_locus[locus])
        if r < 0:
            return None
        return self.indices[self.indptr[r] : self.indptr[r + 1]]


def _load_zenodo_catalog_and_ld(zenodo_dir: Path, cache_dir: Path) -> tuple[np.ndarray, LdGraph]:
    """Load AAFs and CSR LD graph, using local binary cache for sub-second reloads."""
    cache_file = cache_dir / "zenodo_catalog_ld_v1.npz"
    if cache_file.exists():
        with np.load(cache_file, allow_pickle=False) as z:
            aafs = z["aafs"]
            ld = LdGraph(
                row_of_locus=z["row_of_locus"],
                indptr=z["indptr"],
                indices=z["indices"],
                degree=z["degree"],
            )
        return aafs, ld

    aafs = np.fromiter(
        (float(line.split("\t", 1)[0]) for line in (zenodo_dir / "AAFs").open("r", encoding="utf-8")),
        dtype=np.float64,
        count=LOCI_COUNT,
    )

    row_of_locus = np.full(LOCI_COUNT, -1, dtype=np.int32)
    indptr_list = [0]
    flat_chunks: list[np.ndarray] = []
    degree = np.zeros(LOCI_COUNT, dtype=np.int32)

    with (zenodo_dir / "LD_keys_0.2").open("r", encoding="utf-8") as fk, (
        zenodo_dir / "LD_vals_0.2"
    ).open("r", encoding="utf-8") as fv:
        kept_rows = 0
        for lk, lv in zip(fk, fv):
            key = int(lk.strip().rstrip(","))
            if row_of_locus[key] != -1:
                continue  # First row wins (faithful to author_faithful_2023.LdTable)
            vals = np.fromstring(lv.rstrip(", \r\n"), sep=",", dtype=np.int32)
            if vals.size == 0:
                continue
            row_of_locus[key] = kept_rows
            kept_rows += 1
            flat_chunks.append(vals)
            indptr_list.append(indptr_list[-1] + int(vals.size))
            degree[key] = int(vals.size)

    indptr = np.asarray(indptr_list, dtype=np.int32)
    indices = np.concatenate(flat_chunks).astype(np.int32) if flat_chunks else np.empty(0, dtype=np.int32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_file,
        aafs=aafs,
        row_of_locus=row_of_locus,
        indptr=indptr,
        indices=indices,
        degree=degree,
    )
    return aafs, LdGraph(row_of_locus=row_of_locus, indptr=indptr, indices=indices, degree=degree)


def build_s4_streams(
    aafs: np.ndarray,
    *,
    master_seed: int,
    stage_id: int,
    sessions_per_profile: int = 10,
    queries_per_session: int = 1000,
) -> dict[str, np.ndarray]:
    """Generate S4 rank-power benign query streams matching Beacon2025 RiskQueries semantics."""
    order = np.argsort(aafs, kind="mergesort").astype(np.int32)
    ranks = np.linspace(0.0, 1.0, order.size, dtype=np.float64)
    ss = np.random.SeedSequence([master_seed, stage_id])
    child_rngs = [np.random.default_rng(c) for c in ss.spawn(len(S4_PROFILES))]

    streams: dict[str, np.ndarray] = {}
    for (name, risk), rng in zip(S4_PROFILES.items(), child_rngs):
        weights = np.power(ranks, 1.0 - risk)
        probs = weights / weights.sum()
        drawn_rank_pos = rng.choice(
            order.size,
            size=(sessions_per_profile, queries_per_session),
            replace=True,
            p=probs,
        )
        streams[name] = order[drawn_rank_pos].astype(np.int32)
    return streams


def _precompute_rare_carrier_queries(carriers: np.ndarray, aafs: np.ndarray, budget: int) -> np.ndarray:
    """For each person row, precompute their ``budget`` rarest carried minor-allele loci."""
    maf_order = np.argsort(aafs, kind="mergesort").astype(np.int32)
    n_people = carriers.shape[0]
    out = np.full((n_people, budget), -1, dtype=np.int32)
    # Walk loci in ascending AAF order once to fill all people's rarest queries cleanly
    # Direct per-person slice on sorted order: 100 people * 1.34M bools is fast when indexed cleanly,
    # even faster: find nonzero per person and sort by aafs!
    for i in range(n_people):
        pos = np.flatnonzero(carriers[i])
        if pos.size == 0:
            continue
        if pos.size > budget:
            # Partial sort for top-budget smallest (aaf, locus_id)
            part = np.argpartition(aafs[pos], budget - 1)[:budget]
            cand = pos[part]
            order_local = np.lexsort((cand, aafs[cand]))
            chosen = cand[order_local]
        else:
            order_local = np.lexsort((pos, aafs[pos]))
            chosen = pos[order_local]
        out[i, : chosen.size] = chosen.astype(np.int32)
    return out


@dataclass
class SubBeaconPanel:
    """Complete isolated Sub-Beacon environment for either ``tune`` or ``heldout``."""

    split: str
    n_members: int
    aafs: np.ndarray                      # float64[M]
    truthful: np.ndarray                  # uint8[M] (0 or 1, OR over members)
    a_terms: np.ndarray                   # float64[M]
    b_terms: np.ndarray                   # float64[M]
    ld: LdGraph
    members: np.ndarray                   # bool[n_members, M]
    def_ref: np.ndarray                   # bool[n_def_ref, M] (defense-visible reference)
    atk_ref: np.ndarray                   # bool[n_atk_ref, M] (HOST-ONLY attack calibration reference)
    benign_streams: dict[str, np.ndarray] # profile -> int32[sessions, queries]
    member_rare_queries: np.ndarray       # int32[n_members, Q]
    atk_ref_rare_queries: np.ndarray      # int32[n_atk_ref, Q]
    split_sha256: dict[str, str]

    def defense_member_view_packed(self) -> dict[str, np.ndarray]:
        """Pack ONLY defense-permitted arrays (members + def_ref, NEVER atk_ref) for sandbox child."""
        return {
            "members_packed": np.packbits(self.members, axis=1, bitorder="big"),
            "def_ref_packed": np.packbits(self.def_ref, axis=1, bitorder="big"),
            "n_members": np.asarray(self.n_members, dtype=np.int32),
            "n_def_ref": np.asarray(self.def_ref.shape[0], dtype=np.int32),
            "n_loci": np.asarray(self.aafs.size, dtype=np.int32),
        }


def load_subbeacon(
    split: str = "tune",
    *,
    protocol_version: str = "v1",
    root: Path = AGENTD_ROOT,
    zenodo_dir: Path = ZENODO_DIR,
    sequential_budget: int = 2000,
    _allow_heldout_seal: bool = False,
) -> SubBeaconPanel:
    """Load the frozen ``tune`` or ``heldout`` Sub-Beacon with binary caching and hash verification."""
    if split not in ("tune", "heldout"):
        raise ValueError(f"Unknown split: {split!r}")
    if protocol_version not in ("v1", "v2"):
        raise ValueError(f"Unknown protocol_version: {protocol_version!r}")
    if split == "heldout" and not _allow_heldout_seal:
        raise PermissionError(
            "HELDOUT_SPLIT_SEALED: heldout sub-Beacon cannot be loaded from tuning/design code."
        )

    protocol = json.loads((root / "configs" / f"protocol_{protocol_version}.json").read_text(encoding="utf-8"))
    split_file = root / "configs" / f"{split}_split_{protocol_version}.json"
    split_doc = json.loads(split_file.read_text(encoding="utf-8"))
    if split_doc["split"] != split:
        raise ValueError("Split manifest mismatch")

    mem_rows = [int(x) for x in split_doc["zenodo_in_pop_member_rows"]]
    def_rows = [int(x) for x in split_doc["zenodo_not_in_pop_def_ref_rows"]]
    atk_rows = [int(x) for x in split_doc["zenodo_not_in_pop_atk_ref_rows"]]

    # Verify manifest SHA-256 integrity
    for key, rows in (("members", mem_rows), ("def_ref", def_rows), ("atk_ref", atk_rows)):
        digest = hashlib.sha256(np.ascontiguousarray(np.asarray(rows, dtype=np.int64)).tobytes()).hexdigest()
        if digest != split_doc["sha256"][key]:
            raise ValueError(f"Split SHA-256 mismatch on {split}.{key}")

    cache_dir = root / "artifacts" / "cache"
    aafs, ld = _load_zenodo_catalog_and_ld(zenodo_dir, cache_dir)

    cohort_cache = cache_dir / f"subbeacon_{split}_q{sequential_budget}_{protocol_version}.npz"
    split_sig = json.dumps(split_doc["sha256"], sort_keys=True)
    if cohort_cache.exists():
        with np.load(cohort_cache, allow_pickle=False) as z:
            if str(z["split_sig"]) == split_sig:
                m_loci = aafs.size
                members = np.unpackbits(z["members_packed"], axis=1, count=m_loci, bitorder="big").astype(np.bool_)
                def_ref = np.unpackbits(z["def_ref_packed"], axis=1, count=m_loci, bitorder="big").astype(np.bool_)
                atk_ref = np.unpackbits(z["atk_ref_packed"], axis=1, count=m_loci, bitorder="big").astype(np.bool_)
                mem_rare = z["member_rare_queries"]
                atk_rare = z["atk_ref_rare_queries"]
            else:
                cohort_cache = None  # force rebuild
    if cohort_cache is None or not cohort_cache.exists():
        members = _decode_selected_rows(zenodo_dir / "In_Pop.pkl", mem_rows)
        all_ref = _decode_selected_rows(zenodo_dir / "Not_In_Pop.pkl", def_rows + atk_rows)
        def_ref = all_ref[: len(def_rows)]
        atk_ref = all_ref[len(def_rows) :]
        mem_rare = _precompute_rare_carrier_queries(members, aafs, sequential_budget)
        atk_rare = _precompute_rare_carrier_queries(atk_ref, aafs, sequential_budget)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_dir / f"subbeacon_{split}_q{sequential_budget}_{protocol_version}.npz",
            split_sig=np.asarray(split_sig),
            members_packed=np.packbits(members, axis=1, bitorder="big"),
            def_ref_packed=np.packbits(def_ref, axis=1, bitorder="big"),
            atk_ref_packed=np.packbits(atk_ref, axis=1, bitorder="big"),
            member_rare_queries=mem_rare,
            atk_ref_rare_queries=atk_rare,
        )

    n_members = members.shape[0]
    truthful = members.any(axis=0).astype(np.uint8)
    a_terms, b_terms = author_terms(aafs, n_members, delta=float(protocol["attacks"]["lrt_delta"]))

    benign_streams = build_s4_streams(
        aafs,
        master_seed=int(protocol["master_seed"]),
        stage_id=10 if split == "tune" else 90,
        sessions_per_profile=int(protocol["utility"]["sessions_per_profile"]),
        queries_per_session=int(protocol["utility"]["queries_per_session"]),
    )

    return SubBeaconPanel(
        split=split,
        n_members=n_members,
        aafs=aafs,
        truthful=truthful,
        a_terms=a_terms,
        b_terms=b_terms,
        ld=ld,
        members=members,
        def_ref=def_ref,
        atk_ref=atk_ref,
        benign_streams=benign_streams,
        member_rare_queries=mem_rare,
        atk_ref_rare_queries=atk_rare,
        split_sha256=dict(split_doc["sha256"]),
    )
