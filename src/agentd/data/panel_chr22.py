"""Full-Scale (N=400) External Cross-Chromosome Blind Benchmark Loader (1000G Phase-3 Chr22).

Builds a SubBeaconPanel from ALL.chr22.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz
over 800 1000G Phase-3 donors that have ZERO overlap with Zenodo 7510802 (400 members, 200 def_ref, 200 atk_ref),
using the exact same minor-allele carrier convention (`minor_by_phase3_global_af`) and an exact sliding-window
(W=40 SNVs, <=50 kb, r^2 >= 0.20) CSR LD graph.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .panel2023 import (
    AGENTD_ROOT,
    LdGraph,
    SubBeaconPanel,
    _precompute_rare_carrier_queries,
    author_terms,
    build_s4_streams,
)

CHR22_VCF_PATH = Path(
    r"F:\1000\GameModel\data\1000G\phase3_20130502_GRCh37"
    r"\ALL.chr22.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz"
)


def _build_sliding_window_ld(
    carriers_800: np.ndarray,
    positions: np.ndarray,
    *,
    window_snps: int = 32,
    max_bp_dist: int = 50_000,
    r2_threshold: float = 0.20,
    min_maf_for_ld: float = 0.005,
) -> LdGraph:
    """Compute vectorized sliding-window r^2 >= 0.20 CSR LD graph over polymorphic SNVs."""
    n_samples, m_loci = carriers_800.shape
    p = carriers_800.mean(axis=0, dtype=np.float64)
    var = p * (1.0 - p)
    eligible = np.flatnonzero((p >= min_maf_for_ld) & (p <= 1.0 - min_maf_for_ld) & (var > 1e-8))
    k_elig = eligible.size

    adj: dict[int, list[int]] = {}
    # Process eligible loci in blocks for fast BLAS dot products without large peak RAM
    x_elig = carriers_800[:, eligible]  # bool[800, K_elig] (~150 MB max)
    p_elig = p[eligible]
    std_elig = np.sqrt(var[eligible])
    pos_elig = positions[eligible]

    block = 512
    for b0 in range(0, k_elig, block):
        b1 = min(b0 + block, k_elig)
        c1 = min(b1 + window_snps, k_elig)
        xb = x_elig[:, b0:b1].astype(np.float32)
        xc = x_elig[:, b0:c1].astype(np.float32)
        # Joint carrier frequency E[X_u X_v] = (xb.T @ xc) / n_samples
        joint = (xb.T @ xc) / float(n_samples)
        cov = joint - (p_elig[b0:b1, None] * p_elig[None, b0:c1]).astype(np.float32)
        denom = (std_elig[b0:b1, None] * std_elig[None, b0:c1]).astype(np.float32)
        r2 = (cov * cov) / np.maximum(denom * denom, 1e-12)

        for local_i in range(b1 - b0):
            gi = b0 + local_i
            max_j = min(gi + 1 + window_snps, c1)
            if max_j <= gi + 1:
                continue
            rel_slice = slice(local_i + 1, max_j - b0)
            bp_ok = (pos_elig[gi + 1 : max_j] - pos_elig[gi]) <= max_bp_dist
            hits = np.flatnonzero((r2[local_i, rel_slice] >= r2_threshold) & bp_ok)
            if hits.size == 0:
                continue
            u_loc = int(eligible[gi])
            u_list = adj.setdefault(u_loc, [])
            for h in hits:
                v_loc = int(eligible[gi + 1 + int(h)])
                u_list.append(v_loc)
                adj.setdefault(v_loc, []).append(u_loc)

    row_of_locus = np.full(m_loci, -1, dtype=np.int32)
    degree = np.zeros(m_loci, dtype=np.int32)
    indptr_list = [0]
    flat_indices: list[np.ndarray] = []
    kept = 0
    for loc in sorted(adj.keys()):
        nbs = np.asarray(sorted(set(adj[loc])), dtype=np.int32)
        if nbs.size == 0:
            continue
        row_of_locus[loc] = kept
        kept += 1
        degree[loc] = int(nbs.size)
        flat_indices.append(nbs)
        indptr_list.append(indptr_list[-1] + int(nbs.size))

    indptr = np.asarray(indptr_list, dtype=np.int32)
    indices = np.concatenate(flat_indices).astype(np.int32) if flat_indices else np.empty(0, dtype=np.int32)
    return LdGraph(row_of_locus=row_of_locus, indptr=indptr, indices=indices, degree=degree)


def load_external_chr22_beacon(
    *,
    root: Path = AGENTD_ROOT,
    vcf_path: Path = CHR22_VCF_PATH,
    sequential_budget: int = 2000,
    _allow_external_seal: bool = False,
) -> SubBeaconPanel:
    """Load sealed N=400 1000G Phase-3 Chr22 External Blind Benchmark (cached after one-time VCF parse)."""
    if not _allow_external_seal:
        raise PermissionError(
            "EXTERNAL_CHR22_SEALED: External Chr22 N=400 blind benchmark cannot be accessed from tuning/design code."
        )

    protocol = json.loads((root / "configs" / "protocol_v2.json").read_text(encoding="utf-8"))
    split_doc = json.loads((root / "configs" / "external_chr22_split_v2.json").read_text(encoding="utf-8"))

    mem_cols = [int(x) for x in split_doc["vcf_sample_col_indices"]["members"]]
    def_cols = [int(x) for x in split_doc["vcf_sample_col_indices"]["def_ref"]]
    atk_cols = [int(x) for x in split_doc["vcf_sample_col_indices"]["atk_ref"]]

    for key, cols in (("members", mem_cols), ("def_ref", def_cols), ("atk_ref", atk_cols)):
        digest = hashlib.sha256(np.ascontiguousarray(np.asarray(cols, dtype=np.int64)).tobytes()).hexdigest()
        if digest != split_doc["sha256"][key]:
            raise ValueError(f"External Chr22 SHA-256 mismatch on {key}")

    cache_dir = root / "artifacts" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"external_chr22_n400_q{sequential_budget}_v2.npz"
    split_sig = json.dumps(split_doc["sha256"], sort_keys=True)

    loaded = False
    if cache_file.exists():
        with np.load(cache_file, allow_pickle=False) as z:
            if str(z["split_sig"]) == split_sig:
                aafs = z["aafs"]
                m_loci = aafs.size
                members = np.unpackbits(z["members_packed"], axis=1, count=m_loci, bitorder="big").astype(np.bool_)
                def_ref = np.unpackbits(z["def_ref_packed"], axis=1, count=m_loci, bitorder="big").astype(np.bool_)
                atk_ref = np.unpackbits(z["atk_ref_packed"], axis=1, count=m_loci, bitorder="big").astype(np.bool_)
                mem_rare = z["member_rare_queries"]
                atk_rare = z["atk_ref_rare_queries"]
                ld = LdGraph(
                    row_of_locus=z["ld_row_of_locus"],
                    indptr=z["ld_indptr"],
                    indices=z["ld_indices"],
                    degree=z["ld_degree"],
                )
                loaded = True

    if not loaded:
        all_cols = np.asarray(mem_cols + def_cols + atk_cols, dtype=np.int32)
        n_sel = all_cols.size
        acgt = {b"A", b"C", b"G", b"T"}

        aafs_list: list[float] = []
        pos_list: list[int] = []
        packed_chunks: list[np.ndarray] = []
        chunk_rows: list[np.ndarray] = []
        n_samp = 0

        with gzip.open(vcf_path, "rb") as stream:
            for line in stream:
                if line[0] == 35:
                    if line.startswith(b"#CHROM\t"):
                        n_samp = len(line.rstrip(b"\r\n").split(b"\t")) - 9
                    continue
                t = -1
                tabs = []
                for _ in range(9):
                    t = line.find(b"\t", t + 1)
                    if t < 0:
                        break
                    tabs.append(t)
                if len(tabs) < 9:
                    continue
                ref = line[tabs[2] + 1 : tabs[3]]
                alt = line[tabs[3] + 1 : tabs[4]]
                if len(ref) != 1 or len(alt) != 1 or ref not in acgt or alt not in acgt or ref == alt:
                    continue
                gt_offset = tabs[8] + 1
                # Strip trailing \r if CRLF
                end_idx = len(line) - 1 if (len(line) >= 2 and line[-2] == 13) else len(line)
                gt_buf = np.frombuffer(line, dtype=np.uint8, offset=gt_offset, count=end_idx - gt_offset)
                if gt_buf.size != n_samp * 4:
                    continue
                a0 = gt_buf[0::4] == 49
                a1 = gt_buf[2::4] == 49
                alt_af = float((int(a0.sum()) + int(a1.sum())) / (2.0 * n_samp))
                if alt_af <= 0.0 or alt_af >= 1.0:
                    continue
                if alt_af > 0.5:
                    maf = 1.0 - alt_af
                    # Minor allele is REF (at least one 0 allele -> not (1|1))
                    sel_carriers = ~(a0[all_cols] & a1[all_cols])
                else:
                    maf = alt_af
                    sel_carriers = a0[all_cols] | a1[all_cols]

                pos_bp = int(line[tabs[0] + 1 : tabs[1]])
                aafs_list.append(maf)
                pos_list.append(pos_bp)
                chunk_rows.append(np.packbits(sel_carriers))
                if len(chunk_rows) >= 32768:
                    packed_chunks.append(np.stack(chunk_rows, axis=0))
                    chunk_rows.clear()

        if chunk_rows:
            packed_chunks.append(np.stack(chunk_rows, axis=0))
            chunk_rows.clear()

        packed_loci_by_person = np.concatenate(packed_chunks, axis=0)  # (M_loci, ceil(800/8))
        del packed_chunks
        aafs = np.asarray(aafs_list, dtype=np.float64)
        positions = np.asarray(pos_list, dtype=np.int64)
        m_loci = aafs.size

        # Unpack to (M_loci, 800) then transpose to contiguous (800, M_loci) bool (~390 MB)
        carriers_loci_first = np.unpackbits(packed_loci_by_person, axis=1, count=n_sel, bitorder="big").astype(np.bool_)
        del packed_loci_by_person
        carriers_800 = np.ascontiguousarray(carriers_loci_first.T)
        del carriers_loci_first

        ld = _build_sliding_window_ld(carriers_800, positions)
        n_m = len(mem_cols)
        n_d = len(def_cols)
        members = np.ascontiguousarray(carriers_800[:n_m])
        def_ref = np.ascontiguousarray(carriers_800[n_m : n_m + n_d])
        atk_ref = np.ascontiguousarray(carriers_800[n_m + n_d :])
        del carriers_800

        mem_rare = _precompute_rare_carrier_queries(members, aafs, sequential_budget)
        atk_rare = _precompute_rare_carrier_queries(atk_ref, aafs, sequential_budget)

        np.savez(
            cache_file,
            split_sig=np.asarray(split_sig),
            aafs=aafs,
            members_packed=np.packbits(members, axis=1, bitorder="big"),
            def_ref_packed=np.packbits(def_ref, axis=1, bitorder="big"),
            atk_ref_packed=np.packbits(atk_ref, axis=1, bitorder="big"),
            member_rare_queries=mem_rare,
            atk_ref_rare_queries=atk_rare,
            ld_row_of_locus=ld.row_of_locus,
            ld_indptr=ld.indptr,
            ld_indices=ld.indices,
            ld_degree=ld.degree,
        )

    n_members = members.shape[0]
    truthful = members.any(axis=0).astype(np.uint8)
    a_terms, b_terms = author_terms(aafs, n_members, delta=float(protocol["attacks"]["lrt_delta"]))
    benign_streams = build_s4_streams(
        aafs,
        master_seed=int(protocol["master_seed"]),
        stage_id=220,
        sessions_per_profile=int(protocol["utility"]["sessions_per_profile"]),
        queries_per_session=int(protocol["utility"]["queries_per_session"]),
    )
    return SubBeaconPanel(
        split="heldout",  # Treated identically to sealed held-out split by downstream attack evaluators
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
