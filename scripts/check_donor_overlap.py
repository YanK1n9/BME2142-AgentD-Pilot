"""Verify donor identity and overlap between Zenodo 7510802 (Beacon2023) and GameModel 1000G pools.

Streams a prefix of ALL.chr10...vcf.gz, aligns accepted biallelic SNVs against
Zenodo's In_Pop_Beacon.txt (column 2 = alternate allele frequency over 2,504 Phase-3 samples),
matches all 400 In_Pop + 400 Not_In_Pop bitarray rows to exact 1000G Phase-3 sample IDs,
and checks overlap against:
  - GameModel's permanently frozen 177 donors (excluded_reserved_177.txt)
  - GameModel's E70 926 test donors and 1,401 dev donors (E70_phase3_scale/split.tsv)
  - GEUVADIS 268 development donors (geuvadis_development_268.txt)

Writes aggregate and index-level non-genotype overlap manifest to artifacts/donor_overlap_audit.json.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import pickle
from pathlib import Path
import time

import numpy as np

AGENTD_ROOT = Path(__file__).resolve().parents[1]
ZENODO_DIR = Path(
    r"F:\1000\AgentA\artifacts\paper2023_code_zenodo_20261119"
    r"\rajagopalvenkat-PrivacyUtilityTradeoffGenomic-15e39d2"
)
VCF_PATH = Path(
    r"F:\1000\GameModel\data\1000G\phase3_20130502_GRCh37"
    r"\ALL.chr10.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz"
)
POOLS_DIR = Path(r"F:\1000\GameModel\data\1000G\pools")
E70_SPLIT_PATH = Path(r"F:\1000\GameModel\E70_phase3_scale\split.tsv")

FINGERPRINT_LOCI = 4000


class _BitarrayRecords(pickle.Unpickler):
    """Safe unpickler for 2018-era bitarray rows (byte 0 = pad bits)."""

    def find_class(self, module: str, name: str):
        if (module, name) == ("bitarray", "bitarray"):
            return lambda blob, endian: ("bitarray-blob", bytes(blob), str(endian))
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


def decode_prefix_rows(pkl_path: Path, n_loci: int) -> np.ndarray:
    """Decode only the first n_loci bits of every row in a Zenodo bitarray pickle."""
    n_bytes = (n_loci + 7) // 8
    with pkl_path.open("rb") as handle:
        records = _BitarrayRecords(handle).load()
    out = np.empty((len(records), n_loci), dtype=np.uint8)
    for idx, rec in enumerate(records):
        _, blob, endian = rec
        payload = np.frombuffer(blob, dtype=np.uint8, offset=1, count=n_bytes)
        bits = np.unpackbits(payload, bitorder="big" if endian == "big" else "little")
        out[idx] = bits[:n_loci]
    return out


def load_zenodo_prefix_meta(n_loci: int) -> tuple[np.ndarray, list[str], np.ndarray]:
    x_beacon = np.empty(n_loci, dtype=np.uint8)
    alt_af_str: list[str] = []
    aaf = np.empty(n_loci, dtype=np.float64)
    with (ZENODO_DIR / "In_Pop_Beacon.txt").open("r", encoding="utf-8") as f:
        for i in range(n_loci):
            parts = f.readline().rstrip("\r\n").split("\t")
            x_beacon[i] = int(parts[0])
            alt_af_str.append(parts[1].strip())
    with (ZENODO_DIR / "AAFs").open("r", encoding="utf-8") as f:
        for i in range(n_loci):
            aaf[i] = float(f.readline().rstrip("\r\n").split("\t")[0])
    return x_beacon, alt_af_str, aaf


def stream_vcf_prefix(
    vcf_path: Path, target_alt_af_str: list[str]
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, dict]:
    """Align Zenodo prefix SNVs monotonically against chr10 VCF biallelic SNPs."""
    n_target = len(target_alt_af_str)
    samples: list[str] = []
    alt_carriers_list: list[np.ndarray] = []
    ref_carriers_list: list[np.ndarray] = []
    matched_zenodo_cols: list[int] = []
    cursor = 0
    raw_seen = 0
    acgt = {b"A", b"C", b"G", b"T"}

    with gzip.open(vcf_path, "rb") as stream:
        for raw in stream:
            if raw.startswith(b"#"):
                if raw.startswith(b"#CHROM\t"):
                    cols = raw.rstrip(b"\r\n").decode("ascii").split("\t")
                    samples = cols[9:]
                continue
            if cursor >= n_target:
                break
            raw_seen += 1
            fields = raw.rstrip(b"\r\n").split(b"\t", 9)
            if fields[0] not in (b"10", b"chr10"):
                continue
            ref, alt = fields[3], fields[4]
            if len(ref) != 1 or len(alt) != 1 or ref not in acgt or alt not in acgt or ref == alt:
                continue
            info_parts = dict(item.split(b"=", 1) for item in fields[7].split(b";") if b"=" in item)
            if b"AF" not in info_parts or b"," in info_parts[b"AF"]:
                continue
            af_s = info_parts[b"AF"].decode("ascii")

            # Advance past zeroed Zenodo entries ("0.0") when a matching next AF appears within 5 slots
            if target_alt_af_str[cursor] == "0.0":
                # Check if next non-zero matches af_s; if not, this VCF record might itself be the zeroed slot
                look = cursor + 1
                while look < min(n_target, cursor + 8) and target_alt_af_str[look] == "0.0":
                    look += 1
                if look < n_target and target_alt_af_str[look] == af_s:
                    cursor = look

            if cursor < n_target and target_alt_af_str[cursor] == af_s:
                gt_tokens = fields[9].split(b"\t")
                a0 = np.fromiter((tok[0] == 49 for tok in gt_tokens), dtype=np.uint8, count=len(samples))
                a1 = np.fromiter((tok[2] == 49 for tok in gt_tokens), dtype=np.uint8, count=len(samples))
                dosage = a0 + a1
                alt_carriers_list.append((dosage > 0).astype(np.uint8))
                ref_carriers_list.append((dosage < 2).astype(np.uint8))
                matched_zenodo_cols.append(cursor)
                cursor += 1

    matched_cols_arr = np.asarray(matched_zenodo_cols, dtype=np.int64)
    alt_carriers = np.stack(alt_carriers_list, axis=1)
    ref_carriers = np.stack(ref_carriers_list, axis=1)
    stats = {
        "raw_vcf_records_scanned": raw_seen,
        "zenodo_prefix_requested": n_target,
        "exact_af_matched_snvs": int(matched_cols_arr.size),
        "sample_count": len(samples),
    }
    return samples, alt_carriers, ref_carriers, matched_cols_arr, stats


def load_gamemodel_sets() -> dict[str, set[str]]:
    reserved_177 = {
        line.strip()
        for line in (POOLS_DIR / "excluded_reserved_177.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    geuvadis_268 = {
        line.strip()
        for line in (POOLS_DIR / "geuvadis_development_268.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    pool_a = set()
    with (POOLS_DIR / "pool_A_minus_reserved.tsv").open("r", encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            if line.strip():
                pool_a.add(line.split("\t")[0].strip())

    e70_dev, e70_test = set(), set()
    if E70_SPLIT_PATH.exists():
        with E70_SPLIT_PATH.open("r", encoding="utf-8") as f:
            hdr = f.readline().rstrip("\r\n").split("\t")
            sample_col = hdr.index("sample") if "sample" in hdr else 0
            split_col = next((i for i, h in enumerate(hdr) if h in ("split", "role", "partition", "set")), 1)
            for line in f:
                if not line.strip():
                    continue
                parts = line.rstrip("\r\n").split("\t")
                sid, role = parts[sample_col], parts[split_col].lower()
                if "test" in role:
                    e70_test.add(sid)
                elif "dev" in role or "train" in role:
                    e70_dev.add(sid)
    return {
        "reserved_177": reserved_177,
        "geuvadis_dev_268": geuvadis_268,
        "pool_a_2327": pool_a,
        "e70_dev_1401": e70_dev,
        "e70_test_926": e70_test,
    }


def match_rows(
    zenodo_bits: np.ndarray,
    vcf_candidates: dict[str, np.ndarray],
    samples: list[str],
) -> tuple[str, list[int], list[int]]:
    """Find which minor-allele encoding matches Zenodo bits with 0 mismatches."""
    best_mode = ""
    best_indices: list[int] = []
    best_mismatches: list[int] = []
    best_total = 10**12

    for mode, mat in vcf_candidates.items():
        # Fast matrix hamming distance via int32 dot product: dist(u, v) = |u| + |v| - 2 u.v
        u = zenodo_bits.astype(np.int32)
        v = mat.astype(np.int32)
        dists = u.sum(axis=1, keepdims=True) + v.sum(axis=1, keepdims=True).T - 2 * (u @ v.T)
        idx = np.argmin(dists, axis=1)
        min_d = dists[np.arange(u.shape[0]), idx]
        total_d = int(min_d.sum())
        if total_d < best_total:
            best_total = total_d
            best_mode = mode
            best_indices = [int(x) for x in idx]
            best_mismatches = [int(x) for x in min_d]
    return best_mode, best_indices, best_mismatches


def main() -> int:
    t0 = time.time()
    x_beacon, alt_af_str, aaf = load_zenodo_prefix_meta(FINGERPRINT_LOCI)
    in_pop = decode_prefix_rows(ZENODO_DIR / "In_Pop.pkl", FINGERPRINT_LOCI)
    not_in_pop = decode_prefix_rows(ZENODO_DIR / "Not_In_Pop.pkl", FINGERPRINT_LOCI)

    # Verify Beacon OR rule on prefix
    or_mismatch = int(np.sum((in_pop.max(axis=0) != x_beacon)))

    samples, alt_carriers, ref_carriers, matched_cols, vcf_stats = stream_vcf_prefix(VCF_PATH, alt_af_str)
    in_pop_sub = in_pop[:, matched_cols]
    not_in_pop_sub = not_in_pop[:, matched_cols]
    matched_af = np.asarray([float(alt_af_str[c]) for c in matched_cols], dtype=np.float64)

    # Use interior polymorphic loci (0.02 <= AF <= 0.48) where adjacent rare-AC ties cannot collide
    reliable = (matched_af >= 0.02) & (matched_af <= 0.48)
    in_pop_sub = in_pop_sub[:, reliable]
    not_in_pop_sub = not_in_pop_sub[:, reliable]
    vcf_stats["reliable_interior_snvs_for_matching"] = int(reliable.sum())

    # Build candidate minor-allele carrier matrices:
    # 1) minor defined by 1000G Phase-3 global AF > 0.5
    minor_global = np.where((matched_af[reliable] > 0.5)[None, :], ref_carriers[:, reliable], alt_carriers[:, reliable])
    # 2) pure ALT allele carrier
    candidates = {
        "minor_by_phase3_global_af": minor_global,
        "alt_allele_carrier": alt_carriers[:, reliable],
    }

    mode_in, idx_in, mis_in = match_rows(in_pop_sub, candidates, samples)
    mode_not, idx_not, mis_not = match_rows(not_in_pop_sub, candidates, samples)

    gm_sets = load_gamemodel_sets()
    in_ids = [samples[i] for i in idx_in]
    not_ids = [samples[i] for i in idx_not]
    all_800 = set(in_ids) | set(not_ids)

    def summarize_cohort(cohort_ids: list[str]) -> dict:
        s = set(cohort_ids)
        return {
            "count": len(cohort_ids),
            "unique_matched_samples": len(s),
            "overlap_reserved_177": len(s & gm_sets["reserved_177"]),
            "overlap_e70_test_926": len(s & gm_sets["e70_test_926"]),
            "overlap_e70_dev_1401": len(s & gm_sets["e70_dev_1401"]),
            "overlap_geuvadis_dev_268": len(s & gm_sets["geuvadis_dev_268"]),
            "in_pool_a_2327": len(s & gm_sets["pool_a_2327"]),
            "clean_not_177_indices_count": sum(1 for sid in cohort_ids if sid not in gm_sets["reserved_177"]),
            "clean_not_177_nor_926_indices_count": sum(
                1 for sid in cohort_ids if (sid not in gm_sets["reserved_177"] and sid not in gm_sets["e70_test_926"])
            ),
        }

    # Record clean, strictly deduplicated row indices (0..399) in Zenodo In_Pop and Not_In_Pop
    def dedup_clean(ids: list[str], exclude: set[str]) -> list[int]:
        seen: set[str] = set()
        kept: list[int] = []
        for idx_row, sid in enumerate(ids):
            if sid not in exclude and sid not in seen:
                seen.add(sid)
                kept.append(idx_row)
        return kept

    in_clean_no177 = dedup_clean(in_ids, gm_sets["reserved_177"])
    not_clean_no177 = dedup_clean(not_ids, gm_sets["reserved_177"])
    excl_both = gm_sets["reserved_177"] | gm_sets["e70_test_926"]
    in_clean_no177_no926 = dedup_clean(in_ids, excl_both)
    not_clean_no177_no926 = dedup_clean(not_ids, excl_both)

    report = {
        "schema": "agentd-donor-overlap-audit/1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 3),
        "fingerprint_loci": FINGERPRINT_LOCI,
        "beacon_prefix_or_mismatches": or_mismatch,
        "vcf_alignment": vcf_stats,
        "matching": {
            "in_pop_encoding": mode_in,
            "in_pop_max_hamming_mismatch": max(mis_in),
            "in_pop_exact_zero_mismatch_rows": sum(1 for d in mis_in if d == 0),
            "not_in_pop_encoding": mode_not,
            "not_in_pop_max_hamming_mismatch": max(mis_not),
            "not_in_pop_exact_zero_mismatch_rows": sum(1 for d in mis_not if d == 0),
            "in_pop_vs_not_in_pop_overlap": len(set(in_ids) & set(not_ids)),
            "total_unique_samples": len(all_800),
        },
        "gamemodel_set_sizes": {k: len(v) for k, v in gm_sets.items()},
        "in_pop_400_summary": summarize_cohort(in_ids),
        "not_in_pop_400_summary": summarize_cohort(not_ids),
        "combined_800_overlap": {
            "overlap_reserved_177": len(all_800 & gm_sets["reserved_177"]),
            "overlap_e70_test_926": len(all_800 & gm_sets["e70_test_926"]),
            "overlap_e70_dev_1401": len(all_800 & gm_sets["e70_dev_1401"]),
            "overlap_geuvadis_dev_268": len(all_800 & gm_sets["geuvadis_dev_268"]),
        },
        "clean_zenodo_row_indices": {
            "in_pop_excluding_177": in_clean_no177,
            "not_in_pop_excluding_177": not_clean_no177,
            "in_pop_excluding_177_and_926": in_clean_no177_no926,
            "not_in_pop_excluding_177_and_926": not_clean_no177_no926,
        },
    }

    out_path = AGENTD_ROOT / "artifacts" / "donor_overlap_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Print concise summary without dumping long index arrays
    summary_view = {k: v for k, v in report.items() if k != "clean_zenodo_row_indices"}
    print(json.dumps(summary_view, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
