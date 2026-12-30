#!/usr/bin/env python3
"""
Head-to-head parity and psutil benchmark harness comparing legacy QIIME 2
``classify-sklearn`` against the native QIIME2-free MultinomialNB engine.

Usage (on pgptracker-vm with EMP / V3-V4 sequences and Greengenes2 .qza):
    python3 scripts/bench/audit_taxonomy_parity.py \
        --rep-seqs /path/to/rep_seqs.fna \
        --classifier-qza /path/to/2024.09.backbone.v4.nb.qza \
        --out-dir "$HOME/tmp_work/tax_native_bench/emp_v4"
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

import psutil

from pgptracker.stage1_processing.organelle_filter import load_organelle_map
from pgptracker.utils.qza_io import extract_qza_member
from pgptracker.utils.validator import compute_file_sha256


def _load_taxonomy_tsv(path: Path) -> Dict[str, Tuple[str, float]]:
    rows: Dict[str, Tuple[str, float]] = {}
    with open(path, "r", encoding="utf-8") as fh:
        header = fh.readline()
        if not header:
            raise ValueError(f"Empty taxonomy TSV: {path}")
        for line in fh:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                raise ValueError(f"Malformed row in {path}: {line!r}")
            rows[parts[0]] = (parts[1], float(parts[2]))
    return rows


def _compare_outputs(ref_tsv: Path, test_tsv: Path) -> Dict[str, Any]:
    ref = _load_taxonomy_tsv(ref_tsv)
    tst = _load_taxonomy_tsv(test_tsv)
    ref_ids = set(ref.keys())
    tst_ids = set(tst.keys())
    common = ref_ids & tst_ids
    exact_taxon = sum(1 for k in common if ref[k][0] == tst[k][0])
    max_abs_diff = max((abs(ref[k][1] - tst[k][1]) for k in common), default=0.0)

    org_ref = load_organelle_map(ref_tsv)
    org_tst = load_organelle_map(test_tsv)
    org_match = org_ref == org_tst

    n_total = max(len(ref_ids), 1)
    return {
        "n_ref": len(ref_ids),
        "n_test": len(tst_ids),
        "exact_id_set_match": ref_ids == tst_ids,
        "exact_taxon_matches": exact_taxon,
        "exact_taxon_match_pct": round(100.0 * exact_taxon / n_total, 4),
        "confidence_max_abs_diff": float(max_abs_diff),
        "organelle_map_exact_match": org_match,
        "n_organelles_ref": len(org_ref),
        "n_organelles_test": len(org_tst),
    }


def _run_benchmarked_cli(cmd: list[str], tmp_dir: Path) -> Dict[str, Any]:
    env = os.environ.copy()
    env["TMPDIR"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)

    swap_before = psutil.swap_memory().used / (1024 ** 2)
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env)
    ps_proc = psutil.Process(proc.pid)
    peak_rss_mb = 0.0
    cpu_time_s = 0.0

    while proc.poll() is None:
        try:
            rss = ps_proc.memory_info().rss
            ct = ps_proc.cpu_times()
            total_cpu = float(
                ct.user
                + ct.system
                + getattr(ct, "children_user", 0.0)
                + getattr(ct, "children_system", 0.0)
            )
            for child in ps_proc.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                    cct = child.cpu_times()
                    total_cpu += float(
                        cct.user
                        + cct.system
                        + getattr(cct, "children_user", 0.0)
                        + getattr(cct, "children_system", 0.0)
                    )
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            peak_rss_mb = max(peak_rss_mb, rss / (1024 ** 2))
            cpu_time_s = max(cpu_time_s, total_cpu)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            break
        time.sleep(0.1)

    wall_s = time.perf_counter() - t0
    swap_after = psutil.swap_memory().used / (1024 ** 2)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}")

    avg_cores = cpu_time_s / wall_s if wall_s > 0 else 0.0
    return {
        "wall_time_s": round(wall_s, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "peak_rss_gib": round(peak_rss_mb / 1024.0, 3),
        "cpu_time_s": round(cpu_time_s, 3),
        "avg_cores": round(avg_cores, 3),
        "cpu_pct": round(avg_cores * 100.0, 1),
        "swap_delta_mb": round(max(0.0, swap_after - swap_before), 2),
    }


def _write_shuffled_fasta(rep_seqs: Path, out_fasta: Path, seed: int = 42) -> Path:
    src_fasta = rep_seqs
    if rep_seqs.suffix.lower() == ".qza":
        src_fasta = extract_qza_member(
            qza_path=rep_seqs,
            member_relpath="dna-sequences.fasta",
            dest_path=out_fasta.with_name("source_rep_seqs.fna"),
            expected_type_prefix="FeatureData[Sequence]",
        )
    records: List[Tuple[str, str]] = []
    header: str | None = None
    chunks: List[str] = []
    with open(src_fasta, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks)))
                header = line
                chunks = []
            else:
                chunks.append(line)
        if header is not None:
            records.append((header, "".join(chunks)))
    rng = random.Random(seed)
    rng.shuffle(records)
    with open(out_fasta, "w", encoding="utf-8", newline="\n") as fh:
        for h, s in records:
            fh.write(f"{h}\n{s}\n")
    return out_fasta


def main() -> int:
    parser = argparse.ArgumentParser(description="Taxonomy native vs legacy QIIME 2 parity benchmark")
    parser.add_argument("--rep-seqs", required=True, help="Representative sequences (.fna or .qza)")
    parser.add_argument("--classifier-qza", required=True, help="Greengenes2 .qza classifier")
    parser.add_argument("--out-dir", required=True, help="Output directory for benchmark artifacts")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tmp-dir", default=str(Path.home() / "tmp_work"))
    parser.add_argument("--confidence", default="0.7")
    parser.add_argument("--read-orientation", default="auto")
    parser.add_argument("--skip-qiime2", action="store_true", help="Run native benchmark only")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(args.tmp_dir).resolve()
    tmp_dir.mkdir(parents=True, exist_ok=True)

    clf_qza = Path(args.classifier_qza).resolve()
    clf_sha = compute_file_sha256(clf_qza)
    native_cache_dir = clf_qza.parent / "native_cache" / clf_sha[:16]
    if native_cache_dir.exists():
        shutil.rmtree(native_cache_dir)

    pgpt_bin = shutil.which("pgptracker") or sys.executable

    base_cmd = [pgpt_bin] if pgpt_bin != sys.executable else [sys.executable, "-m", "pgptracker.cli.cli"]
    summary: Dict[str, Any] = {
        "rep_seqs": str(args.rep_seqs),
        "classifier_qza": str(clf_qza),
        "threads": args.threads,
        "confidence": str(args.confidence),
        "read_orientation": str(args.read_orientation),
        "benchmarks": {},
        "parity": {},
    }

    if not args.skip_qiime2:
        q2_out = out_dir / "qiime2_legacy"
        q2_cmd = base_cmd + [
            "classify", "--profile", "production",
            "--rep-seqs", str(args.rep_seqs),
            "--classifier-qza", str(clf_qza),
            "--classifier-backend", "qiime2",
            "--confidence", str(args.confidence),
            "--read-orientation", str(args.read_orientation),
            "--threads", str(args.threads),
            "--tmp-dir", str(tmp_dir),
            "-o", str(q2_out),
        ]
        summary["benchmarks"]["qiime2_legacy"] = _run_benchmarked_cli(q2_cmd, tmp_dir)

    cold_out = out_dir / "native_cold"
    cold_cmd = base_cmd + [
        "classify", "--profile", "production",
        "--rep-seqs", str(args.rep_seqs),
        "--classifier-qza", str(clf_qza),
        "--classifier-backend", "native",
        "--confidence", str(args.confidence),
        "--read-orientation", str(args.read_orientation),
        "--threads", str(args.threads),
        "--tmp-dir", str(tmp_dir),
        "-o", str(cold_out),
    ]
    summary["benchmarks"]["native_cold"] = _run_benchmarked_cli(cold_cmd, tmp_dir)

    warm_out = out_dir / "native_warm"
    warm_cmd = base_cmd + [
        "classify", "--profile", "production",
        "--rep-seqs", str(args.rep_seqs),
        "--classifier-qza", str(clf_qza),
        "--classifier-backend", "native",
        "--confidence", str(args.confidence),
        "--read-orientation", str(args.read_orientation),
        "--threads", str(args.threads),
        "--tmp-dir", str(tmp_dir),
        "-o", str(warm_out),
    ]
    summary["benchmarks"]["native_warm"] = _run_benchmarked_cli(warm_cmd, tmp_dir)

    # Permutation invariance check on warm native run.
    perm_dir = out_dir / "native_perm"
    perm_dir.mkdir(parents=True, exist_ok=True)
    perm_fasta = _write_shuffled_fasta(Path(args.rep_seqs), perm_dir / "shuffled_rep_seqs.fna")
    perm_cmd = base_cmd + [
        "classify", "--profile", "production",
        "--rep-seqs", str(perm_fasta),
        "--classifier-qza", str(clf_qza),
        "--classifier-backend", "native",
        "--confidence", str(args.confidence),
        "--read-orientation", str(args.read_orientation),
        "--threads", str(args.threads),
        "--tmp-dir", str(tmp_dir),
        "-o", str(perm_dir),
    ]
    summary["benchmarks"]["native_perm"] = _run_benchmarked_cli(perm_cmd, tmp_dir)

    total_wall = sum(b["wall_time_s"] for b in summary["benchmarks"].values())
    for b in summary["benchmarks"].values():
        b["pct_time"] = round(100.0 * b["wall_time_s"] / total_wall, 1) if total_wall > 0 else 0.0

    warm_tsv = warm_out / "taxonomy" / "taxonomy.tsv"
    perm_tsv = perm_dir / "taxonomy" / "taxonomy.tsv"
    perm_cmp = _compare_outputs(warm_tsv, perm_tsv)
    summary["parity"]["permutation_invariance"] = perm_cmp

    if not args.skip_qiime2:
        q2_tsv = out_dir / "qiime2_legacy" / "taxonomy" / "taxonomy.tsv"
        parity = _compare_outputs(q2_tsv, warm_tsv)
        summary["parity"]["native_float64_vs_qiime2"] = parity
        gate_ok = (
            parity["exact_id_set_match"]
            and parity["exact_taxon_match_pct"] == 100.0
            and parity["confidence_max_abs_diff"] <= 1e-12
            and parity["organelle_map_exact_match"]
            and perm_cmp["exact_id_set_match"]
            and perm_cmp["exact_taxon_match_pct"] == 100.0
            and perm_cmp["confidence_max_abs_diff"] <= 1e-12
        )
        summary["parity"]["gate_passed"] = gate_ok

    summary_path = out_dir / "parity_benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
