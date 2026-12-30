"""
QIIME2 Taxonomic Classification Wrapper for PGPTracker.

This module wraps the QIIME2 feature-classifier (Bokulich et al., 2018)
to assign taxonomy to representative sequences.
"""

import json
import os
import subprocess
import warnings
from pathlib import Path
import requests
import appdirs
import sys
import shutil
from typing import Dict, Optional, Sequence, Union
from tqdm import tqdm
from pgptracker.utils.env_manager import run_command
from pgptracker.utils.validator import ValidationError

CLASSIFIER_URL = "https://ftp.microbio.me/greengenes_release/2024.09/2024.09.backbone.v4.nb.qza"
CLASSIFIER_FILENAME = "2024.09.backbone.v4.nb.qza"
APP_NAME = "PGPTracker"
APP_AUTHOR = "PGPTracker"

# Verified against https://ftp.microbio.me/greengenes_release/2024.09/00README:
# Only V4 (2024.09.backbone.v4.nb.qza) and full-length (2024.09.backbone.full-length.nb.qza)
# are published as pre-trained Naive Bayes .qza classifiers in Greengenes2 2024.09.
CLASSIFIER_PRESETS: Dict[str, Dict[str, Optional[str]]] = {
    "v4": {
        "filename": "2024.09.backbone.v4.nb.qza",
        "url": "https://ftp.microbio.me/greengenes_release/2024.09/2024.09.backbone.v4.nb.qza",
        "region": "V4",
    },
    "full-length": {
        "filename": "2024.09.backbone.full-length.nb.qza",
        "url": "https://ftp.microbio.me/greengenes_release/2024.09/2024.09.backbone.full-length.nb.qza",
        "region": "full-length",
    },
    "v3-v4": {
        "filename": None,
        "url": None,
        "region": "V3-V4",
    },
    "v1-v3": {
        "filename": None,
        "url": None,
        "region": "V1-V3",
    },
}

VALID_CLASSIFIER_PRESETS = tuple(CLASSIFIER_PRESETS.keys())

# --- Private Helpers ---

def _get_cache_dir() -> Path:
    """Finds the user-specific cache directory for PGPTracker."""
    cache_dir = Path(appdirs.user_cache_dir(APP_NAME, APP_AUTHOR))
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir

def _fix_qiime_header(exported_tsv: Path, final_tsv: Path) -> None:
    """
    Rewrites the QIIME2 taxonomy export header to be BIOM-compatible.
    """
    with open(exported_tsv, 'r') as f_in, open(final_tsv, 'w') as f_out:
        # Read and discard the original header (e.g., "Feature-ID\ttaxonomy...")
        f_in.readline()

        # Write the new, BIOM-compatible header
        f_out.write("#OTU/ASV_ID\ttaxonomy\tconfidence\n")

        # Copy the rest of the file data efficiently
        shutil.copyfileobj(f_in, f_out)


def warn_if_classifier_region_mismatch(
    classifier_preset: str,
    region_hints: Optional[Sequence[str]],
    classifier_qza_path: Optional[Path] = None,
) -> Optional[str]:
    """
    Emit a clear warning when dataset region metadata hints do not match the
    selected Greengenes2 classifier preset.
    """
    if not region_hints:
        return None

    normalized = {h.strip().upper() for h in region_hints if h and h.strip()}
    if not normalized:
        return None

    msg: Optional[str] = None
    non_16s = normalized & {"ITS", "18S"}
    if non_16s and "16S" not in normalized:
        msg = (
            f"Dataset region/marker metadata hints ({', '.join(sorted(non_16s))}) indicate non-16S "
            f"amplicons, which are incompatible with Greengenes2 16S classifier preset '{classifier_preset}'."
        )
    elif classifier_qza_path is None:
        preset_key = (classifier_preset or "v4").strip().lower()
        subregions = normalized & {"V4", "V3-V4", "V1-V3"}
        if preset_key == "v4" and subregions and "V4" not in subregions:
            msg = (
                f"Classifier preset mismatch: selected '--classifier-preset v4', but dataset metadata "
                f"hints indicate {', '.join(sorted(subregions))}. Consider '--classifier-preset full-length' "
                f"or a custom region-matched '--classifier-qza'."
            )
        elif preset_key in ("v3-v4", "v1-v3"):
            expected_region = preset_key.upper()
            if subregions and expected_region not in subregions:
                msg = (
                    f"Classifier preset mismatch: selected '--classifier-preset {preset_key}', "
                    f"but dataset metadata hints indicate {', '.join(sorted(subregions))}."
                )

    if msg:
        warnings.warn(msg, UserWarning, stacklevel=2)
        print(f"  [WARNING] {msg}", file=sys.stderr)
    return msg


def _load_nearby_region_hints(rep_seqs_path: Path, output_dir: Path) -> Optional[Sequence[str]]:
    """Best-effort lookup of detected_regions from a nearby dataset_audit_report.json."""
    for candidate in (
        rep_seqs_path.parent / "dataset_audit_report.json",
        output_dir / "dataset_audit_report.json",
    ):
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                regions = data.get("detected_regions")
                if isinstance(regions, list) and regions:
                    return regions
            except (OSError, ValueError):
                continue
    return None


def _resolve_preset_classifier(preset: str = "v4") -> Path:
    """
    Resolve a Greengenes2 2024.09 classifier preset, downloading to cache if needed.

    Fails loudly for presets without a verified official pre-trained .qza URL.
    """
    preset_key = (preset or "v4").strip().lower()
    if preset_key not in CLASSIFIER_PRESETS:
        raise ValueError(
            f"Unknown classifier preset '{preset}'. "
            f"Valid presets: {', '.join(VALID_CLASSIFIER_PRESETS)}."
        )

    spec = CLASSIFIER_PRESETS[preset_key]
    url = spec["url"]
    filename = spec["filename"]
    if not url or not filename:
        raise ValueError(
            f"No verified pre-trained Greengenes2 2024.09 Naive Bayes artifact URL is available "
            f"for preset '{preset_key}'. Please pass a local classifier via '--classifier-qza <path.qza>' "
            f"(or use '--classifier-preset full-length' for the official Greengenes2 2024.09 full-length classifier)."
        )

    cache_dir = _get_cache_dir()
    classifier_path = cache_dir / filename

    if classifier_path.exists():
        print(f"  -> Found '{preset_key}' classifier in cache: {classifier_path}")
        return classifier_path

    print(f"  -> Classifier preset '{preset_key}' not found in cache. Downloading:\n     {classifier_path}")

    part_path = classifier_path.with_name(f".{classifier_path.name}.{os.getpid()}.part")
    try:
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            total_size = int(r.headers.get('content-length', 0))

            progress_bar = tqdm(
                total=total_size,
                unit='iB',
                unit_scale=True,
                desc=f"Downloading Greengenes2 ({preset_key})")

            with open(part_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    progress_bar.update(len(chunk))
                    f.write(chunk)
            progress_bar.close()

        # Basic integrity check (capture size before unlinking)
        actual_size = part_path.stat().st_size
        if total_size > 0 and actual_size != total_size:
            part_path.unlink(missing_ok=True)
            raise IOError(f"Download incomplete. Expected {total_size} bytes, got {actual_size}.")
        os.replace(part_path, classifier_path)
    except Exception:
        part_path.unlink(missing_ok=True)
        raise

    print("  -> Download complete.")
    return classifier_path

# --- Main Function ---

def _classify_taxonomy_qiime2(
    rep_seqs_path: Path,
    seq_format: str,
    classifier_to_use: Path,
    classify_dir: Path,
    threads: int,
    confidence: Union[float, str] = 0.7,
    read_orientation: str = "auto",
    tmp_dir: Optional[Path] = None,
) -> Path:
    """Legacy QIIME 2 classify-sklearn fallback (requires qiime2 conda env)."""
    classified_qza = classify_dir / "taxonomy.qza"
    export_dir = classify_dir / "exported_taxonomy"
    final_taxonomy_tsv = classify_dir / "taxonomy.tsv"

    # 3. Import sequences to .qza if needed
    rep_seqs_qza_to_use = rep_seqs_path
    if seq_format.lower() != 'qza':
        imported_qza = classify_dir / "imported_rep_seqs.qza"
        cmd_import = [
            "qiime", "tools", "import",
            "--type", "FeatureData[Sequence]",
            "--input-path", str(rep_seqs_path),
            "--output-path", str(imported_qza)]
        run_command("qiime", cmd_import, check=True, capture_output=True, tmp_dir=tmp_dir)
        rep_seqs_qza_to_use = imported_qza
        print(f" -> Successfully imported to {imported_qza}")

    # 4. Run classify-sklearn
    print(" -> Running QIIME2 classify-sklearn (Bokulich et al., 2018)...")
    cmd_classify = [
        "qiime", "feature-classifier", "classify-sklearn",
        "--i-reads", str(rep_seqs_qza_to_use),
        "--i-classifier", str(classifier_to_use),
        "--o-classification", str(classified_qza),
        "--p-n-jobs", str(threads),
        "--p-confidence", str(confidence),
        "--p-read-orientation", str(read_orientation),
    ]
    run_command("qiime", cmd_classify, check=True, capture_output=True, tmp_dir=tmp_dir)

    # 5. Export .qza to .tsv
    cmd_export = [
        "qiime", "tools", "export",
        "--input-path", str(classified_qza),
        "--output-path", str(export_dir)
    ]
    try:
        run_command("qiime", cmd_export, check=True, capture_output=True, tmp_dir=tmp_dir)
    except subprocess.CalledProcessError as e:
        print(f" [ERROR] QIIME2 tools export failed: {e.stderr}", file=sys.stderr)
        raise RuntimeError("Taxonomy export failed.") from e

    exported_tsv = export_dir / "taxonomy.tsv"
    if not exported_tsv.exists():
        raise ValidationError(f"QIIME2 export failed to create {exported_tsv}")

    # 6. Fix the header of the exported taxonomy file
    _fix_qiime_header(exported_tsv, final_taxonomy_tsv)
    return final_taxonomy_tsv


def classify_taxonomy(
    rep_seqs_path: Path,
    seq_format: str,
    classifier_qza_path: Optional[Path],
    output_dir: Path,
    threads: int,
    classifier_preset: str = "v4",
    region_hints: Optional[Sequence[str]] = None,
    classifier_backend: str = "native",
    confidence: Union[float, str] = 0.7,
    read_orientation: str = "auto",
    tmp_dir: Optional[Path] = None,
) -> Path:
    """
    Classify representative sequences and write ``taxonomy/taxonomy.tsv``.

    Defaults to ``classifier_backend="native"`` (pure-Python QIIME2-free
    memmap MultinomialNB matching ``q2-feature-classifier@2025.10.0``).
    Pass ``classifier_backend="qiime2"`` to invoke legacy QIIME 2 fallback.
    """
    if classifier_backend not in ("native", "qiime2"):
        raise ValueError(
            f"Unsupported classifier_backend '{classifier_backend}'. "
            "Expected 'native' or 'qiime2'."
        )

    effective_hints = (
        region_hints
        if region_hints is not None
        else _load_nearby_region_hints(rep_seqs_path, output_dir)
    )
    warn_if_classifier_region_mismatch(
        classifier_preset=classifier_preset,
        region_hints=effective_hints,
        classifier_qza_path=classifier_qza_path,
    )

    # 1. Resolve classifier path
    if classifier_qza_path:
        classifier_qza_path = Path(classifier_qza_path)
        print(f"  -> Using custom classifier from: {classifier_qza_path}")
        if not classifier_qza_path.exists():
            raise FileNotFoundError(f"Custom classifier not found: {classifier_qza_path}")
        classifier_to_use = classifier_qza_path
    else:
        classifier_to_use = _resolve_preset_classifier(classifier_preset)

    # 2. Define pathways and ensure output directory exists
    classify_dir = Path(output_dir) / "taxonomy"
    classify_dir.mkdir(parents=True, exist_ok=True)
    final_taxonomy_tsv = classify_dir / "taxonomy.tsv"

    if classifier_backend == "qiime2":
        return _classify_taxonomy_qiime2(
            rep_seqs_path=Path(rep_seqs_path),
            seq_format=seq_format,
            classifier_to_use=classifier_to_use,
            classify_dir=classify_dir,
            threads=threads,
            confidence=confidence,
            read_orientation=read_orientation,
            tmp_dir=tmp_dir,
        )

    # Native QIIME2-free backend
    from pgptracker.taxonomy.native_nb import classify_fasta_native
    from pgptracker.utils.qza_io import extract_qza_member

    rep_seqs_path = Path(rep_seqs_path)
    is_qza = seq_format.lower() == "qza" or rep_seqs_path.suffix.lower() == ".qza"
    if is_qza:
        fasta_to_classify = extract_qza_member(
            qza_path=rep_seqs_path,
            member_relpath="dna-sequences.fasta",
            dest_path=classify_dir / "extracted_rep_seqs.fna",
            expected_type_prefix="FeatureData[Sequence]",
        )
    else:
        fasta_to_classify = rep_seqs_path

    print(" -> Running native QIIME2-free MultinomialNB taxonomy classifier...")
    return classify_fasta_native(
        fasta_path=fasta_to_classify,
        classifier_path=classifier_to_use,
        output_tsv=final_taxonomy_tsv,
        confidence=confidence,
        read_orientation=read_orientation,
        tmp_dir=tmp_dir,
        header=("#OTU/ASV_ID", "taxonomy", "confidence"),
        threads=threads,
    )