"""
Unit tests for pure-Python QZA I/O (qza_io.py) and native QIIME2-free
MultinomialNB taxonomic classifier (taxonomy/native_nb.py).
"""

from __future__ import annotations

import io
import json
import os
import pickle
import tarfile
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

import joblib
import numpy as np
import pytest
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from pgptracker.inference.manifest import ManifestVerificationError
from pgptracker.taxonomy.native_nb import (
    NativeNBClassifier,
    UnsupportedClassifierError,
    _TaxonNode,
    _apply_confidence_to_row,
    _load_restricted_pipeline,
    _write_native_cache_from_arrays,
    classify_fasta_native,
    convert_qza_classifier_to_native,
    reverse_complement_dna,
)
from pgptracker.utils.qza_io import (
    QzaError,
    extract_qza_dir,
    extract_qza_member,
    inspect_qza,
)
from pgptracker.wrappers.qiime import classify as classify_mod


def _make_qza(
    qza_path: Path,
    *,
    uuid: str = "11111111-2222-3333-4444-555555555555",
    semantic_type: str = "FeatureData[Sequence]",
    format_name: str = "DNASequencesDirectoryFormat",
    data_files: dict[str, bytes] | None = None,
    extra_entries: dict[str, bytes] | None = None,
) -> Path:
    meta = f"uuid: {uuid}\ntype: {semantic_type}\nformat: {format_name}\n".encode("utf-8")
    with zipfile.ZipFile(qza_path, "w") as zf:
        zf.writestr(f"{uuid}/metadata.yaml", meta)
        for rel, payload in (data_files or {}).items():
            zf.writestr(f"{uuid}/data/{rel}", payload)
        for raw_name, payload in (extra_entries or {}).items():
            zf.writestr(raw_name, payload)
    return qza_path


def _fit_synthetic_pipeline() -> tuple[Pipeline, list[str], list[str]]:
    train_seqs = [
        "ACGTTGCATGCAACGTTGCATGCAACGT",
        "ACGTTGCATGCAACGTTGCATGCATTTT",
        "GGGGCCCCAAAATTTTGGGGCCCCAAAA",
        "GGGGCCCCAAAATTTTGGGGCCCCTTTT",
        "TATATATATATATACGCGCGCGCGCGCA",
        "ATATATATATATATCGCGCGCGCGCGCG",
    ]
    train_tax = [
        "k__Bacteria; p__Proteobacteria; g__Alpha",
        "k__Bacteria; p__Proteobacteria; g__Alpha",
        "k__Bacteria; p__Proteobacteria; g__Beta",
        "k__Bacteria; p__Proteobacteria; g__Beta",
        "k__Archaea; p__Euryarchaeota; g__Methano",
        "k__Archaea; p__Euryarchaeota; g__Methano",
    ]
    pipe = Pipeline([
        (
            "feat_ext",
            HashingVectorizer(
                analyzer="char_wb",
                n_features=512,
                ngram_range=(7, 7),
                alternate_sign=False,
                norm="l2",
                lowercase=True,
                dtype=np.float64,
            ),
        ),
        (
            "classify",
            MultinomialNB(alpha=0.001, fit_prior=False),
        ),
    ])
    pipe.fit(train_seqs, train_tax)
    return pipe, train_seqs, train_tax


def _save_classifier_qza(tmp_path: Path, pipe: Pipeline, name: str = "clf.qza") -> Path:
    pkl_path = tmp_path / "sklearn_pipeline.pkl"
    joblib.dump(pipe, pkl_path)
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        tf.add(pkl_path, arcname="sklearn_pipeline.pkl")
    pkl_path.unlink()
    ver_bytes = json.dumps({"sklearn-version": "1.6.0"}).encode("utf-8")
    return _make_qza(
        tmp_path / name,
        semantic_type="TaxonomicClassifier",
        format_name="TaxonomicClassiferTemporaryPickleDirFmt",
        data_files={
            "sklearn_version.json": ver_bytes,
            "sklearn_pipeline.tar": tar_buf.getvalue(),
        },
    )


def _reference_q2_predict(
    pipe: Pipeline,
    seqs: list[str],
    confidence: float | str = 0.7,
    separator: str = ";",
) -> list[tuple[str, float]]:
    """Independent reference implementation of q2-feature-classifier@2025.10.0."""
    if confidence == "disable":
        preds = pipe.predict(seqs)
        return [(str(y), -1.0) for y in preds]
    probs = pipe.predict_proba(seqs)
    classes = [str(c) for c in pipe.classes_]
    tree = _TaxonNode.create_tree(classes, separator=separator)
    out = []
    for row_probs, win_idx in zip(probs, probs.argmax(axis=1)):
        out.append(
            _apply_confidence_to_row(
                classes[int(win_idx)],
                row_probs,
                tree,
                confidence=confidence,
                separator=separator,
            )
        )
    return out


# --- qza_io tests ---


def test_qza_io_inspect_and_extract_member(tmp_path):
    fasta_bytes = b">ASV1\nACGTACGT\n>ASV2\nTGCATGCA\n"
    qza = _make_qza(
        tmp_path / "seqs.qza",
        semantic_type="FeatureData[Sequence]",
        data_files={"dna-sequences.fasta": fasta_bytes},
    )
    meta = inspect_qza(qza)
    assert meta.semantic_type == "FeatureData[Sequence]"
    out = extract_qza_member(
        qza,
        "dna-sequences.fasta",
        tmp_path / "out" / "dna-sequences.fna",
        expected_type_prefix="FeatureData[Sequence]",
    )
    assert out.read_bytes() == fasta_bytes


def test_qza_io_rejects_zip_slip(tmp_path):
    bad = _make_qza(
        tmp_path / "evil.qza",
        extra_entries={"11111111-2222-3333-4444-555555555555/data/../../pwned.txt": b"boom"},
    )
    with pytest.raises(QzaError, match="traversal"):
        inspect_qza(bad)
    with pytest.raises(QzaError, match="traversal"):
        extract_qza_dir(bad, tmp_path / "dest")


def test_qza_io_rejects_wrong_semantic_type(tmp_path):
    qza = _make_qza(
        tmp_path / "wrong.qza",
        semantic_type="FeatureTable[Frequency]",
        data_files={"feature-table.biom": b"biom"},
    )
    with pytest.raises(QzaError, match="Unexpected semantic type"):
        extract_qza_member(
            qza,
            "feature-table.biom",
            tmp_path / "x.biom",
            expected_type_prefix="FeatureData[Sequence]",
        )


# --- Reverse complement & FASTA edge cases ---


def test_reverse_complement_iupac_and_case():
    assert reverse_complement_dna("ACGTRYSWKMBDHVN-.acgt") == "acgt.-NBDHVKMWSRYACGT"


# --- Oracle parity: sparse_delta_csr vs dense_memmap vs sklearn MultinomialNB ---


def test_native_sparse_and_dense_match_sklearn_exact(tmp_path):
    pipe, train_seqs, _ = _fit_synthetic_pipeline()
    clf_step = pipe.named_steps["classify"]
    vec_params = {
        "analyzer": "char_wb",
        "n_features": 512,
        "ngram_range": [7, 7],
        "alternate_sign": False,
        "norm": "l2",
        "lowercase": True,
        "dtype": "float64",
    }

    sparse_manifest = _write_native_cache_from_arrays(
        feature_log_prob=clf_step.feature_log_prob_,
        class_log_prior=clf_step.class_log_prior_,
        classes=clf_step.classes_,
        vectorizer_params=vec_params,
        source_qza_sha256="a" * 64,
        source_qza_bytes=123,
        source_sklearn_version="test",
        cache_dir=tmp_path / "sparse_cache",
        sparse_threshold=1.0,  # force sparse_delta_csr
    )
    dense_manifest = _write_native_cache_from_arrays(
        feature_log_prob=clf_step.feature_log_prob_,
        class_log_prior=clf_step.class_log_prior_,
        classes=clf_step.classes_,
        vectorizer_params=vec_params,
        source_qza_sha256="b" * 64,
        source_qza_bytes=123,
        source_sklearn_version="test",
        cache_dir=tmp_path / "dense_cache",
        sparse_threshold=0.0,  # force dense_memmap
    )
    assert sparse_manifest.storage_mode == "sparse_delta_csr"
    assert dense_manifest.storage_mode == "dense_memmap"

    sparse_clf = NativeNBClassifier(sparse_manifest.cache_dir)
    dense_clf = NativeNBClassifier(dense_manifest.cache_dir)

    test_seqs = train_seqs + [
        "acgttgcatgcaacgttgcatgcaacgt",  # lowercase
        "NNNNNNNNNNNNNNNNNNNNNNNNNNNN",  # ambiguous N
        "ACGTT",  # shorter than k=7
        "ACGTTGCATGCAXXXXXXXXXXXXXXXX",  # mixed
    ]
    for conf in (0.7, 0.99, 0.0, "disable"):
        ref = _reference_q2_predict(pipe, test_seqs, confidence=conf)
        sp_out = sparse_clf.predict_sequences(test_seqs, confidence=conf, batch_size=2)
        dn_out = dense_clf.predict_sequences(test_seqs, confidence=conf, batch_size=2)
        for (rt, rc), (st, sc), (dt, dc) in zip(ref, sp_out, dn_out):
            assert st == rt
            assert dt == rt
            assert abs(sc - rc) <= 1e-13
            assert abs(dc - rc) <= 1e-13
            assert abs(sc - dc) <= 1e-13


def test_convert_qza_classifier_end_to_end_and_permutation_invariance(tmp_path):
    pipe, train_seqs, _ = _fit_synthetic_pipeline()
    qza = _save_classifier_qza(tmp_path, pipe)

    fasta = tmp_path / "reads.fna"
    fasta.write_text(
        ">s1 description ignored\nACGTTGCATGCA\nACGTTGCATGCAACGT\n"
        ">s2\nGGGGCCCCAAAATTTTGGGGCCCCAAAA\n"
        ">s3\nTATATATATATATACGCGCGCGCGCGCA\n",
        encoding="utf-8",
    )
    out1 = classify_fasta_native(fasta, qza, tmp_path / "out1.tsv", read_orientation="same", tmp_dir=tmp_path)
    lines1 = [l.split("\t") for l in out1.read_text(encoding="utf-8").splitlines()[1:]]
    assert out1.read_text(encoding="utf-8").startswith("Feature ID\tTaxon\tConfidence\n")

    # Reversed order (permutation invariance for read_orientation='same')
    fasta_rev = tmp_path / "reads_rev.fna"
    fasta_rev.write_text(
        ">s3\nTATATATATATATACGCGCGCGCGCGCA\n"
        ">s2\nGGGGCCCCAAAATTTTGGGGCCCCAAAA\n"
        ">s1\nACGTTGCATGCAACGTTGCATGCAACGT\n",
        encoding="utf-8",
    )
    out2 = classify_fasta_native(fasta_rev, qza, tmp_path / "out2.tsv", read_orientation="same", tmp_dir=tmp_path)
    lines2 = [l.split("\t") for l in out2.read_text(encoding="utf-8").splitlines()[1:]]

    map1 = {r[0]: (r[1], float(r[2])) for r in lines1}
    map2 = {r[0]: (r[1], float(r[2])) for r in lines2}
    assert set(map1.keys()) == set(map2.keys())
    for k in map1:
        assert map1[k][0] == map2[k][0]
        assert abs(map1[k][1] - map2[k][1]) <= 1e-13


def test_orientation_modes_and_auto_tie_uses_rc(tmp_path):
    pipe, _, _ = _fit_synthetic_pipeline()
    qza = _save_classifier_qza(tmp_path, pipe)
    manifest = convert_qza_classifier_to_native(qza, tmp_dir=tmp_path)
    clf = NativeNBClassifier(manifest.cache_dir)

    fwd = "ACGTTGCATGCAACGTTGCATGCAACGT"
    rc = reverse_complement_dna(fwd)

    # All-ambiguous sequences produce exact 0.0 median tie -> q2 chooses reverse-complement
    res_auto = clf.classify_records(["n1"], ["NNNNNNNNNN"], read_orientation="auto", confidence=0.7)
    res_rc = clf.classify_records(["n1"], ["NNNNNNNNNN"], read_orientation="reverse-complement", confidence=0.7)
    assert res_auto == res_rc

    # Forward sequence with 'both' should match 'same' or beat RC
    res_both = clf.classify_records(["f1"], [rc], read_orientation="both", confidence=0.7)
    res_same = clf.classify_records(["f1"], [rc], read_orientation="same", confidence=0.7)
    assert res_both[0][2] >= res_same[0][2]


def test_unassigned_confidence_and_empty_fasta(tmp_path):
    # Force exact tie across 2 classes in different kingdoms -> rank 0 prob = 0.5 < 0.7
    vec_params = {
        "analyzer": "char_wb",
        "n_features": 16,
        "ngram_range": [7, 7],
        "alternate_sign": False,
        "norm": "l2",
        "lowercase": True,
        "dtype": "float64",
    }
    W = np.zeros((2, 16), dtype=np.float64)
    prior = np.array([-np.log(2.0), -np.log(2.0)], dtype=np.float64)
    classes = ["k__Archaea; g__A", "k__Bacteria; g__B"]
    manifest = _write_native_cache_from_arrays(
        feature_log_prob=W,
        class_log_prior=prior,
        classes=classes,
        vectorizer_params=vec_params,
        source_qza_sha256="c" * 64,
        source_qza_bytes=10,
        source_sklearn_version="test",
        cache_dir=tmp_path / "tie_cache",
    )
    clf = NativeNBClassifier(manifest.cache_dir)
    # First-index tie break at confidence=0.0 picks k__Archaea; g__A with prob 0.5
    taxon0, conf0 = clf.predict_sequences(["ACGTACGT"], confidence=0.0)[0]
    assert taxon0 == "k__Archaea; g__A"
    assert abs(conf0 - 0.5) <= 1e-13
    # At confidence=0.7 -> Unassigned with 1.0 - 0.5 = 0.5
    taxon_u, conf_u = clf.predict_sequences(["ACGTACGT"], confidence=0.7)[0]
    assert taxon_u == "Unassigned"
    assert abs(conf_u - 0.5) <= 1e-13

    empty_fasta = tmp_path / "empty.fna"
    empty_fasta.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty reads input"):
        classify_fasta_native(empty_fasta, manifest.cache_dir, tmp_path / "e.tsv")


def test_restricted_unpickler_rejects_unsafe_global(tmp_path):
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    evil_pkl = tmp_path / "evil.pkl"
    evil_pkl.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(RuntimeError, match="Disallowed global"):
        _load_restricted_pipeline(evil_pkl)


def test_manifest_sha256_tamper_rejected(tmp_path):
    pipe, _, _ = _fit_synthetic_pipeline()
    qza = _save_classifier_qza(tmp_path, pipe)
    manifest = convert_qza_classifier_to_native(qza, tmp_dir=tmp_path)
    # Tamper with class_log_prior.npy
    (manifest.cache_dir / "class_log_prior.npy").write_bytes(b"corrupted")
    with pytest.raises(ManifestVerificationError, match="mismatch"):
        NativeNBClassifier(manifest.cache_dir, verify_checksums=True)


def test_unsupported_pipeline_raises(tmp_path):
    pipe = Pipeline([("only_step", HashingVectorizer())])
    qza = _save_classifier_qza(tmp_path, pipe, name="bad_pipe.qza")
    with pytest.raises(UnsupportedClassifierError, match="2-step"):
        convert_qza_classifier_to_native(qza, tmp_dir=tmp_path)


def test_resolve_preset_truncated_download_raises_ioerror(tmp_path):
    fake_resp = Mock()
    fake_resp.__enter__ = Mock(return_value=fake_resp)
    fake_resp.__exit__ = Mock(return_value=False)
    fake_resp.raise_for_status = Mock()
    fake_resp.headers = {"content-length": "100"}
    fake_resp.iter_content = Mock(return_value=[b"short"])

    with (
        patch.object(classify_mod, "_get_cache_dir", return_value=tmp_path),
        patch.object(classify_mod.requests, "get", return_value=fake_resp),
    ):
        with pytest.raises(IOError, match="Download incomplete. Expected 100 bytes, got 5"):
            classify_mod._resolve_preset_classifier("v4")
    # Ensure no leftover .part or target file remains
    assert list(tmp_path.iterdir()) == []


def test_restricted_unpickler_rejects_builtins_getattr(tmp_path):
    class GetattrGadget:
        def __reduce__(self):
            return (getattr, ("abc", "upper"))

    pkl_path = tmp_path / "getattr.pkl"
    pkl_path.write_bytes(pickle.dumps(GetattrGadget()))
    with pytest.raises(RuntimeError, match="Disallowed global.*builtins\\.getattr"):
        _load_restricted_pipeline(pkl_path)


def test_extract_qza_member_rejects_symlink(tmp_path):
    uuid = "11111111-2222-3333-4444-555555555555"
    qza_path = tmp_path / "symlink.qza"
    meta = f"uuid: {uuid}\ntype: FeatureData[Sequence]\nformat: DNASequencesDirectoryFormat\n".encode("utf-8")
    with zipfile.ZipFile(qza_path, "w") as zf:
        zf.writestr(f"{uuid}/metadata.yaml", meta)
        zi = zipfile.ZipInfo(f"{uuid}/data/dna-sequences.fasta")
        zi.external_attr = (0o120777 << 16)
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(QzaError, match="symlink"):
        extract_qza_member(
            qza_path,
            "dna-sequences.fasta",
            tmp_path / "out.fna",
            expected_type_prefix="FeatureData[Sequence]",
        )


def test_native_classifier_context_manager_closes_mmaps(tmp_path):
    pipe, _, _ = _fit_synthetic_pipeline()
    qza = _save_classifier_qza(tmp_path, pipe)
    manifest = convert_qza_classifier_to_native(qza, tmp_dir=tmp_path)
    with NativeNBClassifier(manifest.cache_dir) as clf:
        assert clf._mmaps
        mmaps = [arr._mmap for arr in clf._mmaps if getattr(arr, "_mmap", None) is not None]
        assert mmaps
    assert clf._mmaps == []
    assert all(mm.closed for mm in mmaps)


def test_classify_taxonomy_qiime2_forwards_confidence_and_orientation(tmp_path):
    rep_seqs = tmp_path / "rep_seqs.qza"
    rep_seqs.write_bytes(b"qza")
    clf_qza = tmp_path / "clf.qza"
    clf_qza.write_bytes(b"qza")
    calls = []

    def fake_run_command(env_name, cmd, **kwargs):
        calls.append((env_name, cmd))
        if "classify-sklearn" in cmd:
            return Mock(returncode=0)
        if "export" in cmd:
            export_dir = Path(cmd[cmd.index("--output-path") + 1])
            export_dir.mkdir(parents=True, exist_ok=True)
            (export_dir / "taxonomy.tsv").write_text(
                "Feature ID\tTaxon\tConfidence\na1\tk__Bacteria\t0.9\n",
                encoding="utf-8",
            )
            return Mock(returncode=0)
        return Mock(returncode=0)

    with patch.object(classify_mod, "run_command", side_effect=fake_run_command):
        classify_mod._classify_taxonomy_qiime2(
            rep_seqs_path=rep_seqs,
            seq_format="qza",
            classifier_to_use=clf_qza,
            classify_dir=tmp_path / "taxonomy",
            threads=3,
            confidence=0.85,
            read_orientation="both",
        )

    classify_cmds = [cmd for _, cmd in calls if "classify-sklearn" in cmd]
    assert len(classify_cmds) == 1
    cmd = classify_cmds[0]
    assert "--p-confidence" in cmd and cmd[cmd.index("--p-confidence") + 1] == "0.85"
    assert "--p-read-orientation" in cmd and cmd[cmd.index("--p-read-orientation") + 1] == "both"
    assert "--p-n-jobs" in cmd and cmd[cmd.index("--p-n-jobs") + 1] == "3"
