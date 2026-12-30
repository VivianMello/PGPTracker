"""
Clean-room, QIIME2-free Multinomial Naive Bayes taxonomic classifier.

Matches ``q2-feature-classifier`` (2025.10.0) mathematical semantics while
eliminating QIIME 2 runtime dependencies, stripping dead ``feature_count_``
arrays during one-time conversion, and memory-mapping classifier weights for
low peak RAM and fast streaming inference.
"""

from __future__ import annotations

import ctypes
from contextlib import nullcontext
from dataclasses import dataclass, field
import gzip
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import joblib
from joblib.numpy_pickle import NumpyUnpickler
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer

from pgptracker.inference.manifest import ManifestVerificationError
from pgptracker.inference.ram_guard import get_available_ram_gb
from pgptracker.utils.profiling_tools.profiler import profile_memory
from pgptracker.utils.qza_io import extract_qza_dir
from pgptracker.utils.validator import compute_file_sha256

CLASSIFIER_MANIFEST_FILENAME = "classifier_manifest.json"
MANIFEST_SCHEMA_VERSION = "1.0"
SPARSE_DELTA_THRESHOLD = 0.35
DEFAULT_CLASS_CHUNK_SIZE = 4096
DEFAULT_CONFIDENCE = 0.7
DEFAULT_READ_ORIENTATION = "auto"
DEFAULT_MAX_BATCH_BUFFER_BYTES = 64 * 1024 * 1024  # 64 MiB per (B, C) float64 buffer
DEFAULT_MAX_BATCH_READS = 256
VALID_READ_ORIENTATIONS = ("auto", "same", "reverse-complement", "both")

# Full IUPAC DNA reverse-complement translation table (upper and lower case).
_IUPAC_SRC = "ACGTRYSWKMBDHVNacgtryswkmbdhvn-."
_IUPAC_DST = "TGCAYRSWMKVHDBNtgcayrswmkvhdbn-."
_RC_TABLE = str.maketrans(_IUPAC_SRC, _IUPAC_DST)

# Linux madvise constant for releasing page cache of finished dense blocks.
_MADV_DONTNEED = 4


class UnsupportedClassifierError(ValueError):
    """Raised when a .qza classifier does not use a supported HashingVectorizer + MultinomialNB pipeline."""


def reverse_complement_dna(seq: str) -> str:
    """Return the IUPAC reverse complement of a DNA sequence string."""
    return seq.translate(_RC_TABLE)[::-1]


# --- Restricted joblib unpickler (no qiime2 / q2_feature_classifier import) ---


class _StubBase:
    """Minimal state holder for unpickling sklearn/q2 pipeline objects safely."""

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)


class _StubPipeline(_StubBase):
    pass


class _StubVectorizer(_StubBase):
    pass


class _StubMultinomialNB(_StubBase):
    pass


def _safe_np_reconstruct(subtype: Any, shape: Any, dtype: Any) -> Any:
    return np.ndarray.__new__(subtype, shape, dtype)


def _safe_scalar(dtype: Any, raw_bytes: bytes) -> Any:
    return np.frombuffer(raw_bytes, dtype=dtype)[0]


def _reconstruct_array_stub(
    module: str,
    name: str,
) -> Optional[Any]:
    """Return allowlisted constructor/class for safe joblib/numpy unpickling."""
    stubs: Dict[Tuple[str, str], Any] = {
        ("sklearn.pipeline", "Pipeline"): _StubPipeline,
        ("sklearn.feature_extraction.text", "HashingVectorizer"): _StubVectorizer,
        ("q2_feature_classifier.custom", "ChunkedHashingVectorizer"): _StubVectorizer,
        ("sklearn.naive_bayes", "MultinomialNB"): _StubMultinomialNB,
        ("q2_feature_classifier.custom", "LowMemoryMultinomialNB"): _StubMultinomialNB,
    }
    if (module, name) in stubs:
        return stubs[(module, name)]

    allowlist: Dict[Tuple[str, str], Any] = {
        ("builtins", "slice"): slice,
        ("builtins", "range"): range,
        ("builtins", "set"): set,
        ("builtins", "frozenset"): frozenset,
        ("builtins", "dict"): dict,
        ("builtins", "list"): list,
        ("builtins", "tuple"): tuple,
        ("builtins", "bytes"): bytes,
        ("builtins", "str"): str,
        ("builtins", "int"): int,
        ("builtins", "float"): float,
        ("builtins", "bool"): bool,
        ("builtins", "complex"): complex,
        ("builtins", "object"): object,
        ("collections", "OrderedDict"): __import__("collections").OrderedDict,
        ("copyreg", "_reconstructor"): __import__("copyreg")._reconstructor,
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "dtype"): np.dtype,
        ("numpy", "float32"): np.float32,
        ("numpy", "float64"): np.float64,
        ("numpy", "int8"): np.int8,
        ("numpy", "int16"): np.int16,
        ("numpy", "int32"): np.int32,
        ("numpy", "int64"): np.int64,
        ("numpy", "uint8"): np.uint8,
        ("numpy", "uint16"): np.uint16,
        ("numpy", "uint32"): np.uint32,
        ("numpy", "uint64"): np.uint64,
        ("numpy", "bool_"): np.bool_,
        ("numpy", "str_"): np.str_,
        ("numpy", "object_"): np.object_,
        ("numpy.core.multiarray", "_reconstruct"): _safe_np_reconstruct,
        ("numpy._core.multiarray", "_reconstruct"): _safe_np_reconstruct,
        ("numpy.core.multiarray", "scalar"): _safe_scalar,
        ("numpy._core.multiarray", "scalar"): _safe_scalar,
        ("joblib.numpy_pickle", "NumpyArrayWrapper"): joblib.numpy_pickle.NumpyArrayWrapper,
    }
    if (module, name) in allowlist:
        return allowlist[(module, name)]
    return None


class _RestrictedJoblibUnpickler(NumpyUnpickler):
    """
    Restricted ``joblib`` unpickler that loads fitted ``HashingVectorizer`` +
    ``MultinomialNB`` pipelines with ``mmap_mode='r'`` without importing
    ``qiime2`` or executing arbitrary pickled globals.
    """

    def find_class(self, module: str, name: str) -> Any:
        resolved = _reconstruct_array_stub(module, name)
        if resolved is None:
            raise RuntimeError(
                f"Disallowed global in pickled classifier artifact: {module}.{name}. "
                "Refusing to unpickle for safety; use --classifier-backend qiime2 if needed."
            )
        return resolved


def _load_restricted_pipeline(pkl_path: Path) -> Any:
    """Open ``sklearn_pipeline.pkl`` via ``_RestrictedJoblibUnpickler`` with ``mmap_mode='r'``."""
    with open(pkl_path, "rb") as fh:
        unpickler = _RestrictedJoblibUnpickler(
            str(pkl_path),
            fh,
            ensure_native_byte_order=False,
            mmap_mode="r",
        )
        return unpickler.load()


def _extract_vectorizer_params(vec_stub: _StubVectorizer) -> Dict[str, Any]:
    """Extract JSON-serializable ``HashingVectorizer`` kwargs from an unpickled stub."""
    state = getattr(vec_stub, "__dict__", {})
    unsupported_callables = ("preprocessor", "tokenizer")
    for key in unsupported_callables:
        if state.get(key) is not None:
            raise UnsupportedClassifierError(
                f"Classifier vectorizer uses custom '{key}'; "
                "please pass --classifier-backend qiime2."
            )
    ngram_raw = state.get("ngram_range", (7, 7))
    if isinstance(ngram_raw, (list, tuple)) and len(ngram_raw) == 2:
        ngram_range = [int(ngram_raw[0]), int(ngram_raw[1])]
    else:
        raise UnsupportedClassifierError(
            f"Unsupported vectorizer ngram_range: {ngram_raw!r}"
        )

    dtype_raw = state.get("dtype", np.float64)
    if dtype_raw in (np.float64, "float64", np.dtype("float64")):
        dtype_name = "float64"
    elif dtype_raw in (np.float32, "float32", np.dtype("float32")):
        dtype_name = "float32"
    else:
        raise UnsupportedClassifierError(
            f"Unsupported vectorizer dtype: {dtype_raw!r}"
        )

    params: Dict[str, Any] = {
        "input": str(state.get("input", "content")),
        "encoding": str(state.get("encoding", "utf-8")),
        "decode_error": str(state.get("decode_error", "strict")),
        "strip_accents": state.get("strip_accents", None),
        "lowercase": bool(state.get("lowercase", True)),
        "stop_words": state.get("stop_words", None),
        "token_pattern": str(state.get("token_pattern", r"(?u)\b\w\w+\b")),
        "ngram_range": ngram_range,
        "analyzer": str(state.get("analyzer", "char_wb")),
        "n_features": int(state.get("n_features", 8192)),
        "binary": bool(state.get("binary", False)),
        "norm": state.get("norm", "l2"),
        "alternate_sign": bool(state.get("alternate_sign", False)),
        "dtype": dtype_name,
    }
    return params


def _build_vectorizer_from_params(params: Dict[str, Any]) -> HashingVectorizer:
    """Instantiate ``sklearn.feature_extraction.text.HashingVectorizer`` from manifest JSON."""
    kwargs = dict(params)
    ngram = kwargs.get("ngram_range", [7, 7])
    kwargs["ngram_range"] = (int(ngram[0]), int(ngram[1]))
    dtype_str = str(kwargs.get("dtype", "float64"))
    kwargs["dtype"] = np.float32 if dtype_str == "float32" else np.float64
    return HashingVectorizer(**kwargs)


# --- Taxonomy hierarchy prefix tree (exact match to q2-feature-classifier) ---


@dataclass
class _TaxonNode:
    """Prefix tree over lexicographically sorted class labels."""

    name: str
    offset_index: int
    children: Dict[str, "_TaxonNode"] = field(default_factory=dict, repr=False)
    self_count: int = field(default=0, init=False, repr=False)
    _num_leaves: Optional[int] = field(default=None, init=False, repr=False)

    @classmethod
    def create_tree(cls, classes: Sequence[str], separator: str = ";") -> "_TaxonNode":
        if not all(a <= b for a, b in zip(classes, classes[1:])):
            raise ValueError("Classifier classes must be in lexicographically sorted order.")
        root = cls("Unassigned", 0)
        for class_idx, label in enumerate(classes):
            node = root
            for rank in label.split(separator):
                child = node.children.get(rank)
                if child is None:
                    child = cls(rank, class_idx)
                    node.children[rank] = child
                node = child
            node.self_count += 1
        return root

    @property
    def num_leaf_nodes(self) -> int:
        if self._num_leaves is None:
            self._num_leaves = self.self_count + sum(
                c.num_leaf_nodes for c in self.children.values()
            )
        return self._num_leaves

    @property
    def slice_bounds(self) -> Tuple[int, int]:
        return self.offset_index, self.offset_index + self.num_leaf_nodes


# --- Manifest dataclasses & verification ---


@dataclass(frozen=True)
class NativeClassifierFileEntry:
    path: str
    bytes: int
    sha256: str


@dataclass(frozen=True)
class NativeClassifierManifest:
    schema_version: str
    source_qza_sha256: str
    source_qza_bytes: int
    source_sklearn_version: str
    storage_mode: str
    dtype: str
    n_classes: int
    n_features: int
    nnz: int
    nnz_fraction: float
    vectorizer_params: Dict[str, Any]
    files: Dict[str, NativeClassifierFileEntry]
    cache_dir: Path


def _file_entry(cache_dir: Path, filename: str) -> Dict[str, Any]:
    path = cache_dir / filename
    return {
        "path": filename,
        "bytes": int(path.stat().st_size),
        "sha256": compute_file_sha256(path),
    }


def _load_and_verify_manifest(cache_dir: Path) -> NativeClassifierManifest:
    """Parse ``classifier_manifest.json`` and verify every file's size and SHA-256."""
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / CLASSIFIER_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise ManifestVerificationError(
            f"Native classifier manifest not found: {manifest_path}"
        )

    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestVerificationError(
            f"Malformed JSON in native classifier manifest {manifest_path}: {exc}"
        ) from exc

    files_raw = raw.get("files")
    if not isinstance(files_raw, dict) or not files_raw:
        raise ManifestVerificationError(
            f"Native classifier manifest {manifest_path} missing 'files' entries."
        )

    entries: Dict[str, NativeClassifierFileEntry] = {}
    for key, fobj in files_raw.items():
        rel_path = str(fobj["path"])
        full_path = (cache_dir / rel_path).resolve()
        try:
            full_path.relative_to(cache_dir.resolve())
        except ValueError as exc:
            raise ManifestVerificationError(
                f"Manifest asset '{key}' escapes cache directory: {rel_path}"
            ) from exc
        if not full_path.is_file():
            raise ManifestVerificationError(
                f"Native classifier asset '{key}' is missing: {full_path}"
            )
        expected_bytes = int(fobj["bytes"])
        actual_bytes = full_path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ManifestVerificationError(
                f"Byte size mismatch for '{key}' ({full_path}): "
                f"expected {expected_bytes}, got {actual_bytes}"
            )
        expected_sha = str(fobj["sha256"]).lower()
        actual_sha = compute_file_sha256(full_path)
        if actual_sha != expected_sha:
            raise ManifestVerificationError(
                f"SHA-256 mismatch for '{key}' ({full_path}): "
                f"expected {expected_sha}, got {actual_sha}"
            )
        entries[key] = NativeClassifierFileEntry(
            path=rel_path,
            bytes=expected_bytes,
            sha256=expected_sha,
        )

    return NativeClassifierManifest(
        schema_version=str(raw["schema_version"]),
        source_qza_sha256=str(raw["source_qza_sha256"]),
        source_qza_bytes=int(raw["source_qza_bytes"]),
        source_sklearn_version=str(raw.get("source_sklearn_version", "unknown")),
        storage_mode=str(raw["storage_mode"]),
        dtype=str(raw["dtype"]),
        n_classes=int(raw["n_classes"]),
        n_features=int(raw["n_features"]),
        nnz=int(raw["nnz"]),
        nnz_fraction=float(raw["nnz_fraction"]),
        vectorizer_params=dict(raw["vectorizer_params"]),
        files=entries,
        cache_dir=cache_dir,
    )


# --- One-time conversion from fitted pipeline / .qza to native memmap cache ---


def _write_native_cache_from_arrays(
    *,
    feature_log_prob: np.ndarray,
    class_log_prior: np.ndarray,
    classes: Sequence[str],
    vectorizer_params: Dict[str, Any],
    source_qza_sha256: str,
    source_qza_bytes: int,
    source_sklearn_version: str,
    cache_dir: Path,
    tmp_dir: Optional[Path] = None,
    sparse_threshold: float = SPARSE_DELTA_THRESHOLD,
    class_chunk_size: int = DEFAULT_CLASS_CHUNK_SIZE,
) -> NativeClassifierManifest:
    """
    Convert ``(classes, feature_log_prob, class_log_prior)`` into a verified
    on-disk native cache directory using streaming class chunks.

    Automatically selects ``"sparse_delta_csr"`` when the fraction of entries
    above per-class background minimum ``row_base[c]`` is ``<= sparse_threshold``,
    otherwise writes transposed dense ``float64`` memmap ``feature_log_prob_t.npy``.
    """
    classes_list = [str(c) for c in classes]
    if not all(a <= b for a, b in zip(classes_list, classes_list[1:])):
        raise ValueError("Classifier classes must be lexicographically sorted.")

    n_classes, n_features = int(feature_log_prob.shape[0]), int(feature_log_prob.shape[1])
    if len(classes_list) != n_classes:
        raise ValueError(
            f"classes length ({len(classes_list)}) does not match feature_log_prob rows ({n_classes})."
        )
    if class_log_prior.shape != (n_classes,):
        raise ValueError(
            f"class_log_prior shape {class_log_prior.shape} does not match ({n_classes},)."
        )

    cache_dir = Path(cache_dir)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_parent = Path(tmp_dir) if tmp_dir is not None else cache_dir.parent
    stage_parent.mkdir(parents=True, exist_ok=True)
    # Use cache_dir.parent if stage_parent is on a different mount so os.replace is atomic.
    try:
        same_dev = os.stat(stage_parent).st_dev == os.stat(cache_dir.parent).st_dev
    except OSError:
        same_dev = False
    mkdtemp_parent = stage_parent if same_dev else cache_dir.parent
    stage_dir = Path(tempfile.mkdtemp(prefix=".native_cls_stage_", dir=str(mkdtemp_parent)))

    try:
        # Pass 1: compute per-class minimum background log-prob and column nnz counts.
        row_base = np.empty(n_classes, dtype=np.float64)
        col_counts = np.zeros(n_features, dtype=np.int64)
        total_nnz = 0
        for c0 in range(0, n_classes, class_chunk_size):
            c1 = min(c0 + class_chunk_size, n_classes)
            block = np.asarray(feature_log_prob[c0:c1], dtype=np.float64)
            mins = block.min(axis=1)
            row_base[c0:c1] = mins
            mask = block != mins[:, None]
            col_counts += mask.sum(axis=0, dtype=np.int64)
            total_nnz += int(mask.sum())

        total_entries = max(n_classes * n_features, 1)
        nnz_fraction = float(total_nnz) / float(total_entries)
        use_sparse = nnz_fraction <= sparse_threshold

        # Save classes and priors (always float64).
        (stage_dir / "classes.txt").write_text("\n".join(classes_list) + "\n", encoding="utf-8")
        np.save(stage_dir / "class_log_prior.npy", np.asarray(class_log_prior, dtype=np.float64))

        file_keys: List[str] = ["classes", "class_log_prior"]
        if use_sparse:
            storage_mode = "sparse_delta_csr"
            np.save(stage_dir / "row_base.npy", row_base)
            file_keys.append("row_base")

            indptr = np.zeros(n_features + 1, dtype=np.int64)
            np.cumsum(col_counts, out=indptr[1:])
            np.save(stage_dir / "delta_t_indptr.npy", indptr)
            file_keys.append("delta_t_indptr")

            indices_mm = np.lib.format.open_memmap(
                stage_dir / "delta_t_indices.npy",
                mode="w+",
                dtype=np.int32,
                shape=(total_nnz,),
            )
            data_mm = np.lib.format.open_memmap(
                stage_dir / "delta_t_data.npy",
                mode="w+",
                dtype=np.float64,
                shape=(total_nnz,),
            )
            try:
                cursor = indptr[:-1].copy()

                # Pass 2: populate transposed CSR rows (strictly sorted class indices per feature).
                for c0 in range(0, n_classes, class_chunk_size):
                    c1 = min(c0 + class_chunk_size, n_classes)
                    block = np.asarray(feature_log_prob[c0:c1], dtype=np.float64)
                    delta = block - row_base[c0:c1, None]
                    r_idx, f_idx = np.nonzero(delta)
                    if r_idx.size == 0:
                        continue
                    vals = delta[r_idx, f_idx]
                    c_idx = (r_idx + c0).astype(np.int32)
                    # Sort by (feature_idx, class_idx) so writes are contiguous and ordered.
                    order = np.lexsort((c_idx, f_idx))
                    f_sorted = f_idx[order]
                    c_sorted = c_idx[order]
                    v_sorted = vals[order]

                    unique_f, start_pos, counts = np.unique(
                        f_sorted, return_index=True, return_counts=True
                    )
                    for feat, s_pos, cnt in zip(unique_f, start_pos, counts):
                        dst_start = int(cursor[feat])
                        dst_end = dst_start + int(cnt)
                        indices_mm[dst_start:dst_end] = c_sorted[s_pos : s_pos + cnt]
                        data_mm[dst_start:dst_end] = v_sorted[s_pos : s_pos + cnt]
                        cursor[feat] = dst_end

                indices_mm.flush()
                data_mm.flush()
            finally:
                _close_memmap(indices_mm)
                _close_memmap(data_mm)
                del indices_mm, data_mm
            file_keys.extend(["delta_t_indices", "delta_t_data"])
        else:
            storage_mode = "dense_memmap"
            wt_mm = np.lib.format.open_memmap(
                stage_dir / "feature_log_prob_t.npy",
                mode="w+",
                dtype=np.float64,
                shape=(n_features, n_classes),
            )
            try:
                for c0 in range(0, n_classes, class_chunk_size):
                    c1 = min(c0 + class_chunk_size, n_classes)
                    block = np.asarray(feature_log_prob[c0:c1], dtype=np.float64)
                    wt_mm[:, c0:c1] = block.T
                wt_mm.flush()
            finally:
                _close_memmap(wt_mm)
                del wt_mm
            file_keys.append("feature_log_prob_t")

        filename_map = {
            "classes": "classes.txt",
            "class_log_prior": "class_log_prior.npy",
            "row_base": "row_base.npy",
            "delta_t_indptr": "delta_t_indptr.npy",
            "delta_t_indices": "delta_t_indices.npy",
            "delta_t_data": "delta_t_data.npy",
            "feature_log_prob_t": "feature_log_prob_t.npy",
        }
        files_manifest = {k: _file_entry(stage_dir, filename_map[k]) for k in file_keys}

        manifest_obj = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "source_qza_sha256": source_qza_sha256,
            "source_qza_bytes": int(source_qza_bytes),
            "source_sklearn_version": source_sklearn_version,
            "storage_mode": storage_mode,
            "dtype": "float64",
            "n_classes": n_classes,
            "n_features": n_features,
            "nnz": int(total_nnz),
            "nnz_fraction": round(nnz_fraction, 8),
            "vectorizer_params": vectorizer_params,
            "files": files_manifest,
        }
        (stage_dir / CLASSIFIER_MANIFEST_FILENAME).write_text(
            json.dumps(manifest_obj, indent=2) + "\n",
            encoding="utf-8",
        )

        if cache_dir.exists():
            backup_dir = cache_dir.with_name(f".{cache_dir.name}.old_{os.getpid()}")
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            os.replace(cache_dir, backup_dir)
            try:
                os.replace(stage_dir, cache_dir)
            except Exception:
                os.replace(backup_dir, cache_dir)
                raise
            shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            os.replace(stage_dir, cache_dir)
    except Exception:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    return _load_and_verify_manifest(cache_dir)


@profile_memory
def convert_qza_classifier_to_native(
    classifier_qza_path: Path,
    *,
    cache_dir: Optional[Path] = None,
    tmp_dir: Optional[Path] = None,
    force: bool = False,
    sparse_threshold: float = SPARSE_DELTA_THRESHOLD,
) -> NativeClassifierManifest:
    """
    Convert a QIIME 2 ``TaxonomicClassifier`` ``.qza`` into a SHA-256 verified
    native memmap cache directory without importing ``qiime2``.
    """
    qza_path = Path(classifier_qza_path)
    if not qza_path.is_file():
        raise FileNotFoundError(f"Classifier .qza not found: {qza_path}")

    qza_sha = compute_file_sha256(qza_path)
    qza_bytes = int(qza_path.stat().st_size)

    target_cache = (
        Path(cache_dir)
        if cache_dir is not None
        else (qza_path.parent / "native_cache" / qza_sha[:16])
    )
    if not force and (target_cache / CLASSIFIER_MANIFEST_FILENAME).is_file():
        manifest = _load_and_verify_manifest(target_cache)
        if manifest.source_qza_sha256 == qza_sha:
            return manifest

    work_parent = Path(tmp_dir) if tmp_dir is not None else Path(
        os.environ.get("TMPDIR") or tempfile.gettempdir()
    )
    work_parent.mkdir(parents=True, exist_ok=True)
    extract_dir = Path(tempfile.mkdtemp(prefix="pgpt_qza_cls_", dir=str(work_parent)))

    try:
        extract_qza_dir(
            qza_path,
            extract_dir,
            expected_type_prefix="TaxonomicClassifier",
        )
        version_file = extract_dir / "sklearn_version.json"
        source_sklearn_version = "unknown"
        if version_file.is_file():
            try:
                source_sklearn_version = str(
                    json.loads(version_file.read_text(encoding="utf-8")).get(
                        "sklearn-version", "unknown"
                    )
                )
            except (OSError, ValueError):
                pass

        tar_path = extract_dir / "sklearn_pipeline.tar"
        if not tar_path.is_file():
            raise UnsupportedClassifierError(
                f"Classifier artifact '{qza_path}' missing 'sklearn_pipeline.tar'."
            )

        pkl_path: Optional[Path] = None
        with tarfile.open(tar_path, "r:*") as tf:
            pkl_member = None
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                if os.path.basename(member.name) == "sklearn_pipeline.pkl":
                    pkl_member = member
                    break
            if pkl_member is None:
                raise UnsupportedClassifierError(
                    f"Classifier archive '{qza_path}' missing 'sklearn_pipeline.pkl'."
                )
            pkl_path = extract_dir / "sklearn_pipeline.pkl"
            with tf.extractfile(pkl_member) as src, open(pkl_path, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)

        pipeline = _load_restricted_pipeline(pkl_path)
        steps = getattr(pipeline, "steps", None)
        if not isinstance(steps, (list, tuple)) or len(steps) != 2:
            raise UnsupportedClassifierError(
                "Only 2-step (HashingVectorizer, MultinomialNB) pipelines are supported "
                "by the native backend; use --classifier-backend qiime2."
            )

        vec_step = steps[0][1]
        clf_step = steps[1][1]
        if not isinstance(vec_step, _StubVectorizer) or not isinstance(clf_step, _StubMultinomialNB):
            raise UnsupportedClassifierError(
                "Pipeline does not match (HashingVectorizer, MultinomialNB); "
                "use --classifier-backend qiime2."
            )

        vec_params = _extract_vectorizer_params(vec_step)
        clf_state = getattr(clf_step, "__dict__", {})
        feature_log_prob = clf_state.get("feature_log_prob_")
        class_log_prior = clf_state.get("class_log_prior_")
        classes = clf_state.get("classes_")
        if feature_log_prob is None or class_log_prior is None or classes is None:
            raise UnsupportedClassifierError(
                "Fitted MultinomialNB estimator missing feature_log_prob_, class_log_prior_, or classes_."
            )

        return _write_native_cache_from_arrays(
            feature_log_prob=feature_log_prob,
            class_log_prior=class_log_prior,
            classes=classes,
            vectorizer_params=vec_params,
            source_qza_sha256=qza_sha,
            source_qza_bytes=qza_bytes,
            source_sklearn_version=source_sklearn_version,
            cache_dir=target_cache,
            tmp_dir=work_parent,
            sparse_threshold=sparse_threshold,
        )
    finally:
        shutil.rmtree(extract_dir, ignore_errors=True)


# --- FASTA parser ---


def _iter_fasta(fasta_path: Path) -> Iterator[Tuple[str, str]]:
    """Stream ``(seq_id, sequence)`` pairs from a FASTA file (supports multiline and .gz)."""
    seq_id: Optional[str] = None
    chunks: List[str] = []
    opener = gzip.open if fasta_path.suffix.lower() == ".gz" else open
    with opener(fasta_path, "rt", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if seq_id is not None:
                    yield seq_id, "".join(chunks)
                header = line[1:].strip()
                seq_id = header.split()[0] if header else ""
                chunks = []
            else:
                chunks.append(line)
        if seq_id is not None:
            yield seq_id, "".join(chunks)


# --- Best-effort Linux madvise ---


_LIBC: Optional[Any] = None


def _close_memmap(arr: Any) -> None:
    """Safely close the underlying mmap handle of a numpy memmap array."""
    mm = getattr(arr, "_mmap", None)
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass


def _madvise_dontneed(arr: np.ndarray) -> None:
    """Hint Linux kernel to reclaim pages of a finished memmap slice."""
    global _LIBC
    if not sys_is_linux():
        return
    try:
        if _LIBC is None:
            _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
        addr = arr.ctypes.data
        size = int(arr.nbytes)
        if addr and size > 0:
            _LIBC.madvise(ctypes.c_void_p(addr), ctypes.c_size_t(size), ctypes.c_int(_MADV_DONTNEED))
    except Exception:
        return


def sys_is_linux() -> bool:
    return os.name == "posix" and os.uname().sysname == "Linux"


# --- Native inference engine ---


def _compute_batch_size(n_classes: int, dtype: np.dtype, max_buffer_bytes: int = DEFAULT_MAX_BATCH_BUFFER_BYTES) -> int:
    """Auto-bound read microbatch size using available RAM and buffer cap."""
    itemsize = int(np.dtype(dtype).itemsize)
    row_bytes = max(n_classes * itemsize, 1)
    try:
        avail_bytes = int(get_available_ram_gb() * (1024 ** 3))
        budget = min(max_buffer_bytes, max(avail_bytes // 8, row_bytes))
    except Exception:
        budget = max_buffer_bytes
    b = budget // row_bytes
    return max(1, min(int(b), DEFAULT_MAX_BATCH_READS))


def _apply_confidence_to_row(
    taxon: str,
    class_probs: np.ndarray,
    tree: _TaxonNode,
    confidence: Union[float, str],
    separator: str = ";",
) -> Tuple[str, float]:
    """Compute exact QIIME2 hierarchical confidence truncation for one read."""
    if confidence == "disable":
        return taxon, -1.0

    threshold = float(confidence)
    split_taxon = taxon.split(separator)
    accepted_cum_prob = 0.0
    cum_prob = 0.0
    result: List[str] = []
    current = tree
    for rank in split_taxon:
        current = current.children[rank]
        lo, hi = current.slice_bounds
        cum_prob = float(class_probs[lo:hi].sum())
        if cum_prob < threshold:
            break
        accepted_cum_prob = cum_prob
        result.append(rank)
    if not result:
        return "Unassigned", float(1.0 - cum_prob)
    return separator.join(result), float(accepted_cum_prob)


class NativeNBClassifier:
    """Memory-mapped, SHA-256 verified Multinomial Naive Bayes classifier."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        compute_dtype: str = "float64",
        separator: str = ";",
        verify_checksums: bool = True,
    ) -> None:
        if compute_dtype not in ("float64", "float32"):
            raise ValueError(f"Unsupported compute_dtype '{compute_dtype}'. Expected 'float64' or 'float32'.")

        self.cache_dir = Path(cache_dir)
        self.separator = separator
        self.compute_dtype = np.float64 if compute_dtype == "float64" else np.float32

        if verify_checksums:
            self.manifest = _load_and_verify_manifest(self.cache_dir)
        else:
            raw = json.loads((self.cache_dir / CLASSIFIER_MANIFEST_FILENAME).read_text(encoding="utf-8"))
            self.manifest = NativeClassifierManifest(
                schema_version=str(raw["schema_version"]),
                source_qza_sha256=str(raw["source_qza_sha256"]),
                source_qza_bytes=int(raw["source_qza_bytes"]),
                source_sklearn_version=str(raw.get("source_sklearn_version", "unknown")),
                storage_mode=str(raw["storage_mode"]),
                dtype=str(raw["dtype"]),
                n_classes=int(raw["n_classes"]),
                n_features=int(raw["n_features"]),
                nnz=int(raw["nnz"]),
                nnz_fraction=float(raw["nnz_fraction"]),
                vectorizer_params=dict(raw["vectorizer_params"]),
                files={},
                cache_dir=self.cache_dir,
            )

        classes_text = (self.cache_dir / "classes.txt").read_text(encoding="utf-8")
        self.classes: List[str] = [line for line in classes_text.splitlines() if line != ""]
        self.tree = _TaxonNode.create_tree(self.classes, separator=self.separator)
        self.vectorizer = _build_vectorizer_from_params(self.manifest.vectorizer_params)

        self._mmaps: List[Any] = []
        prior_mm = np.load(self.cache_dir / "class_log_prior.npy", mmap_mode="r")
        try:
            self.class_log_prior = np.array(prior_mm, dtype=self.compute_dtype, copy=True)
        finally:
            _close_memmap(prior_mm)

        self.storage_mode = self.manifest.storage_mode
        if self.storage_mode == "sparse_delta_csr":
            row_base_mm = np.load(self.cache_dir / "row_base.npy", mmap_mode="r")
            try:
                self.row_base = np.array(row_base_mm, dtype=self.compute_dtype, copy=True)
            finally:
                _close_memmap(row_base_mm)
            indptr = np.load(self.cache_dir / "delta_t_indptr.npy", mmap_mode="r")
            indices = np.load(self.cache_dir / "delta_t_indices.npy", mmap_mode="r")
            data_mm = np.load(self.cache_dir / "delta_t_data.npy", mmap_mode="r")
            if self.compute_dtype == np.float32:
                try:
                    data = np.array(data_mm, dtype=np.float32, copy=True)
                finally:
                    _close_memmap(data_mm)
            else:
                data = data_mm
                self._mmaps.append(data_mm)
            self._mmaps.append(indices)
            self.delta_t = sparse.csr_matrix(
                (data, indices, indptr),
                shape=(self.manifest.n_features, self.manifest.n_classes),
                copy=False,
            )
            if np.shares_memory(self.delta_t.indptr, indptr):
                self._mmaps.append(indptr)
            else:
                _close_memmap(indptr)
            self.weight_t_mm = None
        elif self.storage_mode == "dense_memmap":
            self.weight_t_mm = np.load(self.cache_dir / "feature_log_prob_t.npy", mmap_mode="r")
            self._mmaps.append(self.weight_t_mm)
            self.row_base = None
            self.delta_t = None
        else:
            raise UnsupportedClassifierError(f"Unknown native storage_mode '{self.storage_mode}'.")

    def close(self) -> None:
        """Close all open mmap file descriptors held by this classifier."""
        for arr in self._mmaps:
            _close_memmap(arr)
        self._mmaps.clear()
        self.delta_t = None
        self.weight_t_mm = None

    def __enter__(self) -> "NativeNBClassifier":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _predict_batch_sparse(
        self,
        seqs: Sequence[str],
        confidence: Union[float, str],
        return_max_prob: bool = False,
    ) -> List[Tuple[Any, ...]]:
        X_b = self.vectorizer.transform(seqs)
        if self.compute_dtype == np.float32:
            X_b = X_b.astype(np.float32, copy=False)
        x_row_sum = np.asarray(X_b.sum(axis=1)).ravel()

        J = (X_b @ self.delta_t).toarray()
        if J.dtype != self.compute_dtype:
            J = J.astype(self.compute_dtype, copy=False)
        J += np.outer(x_row_sum, self.row_base)
        J += self.class_log_prior

        # First-index argmax tie breaking matches numpy/sklearn.
        y_idx = J.argmax(axis=1)
        if confidence == "disable" and not return_max_prob:
            return [(self.classes[int(idx)], -1.0) for idx in y_idx]

        # In-place numerically stable log-sum-exp softmax.
        m = J.max(axis=1, keepdims=True)
        J -= m
        np.exp(J, out=J)
        J /= J.sum(axis=1, keepdims=True)

        if confidence == "disable":
            return [
                (self.classes[int(idx)], -1.0, float(J[i, int(idx)]))
                for i, idx in enumerate(y_idx)
            ]

        out: List[Tuple[Any, ...]] = []
        for i, idx in enumerate(y_idx):
            taxon, conf = _apply_confidence_to_row(
                self.classes[int(idx)],
                J[i],
                self.tree,
                confidence=confidence,
                separator=self.separator,
            )
            if return_max_prob:
                out.append((taxon, conf, float(J[i, int(idx)])))
            else:
                out.append((taxon, conf))
        return out

    def _predict_batch_dense(
        self,
        seqs: Sequence[str],
        confidence: Union[float, str],
        class_block_size: int = DEFAULT_CLASS_CHUNK_SIZE,
        return_max_prob: bool = False,
    ) -> List[Tuple[Any, ...]]:
        X_b = self.vectorizer.transform(seqs)
        if self.compute_dtype == np.float32:
            X_b = X_b.astype(np.float32, copy=False)
        n_rows = len(seqs)
        n_classes = self.manifest.n_classes
        wt = self.weight_t_mm

        row_max = np.full(n_rows, -np.inf, dtype=self.compute_dtype)
        row_sum_exp = np.zeros(n_rows, dtype=self.compute_dtype)
        best_val = np.full(n_rows, -np.inf, dtype=self.compute_dtype)
        best_idx = np.zeros(n_rows, dtype=np.int64)

        # Pass 1: online log-sum-exp & winning class (strict '>' preserves first-index ties).
        for c0 in range(0, n_classes, class_block_size):
            c1 = min(c0 + class_block_size, n_classes)
            w_slice = wt[:, c0:c1]
            w_blk = np.asarray(w_slice, dtype=self.compute_dtype)
            j_blk = X_b @ w_blk
            j_blk += self.class_log_prior[c0:c1]

            blk_max = j_blk.max(axis=1)
            blk_arg = j_blk.argmax(axis=1) + c0
            better = blk_max > best_val
            best_val = np.where(better, blk_max, best_val)
            best_idx = np.where(better, blk_arg, best_idx)

            new_max = np.maximum(row_max, blk_max)
            scale_old = np.where(np.isfinite(row_max), np.exp(row_max - new_max), 0.0)
            row_sum_exp = row_sum_exp * scale_old + np.exp(j_blk - new_max[:, None]).sum(axis=1)
            row_max = new_max
            _madvise_dontneed(w_slice)

        log_norm = row_max + np.log(row_sum_exp)
        if confidence == "disable":
            if return_max_prob:
                max_probs = np.exp(best_val - log_norm)
                return [
                    (self.classes[int(idx)], -1.0, float(max_probs[i]))
                    for i, idx in enumerate(best_idx)
                ]
            return [(self.classes[int(idx)], -1.0) for idx in best_idx]

        # Pass 2: accumulate exact prefix-range probability sums per read.
        rank_bounds: List[List[Tuple[str, int, int]]] = []
        for idx in best_idx:
            taxon = self.classes[int(idx)]
            node = self.tree
            bounds: List[Tuple[str, int, int]] = []
            for rank in taxon.split(self.separator):
                node = node.children[rank]
                lo, hi = node.slice_bounds
                bounds.append((rank, lo, hi))
            rank_bounds.append(bounds)

        prefix_probs = [np.zeros(len(b), dtype=self.compute_dtype) for b in rank_bounds]

        for c0 in range(0, n_classes, class_block_size):
            c1 = min(c0 + class_block_size, n_classes)
            w_slice = wt[:, c0:c1]
            w_blk = np.asarray(w_slice, dtype=self.compute_dtype)
            j_blk = X_b @ w_blk
            j_blk += self.class_log_prior[c0:c1]
            j_blk -= log_norm[:, None]
            np.exp(j_blk, out=j_blk)

            for i, bounds in enumerate(rank_bounds):
                for r_i, (_, lo, hi) in enumerate(bounds):
                    ov_lo = max(lo, c0)
                    ov_hi = min(hi, c1)
                    if ov_lo < ov_hi:
                        prefix_probs[i][r_i] += j_blk[i, ov_lo - c0 : ov_hi - c0].sum()
            _madvise_dontneed(w_slice)

        threshold = float(confidence)
        max_probs = np.exp(best_val - log_norm) if return_max_prob else None
        out: List[Tuple[Any, ...]] = []
        for i, bounds in enumerate(rank_bounds):
            accepted_cum = 0.0
            cum = 0.0
            kept: List[str] = []
            for r_i, (rank, _, _) in enumerate(bounds):
                cum = float(prefix_probs[i][r_i])
                if cum < threshold:
                    break
                accepted_cum = cum
                kept.append(rank)
            if not kept:
                res_t, res_c = "Unassigned", float(1.0 - cum)
            else:
                res_t, res_c = self.separator.join(kept), float(accepted_cum)
            if max_probs is not None:
                out.append((res_t, res_c, float(max_probs[i])))
            else:
                out.append((res_t, res_c))
        return out

    def predict_sequences(
        self,
        seqs: Sequence[str],
        *,
        confidence: Union[float, str] = DEFAULT_CONFIDENCE,
        batch_size: Optional[int] = None,
        return_max_prob: bool = False,
    ) -> List[Tuple[Any, ...]]:
        """Predict ``(taxon, confidence)`` for a list of DNA sequence strings."""
        if not seqs:
            return []
        if confidence != "disable":
            conf_f = float(confidence)
            if not (0.0 <= conf_f <= 1.0):
                raise ValueError(f"confidence must be in [0, 1] or 'disable', got {confidence!r}")
        eff_batch = batch_size or _compute_batch_size(self.manifest.n_classes, self.compute_dtype)
        results: List[Tuple[Any, ...]] = []
        for i in range(0, len(seqs), eff_batch):
            chunk = seqs[i : i + eff_batch]
            if self.storage_mode == "sparse_delta_csr":
                results.extend(
                    self._predict_batch_sparse(chunk, confidence, return_max_prob=return_max_prob)
                )
            else:
                results.extend(
                    self._predict_batch_dense(chunk, confidence, return_max_prob=return_max_prob)
                )
        return results

    def classify_records(
        self,
        seq_ids: Sequence[str],
        seqs: Sequence[str],
        *,
        confidence: Union[float, str] = DEFAULT_CONFIDENCE,
        read_orientation: str = DEFAULT_READ_ORIENTATION,
        batch_size: Optional[int] = None,
    ) -> List[Tuple[str, str, float]]:
        """Classify ``(seq_id, seq)`` pairs matching QIIME 2 ``classify-sklearn`` orientation rules."""
        if not seq_ids:
            raise ValueError("empty reads input")
        if read_orientation not in VALID_READ_ORIENTATIONS:
            raise ValueError(
                f"Invalid read_orientation '{read_orientation}'. "
                f"Expected one of {VALID_READ_ORIENTATIONS}."
            )

        if read_orientation == "same":
            preds = self.predict_sequences(seqs, confidence=confidence, batch_size=batch_size)
            return [(sid, t, c) for sid, (t, c) in zip(seq_ids, preds)]

        if read_orientation == "reverse-complement":
            rc_seqs = [reverse_complement_dna(s) for s in seqs]
            preds = self.predict_sequences(rc_seqs, confidence=confidence, batch_size=batch_size)
            return [(sid, t, c) for sid, (t, c) in zip(seq_ids, preds)]

        if read_orientation == "both":
            fwd_preds = self.predict_sequences(
                seqs, confidence=confidence, batch_size=batch_size, return_max_prob=True
            )
            rc_seqs = [reverse_complement_dna(s) for s in seqs]
            rc_preds = self.predict_sequences(
                rc_seqs, confidence=confidence, batch_size=batch_size, return_max_prob=True
            )
            out: List[Tuple[str, str, float]] = []
            for sid, (ft, fc, f_prob), (rt, rc, r_prob) in zip(seq_ids, fwd_preds, rc_preds):
                if confidence == "disable":
                    choose_fwd = f_prob >= r_prob
                else:
                    f_assigned = ft != "Unassigned"
                    r_assigned = rt != "Unassigned"
                    if f_assigned != r_assigned:
                        choose_fwd = f_assigned
                    elif f_assigned:
                        choose_fwd = (fc > rc) or (fc == rc and f_prob >= r_prob)
                    else:
                        choose_fwd = f_prob >= r_prob
                if choose_fwd:
                    out.append((sid, ft, fc))
                else:
                    out.append((sid, rt, rc))
            return out

        # read_orientation == "auto"
        n_probe = min(100, len(seqs))
        probe_fwd = seqs[:n_probe]
        probe_rc = [reverse_complement_dna(s) for s in probe_fwd]
        same_conf = np.array(
            [c for _, c in self.predict_sequences(probe_fwd, confidence=0.0, batch_size=batch_size)],
            dtype=np.float64,
        )
        rc_conf = np.array(
            [c for _, c in self.predict_sequences(probe_rc, confidence=0.0, batch_size=batch_size)],
            dtype=np.float64,
        )
        if float(np.median(same_conf - rc_conf)) > 0.0:
            chosen_seqs = seqs
        else:
            chosen_seqs = [reverse_complement_dna(s) for s in seqs]

        preds = self.predict_sequences(chosen_seqs, confidence=confidence, batch_size=batch_size)
        return [(sid, t, c) for sid, (t, c) in zip(seq_ids, preds)]


@profile_memory
def classify_fasta_native(
    fasta_path: Path,
    classifier_path: Path,
    output_tsv: Path,
    *,
    confidence: Union[float, str] = DEFAULT_CONFIDENCE,
    read_orientation: str = DEFAULT_READ_ORIENTATION,
    tmp_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    compute_dtype: str = "float64",
    header: Tuple[str, str, str] = ("Feature ID", "Taxon", "Confidence"),
    threads: Optional[int] = None,
) -> Path:
    """
    Classify a FASTA file using either a pre-converted native cache directory
    or a QIIME 2 ``.qza`` classifier (converted once on demand and verified via SHA-256).
    """
    fasta_path = Path(fasta_path)
    classifier_path = Path(classifier_path)
    output_tsv = Path(output_tsv)

    if classifier_path.is_dir() and (classifier_path / CLASSIFIER_MANIFEST_FILENAME).is_file():
        native_cache_dir = classifier_path
    else:
        manifest = convert_qza_classifier_to_native(
            classifier_path,
            cache_dir=cache_dir,
            tmp_dir=tmp_dir,
        )
        native_cache_dir = manifest.cache_dir

    seq_ids: List[str] = []
    seqs: List[str] = []
    for sid, seq in _iter_fasta(fasta_path):
        seq_ids.append(sid)
        seqs.append(seq)
    if not seq_ids:
        raise ValueError("empty reads input")

    if threads is not None and threads > 0:
        from threadpoolctl import threadpool_limits

        limit_ctx = threadpool_limits(limits=int(threads))
    else:
        limit_ctx = nullcontext()

    with NativeNBClassifier(native_cache_dir, compute_dtype=compute_dtype) as clf:
        with limit_ctx:
            rows = clf.classify_records(
                seq_ids,
                seqs,
                confidence=confidence,
                read_orientation=read_orientation,
            )

    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    part_tsv = output_tsv.with_name(f".{output_tsv.name}.{os.getpid()}.part")
    try:
        with open(part_tsv, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(f"{header[0]}\t{header[1]}\t{header[2]}\n")
            for sid, taxon, conf in rows:
                fh.write(f"{sid}\t{taxon}\t{conf!r}\n")
        os.replace(part_tsv, output_tsv)
    except Exception:
        part_tsv.unlink(missing_ok=True)
        raise

    return output_tsv
