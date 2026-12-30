"""
Versioned functional inference backend contract for PGPTracker.

Defines the pluggable ``FunctionalInferenceBackend`` protocol, versioned
request/result dataclasses, and backend registry designed for v1.6 16S
phylogenetic placement (``phylo16s_epang_pic``) as well as v2.0 backends
(e.g., ``wgs_diamond_hmmer``, ``glm_probe``) without altering Stage 1/2
downstream modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, runtime_checkable


CONTRACT_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class BackendCapabilities:
    """Declares capabilities and input modalities supported by a backend."""

    name: str
    version: str
    modality: str  # e.g. "amplicon_16s", "wgs_mag", "foundation_model"
    produces_tree: bool = True
    supports_multi_domain: bool = False
    description: str = ""


@dataclass
class InferenceRequest:
    """Standardized versioned input contract for any functional inference backend."""

    rep_seqs_path: Path
    output_dir: Path
    db_manifest_path: Optional[Path] = None
    db_dir: Optional[Path] = None
    feature_table_path: Optional[Path] = None
    threads: int = 4
    ram_budget_gb: Optional[float] = None
    tmp_dir: Optional[Path] = None
    strict_tmp_disk: bool = False
    seed: int = 100
    max_nsti: float = 1.7
    min_align: float = 0.8
    epa_chunk_size: int = 2000
    hsp_chunk_size: int = 256
    min_edge_length: float = 1e-5
    filter_acc_lwr: float = 0.99
    filter_max: int = 100
    domain_mode: Optional[str] = None
    conda_env: Optional[str] = None
    extra_params: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = CONTRACT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.rep_seqs_path = Path(self.rep_seqs_path)
        self.output_dir = Path(self.output_dir)
        if self.db_manifest_path is not None:
            self.db_manifest_path = Path(self.db_manifest_path)
        if self.db_dir is not None:
            self.db_dir = Path(self.db_dir)
        if self.feature_table_path is not None:
            self.feature_table_path = Path(self.feature_table_path)
        if self.tmp_dir is not None:
            self.tmp_dir = Path(self.tmp_dir)
        if self.threads < 1:
            raise ValueError(f"threads must be >= 1, got {self.threads}")
        if not (0.0 <= self.min_align <= 1.0):
            raise ValueError(f"min_align must be in [0.0, 1.0], got {self.min_align}")
        if self.epa_chunk_size < 1:
            raise ValueError(f"epa_chunk_size must be >= 1, got {self.epa_chunk_size}")
        if self.hsp_chunk_size < 1:
            raise ValueError(f"hsp_chunk_size must be >= 1, got {self.hsp_chunk_size}")
        if self.min_edge_length <= 0.0:
            raise ValueError(f"min_edge_length must be > 0, got {self.min_edge_length}")
        if self.domain_mode is not None and self.domain_mode not in (
            "dual_bac_arc",
            "single_bacteria",
        ):
            raise ValueError(
                f"domain_mode must be 'dual_bac_arc', 'single_bacteria', or None; "
                f"got {self.domain_mode!r}"
            )


@dataclass
class InferenceResult:
    """
    Standardized versioned outputs emitted by any FunctionalInferenceBackend.

    Downstream Stage 1/2 consumers (``gen_ko_abun.py``, ``strat_pgpt.py``,
    ``unstrat_pgpt.py``, Stage 2, ``report_html.py``, ``export_r.py``, and
    ``validator.py``) depend strictly on these standardized output files:

    - ``marker_nsti_path``: ``marker_nsti_predicted.tsv.gz`` with columns
      ``sequence``, ``16S_rRNA_Count`` (or marker count), ``metadata_NSTI``,
      ``closest_reference_genome``.
    - ``ko_predicted_path``: ``KO_predicted.tsv.gz`` with columns ``sequence``
      and ``ko:Kxxxxx`` traits.
    - ``placed_tree_path``: ``placed_seqs.tre`` (or ``None`` for tree-free WGS/MAG backends).
    - ``placement_summary_path``: ``placement_summary.tsv`` with columns
      ``sequence``, ``status``, ``lwr``, ``edge_num``, ``domain``.
    - ``provenance_path``: ``provenance.json``.
    """

    backend_name: str
    backend_version: str
    marker_nsti_path: Path
    ko_predicted_path: Path
    provenance_path: Path
    placed_tree_path: Optional[Path] = None
    placement_summary_path: Optional[Path] = None
    warnings: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = CONTRACT_SCHEMA_VERSION


@runtime_checkable
class FunctionalInferenceBackend(Protocol):
    """Protocol implemented by all PGPTracker functional inference backends."""

    @property
    def capabilities(self) -> BackendCapabilities:
        """Return static metadata and capability declarations for this backend."""
        ...

    def run(self, request: InferenceRequest) -> InferenceResult:
        """Execute functional inference and emit standardized output artifacts."""
        ...


_BACKEND_REGISTRY: Dict[str, Callable[[], FunctionalInferenceBackend]] = {}


def register_backend(
    name: str,
    factory: Callable[[], FunctionalInferenceBackend],
) -> None:
    """Register a backend factory by its canonical CLI name."""
    if not name or not isinstance(name, str):
        raise ValueError("Backend name must be a non-empty string.")
    _BACKEND_REGISTRY[name] = factory


def get_backend(name: str) -> FunctionalInferenceBackend:
    """Instantiate a registered backend by name."""
    if name not in _BACKEND_REGISTRY:
        available = ", ".join(sorted(_BACKEND_REGISTRY.keys())) or "<none>"
        raise ValueError(
            f"Unknown functional inference backend '{name}'. "
            f"Registered backends: {available}"
        )
    return _BACKEND_REGISTRY[name]()


def list_backends() -> List[str]:
    """Return sorted list of registered backend names."""
    return sorted(_BACKEND_REGISTRY.keys())
