"""
Pluggable functional inference framework for PGPTracker.

Registers the default PICRUSt2-independent ``phylo16s_epang_pic`` backend
and exposes the versioned ``FunctionalInferenceBackend`` contract for v2.0
extensibility (e.g., ``wgs_diamond_hmmer``, ``glm_probe``).
"""

from pgptracker.inference.base import (
    BackendCapabilities,
    CONTRACT_SCHEMA_VERSION,
    FunctionalInferenceBackend,
    InferenceRequest,
    InferenceResult,
    get_backend,
    list_backends,
    register_backend,
)
from pgptracker.inference.backend_phylo16s import (
    BACKEND_NAME as PHYLO16S_BACKEND_NAME,
    Phylo16SEpaNgPicBackend,
)

register_backend(PHYLO16S_BACKEND_NAME, Phylo16SEpaNgPicBackend)

__all__ = [
    "BackendCapabilities",
    "CONTRACT_SCHEMA_VERSION",
    "FunctionalInferenceBackend",
    "InferenceRequest",
    "InferenceResult",
    "PHYLO16S_BACKEND_NAME",
    "Phylo16SEpaNgPicBackend",
    "get_backend",
    "list_backends",
    "register_backend",
]
