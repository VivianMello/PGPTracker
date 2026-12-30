"""
Clean-room O(|V|) NSTI and weighted Phylogenetic Independent Contrasts (PIC)
Hidden-State Prediction (HSP) engine in Python/NumPy/SciPy.

Implements the published mathematical formulations:
- Geodetic Nearest Sequenced Taxon Index (NSTI) via exact 2-pass O(|V|)
  dynamic programming on raw edge lengths with prefix/suffix child scans on
  polytomies and deterministic lexicographic tie-breaking.
- Weighted PIC hidden-state reconstruction (Felsenstein 1985; Garland & Ives
  2000; Louca & Doebeli 2018) via exact 2-pass O(|V|) tree traversal in
  ``float64``:
  * Zero/non-positive branch lengths are replaced with ``min_edge_length``
    (default ``1e-5``) while strictly positive branch lengths retain their
    exact phylogenetic distances (preventing distortion on fine-scale edges
    in ``(0, 1e-5)``).
  * Pass 1 (post-order, bottom-up on the induced observed-tip subtree):
    internal nodes with >= 2 observed child subtrees compute the inverse-
    variance weighted PIC mean ``mu_u = sum(w_c * mu_c) / W_u`` and
    accumulated effective length ``eff_len_u = (1 / W_u) + d_u``; internal
    nodes with exactly 1 observed child subtree are unary in the pruned
    observed subtree and carry their single observed descendant upward with
    ``eff_len_u = eff_len_c + d_u``.
  * Pass 2 (pre-order, top-down): every unresolved internal node and every
    unobserved query tip inherits its parent's reconstructed state.
- Precomputed shared structural weights for ``NA``-free column chunks,
  automatic masked fallback for columns containing reference ``NA`` values,
  and bounded-RAM chunked streaming ``.tsv.gz`` output preserving ``ko:``
  column prefixes.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import gzip
from pathlib import Path
import shutil
from typing import Collection, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import polars as pl
from scipy import sparse

from pgptracker.inference.tree_io import FlatTree
from pgptracker.utils.profiling_tools.profiler import profile_memory


DEFAULT_MIN_EDGE_LENGTH = 1e-5
_NA_TOKENS = frozenset({"", "NA", "NaN", "nan", "NULL", "null", "None"})


@dataclass(frozen=True)
class NSTIResult:
    """Exact 2-pass geodetic NSTI and closest reference tip per query."""

    query_labels: Tuple[str, ...]
    nsti: np.ndarray  # float64, aligned with query_labels
    closest_reference_genome: Tuple[str, ...]
    node_nsti: np.ndarray  # float64, shape (n_nodes,)
    node_closest_ref: np.ndarray  # int32, shape (n_nodes,) node index of closest ref


def _better_ref(
    dist_a: float,
    ref_a: int,
    dist_b: float,
    ref_b: int,
    labels: Tuple[str, ...],
) -> bool:
    """Return True if candidate ``(dist_a, ref_a)`` is strictly better than ``(dist_b, ref_b)``."""
    if ref_a < 0:
        return False
    if ref_b < 0:
        return True
    if dist_a < dist_b:
        return True
    if dist_a == dist_b:
        return labels[ref_a] < labels[ref_b]
    return False


def compute_nsti(
    tree: FlatTree,
    reference_labels: Iterable[str],
    query_labels: Optional[Sequence[str]] = None,
) -> NSTIResult:
    """
    Compute exact geodetic NSTI and closest reference genome for all tips
    using raw edge lengths (``tree.edge_length``, no 1e-5 floor) in 2 O(|V|) passes.

    Uses prefix/suffix minimum scans across children on the pre-order pass so
    arbitrary polytomies are exact in O(deg(u)).
    Tie-breaking: when two reference tips are at identical geodetic distance,
    the lexicographically smallest reference tip label is selected deterministically.
    """
    n_nodes = tree.n_nodes
    labels = tree.labels
    edge_len = tree.edge_length
    ch_ptr = tree.children_ptr
    ch_idx = tree.children_idx

    ref_set: Set[str] = set(reference_labels)
    ref_nodes = [
        tree.tip_label_to_node[lbl]
        for lbl in ref_set
        if lbl in tree.tip_label_to_node
    ]
    if not ref_nodes:
        raise ValueError(
            "None of the reference tip labels were found in the phylogenetic tree."
        )

    down_dist = np.full(n_nodes, np.inf, dtype=np.float64)
    down_ref = np.full(n_nodes, -1, dtype=np.int32)
    for r in ref_nodes:
        down_dist[r] = 0.0
        down_ref[r] = r

    # Pass 1 (Post-order, bottom-up): nearest reference tip in each subtree
    for u_val in tree.postorder:
        u = int(u_val)
        start = int(ch_ptr[u])
        end = int(ch_ptr[u + 1])
        if start == end:
            continue
        best_d = float(down_dist[u])
        best_r = int(down_ref[u])
        for idx in range(start, end):
            c = int(ch_idx[idx])
            rc = int(down_ref[c])
            if rc < 0:
                continue
            cand_d = float(down_dist[c]) + float(edge_len[c])
            if _better_ref(cand_d, rc, best_d, best_r, labels):
                best_d = cand_d
                best_r = rc
        down_dist[u] = best_d
        down_ref[u] = best_r

    # Pass 2 (Pre-order, top-down): nearest reference tip outside each subtree
    # Uses prefix/suffix best across children so polytomies are exact in O(deg(u))
    up_dist = np.full(n_nodes, np.inf, dtype=np.float64)
    up_ref = np.full(n_nodes, -1, dtype=np.int32)

    for u_val in tree.preorder:
        u = int(u_val)
        start = int(ch_ptr[u])
        end = int(ch_ptr[u + 1])
        k = end - start
        if k == 0:
            continue

        u_up_d = float(up_dist[u])
        u_up_r = int(up_ref[u])

        if k == 1:
            c0 = int(ch_idx[start])
            if u_up_r >= 0:
                up_dist[c0] = u_up_d + float(edge_len[c0])
                up_ref[c0] = u_up_r
            continue

        if k == 2:
            c0 = int(ch_idx[start])
            c1 = int(ch_idx[start + 1])
            r0 = int(down_ref[c0])
            r1 = int(down_ref[c1])
            d0 = float(down_dist[c0]) + float(edge_len[c0]) if r0 >= 0 else np.inf
            d1 = float(down_dist[c1]) + float(edge_len[c1]) if r1 >= 0 else np.inf

            src_d, src_r = u_up_d, u_up_r
            if _better_ref(d1, r1, src_d, src_r, labels):
                src_d, src_r = d1, r1
            if src_r >= 0:
                up_dist[c0] = src_d + float(edge_len[c0])
                up_ref[c0] = src_r

            src_d, src_r = u_up_d, u_up_r
            if _better_ref(d0, r0, src_d, src_r, labels):
                src_d, src_r = d0, r0
            if src_r >= 0:
                up_dist[c1] = src_d + float(edge_len[c1])
                up_ref[c1] = src_r
            continue

        # General polytomy (k >= 3): prefix and suffix minimum scans
        c_nodes = [int(ch_idx[start + j]) for j in range(k)]
        c_refs = [int(down_ref[c]) for c in c_nodes]
        c_dists = [
            float(down_dist[c]) + float(edge_len[c]) if c_refs[j] >= 0 else np.inf
            for j, c in enumerate(c_nodes)
        ]

        pref_d = [np.inf] * k
        pref_r = [-1] * k
        cur_d, cur_r = u_up_d, u_up_r
        for j in range(k):
            pref_d[j] = cur_d
            pref_r[j] = cur_r
            if _better_ref(c_dists[j], c_refs[j], cur_d, cur_r, labels):
                cur_d, cur_r = c_dists[j], c_refs[j]

        suff_d = np.inf
        suff_r = -1
        for j in range(k - 1, -1, -1):
            src_d, src_r = pref_d[j], pref_r[j]
            if _better_ref(suff_d, suff_r, src_d, src_r, labels):
                src_d, src_r = suff_d, suff_r
            if src_r >= 0:
                c = c_nodes[j]
                up_dist[c] = src_d + float(edge_len[c])
                up_ref[c] = src_r
            if _better_ref(c_dists[j], c_refs[j], suff_d, suff_r, labels):
                suff_d, suff_r = c_dists[j], c_refs[j]

    # Combine down and up for every node
    node_nsti = np.empty(n_nodes, dtype=np.float64)
    node_closest = np.empty(n_nodes, dtype=np.int32)
    for u in range(n_nodes):
        dd, dr = float(down_dist[u]), int(down_ref[u])
        ud, ur = float(up_dist[u]), int(up_ref[u])
        if _better_ref(ud, ur, dd, dr, labels):
            node_nsti[u] = ud
            node_closest[u] = ur
        else:
            node_nsti[u] = dd
            node_closest[u] = dr

    if query_labels is None:
        q_list = sorted(
            labels[int(t)]
            for t in tree.tip_indices
            if labels[int(t)] not in ref_set
        )
    else:
        q_list = list(query_labels)

    q_nsti = np.empty(len(q_list), dtype=np.float64)
    q_closest: List[str] = []
    for i, qlbl in enumerate(q_list):
        nid = tree.tip_label_to_node[qlbl]
        q_nsti[i] = node_nsti[nid]
        cid = int(node_closest[nid])
        q_closest.append(labels[cid] if cid >= 0 else "")

    return NSTIResult(
        query_labels=tuple(q_list),
        nsti=q_nsti,
        closest_reference_genome=tuple(q_closest),
        node_nsti=node_nsti,
        node_closest_ref=node_closest,
    )


@dataclass(frozen=True)
class _HeightLevelGroup:
    """Vectorized post-order batch for internal nodes at a single tree height."""

    unary_u: np.ndarray  # int32
    unary_c0: np.ndarray  # int32
    bin_u: np.ndarray  # int32
    bin_c0: np.ndarray  # int32
    bin_c1: np.ndarray  # int32
    bin_w1: np.ndarray  # float64
    poly_items: Tuple[Tuple[int, np.ndarray, np.ndarray], ...]  # (u, obs_children, norm_weights)


@dataclass(frozen=True)
class _DepthInheritGroup:
    """Vectorized pre-order top-down inheritance batch at a single tree depth."""

    nodes: np.ndarray  # int32 unresolved nodes at depth d
    parents: np.ndarray  # int32 parent indices of those nodes


@dataclass(frozen=True)
class PICStructure:
    """
    Precomputed topological weights and level-batched schedules for
    NA-free weighted PIC hidden-state prediction (Louca & Doebeli 2018).
    """

    observed_mask: np.ndarray  # bool, shape (n_nodes,)
    edge_length_pic: np.ndarray  # float64, shape (n_nodes,)
    has_obs: np.ndarray  # bool, shape (n_nodes,)
    resolved: np.ndarray  # bool, shape (n_nodes,)
    eff_len: np.ndarray  # float64, shape (n_nodes,) v_u + d_u carried upward
    height_levels: Tuple[_HeightLevelGroup, ...]
    inherit_levels: Tuple[_DepthInheritGroup, ...]


def precompute_pic_structure(
    tree: FlatTree,
    observed_node_mask: np.ndarray,
    min_edge_length: float = DEFAULT_MIN_EDGE_LENGTH,
    clamp_positive_edges: bool = False,
) -> PICStructure:
    """
    Precompute structural weights and level-batched execution schedules for
    weighted PIC (Felsenstein 1985; Garland & Ives 2000; Louca & Doebeli 2018)
    given a fixed boolean mask of observed reference leaves.

    By default (``clamp_positive_edges=False``), only zero/non-positive branch
    lengths are replaced with ``min_edge_length`` (``1e-5``) while strictly
    positive branch lengths keep their exact values (matching the published
    ``castor::hsp_independent_contrasts`` convention).
    """
    n_nodes = tree.n_nodes
    obs_mask = np.asarray(observed_node_mask, dtype=bool)
    if obs_mask.shape != (n_nodes,):
        raise ValueError(f"observed_node_mask shape {obs_mask.shape} != ({n_nodes},)")

    eps = float(min_edge_length)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"min_edge_length must be finite and > 0, got {min_edge_length}")
    if clamp_positive_edges:
        d_pic = np.maximum(tree.edge_length, eps)
    else:
        d_pic = np.where(tree.edge_length <= 0.0, eps, tree.edge_length).astype(
            np.float64, copy=True
        )
    d_pic[tree.root] = 0.0

    ch_ptr = tree.children_ptr
    ch_idx = tree.children_idx

    has_obs = np.zeros(n_nodes, dtype=bool)
    resolved = np.zeros(n_nodes, dtype=bool)
    eff_len = np.zeros(n_nodes, dtype=np.float64)

    obs_leaves = np.flatnonzero(obs_mask & tree.is_tip)
    has_obs[obs_leaves] = True
    resolved[obs_leaves] = True
    eff_len[obs_leaves] = d_pic[obs_leaves]

    max_height = int(tree.height.max()) if n_nodes > 0 else 0
    by_h_unary: List[List[Tuple[int, int]]] = [[] for _ in range(max_height + 1)]
    by_h_bin: List[List[Tuple[int, int, int, float]]] = [[] for _ in range(max_height + 1)]
    by_h_poly: List[List[Tuple[int, np.ndarray, np.ndarray]]] = [[] for _ in range(max_height + 1)]

    # Pass 1 structural schedule (post-order)
    for u_val in tree.postorder:
        u = int(u_val)
        start = int(ch_ptr[u])
        end = int(ch_ptr[u + 1])
        if start == end:
            continue
        obs_ch = [int(ch_idx[i]) for i in range(start, end) if has_obs[int(ch_idx[i])]]
        m = len(obs_ch)
        if m == 0:
            continue

        has_obs[u] = True
        h = int(tree.height[u])
        if m == 1:
            c0 = obs_ch[0]
            eff_len[u] = float(eff_len[c0]) + float(d_pic[u])
            by_h_unary[h].append((u, c0))
            if u == tree.root:
                resolved[u] = True
        elif m == 2:
            c0, c1 = obs_ch[0], obs_ch[1]
            w0_raw = 1.0 / float(eff_len[c0])
            w1_raw = 1.0 / float(eff_len[c1])
            w_sum = w0_raw + w1_raw
            inv_w = 1.0 / w_sum
            eff_len[u] = inv_w + float(d_pic[u])
            resolved[u] = True
            by_h_bin[h].append((u, c0, c1, w1_raw * inv_w))
        else:
            c_arr = np.asarray(obs_ch, dtype=np.int32)
            w_raw = 1.0 / eff_len[c_arr]
            w_sum = float(np.sum(w_raw))
            inv_w = 1.0 / w_sum
            eff_len[u] = inv_w + float(d_pic[u])
            resolved[u] = True
            by_h_poly[h].append((u, c_arr, w_raw * inv_w))

    height_levels: List[_HeightLevelGroup] = []
    for h in range(1, max_height + 1):
        if not by_h_unary[h] and not by_h_bin[h] and not by_h_poly[h]:
            continue
        un = by_h_unary[h]
        bn = by_h_bin[h]
        height_levels.append(
            _HeightLevelGroup(
                unary_u=np.asarray([x[0] for x in un], dtype=np.int32),
                unary_c0=np.asarray([x[1] for x in un], dtype=np.int32),
                bin_u=np.asarray([x[0] for x in bn], dtype=np.int32),
                bin_c0=np.asarray([x[1] for x in bn], dtype=np.int32),
                bin_c1=np.asarray([x[2] for x in bn], dtype=np.int32),
                bin_w1=np.asarray([x[3] for x in bn], dtype=np.float64),
                poly_items=tuple(by_h_poly[h]),
            )
        )

    # Pass 2 structural schedule (pre-order top-down inheritance by tree depth)
    max_depth = int(tree.depth.max()) if n_nodes > 0 else 0
    by_d_unres: List[List[Tuple[int, int]]] = [[] for _ in range(max_depth + 1)]
    for u_val in tree.preorder:
        u = int(u_val)
        if not resolved[u]:
            p = int(tree.parent[u])
            if p >= 0:
                by_d_unres[int(tree.depth[u])].append((u, p))

    inherit_levels: List[_DepthInheritGroup] = []
    for d in range(1, max_depth + 1):
        pairs = by_d_unres[d]
        if not pairs:
            continue
        inherit_levels.append(
            _DepthInheritGroup(
                nodes=np.asarray([x[0] for x in pairs], dtype=np.int32),
                parents=np.asarray([x[1] for x in pairs], dtype=np.int32),
            )
        )

    return PICStructure(
        observed_mask=obs_mask,
        edge_length_pic=d_pic,
        has_obs=has_obs,
        resolved=resolved,
        eff_len=eff_len,
        height_levels=tuple(height_levels),
        inherit_levels=tuple(inherit_levels),
    )


def _predict_pic_vectorized_clean(
    tree: FlatTree,
    structure: PICStructure,
    ref_node_indices: np.ndarray,
    ref_values: np.ndarray,
    target_node_indices: np.ndarray,
) -> np.ndarray:
    """
    Fast vectorized 2-pass weighted PIC (Louca & Doebeli 2018) for a batch of
    NA-free float64 columns sharing the exact same ``PICStructure``.
    """
    n_nodes = tree.n_nodes
    n_cols = ref_values.shape[1]

    state = np.full((n_nodes, n_cols), np.nan, dtype=np.float64)
    state[ref_node_indices] = ref_values

    # Pass 1 (Post-order, bottom-up by tree height)
    # Use constant-preserving affine form x0 + w1*(x1 - x0) so uniform clades
    # (e.g. all 0.0 or all 1.0) suffer zero 1-ULP IEEE-754 drift.
    for grp in structure.height_levels:
        if grp.unary_u.size:
            state[grp.unary_u] = state[grp.unary_c0]
        if grp.bin_u.size:
            s0 = state[grp.bin_c0]
            s1 = state[grp.bin_c1]
            state[grp.bin_u] = s0 + grp.bin_w1[:, None] * (s1 - s0)
        for u, c_arr, w_arr in grp.poly_items:
            s0 = state[int(c_arr[0])]
            state[u] = s0 + np.dot(w_arr[1:], state[c_arr[1:]] - s0)

    # Pass 2 (Pre-order, top-down inheritance by tree depth)
    for grp in structure.inherit_levels:
        state[grp.nodes] = state[grp.parents]

    return state[target_node_indices]


def predict_pic_chunk(
    tree: FlatTree,
    ref_node_indices: np.ndarray,
    ref_values: np.ndarray,
    target_node_indices: Optional[np.ndarray] = None,
    structure: Optional[PICStructure] = None,
    min_edge_length: float = DEFAULT_MIN_EDGE_LENGTH,
    clamp_positive_edges: bool = False,
) -> np.ndarray:
    """
    Predict hidden states via 2-pass O(|V|) weighted PIC in ``float64``.

    Args:
        tree: Parsed ``FlatTree``.
        ref_node_indices: 1D int32 array of tree node indices for observed references.
        ref_values: 1D ``(n_ref,)`` or 2D ``(n_ref, n_cols)`` float64 reference trait matrix.
        target_node_indices: Node indices to return predictions for (defaults to all
            unobserved tips in sorted label order).
        structure: Optional precomputed ``PICStructure`` for NA-free columns.
        min_edge_length: Replacement length for zero/non-positive edges (default ``1e-5``).
        clamp_positive_edges: If ``True``, also clamp strictly positive edges ``< min_edge_length``.

    Returns:
        float64 array of shape ``(len(target_node_indices), n_cols)`` (or 1D if input was 1D).
    """
    ref_nodes = np.asarray(ref_node_indices, dtype=np.int32)
    vals = np.asarray(ref_values, dtype=np.float64)
    squeeze_1d = vals.ndim == 1
    if squeeze_1d:
        vals = vals[:, None]

    if vals.shape[0] != ref_nodes.size:
        raise ValueError(
            f"ref_values rows ({vals.shape[0]}) != len(ref_node_indices) ({ref_nodes.size})"
        )

    if target_node_indices is None:
        ref_node_set = set(int(x) for x in ref_nodes)
        q_pairs = sorted(
            (tree.labels[int(t)], int(t))
            for t in tree.tip_indices
            if int(t) not in ref_node_set
        )
        targets = np.asarray([p[1] for p in q_pairs], dtype=np.int32)
    else:
        targets = np.asarray(target_node_indices, dtype=np.int32)

    n_cols = vals.shape[1]
    if n_cols == 0 or targets.size == 0:
        empty = np.empty((targets.size, n_cols), dtype=np.float64)
        return empty[:, 0] if squeeze_1d else empty

    if structure is None:
        obs_mask = np.zeros(tree.n_nodes, dtype=bool)
        obs_mask[ref_nodes] = True
        structure = precompute_pic_structure(
            tree,
            observed_node_mask=obs_mask,
            min_edge_length=min_edge_length,
            clamp_positive_edges=clamp_positive_edges,
        )

    col_has_na = np.any(~np.isfinite(vals), axis=0)
    if not np.any(col_has_na):
        result = _predict_pic_vectorized_clean(
            tree=tree,
            structure=structure,
            ref_node_indices=ref_nodes,
            ref_values=vals,
            target_node_indices=targets,
        )
    else:
        result = np.empty((targets.size, n_cols), dtype=np.float64)
        clean_cols = np.flatnonzero(~col_has_na)
        na_cols = np.flatnonzero(col_has_na)
        if clean_cols.size:
            result[:, clean_cols] = _predict_pic_vectorized_clean(
                tree=tree,
                structure=structure,
                ref_node_indices=ref_nodes,
                ref_values=vals[:, clean_cols],
                target_node_indices=targets,
            )
        na_groups: Dict[bytes, Tuple[np.ndarray, List[int]]] = {}
        for col_idx in na_cols:
            c = int(col_idx)
            fmask = np.isfinite(vals[:, c])
            key = fmask.tobytes()
            if key not in na_groups:
                na_groups[key] = (fmask, [c])
            else:
                na_groups[key][1].append(c)

        for fmask, cols_in_group in na_groups.values():
            if not np.any(fmask):
                result[:, cols_in_group] = np.nan
                continue
            valid_ref_nodes = ref_nodes[fmask]
            obs_mask_g = np.zeros(tree.n_nodes, dtype=bool)
            obs_mask_g[valid_ref_nodes] = True
            col_struct = precompute_pic_structure(
                tree,
                observed_node_mask=obs_mask_g,
                min_edge_length=min_edge_length,
                clamp_positive_edges=clamp_positive_edges,
            )
            result[:, cols_in_group] = _predict_pic_vectorized_clean(
                tree=tree,
                structure=col_struct,
                ref_node_indices=valid_ref_nodes,
                ref_values=vals[np.ix_(fmask, cols_in_group)],
                target_node_indices=targets,
            )

    return result[:, 0] if squeeze_1d else result


def _parse_numeric_row(raw_fields_str: str, expected_cols: int) -> np.ndarray:
    """
    Fast parse of a tab-separated float64 row with automatic fallback when
    ``NA``/non-numeric tokens appear (NumPy 2.x raises ValueError on unmatched tokens).
    """
    try:
        arr = np.fromstring(raw_fields_str, sep="\t", dtype=np.float64)
        if arr.size == expected_cols:
            return arr
    except ValueError:
        pass
    tokens = raw_fields_str.rstrip("\r\n").split("\t")
    if len(tokens) != expected_cols:
        raise ValueError(
            f"Malformed trait table row: expected {expected_cols} value columns, "
            f"got {len(tokens)}."
        )
    out = np.empty(expected_cols, dtype=np.float64)
    for i, tok in enumerate(tokens):
        s = tok.strip()
        if s in _NA_TOKENS:
            out[i] = np.nan
        else:
            out[i] = float(s)
    return out


def load_trait_table_sparse(
    trait_path: Path,
    *,
    allowed_row_ids: Optional[Collection[str]] = None,
) -> Tuple[List[str], List[str], sparse.csc_matrix]:
    """
    Stream-parse a reference trait table (``.tsv`` or ``.tsv.gz``) into a
    memory-compact ``scipy.sparse.csc_matrix`` (float64).

    Non-zero values and ``NaN``s are stored explicitly; zeros stay implicit.
    When ``allowed_row_ids`` is provided, rows absent from that set are skipped
    during streaming (while still validating duplicate IDs across the file and
    verifying at least 10% overlap with ``allowed_row_ids``).
    """
    trait_path = Path(trait_path)
    if not trait_path.is_file():
        raise FileNotFoundError(f"Reference trait table not found: {trait_path}")

    opener = gzip.open if trait_path.suffix.lower() == ".gz" else open
    row_ids: List[str] = []
    seen_ids: Set[str] = set()
    data_parts: List[np.ndarray] = []
    col_parts: List[np.ndarray] = []
    indptr: List[int] = [0]
    total_rows_seen = 0

    with opener(trait_path, "rt", encoding="utf-8") as fh:
        header_line = fh.readline()
        if not header_line:
            raise ValueError(f"Reference trait table is empty: {trait_path}")
        header = header_line.rstrip("\r\n").split("\t")
        if len(header) < 2:
            raise ValueError(
                f"Reference trait table must have an ID column and >=1 trait column: {trait_path}"
            )
        trait_cols = header[1:]
        n_cols = len(trait_cols)

        for line_num, line in enumerate(fh, start=2):
            if not line.strip():
                continue
            tab = line.find("\t")
            if tab < 0:
                raise ValueError(
                    f"Malformed line {line_num} in {trait_path}: missing tab delimiter."
                )
            rid = line[:tab].strip()
            if rid in seen_ids:
                raise ValueError(
                    f"Duplicate reference ID '{rid}' detected in {trait_path} at line {line_num}."
                )
            seen_ids.add(rid)
            total_rows_seen += 1
            if allowed_row_ids is not None and rid not in allowed_row_ids:
                continue

            row_ids.append(rid)
            arr = _parse_numeric_row(line[tab + 1 :], n_cols)
            nz = np.flatnonzero(arr != 0.0)
            col_parts.append(nz.astype(np.int32))
            data_parts.append(arr[nz])
            indptr.append(indptr[-1] + int(nz.size))

    del seen_ids
    if total_rows_seen == 0:
        raise ValueError(f"Reference trait table contains no data rows: {trait_path}")
    if not row_ids:
        raise ValueError(
            "None of the reference IDs from the trait table matched tips in the tree."
        )
    if allowed_row_ids is not None and (len(row_ids) / total_rows_seen < 0.1):
        raise ValueError(
            f"Fewer than 10% of reference trait IDs ({len(row_ids)}/{total_rows_seen}) "
            "matched tips in the phylogenetic tree."
        )

    data = np.concatenate(data_parts) if data_parts else np.empty(0, dtype=np.float64)
    del data_parts
    indices = np.concatenate(col_parts) if col_parts else np.empty(0, dtype=np.int32)
    del col_parts

    csr = sparse.csr_matrix(
        (data, indices, np.asarray(indptr, dtype=np.int64)),
        shape=(len(row_ids), n_cols),
    )
    del data, indices, indptr
    csc = csr.tocsc()
    del csr
    return row_ids, trait_cols, csc


def _align_reference_rows_to_tree(
    tree: FlatTree,
    ref_ids: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, Set[str]]:
    """
    Map reference table row indices to ``FlatTree`` tip node indices.

    Returns ``(table_row_idx, tree_node_idx, matched_ref_label_set)``.
    """
    tbl_rows: List[int] = []
    tree_nodes: List[int] = []
    matched_labels: Set[str] = set()
    tip_map = tree.tip_label_to_node

    for row_i, rid in enumerate(ref_ids):
        nid = tip_map.get(rid)
        if nid is not None:
            tbl_rows.append(row_i)
            tree_nodes.append(nid)
            matched_labels.add(rid)

    if not tbl_rows:
        raise ValueError(
            "None of the reference IDs from the trait table matched tips in the tree."
        )
    if len(tbl_rows) / max(len(ref_ids), 1) < 0.1:
        raise ValueError(
            f"Fewer than 10% of reference trait IDs ({len(tbl_rows)}/{len(ref_ids)}) "
            "matched tips in the phylogenetic tree."
        )

    return (
        np.asarray(tbl_rows, dtype=np.int32),
        np.asarray(tree_nodes, dtype=np.int32),
        matched_labels,
    )


@profile_memory
def run_marker_and_nsti_hsp(
    tree: FlatTree,
    marker_trait_path: Path,
    output_path: Path,
    *,
    min_edge_length: float = DEFAULT_MIN_EDGE_LENGTH,
    query_labels: Optional[Sequence[str]] = None,
) -> Tuple[Path, NSTIResult]:
    """
    Run 2-pass NSTI (raw edge lengths) and 2-pass weighted PIC for marker gene
    copy numbers (e.g. ``16S_rRNA_Count``) and stream output to
    ``marker_nsti_predicted.tsv.gz``.
    """
    ref_ids, trait_cols, csc = load_trait_table_sparse(
        marker_trait_path,
        allowed_row_ids=tree.tip_label_to_node,
    )
    tbl_rows, ref_nodes, matched_ref_set = _align_reference_rows_to_tree(tree, ref_ids)

    nsti_res = compute_nsti(
        tree=tree,
        reference_labels=matched_ref_set,
        query_labels=query_labels,
    )
    target_nodes = np.asarray(
        [tree.tip_label_to_node[q] for q in nsti_res.query_labels],
        dtype=np.int32,
    )

    ref_vals = csc[tbl_rows, :].toarray()
    preds = predict_pic_chunk(
        tree=tree,
        ref_node_indices=ref_nodes,
        ref_values=ref_vals,
        target_node_indices=target_nodes,
        min_edge_length=min_edge_length,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["sequence"] + list(trait_cols) + ["metadata_NSTI", "closest_reference_genome"]

    if output_path.suffix.lower() == ".gz":
        ctx = gzip.open(output_path, "wt", encoding="utf-8", compresslevel=6)
    else:
        ctx = open(output_path, "wt", encoding="utf-8")

    with ctx as fh:
        fh.write("\t".join(header) + "\n")
        for i, qid in enumerate(nsti_res.query_labels):
            vals_str = "\t".join(repr(float(preds[i, j])) for j in range(preds.shape[1]))
            fh.write(
                f"{qid}\t{vals_str}\t{repr(float(nsti_res.nsti[i]))}\t"
                f"{nsti_res.closest_reference_genome[i]}\n"
            )

    return output_path, nsti_res


@profile_memory
def run_ko_hsp_streaming(
    tree: FlatTree,
    ko_trait_path: Path,
    output_path: Path,
    tmp_dir: Path,
    *,
    hsp_chunk_size: int = 256,
    min_edge_length: float = DEFAULT_MIN_EDGE_LENGTH,
    query_labels: Optional[Sequence[str]] = None,
    row_write_batch: int = 512,
    compresslevel: int = 6,
) -> Tuple[Path, int, int, float]:
    """
    Run chunked 2-pass weighted PIC across all KO trait columns in ``float64``
    with shared structural weight precomputation, spilling per-chunk outputs
    to ``tmp_dir`` and streaming the final ``KO_predicted.tsv.gz`` in bounded RAM.

    Preserves exact trait column names (including ``ko:`` prefixes).
    Returns ``(output_path, n_queries, n_traits, peak_chunk_disk_mb)``.
    """
    ref_ids, trait_cols, csc = load_trait_table_sparse(
        ko_trait_path,
        allowed_row_ids=tree.tip_label_to_node,
    )
    tbl_rows, ref_nodes, matched_ref_set = _align_reference_rows_to_tree(tree, ref_ids)

    if query_labels is None:
        q_list = sorted(
            tree.labels[int(t)]
            for t in tree.tip_indices
            if tree.labels[int(t)] not in matched_ref_set
        )
    else:
        q_list = list(query_labels)

    n_queries = len(q_list)
    if n_queries == 0:
        raise ValueError(
            "No query tips found in phylogenetic tree for KO hidden-state prediction."
        )

    target_nodes = np.asarray(
        [tree.tip_label_to_node[q] for q in q_list],
        dtype=np.int32,
    )

    obs_mask = np.zeros(tree.n_nodes, dtype=bool)
    obs_mask[ref_nodes] = True
    structure = precompute_pic_structure(
        tree=tree,
        observed_node_mask=obs_mask,
        min_edge_length=min_edge_length,
    )

    n_traits = len(trait_cols)
    chunk_dir = Path(tmp_dir) / "hsp_ko_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunk_files: List[Path] = []
    peak_chunk_disk_mb = 0.0

    try:
        for c0 in range(0, n_traits, hsp_chunk_size):
            c1 = min(c0 + hsp_chunk_size, n_traits)
            dense_chunk = csc[:, c0:c1].toarray()[tbl_rows, :]
            pred_chunk = predict_pic_chunk(
                tree=tree,
                ref_node_indices=ref_nodes,
                ref_values=dense_chunk,
                target_node_indices=target_nodes,
                structure=structure,
                min_edge_length=min_edge_length,
            )
            chunk_path = chunk_dir / f"chunk_{c0:06d}_{c1:06d}.npy"
            np.save(chunk_path, pred_chunk)
            chunk_files.append(chunk_path)
            del dense_chunk, pred_chunk

        peak_chunk_disk_mb = sum(
            p.stat().st_size for p in chunk_files if p.exists()
        ) / (1024 ** 2)

        del csc, structure
        gc.collect()

        # Stream-merge chunk memmaps in row stripes directly into gzipped TSV
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        memmaps: List[np.ndarray] = []
        try:
            memmaps = [np.load(p, mmap_mode="r") for p in chunk_files]

            if output_path.suffix.lower() == ".gz":
                ctx = gzip.open(output_path, "wb", compresslevel=compresslevel)
            else:
                ctx = open(output_path, "wb")

            with ctx as gz_out:
                for r0 in range(0, n_queries, row_write_batch):
                    r1 = min(r0 + row_write_batch, n_queries)
                    stripe = np.hstack([m[r0:r1, :] for m in memmaps])
                    df_stripe = pl.from_numpy(
                        stripe,
                        schema=trait_cols,
                        orient="row",
                    ).insert_column(0, pl.Series("sequence", q_list[r0:r1]))
                    df_stripe.write_csv(
                        gz_out,
                        separator="\t",
                        include_header=(r0 == 0),
                    )
                    del stripe, df_stripe
        finally:
            for mm in memmaps:
                raw_mm = getattr(mm, "_mmap", None)
                if raw_mm is not None:
                    try:
                        raw_mm.close()
                    except Exception:
                        pass
            memmaps.clear()
            gc.collect()
    finally:
        shutil.rmtree(chunk_dir, ignore_errors=True)

    return output_path, n_queries, n_traits, round(peak_chunk_disk_mb, 2)
