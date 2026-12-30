#!/usr/bin/env python3
"""
Permanent standalone mathematical and logic audit oracle for PGPTracker.

Design contract:
- All oracle reference calculations use ONLY standard library, NumPy, SciPy,
  and Pandas (ZERO imports from ``pgptracker``).
- A separate comparison harness validates PGPTracker function signatures via
  ``inspect.signature`` before invoking them and compares outputs against the
  independent oracle on:
    1. Deterministic synthetic fixtures covering edge cases (zeros, constant
       features, unsorted/partial sample IDs, Unclassified taxa, Archaea +
       Bacteria union, many-to-many KO->PGPT, n=1, NA, polytomy tree with
       zero-length and fine-scale positive edges).
    2. An optional tiny real-data slice (10 samples x 50 ASVs) if local
       validation intermediates are present (reports ``SKIPPED (not local)``
       otherwise).
"""

from __future__ import annotations

import argparse
from collections import deque
import gzip
import inspect
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as ss
from scipy.spatial.distance import pdist, squareform


# =============================================================================
# PART 1: PURE CLEAN-ROOM ORACLE (ZERO pgptracker IMPORTS)
# =============================================================================


def oracle_parse_newick_graph(
    newick: str,
) -> Tuple[int, int, Dict[int, int], Dict[int, List[int]], Dict[int, float], Dict[int, str]]:
    """
    Minimal independent Newick parser returning:
    ``(n_nodes, root, parent_map, children_map, edge_len_map, label_map)``.
    """
    s = newick.strip().rstrip(";")
    parent: Dict[int, int] = {0: -1}
    children: Dict[int, List[int]] = {0: []}
    edge_len: Dict[int, float] = {0: 0.0}
    labels: Dict[int, str] = {0: ""}
    next_id = 1
    stack: List[int] = [0]
    i = 0
    n = len(s)

    def _read_lbl_len(pos: int) -> Tuple[str, float, int]:
        while pos < n and s[pos] in " \t\r\n":
            pos += 1
        start = pos
        while pos < n and s[pos] not in ",():;":
            pos += 1
        lbl = s[start:pos].strip().strip("'\"")
        blen = 0.0
        if pos < n and s[pos] == ":":
            pos += 1
            start = pos
            while pos < n and s[pos] not in ",():;":
                pos += 1
            val = float(s[start:pos].strip())
            blen = val if val > 0.0 else 0.0
        return lbl, blen, pos

    if s.startswith("("):
        i = 1
        expect_child = True
        while i < n:
            while i < n and s[i] in " \t\r\n":
                i += 1
            if i >= n:
                break
            ch = s[i]
            if expect_child:
                if ch == "(":
                    nid = next_id
                    next_id += 1
                    p = stack[-1]
                    parent[nid] = p
                    children[nid] = []
                    edge_len[nid] = 0.0
                    labels[nid] = ""
                    children[p].append(nid)
                    stack.append(nid)
                    i += 1
                else:
                    nid = next_id
                    next_id += 1
                    p = stack[-1]
                    parent[nid] = p
                    children[nid] = []
                    children[p].append(nid)
                    lbl, blen, i = _read_lbl_len(i)
                    labels[nid] = lbl
                    edge_len[nid] = blen
                    expect_child = False
            else:
                if ch == ",":
                    i += 1
                    expect_child = True
                elif ch == ")":
                    closed = stack.pop()
                    i += 1
                    lbl, blen, i = _read_lbl_len(i)
                    labels[closed] = lbl
                    edge_len[closed] = blen
                    expect_child = False
                else:
                    raise ValueError(f"Unexpected char {ch!r} at pos {i}")
    else:
        lbl, blen, _ = _read_lbl_len(0)
        labels[0] = lbl
        edge_len[0] = blen

    edge_len[0] = 0.0
    return next_id, 0, parent, children, edge_len, labels


def oracle_nsti(
    newick: str,
    ref_labels: Sequence[str],
    query_labels: Sequence[str],
) -> Tuple[np.ndarray, List[str]]:
    """
    Independent exact NSTI via undirected tree BFS from each query tip using
    RAW edge lengths (no 1e-5 floor) and deterministic lexicographic tie-breaking.
    """
    n_nodes, _, parent, children, edge_len, labels = oracle_parse_newick_graph(newick)
    adj: Dict[int, List[Tuple[int, float]]] = {u: [] for u in range(n_nodes)}
    for u in range(n_nodes):
        p = parent[u]
        if p >= 0:
            w = edge_len[u]
            adj[u].append((p, w))
            adj[p].append((u, w))

    tip_to_node = {
        labels[u]: u for u in range(n_nodes) if not children[u] and labels[u]
    }
    ref_nodes = {tip_to_node[r] for r in ref_labels if r in tip_to_node}

    nsti_out: List[float] = []
    closest_out: List[str] = []
    for q in query_labels:
        q_node = tip_to_node[q]
        dist = {q_node: 0.0}
        queue: deque[int] = deque([q_node])
        while queue:
            u = queue.popleft()
            for v, w in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + w
                    queue.append(v)
        best_d = math.inf
        best_lbl = ""
        for rn in ref_nodes:
            d = dist[rn]
            rlbl = labels[rn]
            if d < best_d or (d == best_d and rlbl < best_lbl):
                best_d = d
                best_lbl = rlbl
        nsti_out.append(best_d)
        closest_out.append(best_lbl)

    return np.asarray(nsti_out, dtype=np.float64), closest_out


def oracle_weighted_pic(
    newick: str,
    ref_values: Dict[str, np.ndarray],
    query_labels: Sequence[str],
    min_edge_length: float = 1e-5,
) -> np.ndarray:
    """
    Independent 2-pass weighted PIC (Felsenstein 1985; Louca & Doebeli 2018)
    per trait column, handling NA reference entries, unary nodes, polytomies,
    and replacing ONLY non-positive (<= 0.0) branch lengths with min_edge_length.
    """
    n_nodes, root, parent, children, edge_len, labels = oracle_parse_newick_graph(newick)
    d_pic = {
        u: (0.0 if u == root else (min_edge_length if edge_len[u] <= 0.0 else edge_len[u]))
        for u in range(n_nodes)
    }
    tip_to_node = {
        labels[u]: u for u in range(n_nodes) if not children[u] and labels[u]
    }
    n_cols = next(iter(ref_values.values())).shape[0]
    out = np.full((len(query_labels), n_cols), np.nan, dtype=np.float64)

    # Iterative postorder and preorder
    preorder: List[int] = []
    stk = [root]
    while stk:
        u = stk.pop()
        preorder.append(u)
        for c in reversed(children[u]):
            stk.append(c)
    postorder = list(reversed(preorder))

    for col in range(n_cols):
        obs_node_vals: Dict[int, float] = {}
        for rlbl, vec in ref_values.items():
            val = float(vec[col])
            if np.isfinite(val) and rlbl in tip_to_node:
                obs_node_vals[tip_to_node[rlbl]] = val
        if not obs_node_vals:
            continue

        has_obs = {u: (u in obs_node_vals) for u in range(n_nodes)}
        resolved = {u: (u in obs_node_vals) for u in range(n_nodes)}
        state = {u: obs_node_vals.get(u, np.nan) for u in range(n_nodes)}
        eff_len = {u: (d_pic[u] if u in obs_node_vals else 0.0) for u in range(n_nodes)}

        # Pass 1: bottom-up
        for u in postorder:
            obs_ch = [c for c in children[u] if has_obs[c]]
            if not obs_ch:
                continue
            has_obs[u] = True
            if len(obs_ch) == 1:
                c0 = obs_ch[0]
                state[u] = state[c0]
                eff_len[u] = eff_len[c0] + d_pic[u]
                if u == root:
                    resolved[u] = True
            else:
                ws = [1.0 / eff_len[c] for c in obs_ch]
                w_sum = sum(ws)
                state[u] = sum(w * state[c] for w, c in zip(ws, obs_ch)) / w_sum
                eff_len[u] = (1.0 / w_sum) + d_pic[u]
                resolved[u] = True

        # Pass 2: top-down inheritance
        for u in preorder:
            if not resolved[u]:
                p = parent[u]
                if p >= 0:
                    state[u] = state[p]

        for qi, qlbl in enumerate(query_labels):
            out[qi, col] = state[tip_to_node[qlbl]]

    return out


def oracle_gen_ko_abun(
    counts_df: pd.DataFrame,
    marker_df: pd.DataFrame,
    ko_df: pd.DataFrame,
    max_nsti: float = 1.7,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Independent marker normalization and unstratified KO aggregation:
    N_{i,s} = round(A_{i,s} / m_i, 2) once; F_{k,s} = sum_i N_{i,s} * G_{i,k}.
    Preserves zero-marker inf/NaN propagation without coercing 0 -> 1.
    """
    sample_cols = [c for c in counts_df.columns if c != "ASV_ID"]
    ko_cols = [c for c in ko_df.columns if c.startswith("ko:")]

    m_filt = marker_df.copy()
    if "metadata_NSTI" in m_filt.columns:
        m_filt = m_filt[m_filt["metadata_NSTI"].notna() & (m_filt["metadata_NSTI"] <= max_nsti)]

    k_filt = ko_df.copy()
    if "metadata_NSTI" in k_filt.columns:
        k_filt = k_filt[k_filt["metadata_NSTI"].notna() & (k_filt["metadata_NSTI"] <= max_nsti)]

    common = (
        set(counts_df["ASV_ID"])
        & set(m_filt["ASV_ID"])
        & set(k_filt["ASV_ID"])
    )
    c_sub = counts_df[counts_df["ASV_ID"].isin(common)].set_index("ASV_ID").sort_index()
    m_sub = m_filt[m_filt["ASV_ID"].isin(common)].set_index("ASV_ID").loc[c_sub.index]
    k_sub = k_filt[k_filt["ASV_ID"].isin(common)].set_index("ASV_ID").loc[c_sub.index]

    marker_col = [
        c for c in m_sub.columns
        if not c.startswith("metadata_") and c != "closest_reference_genome"
    ][0]
    m_vals = m_sub[marker_col].to_numpy(dtype=np.float64)[:, None]
    a_vals = c_sub[sample_cols].to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        n_vals = np.round(a_vals / m_vals, 2)

    norm_df = pd.DataFrame(n_vals, index=c_sub.index, columns=sample_cols).reset_index()

    g_vals = k_sub[ko_cols].to_numpy(dtype=np.float64)
    acc = np.zeros((len(ko_cols), len(sample_cols)), dtype=np.float64)
    has_contrib = np.zeros(len(ko_cols), dtype=bool)
    for i in range(g_vals.shape[0]):
        g_row = g_vals[i]
        n_row = n_vals[i]
        kg = np.isnan(g_row) | np.isinf(g_row) | (g_row > 0.0)
        kn = np.isnan(n_row) | np.isinf(n_row) | (n_row > 0.0)
        ki = np.flatnonzero(kg)
        si = np.flatnonzero(kn)
        if ki.size > 0 and si.size > 0:
            acc[np.ix_(ki, si)] += np.outer(g_row[ki], n_row[si])
            has_contrib[ki] = True

    kept = np.flatnonzero(has_contrib)
    unstrat_df = pd.DataFrame(
        acc[kept],
        columns=sample_cols,
    )
    unstrat_df.insert(0, "function", [ko_cols[idx] for idx in kept])
    return norm_df, unstrat_df


def oracle_pgpt_unstrat_and_strat(
    norm_df: pd.DataFrame,
    ko_df: pd.DataFrame,
    tax_map: Dict[str, Optional[str]],
    pathways_pairs: Sequence[Tuple[str, str]],
    tax_level: str = "Family",
    pgpt_level: str = "Lv3",
    keep_unclassified: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Independent unstratified and ASV-level stratified PGPT aggregation.
    Deduplicates (KO, pgpt_level) pairs while allowing many-to-many KO -> PGPT.
    """
    sample_cols = [c for c in norm_df.columns if c != "ASV_ID"]
    ko_cols = [c for c in ko_df.columns if c.startswith("ko:")]
    unique_pairs = sorted(set(pathways_pairs))

    # Build KO -> list of PGPTs
    ko_to_pgpts: Dict[str, List[str]] = {}
    for ko, pgpt in unique_pairs:
        ko_to_pgpts.setdefault(ko, []).append(pgpt)

    k_idx = ko_df.set_index("ASV_ID")
    n_idx = norm_df.set_index("ASV_ID")
    common_asvs = sorted(set(n_idx.index) & set(k_idx.index))

    unstrat_acc: Dict[Tuple[str, str], float] = {}
    strat_acc: Dict[Tuple[str, str, str], float] = {}

    for asv in common_asvs:
        raw_tax = tax_map.get(asv)
        if raw_tax is None or raw_tax == "":
            if not keep_unclassified:
                continue
            taxon = f"Unclassified_{tax_level}"
        else:
            taxon = raw_tax

        # Collapse KO copies to PGPT copies per ASV
        asv_pgpt_copies: Dict[str, float] = {}
        for ko in ko_cols:
            cval = float(k_idx.loc[asv, ko])
            if cval > 0.0 and ko in ko_to_pgpts:
                for pgpt in ko_to_pgpts[ko]:
                    asv_pgpt_copies[pgpt] = asv_pgpt_copies.get(pgpt, 0.0) + cval

        for s in sample_cols:
            aval = float(n_idx.loc[asv, s])
            if aval <= 0.0:
                continue
            for pgpt, copies in asv_pgpt_copies.items():
                contrib = aval * copies
                unstrat_acc[(pgpt, s)] = unstrat_acc.get((pgpt, s), 0.0) + contrib
                strat_acc[(taxon, pgpt, s)] = strat_acc.get((taxon, pgpt, s), 0.0) + contrib

    pgpts = sorted({p for p, _ in unstrat_acc})
    u_rows = []
    for p in pgpts:
        row: Dict[str, Any] = {pgpt_level: p}
        for s in sample_cols:
            row[s] = unstrat_acc.get((p, s), 0.0)
        u_rows.append(row)
    unstrat_df = pd.DataFrame(u_rows)

    s_rows = [
        {tax_level: t, pgpt_level: p, "Sample": s, "Total_PGPT_Abundance": v}
        for (t, p, s), v in sorted(strat_acc.items())
    ]
    strat_df = pd.DataFrame(s_rows)
    return unstrat_df, strat_df


def oracle_clr(matrix: np.ndarray, method: str = "multiplicative") -> np.ndarray:
    """
    Independent CLR / rCLR implementation in pure NumPy.
    For ``multiplicative``: closure + multiplicative zero replacement
    (Martín-Fernández et al., 2003; delta = 1 / D^2) + centered log-ratio.
    For ``rclr``: log(x_pos) - mean(log(x_pos)) per row, keeping zeros at 0.0.
    """
    mat = np.asarray(matrix, dtype=np.float64)
    n_samples, n_features = mat.shape
    out = np.zeros((n_samples, n_features), dtype=np.float64)
    if n_samples == 0 or n_features <= 1:
        return out

    delta = 1.0 / float(n_features * n_features)
    for i in range(n_samples):
        row = mat[i]
        if method == "rclr":
            pos = row > 0.0
            if np.any(pos):
                lp = np.log(row[pos])
                out[i, pos] = lp - float(np.mean(lp))
        else:
            row_sum = float(np.sum(row))
            if row_sum == 0.0:
                continue
            comp = row / row_sum
            zero_mask = comp == 0.0
            n_zeros = int(np.sum(zero_mask))
            if n_zeros > 0:
                comp = comp * (1.0 - n_zeros * delta)
                comp[zero_mask] = delta
            lcomp = np.log(comp)
            out[i] = lcomp - float(np.mean(lcomp))
    return out


def oracle_shannon_bits(matrix: np.ndarray) -> np.ndarray:
    """Independent Shannon entropy in bits (log2) on raw/relative abundances."""
    mat = np.asarray(matrix, dtype=np.float64)
    out = np.zeros(mat.shape[0], dtype=np.float64)
    for i in range(mat.shape[0]):
        total = float(np.sum(mat[i]))
        if total <= 0.0:
            out[i] = 0.0
            continue
        p = mat[i] / total
        p = p[p > 0.0]
        out[i] = float(-np.sum(p * np.log2(p)))
    return out


def oracle_aitchison_and_permanova_r2(
    clr_matrix: np.ndarray,
    group_labels: Sequence[str],
) -> Tuple[np.ndarray, float]:
    """Independent Aitchison distance (Euclidean on CLR) and Anderson (2001) R^2."""
    dmat = squareform(pdist(np.asarray(clr_matrix, dtype=np.float64), metric="euclidean"))
    d2 = dmat * dmat
    n = d2.shape[0]
    ss_total = float(np.sum(d2) / (2.0 * n)) if n > 0 else 0.0
    g_arr = np.asarray(list(group_labels))
    ss_within = 0.0
    for grp in np.unique(g_arr):
        idx = np.flatnonzero(g_arr == grp)
        ss_within += float(np.sum(d2[np.ix_(idx, idx)]) / (2.0 * idx.size))
    r2 = float(np.clip((ss_total - ss_within) / ss_total, 0.0, 1.0)) if ss_total > 0.0 else 0.0
    return dmat, r2


def oracle_kruskal_mwu_cliffs_fdr(
    X: np.ndarray,
    groups: np.ndarray,
    g1: str,
    g2: str,
) -> Dict[str, np.ndarray]:
    """
    Independent per-column Kruskal-Wallis H/p/epsilon_sq, Mann-Whitney U/p,
    O(n1*n2) pairwise Cliff's delta, and manual Benjamini-Hochberg FDR q-values.
    """
    n_samples, n_features = X.shape
    kw_h = np.full(n_features, np.nan, dtype=np.float64)
    kw_p = np.full(n_features, np.nan, dtype=np.float64)
    kw_e = np.full(n_features, np.nan, dtype=np.float64)
    mwu_u = np.full(n_features, np.nan, dtype=np.float64)
    mwu_p = np.full(n_features, np.nan, dtype=np.float64)
    cd = np.full(n_features, np.nan, dtype=np.float64)

    uniq = sorted(set(groups.tolist()))
    for j in range(n_features):
        col = X[:, j]
        g_arrays = [col[(groups == g) & ~np.isnan(col)] for g in uniq]
        g_arrays = [a for a in g_arrays if a.size > 0]
        if len(g_arrays) >= 2:
            all_vals = np.concatenate(g_arrays)
            if np.min(all_vals) != np.max(all_vals):
                st, pv = ss.kruskal(*g_arrays)
                kw_h[j] = float(st)
                kw_p[j] = float(pv)
                n_j = all_vals.size
                k_j = len(g_arrays)
                if n_j > k_j and np.isfinite(st):
                    kw_e[j] = float(np.clip((st - k_j + 1.0) / float(n_j - k_j), 0.0, 1.0))

        a1 = col[(groups == g1) & ~np.isnan(col)]
        a2 = col[(groups == g2) & ~np.isnan(col)]
        if a1.size > 0 and a2.size > 0:
            st_u, pv_u = ss.mannwhitneyu(a1, a2, alternative="two-sided")
            mwu_u[j] = float(st_u)
            mwu_p[j] = float(pv_u)
            # Direct O(n1 * n2) pairwise Cliff's delta
            gt = np.sum(a1[:, None] > a2[None, :])
            lt = np.sum(a1[:, None] < a2[None, :])
            cd[j] = float((gt - lt) / float(a1.size * a2.size))

    # Manual Benjamini-Hochberg FDR ignoring NaNs
    def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
        q = np.full(pvals.shape, np.nan, dtype=np.float64)
        valid = np.flatnonzero(np.isfinite(pvals))
        m = valid.size
        if m == 0:
            return q
        pv = pvals[valid]
        order = np.argsort(pv)
        ranked = pv[order]
        adj = ranked * float(m) / np.arange(1, m + 1, dtype=np.float64)
        adj = np.minimum.accumulate(adj[::-1])[::-1]
        adj = np.clip(adj, 0.0, 1.0)
        q_valid = np.empty(m, dtype=np.float64)
        q_valid[order] = adj
        q[valid] = q_valid
        return q

    return {
        "kw_h": kw_h,
        "kw_p": kw_p,
        "kw_e": kw_e,
        "kw_q": _bh_fdr(kw_p),
        "mwu_u": mwu_u,
        "mwu_p": mwu_p,
        "mwu_q": _bh_fdr(mwu_p),
        "cliffs_delta": cd,
    }


def oracle_unsupervised_prefilter(
    raw_mat: np.ndarray,
    clr_mat: np.ndarray,
    feature_names: Sequence[str],
    min_prevalence: float = 0.2,
    min_variance: float = 0.01,
    max_features: Optional[int] = None,
) -> List[str]:
    """Independent unsupervised prevalence (raw > 0) + CLR variance (ddof=0) filter."""
    prev = np.mean(raw_mat > 0.0, axis=0)
    keep = [i for i in range(len(feature_names)) if prev[i] >= min_prevalence]
    if min_variance > 0.0 and keep:
        variances = np.var(clr_mat[:, keep], axis=0, ddof=0)
        keep = [idx for idx, v in zip(keep, variances) if v >= min_variance]
    if max_features is not None and len(keep) > max_features:
        variances = np.var(clr_mat[:, keep], axis=0, ddof=0)
        order = np.argsort(-variances, kind="mergesort")[:max_features]
        keep = [keep[o] for o in order]
    return [feature_names[i] for i in keep]


def oracle_naive_bayes_predict(
    X_counts: np.ndarray,
    feature_log_prob: np.ndarray,
    class_log_prior: np.ndarray,
    classes: Sequence[str],
    confidence: Union[float, str] = 0.7,
    separator: str = ";",
) -> Tuple[List[Tuple[str, float]], np.ndarray]:
    """
    Pure-NumPy MultinomialNB + hierarchical prefix-set confidence oracle.
    Zero pgptracker/sklearn imports.
    """
    J = np.asarray(X_counts, dtype=np.float64) @ np.asarray(feature_log_prob, dtype=np.float64).T
    J = J + np.asarray(class_log_prior, dtype=np.float64)[None, :]
    m = np.max(J, axis=1, keepdims=True)
    probs = np.exp(J - m)
    probs /= np.sum(probs, axis=1, keepdims=True)
    y_idx = np.argmax(J, axis=1)
    max_probs = probs[np.arange(len(y_idx)), y_idx]

    preds: List[Tuple[str, float]] = []
    for i, best_i in enumerate(y_idx):
        if confidence == "disable":
            preds.append((classes[int(best_i)], -1.0))
            continue
        thr = float(confidence)
        ranks = classes[int(best_i)].split(separator)
        kept: List[str] = []
        accepted = 0.0
        last_cum = 0.0
        for depth in range(1, len(ranks) + 1):
            prefix = separator.join(ranks[:depth])
            cum = float(
                sum(
                    probs[i, c_idx]
                    for c_idx, cls_label in enumerate(classes)
                    if cls_label == prefix or cls_label.startswith(prefix + separator)
                )
            )
            last_cum = cum
            if cum < thr:
                break
            accepted = cum
            kept.append(ranks[depth - 1])
        if not kept:
            preds.append(("Unassigned", float(1.0 - last_cum)))
        else:
            preds.append((separator.join(kept), float(accepted)))
    return preds, max_probs


def oracle_jplace_select_best(
    rows: Sequence[Sequence[Any]],
    edge_col: int,
    lik_col: int,
) -> Sequence[Any]:
    """Pure-Python jplace selector: max finite likelihood, tie-break max edge_num."""
    def _key(r: Sequence[Any]) -> Tuple[float, int]:
        raw = float(r[lik_col])
        return (raw if np.isfinite(raw) else -np.inf, int(r[edge_col]))

    return max(rows, key=_key)


def oracle_project_sto_seq(
    aligned_sto_seq: str,
    rf_str: str,
    alignment_columns: int,
    ref_match_cols: Optional[np.ndarray] = None,
) -> str:
    """Pure-Python Stockholm #=GC RF=='x' projection onto reference MSA grid."""
    rf_idx = [i for i, ch in enumerate(rf_str) if ch in ("x", "X")]
    if ref_match_cols is None:
        return "".join(aligned_sto_seq[i] for i in rf_idx)
    grid = ["-"] * alignment_columns
    for q_pos, col_idx in enumerate(ref_match_cols):
        grid[int(col_idx)] = aligned_sto_seq[rf_idx[q_pos]]
    return "".join(grid)


def oracle_select_asv_domains(
    all_ids: Sequence[str],
    bac: Dict[str, Tuple[float, float]],
    arc: Dict[str, Tuple[float, float]],
) -> Dict[str, str]:
    """Pure-Python dual-domain routing oracle: min NSTI, max LWR, bacteria tiebreak."""
    out: Dict[str, str] = {}
    for qid in sorted(all_ids):
        b = bac.get(qid)
        a = arc.get(qid)
        if b is not None and a is None:
            out[qid] = "bacteria"
        elif a is not None and b is None:
            out[qid] = "archaea"
        elif b is not None and a is not None:
            b_nsti, b_lwr = b
            a_nsti, a_lwr = a
            if a_nsti < b_nsti:
                out[qid] = "archaea"
            elif b_nsti < a_nsti:
                out[qid] = "bacteria"
            else:
                out[qid] = "archaea" if a_lwr > b_lwr else "bacteria"
    return out


# =============================================================================
# PART 2: COMPARISON HARNESS (INSPECTS SIGNATURES BEFORE CALLING PGPTRACKER)
# =============================================================================


def _check_sig(func: Callable[..., Any], expected_params: Sequence[str]) -> None:
    sig = inspect.signature(func)
    has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_kw:
        return
    missing = [p for p in expected_params if p not in sig.parameters]
    if missing:
        raise TypeError(
            f"Signature mismatch on {func.__qualname__}: missing {missing} "
            f"(available: {sorted(sig.parameters)})"
        )


def _max_abs_diff_nan_aware(a: np.ndarray, b: np.ndarray) -> float:
    a_arr = np.asarray(a, dtype=np.float64).ravel()
    b_arr = np.asarray(b, dtype=np.float64).ravel()
    if a_arr.shape != b_arr.shape:
        return float("inf")
    if a_arr.size == 0:
        return 0.0
    nan_a = np.isnan(a_arr)
    nan_b = np.isnan(b_arr)
    if not np.array_equal(nan_a, nan_b):
        return float("inf")
    inf_a = np.isinf(a_arr)
    inf_b = np.isinf(b_arr)
    if not np.array_equal(inf_a, inf_b):
        return float("inf")
    if np.any(inf_a) and not np.array_equal(np.sign(a_arr[inf_a]), np.sign(b_arr[inf_b])):
        return float("inf")
    fin = np.isfinite(a_arr) & np.isfinite(b_arr)
    if not np.any(fin):
        return 0.0
    return float(np.max(np.abs(a_arr[fin] - b_arr[fin])))


def _run_synthetic_suite() -> Dict[str, Dict[str, Any]]:
    import polars as pl
    from pgptracker.inference.backend_phylo16s import merge_ko_predicted_tables
    from pgptracker.inference.hsp_native import compute_nsti, predict_pic_chunk
    from pgptracker.inference.tree_io import parse_newick
    from pgptracker.stage1_processing.gen_ko_abun import run_metagenome_pipeline
    from pgptracker.stage1_processing.strat_pgpt import (
        collapse_ko_to_pgpt_by_asv,
        join_and_calculate_batched,
        prepare_asv_abundances,
    )
    from pgptracker.stage1_processing.unstrat_pgpt import generate_unstratified_pgpt
    from pgptracker.stage2_analysis.clr_normalize import apply_clr
    from pgptracker.stage2_analysis.clustering_ML import (
        _prepare_ml_data,
        evaluate_cv_metrics,
        unsupervised_feature_prefilter,
    )
    from pgptracker.stage2_analysis.diversity import (
        calculate_alpha_diversity,
        calculate_beta_diversity,
        permanova_test,
    )
    from pgptracker.stage2_analysis.statistics import (
        fdr_correction,
        kruskal_wallis_test,
        mann_whitney_u_test,
    )

    results: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # 1. NSTI (polytomy + zero-length edge + fine-scale 1e-7 edge + tie)
    # ------------------------------------------------------------------
    _check_sig(compute_nsti, ["tree", "reference_labels", "query_labels"])
    newick = "((R1:0.0,Q_zero:0.0,R2:0.0):0.1,(R3:1e-7,Q_fine:0.05):0.2,(Q_unary:0.3,R4:0.4):0.1);"
    ref_labels = ["R1", "R2", "R3", "R4"]
    q_labels = ["Q_zero", "Q_fine", "Q_unary"]
    tree = parse_newick(newick)
    nsti_pg = compute_nsti(tree, reference_labels=ref_labels, query_labels=q_labels)
    nsti_or, closest_or = oracle_nsti(newick, ref_labels=ref_labels, query_labels=q_labels)
    nsti_diff = _max_abs_diff_nan_aware(nsti_pg.nsti, nsti_or)
    tie_ok = list(nsti_pg.closest_reference_genome) == closest_or
    results["stage1_nsti_polytomy_raw_edges"] = {
        "synthetic_diff": nsti_diff if tie_ok else float("inf"),
        "tolerance": 1e-12,
        "notes": f"closest_tie_ok={tie_ok}, Q_zero_nsti={nsti_pg.nsti[0]:.1e}",
    }

    # ------------------------------------------------------------------
    # 2. Weighted PIC (polytomy + zero edge 1e-5 + fine edge 1e-7 + NA)
    # ------------------------------------------------------------------
    _check_sig(predict_pic_chunk, ["tree", "ref_node_indices", "ref_values", "target_node_indices"])
    ref_nodes = np.asarray([tree.tip_label_to_node[r] for r in ref_labels], dtype=np.int32)
    q_nodes = np.asarray([tree.tip_label_to_node[q] for q in q_labels], dtype=np.int32)
    ref_mat = np.array(
        [
            [1.0, 2.0, np.nan],  # R1
            [3.0, 2.0, 4.0],     # R2
            [5.0, 2.0, 6.0],     # R3
            [9.0, 2.0, np.nan],  # R4
        ],
        dtype=np.float64,
    )
    pic_pg = predict_pic_chunk(
        tree=tree,
        ref_node_indices=ref_nodes,
        ref_values=ref_mat,
        target_node_indices=q_nodes,
        min_edge_length=1e-5,
    )
    pic_or = oracle_weighted_pic(
        newick,
        ref_values={r: ref_mat[i] for i, r in enumerate(ref_labels)},
        query_labels=q_labels,
        min_edge_length=1e-5,
    )
    results["stage1_weighted_pic_polytomy_na"] = {
        "synthetic_diff": _max_abs_diff_nan_aware(pic_pg, pic_or),
        "tolerance": 1e-12,
        "notes": "zero edge->1e-5, positive 1e-7 preserved, NA column masked",
    }

    # ------------------------------------------------------------------
    # 3. Dual-domain KO merge (Archaea + Bacteria union zero-fill)
    # ------------------------------------------------------------------
    _check_sig(merge_ko_predicted_tables, ["bac_ko_path", "arc_ko_path", "output_path"])
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        bac_p = tdp / "bac.tsv.gz"
        arc_p = tdp / "arc.tsv.gz"
        out_p = tdp / "merged.tsv.gz"
        with gzip.open(bac_p, "wt", encoding="utf-8") as fh:
            fh.write("sequence\tko:K00001\tko:K00002\nASV_B1\t1.0\t2.0\nASV_B2\t0.0\t3.0\n")
        with gzip.open(arc_p, "wt", encoding="utf-8") as fh:
            fh.write("sequence\tko:K00002\tko:K00099\nASV_A1\t4.0\t5.0\n")
        n_rows, n_cols = merge_ko_predicted_tables(bac_p, arc_p, out_p)
        df_m = pd.read_csv(out_p, sep="\t").set_index("sequence")
        expected_m = pd.DataFrame(
            {
                "ko:K00001": [0.0, 1.0, 0.0],
                "ko:K00002": [4.0, 2.0, 3.0],
                "ko:K00099": [5.0, 0.0, 0.0],
            },
            index=["ASV_A1", "ASV_B1", "ASV_B2"],
        )
        no_nan = not df_m.isna().any().any()
        diff_m = _max_abs_diff_nan_aware(
            df_m.loc[expected_m.index, expected_m.columns].to_numpy(),
            expected_m.to_numpy(),
        )
        results["stage1_dual_domain_ko_merge"] = {
            "synthetic_diff": diff_m if (no_nan and n_rows == 3 and n_cols == 3) else float("inf"),
            "tolerance": 1e-12,
            "notes": f"rows={n_rows}, cols={n_cols}, zero_fill_no_nan={no_nan}",
        }

    # ------------------------------------------------------------------
    # 4. Marker normalization + unstratified KO (gen_ko_abun.py)
    # ------------------------------------------------------------------
    _check_sig(
        run_metagenome_pipeline,
        ["table_path", "marker_path", "ko_predicted_path", "output_dir", "max_nsti"],
    )
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        counts_df = pd.DataFrame(
            {
                "ASV_ID": ["ASV1", "ASV2", "ASV_HIGH_NSTI", "ASV_ZERO_MARKER"],
                "S1": [10.0, 30.0, 100.0, 5.0],
                "S2": [0.0, 15.0, 50.0, 0.0],
            }
        )
        marker_df = pd.DataFrame(
            {
                "ASV_ID": ["ASV1", "ASV2", "ASV_HIGH_NSTI", "ASV_ZERO_MARKER"],
                "16S_rRNA_Count": [2.0, 3.0, 1.0, 0.0],
                "metadata_NSTI": [0.1, 0.5, 2.5, 0.2],
            }
        )
        ko_df = pd.DataFrame(
            {
                "ASV_ID": ["ASV1", "ASV2", "ASV_HIGH_NSTI", "ASV_ZERO_MARKER"],
                "ko:K02584": [2.0, 1.0, 9.0, 0.0],
                "ko:K02585": [0.0, 4.0, 9.0, 1.0],
            }
        )
        t_path = tdp / "table.tsv"
        m_path = tdp / "marker.tsv.gz"
        k_path = tdp / "ko.tsv.gz"
        counts_df.to_csv(t_path, sep="\t", index=False)
        marker_df.to_csv(m_path, sep="\t", index=False, compression="gzip")
        ko_df.to_csv(k_path, sep="\t", index=False, compression="gzip")

        out = run_metagenome_pipeline(
            table_path=t_path,
            marker_path=m_path,
            ko_predicted_path=k_path,
            output_dir=tdp / "out",
            max_nsti=1.7,
        )
        pg_norm = pd.read_csv(out["seqtab_norm"], sep="\t").rename(columns={"normalized": "ASV_ID"})
        pg_ko = pd.read_csv(out["pred_metagenome_unstrat"], sep="\t")
        or_norm, or_ko = oracle_gen_ko_abun(counts_df, marker_df, ko_df, max_nsti=1.7)

        pg_norm_s = pg_norm.set_index("ASV_ID").loc[or_norm["ASV_ID"], ["S1", "S2"]].to_numpy()
        or_norm_s = or_norm.set_index("ASV_ID")[["S1", "S2"]].to_numpy()
        pg_ko_s = pg_ko.set_index("function").loc[or_ko["function"], ["S1", "S2"]].to_numpy()
        or_ko_s = or_ko.set_index("function")[["S1", "S2"]].to_numpy()

        # Verify zero marker produced inf (S1) and NaN (S2), never coerced 0 -> 1
        zm_s1 = float(pg_norm.set_index("ASV_ID").loc["ASV_ZERO_MARKER", "S1"])
        zm_s2 = float(pg_norm.set_index("ASV_ID").loc["ASV_ZERO_MARKER", "S2"])
        zm_ok = math.isinf(zm_s1) and math.isnan(zm_s2)

        diff_ko = max(
            _max_abs_diff_nan_aware(pg_norm_s, or_norm_s),
            _max_abs_diff_nan_aware(pg_ko_s, or_ko_s),
        )
        results["stage1_gen_ko_abun_and_zero_marker"] = {
            "synthetic_diff": diff_ko if zm_ok else float("inf"),
            "tolerance": 1e-12,
            "notes": f"zero_marker_inf_nan_ok={zm_ok}, NSTI>1.7 excluded",
        }

    # ------------------------------------------------------------------
    # 5. PGPT unstrat vs strat conservation (many-to-many + Unclassified)
    # ------------------------------------------------------------------
    _check_sig(prepare_asv_abundances, ["ftable", "tax_level", "sample_cols", "keep_unclassified"])
    _check_sig(
        collapse_ko_to_pgpt_by_asv,
        ["ko_predicted", "tax_map", "pathways", "tax_level", "pgpt_level"],
    )
    _check_sig(
        join_and_calculate_batched,
        ["asv_abun", "asv_pgpt", "output_path", "tax_level", "pgpt_level"],
    )
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        norm_df = pd.DataFrame(
            {
                "ASV_ID": ["A1", "A2", "A3"],
                "S1": [4.5, 2.0, 1.5],
                "S2": [0.0, 3.5, 2.5],
            }
        )
        ko_df = pd.DataFrame(
            {
                "ASV_ID": ["A1", "A2", "A3"],
                "ko:K02584": [2.0, 0.0, 1.0],
                "ko:K02585": [1.0, 3.0, 0.5],
            }
        )
        # Many-to-many: ko:K02584 maps to TWO distinct Lv3 traits + duplicate pair
        pathways_pairs = [
            ("ko:K02584", "TRAIT_X"),
            ("ko:K02584", "TRAIT_Y"),
            ("ko:K02584", "TRAIT_X"),  # duplicate pair
            ("ko:K02585", "TRAIT_X"),
        ]
        tax_map = {"A1": "Bacillaceae", "A2": None, "A3": "Bacillaceae"}

        or_unstrat, or_strat = oracle_pgpt_unstrat_and_strat(
            norm_df=norm_df,
            ko_df=ko_df,
            tax_map=tax_map,
            pathways_pairs=pathways_pairs,
            tax_level="Family",
            pgpt_level="Lv3",
            keep_unclassified=True,
        )

        # Run PGPTracker stratified functions with the exact same many-to-many pathways
        ftable_pl = pl.DataFrame(
            {
                "OTU/ASV_ID": ["A1", "A2", "A3"],
                "Family": ["Bacillaceae", None, "Bacillaceae"],
                "S1": [4.5, 2.0, 1.5],
                "S2": [0.0, 3.5, 2.5],
            }
        )
        ko_pl = pl.DataFrame(
            {
                "sequence": ["A1", "A2", "A3"],
                "ko:K02584": [2.0, 0.0, 1.0],
                "ko:K02585": [1.0, 3.0, 0.5],
            }
        )
        pw_pl = pl.DataFrame(
            {
                "KO": [p[0] for p in pathways_pairs],
                "Lv3": [p[1] for p in pathways_pairs],
            }
        )
        asv_abun, tax_map_pl, asv_col = prepare_asv_abundances(
            ftable_pl, "Family", ["S1", "S2"], keep_unclassified=True
        )
        asv_pgpt = collapse_ko_to_pgpt_by_asv(
            ko_pl, tax_map_pl, pw_pl, tax_level="Family", pgpt_level="Lv3"
        )
        strat_out = tdp / "family_strat.tsv"
        join_and_calculate_batched(
            asv_abun, asv_pgpt, strat_out, tax_level="Family", pgpt_level="Lv3", asv_col=asv_col
        )
        pg_strat = pd.read_csv(strat_out, sep="\t")

        # Compare stratified rows vs oracle AND verify sum_taxa(strat) == oracle_unstrat
        merged_s = or_strat.merge(
            pg_strat,
            on=["Family", "Lv3", "Sample"],
            how="outer",
            suffixes=("_or", "_pg"),
        ).fillna(0.0)
        diff_strat = _max_abs_diff_nan_aware(
            merged_s["Total_PGPT_Abundance_or"].to_numpy(),
            merged_s["Total_PGPT_Abundance_pg"].to_numpy(),
        )
        sum_by_pgpt = (
            pg_strat.groupby(["Lv3", "Sample"])["Total_PGPT_Abundance"]
            .sum()
            .unstack(fill_value=0.0)
            .reindex(index=or_unstrat["Lv3"], columns=["S1", "S2"], fill_value=0.0)
        )
        diff_cons = _max_abs_diff_nan_aware(
            sum_by_pgpt.to_numpy(),
            or_unstrat.set_index("Lv3")[["S1", "S2"]].to_numpy(),
        )
        # Also verify generate_unstratified_pgpt against oracle_unstrat
        from unittest.mock import patch as _mock_patch
        or_norm_idx = norm_df.set_index("ASV_ID")
        or_ko_idx = ko_df.set_index("ASV_ID")
        ko_unstrat_rows = []
        for ko_col in [c for c in ko_df.columns if c.startswith("ko:")]:
            row_u: Dict[str, Any] = {"function": ko_col}
            for s in ["S1", "S2"]:
                row_u[s] = float(
                    np.sum(
                        or_norm_idx[s].to_numpy(dtype=np.float64)
                        * or_ko_idx.loc[or_norm_idx.index, ko_col].to_numpy(dtype=np.float64)
                    )
                )
            ko_unstrat_rows.append(row_u)
        ko_unstrat_p = tdp / "ko_unstrat_syn.tsv.gz"
        pd.DataFrame(ko_unstrat_rows).to_csv(ko_unstrat_p, sep="\t", index=False, compression="gzip")
        pw_unique = pw_pl.unique()
        with _mock_patch(
            "pgptracker.stage1_processing.unstrat_pgpt.load_pathways_db",
            return_value=pw_unique,
        ):
            pg_unstrat_p = generate_unstratified_pgpt(ko_unstrat_p, tdp / "unstrat_syn", "Lv3")
        pg_unstrat_df = pd.read_csv(pg_unstrat_p, sep="\t").set_index("Lv3").reindex(
            index=or_unstrat["Lv3"], columns=["S1", "S2"], fill_value=0.0
        )
        diff_unstrat = _max_abs_diff_nan_aware(
            pg_unstrat_df.to_numpy(),
            or_unstrat.set_index("Lv3")[["S1", "S2"]].to_numpy(),
        )
        has_unclass = "Unclassified_Family" in set(pg_strat["Family"])
        results["stage1_pgpt_conservation_many_to_many"] = {
            "synthetic_diff": max(diff_strat, diff_cons, diff_unstrat) if has_unclass else float("inf"),
            "tolerance": 1e-10,
            "notes": (
                f"unclassified_kept={has_unclass}, mass_cons_diff={diff_cons:.2e}, "
                f"unstrat_diff={diff_unstrat:.2e}"
            ),
        }

    # ------------------------------------------------------------------
    # 6. CLR & rCLR (row-sum ~ 0, scale invariance, wide vs long parity)
    # ------------------------------------------------------------------
    _check_sig(
        apply_clr,
        ["input_path", "input_format", "output_dir", "base_name", "clr_method"],
    )
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        raw_mat = np.array(
            [
                [10.0, 0.0, 30.0, 5.0],
                [0.0, 20.0, 0.0, 80.0],
                [0.0, 0.0, 0.0, 0.0],  # all-zero row edge case
                [1.0, 2.0, 3.0, 4.0],
            ],
            dtype=np.float64,
        )
        samples = ["S1", "S2", "S3", "S4"]
        feats = ["F1", "F2", "F3", "F4"]

        # Wide D_N input
        wide_dn = pd.DataFrame(raw_mat.T, columns=samples)
        wide_dn.insert(0, "Lv3", feats)
        wide_dn_p = tdp / "wide_dn.tsv"
        wide_dn.to_csv(wide_dn_p, sep="\t", index=False)

        # Scaled Wide D_N input (scale invariance: 7.5 * X)
        wide_scaled = pd.DataFrame((7.5 * raw_mat).T, columns=samples)
        wide_scaled.insert(0, "Lv3", feats)
        wide_scaled_p = tdp / "wide_scaled.tsv"
        wide_scaled.to_csv(wide_scaled_p, sep="\t", index=False)

        # Long input (same matrix)
        long_rows = []
        for i, s in enumerate(samples):
            for j, f in enumerate(feats):
                long_rows.append({"Tax": "T1", "Lv3": f, "Sample": s, "Total_PGPT_Abundance": raw_mat[i, j]})
        long_p = tdp / "long.tsv"
        pd.DataFrame(long_rows).to_csv(long_p, sep="\t", index=False)

        max_clr_err = 0.0
        for method in ("multiplicative", "rclr"):
            or_clr = oracle_clr(raw_mat, method=method)
            out_w = apply_clr(
                wide_dn_p, "wide", tdp / f"w_{method}", "test",
                wide_orientation="D_N", wide_id_col="Lv3", clr_method=method,
            )
            out_s = apply_clr(
                wide_scaled_p, "wide", tdp / f"s_{method}", "test",
                wide_orientation="D_N", wide_id_col="Lv3", clr_method=method,
            )
            out_l = apply_clr(
                long_p, "long", tdp / f"l_{method}", "test",
                clr_method=method,
            )
            pg_w = pd.read_csv(out_w["clr_wide_N_D"], sep="\t").set_index("Sample").loc[samples, feats].to_numpy()
            pg_s = pd.read_csv(out_s["clr_wide_N_D"], sep="\t").set_index("Sample").loc[samples, feats].to_numpy()
            pg_l_df = pd.read_csv(out_l["clr_wide_N_D"], sep="\t").set_index("Sample")
            pg_l = pg_l_df.loc[samples, [f"T1|{f}" for f in feats]].to_numpy()

            err_w = _max_abs_diff_nan_aware(pg_w, or_clr)
            err_scale = _max_abs_diff_nan_aware(pg_w, pg_s)
            err_long = _max_abs_diff_nan_aware(pg_w, pg_l)
            row_sum_err = float(np.max(np.abs(np.sum(pg_w, axis=1))))
            max_clr_err = max(max_clr_err, err_w, err_scale, err_long, row_sum_err)

        results["stage2_clr_rclr_scale_and_orientation"] = {
            "synthetic_diff": max_clr_err,
            "tolerance": 1e-10,
            "notes": "multiplicative+rclr, row_sum~0, scale_inv, wide==long",
        }

    # ------------------------------------------------------------------
    # 7. Alpha (Shannon log2), Beta (Aitchison), PERMANOVA R2 + seed
    # ------------------------------------------------------------------
    _check_sig(calculate_alpha_diversity, ["df_wide_N_D_raw", "sample_id_col", "metrics"])
    _check_sig(calculate_beta_diversity, ["df_wide", "id_col", "metric"])
    _check_sig(permanova_test, ["distance_matrix", "metadata", "sample_id_col", "formula", "seed"])
    raw_div = np.array(
        [
            [10.0, 10.0, 10.0, 10.0],  # Shannon = log2(4) = 2.0 bits
            [50.0, 50.0, 0.0, 0.0],    # Shannon = log2(2) = 1.0 bits
            [100.0, 0.0, 0.0, 0.0],    # Shannon = 0.0 bits
            [5.0, 15.0, 30.0, 50.0],
            [2.0, 8.0, 40.0, 50.0],
            [40.0, 40.0, 10.0, 10.0],
        ],
        dtype=np.float64,
    )
    div_samples = [f"S{i+1}" for i in range(6)]
    div_feats = ["F1", "F2", "F3", "F4"]
    df_raw_pl = pl.DataFrame(raw_div, schema=div_feats).insert_column(0, pl.Series("Sample", div_samples))
    clr_div = oracle_clr(raw_div, method="multiplicative")
    df_clr_pl = pl.DataFrame(clr_div, schema=div_feats).insert_column(0, pl.Series("Sample", div_samples))
    # Intentionally unsorted metadata
    meta_pl = pl.DataFrame(
        {
            "Sample": ["S6", "S2", "S4", "S1", "S5", "S3"],
            "Group": ["A", "A", "B", "A", "B", "B"],
        }
    )

    alpha_pg = calculate_alpha_diversity(df_raw_pl, "Sample", ["shannon"])
    sh_pg = (
        alpha_pg.to_pandas().set_index("Sample").loc[div_samples, "Value"].to_numpy(dtype=np.float64)
    )
    sh_or = oracle_shannon_bits(raw_div)
    sh_diff = _max_abs_diff_nan_aware(sh_pg, sh_or)

    dm_pg = calculate_beta_diversity(df_clr_pl, "Sample", "aitchison")
    aligned_groups = ["A", "A", "B", "B", "B", "A"]
    dmat_or, r2_or = oracle_aitchison_and_permanova_r2(clr_div, aligned_groups)
    n_div = len(aligned_groups)
    g_div = len(set(aligned_groups))
    pseudo_f_or = (
        (r2_or / (g_div - 1.0)) / ((1.0 - r2_or) / (n_div - g_div))
        if (0.0 < r2_or < 1.0 and n_div > g_div and g_div > 1)
        else 0.0
    )
    beta_diff = _max_abs_diff_nan_aware(dm_pg.data, dmat_or)

    perm1 = permanova_test(dm_pg, meta_pl, "Sample", "~Group", seed=42)
    perm2 = permanova_test(dm_pg, meta_pl, "Sample", "~Group", seed=42)
    r2_diff = abs(perm1["r_squared"] - r2_or)
    f_or_diff = abs(perm1["test_statistic"] - pseudo_f_or)
    f_det_diff = abs(perm1["test_statistic"] - perm2["test_statistic"])
    p_det_diff = abs(perm1["p_value"] - perm2["p_value"])
    seed_det = (
        (perm1["seed"] == 42 and perm2["seed"] == 42)
        and (f_det_diff <= 1e-12)
        and (p_det_diff == 0.0)
        and (perm1["r_squared"] == perm2["r_squared"])
    )
    no_np_repr = "np.float64" not in repr(perm1) and "numpy" not in repr(perm1)
    results["stage2_diversity_shannon_aitchison_permanova"] = {
        "synthetic_diff": (
            max(sh_diff, beta_diff, r2_diff, f_or_diff, f_det_diff)
            if (seed_det and no_np_repr)
            else float("inf")
        ),
        "tolerance": 1e-12,
        "notes": (
            f"seed_det={seed_det}, p_jitter={p_det_diff:.4f}, "
            f"f_or_diff={f_or_diff:.2e}, clean_repr={no_np_repr}, R2={perm1['r_squared']:.4f}"
        ),
    }

    # ------------------------------------------------------------------
    # 8. Statistics (KW H/p/eps_sq, MWU, Cliff's delta, BH-FDR + NaN/const)
    # ------------------------------------------------------------------
    _check_sig(kruskal_wallis_test, ["df_wide_N_D", "metadata", "sample_id_col", "feature_col", "group_col", "value_col"])
    _check_sig(mann_whitney_u_test, ["df_wide_N_D", "metadata", "sample_id_col", "feature_col", "group_col", "value_col", "group_1", "group_2"])
    _check_sig(fdr_correction, ["p_values", "method", "alpha"])
    st_samples = [f"S{i+1}" for i in range(9)]
    X_st = np.array(
        [
            [1.0, 5.0, 10.0, np.nan],
            [1.0, 5.0, 12.0, 2.0],
            [2.0, 5.0, 14.0, 3.0],
            [5.0, 5.0, 20.0, 4.0],
            [5.0, 5.0, 22.0, 5.0],
            [6.0, 5.0, 24.0, 6.0],
            [9.0, 5.0, 1.0, 8.0],
            [9.0, 5.0, 2.0, 9.0],
            [10.0, 5.0, 3.0, 10.0],
        ],
        dtype=np.float64,
    )
    st_feats = ["F_ties", "F_const", "F_shift", "F_nan"]
    df_st = pl.DataFrame(X_st, schema=st_feats).insert_column(0, pl.Series("Sample", st_samples))
    # Unsorted + extra unmatched metadata sample
    meta_st = pl.DataFrame(
        {
            "Sample": ["S9", "S8", "S7", "S1", "S2", "S3", "S6", "S5", "S4", "S_EXTRA"],
            "Group": ["C", "C", "C", "A", "A", "A", "B", "B", "B", "A"],
        }
    )
    kw_pg = kruskal_wallis_test(df_st, meta_st, "Sample", "Feature", "Group", "Value")
    kw_pg = kw_pg.with_columns(fdr_correction(kw_pg["p_value"]).alias("q_value"))
    mwu_pg = mann_whitney_u_test(df_st, meta_st, "Sample", "Feature", "Group", "Value", "A", "B")
    mwu_pg = mwu_pg.with_columns(fdr_correction(mwu_pg["p_value"]).alias("q_value"))

    or_st = oracle_kruskal_mwu_cliffs_fdr(
        X_st, np.array(["A", "A", "A", "B", "B", "B", "C", "C", "C"]), "A", "B"
    )
    kw_pd = kw_pg.to_pandas().set_index("Feature").loc[st_feats]
    mwu_pd = mwu_pg.to_pandas().set_index("Feature").loc[st_feats]

    st_diff = max(
        _max_abs_diff_nan_aware(kw_pd["test_statistic"].to_numpy(), or_st["kw_h"]),
        _max_abs_diff_nan_aware(kw_pd["p_value"].to_numpy(), or_st["kw_p"]),
        _max_abs_diff_nan_aware(kw_pd["epsilon_sq"].to_numpy(), or_st["kw_e"]),
        _max_abs_diff_nan_aware(kw_pd["q_value"].to_numpy(), or_st["kw_q"]),
        _max_abs_diff_nan_aware(mwu_pd["test_statistic"].to_numpy(), or_st["mwu_u"]),
        _max_abs_diff_nan_aware(mwu_pd["p_value"].to_numpy(), or_st["mwu_p"]),
        _max_abs_diff_nan_aware(mwu_pd["cliffs_delta"].to_numpy(), or_st["cliffs_delta"]),
        _max_abs_diff_nan_aware(mwu_pd["q_value"].to_numpy(), or_st["mwu_q"]),
    )
    bounds_ok = bool(
        np.all((kw_pd["epsilon_sq"].dropna() >= 0.0) & (kw_pd["epsilon_sq"].dropna() <= 1.0))
        and np.all((mwu_pd["cliffs_delta"].dropna() >= -1.0) & (mwu_pd["cliffs_delta"].dropna() <= 1.0))
    )
    results["stage2_stats_kw_mwu_cliffs_fdr"] = {
        "synthetic_diff": st_diff if bounds_ok else float("inf"),
        "tolerance": 1e-12,
        "notes": f"ties+const+NaN+unsorted_meta, bounds_ok={bounds_ok}",
    }

    # ------------------------------------------------------------------
    # 9. ML prefilter, unsorted/partial alignment & singleton CV drop
    # ------------------------------------------------------------------
    _check_sig(
        unsupervised_feature_prefilter,
        ["df_wide_N_D_clr", "sample_id_col", "df_wide_N_D_raw", "min_prevalence", "min_variance", "max_features"],
    )
    _check_sig(evaluate_cv_metrics, ["df_wide_N_D_clr", "metadata", "sample_id_col", "target_col", "analysis_type"])
    rng = np.random.default_rng(123)
    ml_samples = [f"M{i+1}" for i in range(11)]
    raw_ml = np.column_stack(
        [
            rng.uniform(1.0, 20.0, size=11),               # high prev, high var
            np.array([1.0] + [0.0] * 10),                  # low prev (< 0.2)
            np.full(11, 5.0),                              # constant (var == 0)
            rng.uniform(5.0, 10.0, size=11),               # high prev, medium var
        ]
    )
    clr_ml = oracle_clr(raw_ml, method="multiplicative")
    ml_feats = ["F_hi", "F_rare", "F_const", "F_med"]
    df_raw_ml = pl.DataFrame(raw_ml, schema=ml_feats).insert_column(0, pl.Series("Sample", ml_samples))
    df_clr_ml = pl.DataFrame(clr_ml, schema=ml_feats).insert_column(0, pl.Series("Sample", ml_samples))

    _, kept_pg = unsupervised_feature_prefilter(
        df_clr_ml, "Sample", df_wide_N_D_raw=df_raw_ml,
        min_prevalence=0.2, min_variance=1e-6, max_features=2,
    )
    kept_or = oracle_unsupervised_prefilter(
        raw_ml, clr_ml, ml_feats, min_prevalence=0.2, min_variance=1e-6, max_features=2
    )
    # Unsorted metadata with singleton class ("SINGLE") and an extra sample ("M99")
    meta_ml = pl.DataFrame(
        {
            "Sample": ["M11", "M10", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M99"],
            "Target": ["SINGLE", "B", "A", "A", "A", "A", "A", "B", "B", "B", "B", "A"],
        }
    )
    X_al, y_al, _, tmap = _prepare_ml_data(df_clr_ml, meta_ml, "Sample", "Target", "classification")
    # Verify exact row-to-label alignment regardless of Polars inner-join row order
    true_label_by_sample = dict(zip(meta_ml["Sample"].to_list(), meta_ml["Target"].to_list()))
    expected_pairs = {
        (tuple(np.round(clr_ml[idx], 12)), true_label_by_sample[s])
        for idx, s in enumerate(ml_samples)
    }
    actual_pairs = {
        (tuple(np.round(X_al[i], 12)), tmap[int(y_al[i])])
        for i in range(X_al.shape[0])
    }
    align_ok = (X_al.shape == (11, 4)) and (actual_pairs == expected_pairs)

    cv_res = evaluate_cv_metrics(
        df_clr_ml, meta_ml, "Sample", "Target", "classification",
        n_splits=3, random_state=42, n_jobs=1, ml_screen="supervised", max_features=2,
    )
    singleton_dropped = "SINGLE" in cv_res.get("dropped_singleton_classes", {})
    cv_ok = cv_res.get("status") == "ok" and singleton_dropped and cv_res.get("n_samples_evaluated") == 10
    prefilter_ok = kept_pg == kept_or
    results["stage2_ml_alignment_prefilter_and_cv"] = {
        "synthetic_diff": 0.0 if (prefilter_ok and align_ok and cv_ok) else float("inf"),
        "tolerance": 0.0,
        "notes": f"prefilter_ok={prefilter_ok}, align_ok={align_ok}, singleton_cv_ok={cv_ok}",
    }

    # ------------------------------------------------------------------
    # 10. Taxonomy NativeNB: sparse vs dense, mixed-depth prefix, orientation
    # ------------------------------------------------------------------
    from sklearn.feature_extraction.text import HashingVectorizer
    from pgptracker.taxonomy.native_nb import (
        NativeNBClassifier,
        _TaxonNode,
        _write_native_cache_from_arrays,
        reverse_complement_dna,
    )

    _check_sig(_write_native_cache_from_arrays, ["feature_log_prob", "class_log_prior", "classes", "cache_dir"])
    classes_nb = [
        "d__Archaea;p__Eury;c__Meth",
        "d__Bacteria;p__A",
        "d__Bacteria;p__A;c__B",
        "d__Bacteria;p__A;c__C",
    ]
    tree_nb = _TaxonNode.create_tree(classes_nb, separator=";")
    bounds_ok_nb = tree_nb.children["d__Bacteria"].children["p__A"].slice_bounds == (1, 4)

    n_feats_nb = 64
    vec_params_nb = {
        "analyzer": "char_wb",
        "ngram_range": (4, 4),
        "n_features": n_feats_nb,
        "alternate_sign": False,
        "norm": None,
        "lowercase": False,
    }
    vec_nb = HashingVectorizer(**vec_params_nb)
    rng_nb = np.random.default_rng(77)
    flp = np.log(rng_nb.dirichlet(np.ones(n_feats_nb) * 0.5, size=len(classes_nb)))
    # Make class 2 strongly prefer ACGTACGTACGT and class 0 prefer TTTTTTTTGGGG
    x_fwd = vec_nb.transform(["ACGTACGTACGTACGT"]).toarray()[0]
    x_rc_pref = vec_nb.transform([reverse_complement_dna("CCCCCCCCAAAAAAAA")]).toarray()[0]
    flp[2] = np.where(x_fwd > 0, -0.5, -10.0)
    flp[2] -= np.log(np.exp(flp[2]).sum())
    flp[0] = np.where(x_rc_pref > 0, -0.5, -10.0)
    flp[0] -= np.log(np.exp(flp[0]).sum())
    clp = np.zeros(len(classes_nb), dtype=np.float64)

    seqs_nb = ["ACGTACGTACGTACGT", "TTTTTTTTGGGGGGGG"]
    X_nb = vec_nb.transform(seqs_nb).toarray()
    or_preds, _ = oracle_naive_bayes_predict(X_nb, flp, clp, classes_nb, confidence=0.7)

    nb_diff = 0.0
    orient_ok = False
    perm_ok = False
    with tempfile.TemporaryDirectory() as td:
        for mode_name, thr in [("sparse", 1.0), ("dense", 0.0)]:
            cdir = Path(td) / f"nb_{mode_name}"
            _write_native_cache_from_arrays(
                feature_log_prob=flp,
                class_log_prior=clp,
                classes=classes_nb,
                vectorizer_params=vec_params_nb,
                source_qza_sha256="0" * 64,
                source_qza_bytes=1,
                source_sklearn_version="1.5.0",
                cache_dir=cdir,
                sparse_threshold=thr,
            )
            with NativeNBClassifier(cdir) as clf:
                pg_preds = clf.predict_sequences(seqs_nb, confidence=0.7)
                for (pt, pc), (ot, oc) in zip(pg_preds, or_preds):
                    if pt != ot:
                        nb_diff = float("inf")
                    nb_diff = max(nb_diff, abs(pc - oc))

                # read_orientation="both": RC-only read should pick RC over Unassigned fwd
                both_res = clf.classify_records(
                    ["r1", "r2"],
                    ["ACGTACGTACGTACGT", "CCCCCCCCAAAAAAAA"],
                    confidence=0.7,
                    read_orientation="both",
                )
                both_dis = clf.classify_records(
                    ["r2"],
                    ["CCCCCCCCAAAAAAAA"],
                    confidence="disable",
                    read_orientation="both",
                )
                orient_ok = (
                    both_res[0][1] == "d__Bacteria;p__A;c__B"
                    and both_res[1][1].startswith("d__Archaea")
                    and both_dis[0][1] == "d__Archaea;p__Eury;c__Meth"
                )
                # Permutation invariance
                p1 = clf.predict_sequences(seqs_nb, confidence=0.7)
                p2 = clf.predict_sequences(list(reversed(seqs_nb)), confidence=0.7)
                perm_ok = p1[0] == p2[1] and p1[1] == p2[0]

    results["taxonomy_native_nb_sparse_dense_prefix_and_orientation"] = {
        "synthetic_diff": nb_diff if (bounds_ok_nb and orient_ok and perm_ok) else float("inf"),
        "tolerance": 1e-12,
        "notes": f"bounds_ok={bounds_ok_nb}, orient_ok={orient_ok}, perm_ok={perm_ok}",
    }

    # ------------------------------------------------------------------
    # 11. Inference: unary-node invariance, jplace NaN, Stockholm RF, domain routing
    # ------------------------------------------------------------------
    from pgptracker.inference.backend_phylo16s import DomainCandidate, select_asv_domains
    from pgptracker.inference.epa_placement import _select_best_row
    from pgptracker.inference.hmmalign_runner import parse_stockholm_queries_streaming

    _check_sig(select_asv_domains, ["all_input_ids", "bac_candidates", "arc_candidates", "bac_aligned_ids", "arc_aligned_ids"])
    # Unary-node split invariance on NSTI & PIC
    t_plain = parse_newick("(A:0.3,B:0.7):0.0;")
    t_unary = parse_newick("((A:0.1):0.2,(B:0.4):0.3):0.0;")
    nsti_p = compute_nsti(t_plain, reference_labels=["A"], query_labels=["B"])
    nsti_u = compute_nsti(t_unary, reference_labels=["A"], query_labels=["B"])
    pic_p = predict_pic_chunk(
        tree=t_plain,
        ref_node_indices=[t_plain.tip_label_to_node["A"]],
        ref_values=np.array([[2.0]], dtype=np.float64),
        target_node_indices=[t_plain.tip_label_to_node["B"]],
        min_edge_length=1e-5,
    )
    pic_u = predict_pic_chunk(
        tree=t_unary,
        ref_node_indices=[t_unary.tip_label_to_node["A"]],
        ref_values=np.array([[2.0]], dtype=np.float64),
        target_node_indices=[t_unary.tip_label_to_node["B"]],
        min_edge_length=1e-5,
    )
    unary_diff = max(
        float(np.max(np.abs(nsti_p.nsti - nsti_u.nsti))),
        float(np.max(np.abs(pic_p - pic_u))),
    )

    # jplace selector with NaN first row
    jrows = [[10, -50.0, 0.2], [5, float("nan"), 0.5], [12, -50.0, 0.8]]
    # Put NaN at index 0 to test NaN-first trap
    jrows_nan0 = [[5, float("nan"), 0.5], [10, -50.0, 0.2], [12, -50.0, 0.8]]
    j_ok = _select_best_row(jrows_nan0, edge_col=0, lik_col=1) == oracle_jplace_select_best(
        jrows_nan0, edge_col=0, lik_col=1
    )

    # Stockholm #=GC RF=='x' projection
    with tempfile.TemporaryDirectory() as td:
        sto_p = Path(td) / "aln.sto"
        sto_p.write_text(
            "# STOCKHOLM 1.0\n"
            "ref1      AC-GT\n"
            "q1        AaCGT\n"
            "#=GC RF   x.xxx\n"
            "//\n",
            encoding="utf-8",
        )
        kept_sto, poor_sto, _ = parse_stockholm_queries_streaming(
            sto_p, {"q1": 4}, alignment_columns=6, ref_match_cols=np.array([0, 2, 3, 5]), min_align=0.8
        )
        sto_ok = (
            not poor_sto
            and kept_sto["q1"] == oracle_project_sto_seq("AaCGT", "x.xxx", 6, np.array([0, 2, 3, 5]))
        )

    # Dual-domain routing
    bac_c = {
        "A1": DomainCandidate(sequence="A1", domain="bacteria", nsti=0.1, lwr=0.9, edge_num=1),
        "A2": DomainCandidate(sequence="A2", domain="bacteria", nsti=0.2, lwr=0.5, edge_num=2),
    }
    arc_c = {
        "A1": DomainCandidate(sequence="A1", domain="archaea", nsti=0.3, lwr=0.95, edge_num=3),
        "A2": DomainCandidate(sequence="A2", domain="archaea", nsti=0.2, lwr=0.8, edge_num=4),
    }
    _, _, recs_dom = select_asv_domains(["A1", "A2"], bac_c, arc_c, {"A1", "A2"}, {"A1", "A2"})
    or_dom = oracle_select_asv_domains(["A1", "A2"], {"A1": (0.1, 0.9), "A2": (0.2, 0.5)}, {"A1": (0.3, 0.95), "A2": (0.2, 0.8)})
    dom_ok = all(r.domain == or_dom[r.sequence] for r in recs_dom)

    results["inference_unary_jplace_hmm_and_domain_routing"] = {
        "synthetic_diff": unary_diff if (j_ok and sto_ok and dom_ok) else float("inf"),
        "tolerance": 1e-12,
        "notes": f"jplace_ok={j_ok}, sto_ok={sto_ok}, domain_ok={dom_ok}",
    }

    # ------------------------------------------------------------------
    # 12. Fetch: sizing, SINGLE _2 role, assay classification, SisGen, reserved cols, max_samples=0, local-dir dedup
    # ------------------------------------------------------------------
    from pgptracker.fetch.auditor import audit_bioproject, classify_run
    from pgptracker.fetch.ena_client import _infer_fastq_role
    from pgptracker.fetch.formatter import build_local_dir_manifest, filter_runs

    _check_sig(audit_bioproject, ["accession", "ena_runs", "ncbi_metadata", "output_dir"])
    role_ok = _infer_fastq_role("Sample_2.fastq.gz", 0, 1, "SINGLE") == "single"
    cls_16s, _ = classify_run({"library_strategy": "AMPLICON", "experiment_title": "16S V4"}, {}, {}, ())
    cls_wgs, _ = classify_run({"library_strategy": "WGS", "experiment_title": "shotgun"}, {}, {}, ())
    cls_ok = (cls_16s == "16S_AMPLICON") and (cls_wgs == "WGS")

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ena_mock = [
            {
                "run_accession": "ERR1",
                "sample_accession": "SAMN1",
                "experiment_accession": "ERX1",
                "library_strategy": "AMPLICON",
                "library_source": "METAGENOMIC",
                "library_selection": "PCR",
                "library_layout": "SINGLE",
                "fastq_count": 1,
                "needs_sra_tools_fallback": False,
                "has_anomalous_fastq_count": False,
                "fastq_files": [{"url": "https://example.org/ERR1.fastq.gz", "md5": "abc"}],
                "scientific_name": "soil metagenome",
                "study_title": "Rhizosphere microbiome from Brazil",
                "total_fastq_bytes": 1024 ** 3,
            }
        ]
        bs_mock = {"SAMN1": {"sample_accession": "EVIL_OVERWRITE", "#SampleID": "EVIL", "env": "soil"}}
        audit_dir = tdp / "audit"
        audit_res = audit_bioproject(
            "PRJNA_TEST",
            ena_mock,
            {"biosamples": bs_mock, "bioproject": {"title": "Soil"}, "sra_runs": {}},
            audit_dir,
        )
        rep = audit_res["report"]
        meta_txt = (audit_dir / "metadata_clean.tsv").read_text(encoding="utf-8")
        meta_lines = [ln.split("\t") for ln in meta_txt.strip().splitlines()]
        hdr = meta_lines[0]
        row1 = dict(zip(hdr, meta_lines[1]))
        audit_ok = (
            rep["sisgen_review_required"] is True
            and rep["estimated_gb"] == 1.0
            and row1["#SampleID"] == "ERR1"
            and row1["sample_accession"] == "SAMN1"
            and row1.get("biosample_sample_accession") == "EVIL_OVERWRITE"
        )

        filter_zero_ok = filter_runs(audit_res["enriched_runs"], max_samples=0) == []

        fdir = tdp / "local_fastqs"
        fdir.mkdir()
        for fn in ["S1_R1.fastq.gz", "S1_R2.fastq.gz", "S1.fastq.gz"]:
            (fdir / fn).write_bytes(b"")
        local_out = tdp / "local_out"
        build_local_dir_manifest(fdir, local_out)
        m_lines = (local_out / "pgptracker_manifest.tsv").read_text(encoding="utf-8").strip().splitlines()
        local_dedup_ok = len(m_lines) == 2  # header + 1 row for S1

    results["fetch_audit_sizing_sisgen_and_manifest_invariants"] = {
        "synthetic_diff": 0.0 if (role_ok and cls_ok and audit_ok and filter_zero_ok and local_dedup_ok) else float("inf"),
        "tolerance": 0.0,
        "notes": f"role={role_ok}, cls={cls_ok}, audit={audit_ok}, filter0={filter_zero_ok}, dedup={local_dedup_ok}",
    }

    return results


def _run_real_slice_suite(slice_dir: Optional[Path]) -> Dict[str, Optional[float]]:
    """
    Run tiny real-data slice checks (10 samples x 50 ASVs) if local validation
    intermediates exist under ``slice_dir``. Returns ``None`` for skipped steps.
    """
    out: Dict[str, Optional[float]] = {}
    if slice_dir is None or not slice_dir.exists():
        return out

    ko_path = slice_dir / "picrust2_intermediates" / "KO_predicted.tsv.gz"
    marker_path = slice_dir / "picrust2_intermediates" / "marker_nsti_predicted.tsv.gz"
    merged_path = slice_dir / "merged" / "norm_wt_feature_table.tsv"
    if not (ko_path.is_file() and marker_path.is_file() and merged_path.is_file()):
        return out

    import polars as pl
    from pgptracker.stage1_processing.gen_ko_abun import run_metagenome_pipeline
    from pgptracker.stage1_processing.strat_pgpt import (
        collapse_ko_to_pgpt_by_asv,
        join_and_calculate_batched,
        prepare_asv_abundances,
    )
    from pgptracker.stage1_processing.unstrat_pgpt import (
        generate_unstratified_pgpt,
        load_pathways_db,
    )
    from pgptracker.stage2_analysis.clr_normalize import apply_clr
    from pgptracker.stage2_analysis.diversity import (
        calculate_alpha_diversity,
        calculate_beta_diversity,
    )

    # Extract 10 samples x 50 ASVs from real merged table
    df_merged = pl.read_csv(merged_path, separator="\t", n_rows=50)
    tax_cols = {"Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species"}
    asv_col = df_merged.columns[0]
    sample_cols = [c for c in df_merged.columns if c != asv_col and c not in tax_cols][:10]
    asv_ids = df_merged.get_column(asv_col).cast(pl.String).to_list()
    asv_set = set(asv_ids)

    # Read matching rows from marker and KO files
    df_marker_all = pd.read_csv(marker_path, sep="\t")
    m_id_col = df_marker_all.columns[0]
    df_marker = df_marker_all[df_marker_all[m_id_col].astype(str).isin(asv_set)].copy()
    df_marker = df_marker.rename(columns={m_id_col: "ASV_ID"})

    ko_rows: List[str] = []
    with gzip.open(ko_path, "rt", encoding="utf-8") as fh:
        ko_header = fh.readline()
        for line in fh:
            if line.split("\t", 1)[0] in asv_set:
                ko_rows.append(line)
                if len(ko_rows) == len(asv_set):
                    break
    if not ko_rows or df_marker.empty:
        return out

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ko_slice_p = tdp / "ko_slice.tsv.gz"
        with gzip.open(ko_slice_p, "wt", encoding="utf-8") as fh:
            fh.write(ko_header)
            fh.writelines(ko_rows)
        df_ko = pd.read_csv(ko_slice_p, sep="\t")
        k_id_col = df_ko.columns[0]
        df_ko = df_ko.rename(columns={k_id_col: "ASV_ID"})

        # Reconstruct synthetic raw counts from norm * marker so gen_ko_abun runs end-to-end
        df_norm_pd = df_merged.select([asv_col] + sample_cols).to_pandas().rename(columns={asv_col: "ASV_ID"})
        m_map = df_marker.set_index("ASV_ID")["16S_rRNA_Count"].to_dict()
        df_counts = df_norm_pd.copy()
        for s in sample_cols:
            df_counts[s] = [
                round(float(v) * max(float(m_map.get(a, 1.0)), 1.0), 4)
                for a, v in zip(df_counts["ASV_ID"], df_counts[s])
            ]

        c_p = tdp / "counts.tsv"
        m_p = tdp / "marker.tsv.gz"
        df_counts.to_csv(c_p, sep="\t", index=False)
        df_marker.to_csv(m_p, sep="\t", index=False, compression="gzip")

        pg_out = run_metagenome_pipeline(
            table_path=c_p,
            marker_path=m_p,
            ko_predicted_path=ko_slice_p,
            output_dir=tdp / "gen_ko",
            max_nsti=1.7,
        )
        pg_ko = pd.read_csv(pg_out["pred_metagenome_unstrat"], sep="\t")
        or_norm, or_ko = oracle_gen_ko_abun(df_counts, df_marker, df_ko, max_nsti=1.7)
        pg_ko_aligned = pg_ko.set_index("function").loc[or_ko["function"], sample_cols].to_numpy()
        out["stage1_gen_ko_abun_and_zero_marker"] = _max_abs_diff_nan_aware(
            pg_ko_aligned, or_ko.set_index("function")[sample_cols].to_numpy()
        )

        # PGPT unstrat vs strat conservation on real slice
        unstrat_pgpt_p = generate_unstratified_pgpt(
            pg_out["pred_metagenome_unstrat"], tdp / "unstrat_pgpt", "Lv3"
        )
        pg_unstrat = pd.read_csv(unstrat_pgpt_p, sep="\t")
        # Build norm table with Family column from real merged slice
        pg_norm_df = pl.read_csv(pg_out["seqtab_norm"], separator="\t").rename({"normalized": asv_col})
        ftable_slice = pg_norm_df.join(
            df_merged.select([asv_col, "Family"]), on=asv_col, how="left"
        )
        pw_df = load_pathways_db("Lv3")
        asv_abun, tmap_pl, acol = prepare_asv_abundances(
            ftable_slice, "Family", sample_cols, keep_unclassified=True
        )
        asv_pgpt = collapse_ko_to_pgpt_by_asv(
            ko_slice_p, tmap_pl, pw_df, tax_level="Family", pgpt_level="Lv3"
        )
        strat_p = tdp / "strat_pgpt.tsv"
        join_and_calculate_batched(
            asv_abun, asv_pgpt, strat_p, tax_level="Family", pgpt_level="Lv3", asv_col=acol
        )
        pg_strat = pd.read_csv(strat_p, sep="\t")
        strat_sum = (
            pg_strat.groupby(["Lv3", "Sample"])["Total_PGPT_Abundance"]
            .sum()
            .unstack(fill_value=0.0)
            .reindex(index=pg_unstrat["Lv3"], columns=sample_cols, fill_value=0.0)
        )
        out["stage1_pgpt_conservation_many_to_many"] = _max_abs_diff_nan_aware(
            strat_sum.to_numpy(), pg_unstrat.set_index("Lv3")[sample_cols].to_numpy()
        )

        # Stage 2 CLR & Diversity on real unstratified PGPT slice
        clr_res = apply_clr(
            unstrat_pgpt_p, "wide", tdp / "clr", "real",
            wide_orientation="D_N", wide_id_col="Lv3", clr_method="multiplicative",
        )
        pg_clr_df = pd.read_csv(clr_res["clr_wide_N_D"], sep="\t").set_index("Sample").loc[sample_cols]
        pg_raw_df = pd.read_csv(clr_res["raw_wide_N_D"], sep="\t").set_index("Sample").loc[sample_cols]
        or_clr = oracle_clr(pg_raw_df.to_numpy(dtype=np.float64), method="multiplicative")
        out["stage2_clr_rclr_scale_and_orientation"] = _max_abs_diff_nan_aware(
            pg_clr_df.to_numpy(dtype=np.float64), or_clr
        )

        alpha_pg = calculate_alpha_diversity(
            pl.read_csv(clr_res["raw_wide_N_D"], separator="\t"), "Sample", ["shannon"]
        )
        sh_pg = alpha_pg.to_pandas().set_index("Sample").loc[sample_cols, "Value"].to_numpy(dtype=np.float64)
        sh_or = oracle_shannon_bits(pg_raw_df.to_numpy(dtype=np.float64))
        dm_pg = calculate_beta_diversity(
            pl.read_csv(clr_res["clr_wide_N_D"], separator="\t"), "Sample", "aitchison"
        )
        dm_pg_aligned = dm_pg.filter(sample_cols).data
        dmat_or, _ = oracle_aitchison_and_permanova_r2(or_clr, ["G1"] * len(sample_cols))
        out["stage2_diversity_shannon_aitchison_permanova"] = max(
            _max_abs_diff_nan_aware(sh_pg, sh_or),
            _max_abs_diff_nan_aware(dm_pg_aligned, dmat_or),
        )

    return out


def _print_table(rows: List[Dict[str, Any]]) -> None:
    headers = ["Step", "Synthetic max_abs_diff", "Real Slice max_abs_diff", "Tolerance", "Status"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        syn_s = f"{r['synthetic_diff']:.3e}" if np.isfinite(r["synthetic_diff"]) else "INF"
        real_v = r["real_slice_diff"]
        if real_v is None:
            real_s = "SKIPPED (not local)"
        else:
            real_s = f"{real_v:.3e}" if np.isfinite(real_v) else "INF"
        tol_s = f"{r['tolerance']:.1e}"
        lines.append(f"| `{r['step']}` | {syn_s} | {real_s} | {tol_s} | {r['status']} |")
    print("\n".join(lines))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independent clean-room mathematical and logic audit oracle for PGPTracker."
    )
    parser.add_argument(
        "--slice-dir",
        type=Path,
        default=None,
        help="Optional directory with real Stage 1 intermediates (10x50 slice). "
        "Defaults to validation_v16/emp/stage1 if present.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any parity tolerance fails.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write JSON parity report.",
    )
    args = parser.parse_args(argv)

    default_slice = Path("validation_v16/emp/stage1")
    slice_dir = args.slice_dir if args.slice_dir is not None else (
        default_slice if default_slice.exists() else None
    )

    syn_results = _run_synthetic_suite()
    real_results = _run_real_slice_suite(slice_dir)

    rows: List[Dict[str, Any]] = []
    any_fail = False
    for step, info in syn_results.items():
        syn_diff = float(info["synthetic_diff"])
        tol = float(info["tolerance"])
        real_diff = real_results.get(step)
        syn_ok = np.isfinite(syn_diff) and (syn_diff <= tol)
        real_ok = (real_diff is None) or (np.isfinite(real_diff) and real_diff <= tol)
        passed = syn_ok and real_ok
        if not passed:
            any_fail = True
        rows.append(
            {
                "step": step,
                "synthetic_diff": syn_diff,
                "real_slice_diff": real_diff,
                "tolerance": tol,
                "status": "PASS" if passed else "FAIL",
                "notes": info.get("notes", ""),
            }
        )

    _print_table(rows)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    if args.strict and any_fail:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
