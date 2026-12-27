"""
Unit and mathematical invariant tests for clean-room Newick parsing,
2-pass O(|V|) NSTI (with prefix/suffix polytomy propagation), and
2-pass O(|V|) weighted PIC HSP engine (Felsenstein 1985; Louca & Doebeli 2018).
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Dict, List

import numpy as np
import polars as pl
import pytest

from pgptracker.inference.hsp_native import (
    DEFAULT_MIN_EDGE_LENGTH,
    compute_nsti,
    precompute_pic_structure,
    predict_pic_chunk,
    run_ko_hsp_streaming,
    run_marker_and_nsti_hsp,
)
from pgptracker.inference.tree_io import FlatTree, count_newick_tips_str, parse_newick


def _independent_louca_pic_oracle(
    tree: FlatTree,
    ref_values_by_node: Dict[int, float],
    min_edge_length: float = DEFAULT_MIN_EDGE_LENGTH,
) -> np.ndarray:
    """
    Independent scalar reference implementation of Louca & Doebeli (2018)
    weighted PIC (post-order on induced observed subtree + pre-order top-down
    inheritance) for cross-checking the level-vectorized NumPy engine.
    """
    n = tree.n_nodes
    d = [
        float(min_edge_length) if tree.edge_length[u] <= 0.0 else float(tree.edge_length[u])
        for u in range(n)
    ]
    d[tree.root] = 0.0

    has_obs = [False] * n
    resolved = [False] * n
    state = [float("nan")] * n
    eff_len = [0.0] * n

    for nid, val in ref_values_by_node.items():
        has_obs[nid] = True
        resolved[nid] = True
        state[nid] = float(val)
        eff_len[nid] = d[nid]

    for u_val in tree.postorder:
        u = int(u_val)
        obs_c = [int(c) for c in tree.children_of(u) if has_obs[int(c)]]
        if not obs_c:
            continue
        has_obs[u] = True
        if len(obs_c) == 1:
            c0 = obs_c[0]
            state[u] = state[c0]
            eff_len[u] = eff_len[c0] + d[u]
            if u == tree.root:
                resolved[u] = True
        else:
            w_sum = sum(1.0 / eff_len[c] for c in obs_c)
            state[u] = sum((1.0 / eff_len[c]) * state[c] for c in obs_c) / w_sum
            eff_len[u] = (1.0 / w_sum) + d[u]
            resolved[u] = True

    for u_val in tree.preorder:
        u = int(u_val)
        if not resolved[u]:
            p = int(tree.parent[u])
            if p >= 0:
                state[u] = state[p]

    return np.asarray(state, dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Newick parsing & iterative safety
# ---------------------------------------------------------------------------

def test_parse_newick_quoted_comments_and_negative_zero():
    nwk = "[comment] ('Ref A':-0.0, \"Ref B\":0.25[branch]):0.5;"
    tree = parse_newick(nwk)
    assert tree.n_nodes == 3
    assert set(tree.tip_label_to_node.keys()) == {"Ref A", "Ref B"}
    assert tree.edge_length[tree.tip_label_to_node["Ref A"]] == 0.0
    assert tree.edge_length[tree.tip_label_to_node["Ref B"]] == pytest.approx(0.25)
    assert tree.edge_length[tree.root] == 0.0


def test_parse_newick_duplicate_tip_raises():
    with pytest.raises(ValueError, match="Duplicate tip label"):
        parse_newick("(A:0.1,A:0.2);")


def test_parse_newick_edge_cases_and_lightweight_tip_counter(caplog):
    import logging

    with pytest.raises(ValueError, match="Empty clade"):
        parse_newick("();")

    with pytest.raises(ValueError, match="Unexpected trailing token"):
        parse_newick("(A:0.1,B:0.2); (C:0.1,D:0.2);")

    with pytest.raises(ValueError, match="Unexpected ';'"):
        parse_newick("(A:0.1,;)")

    # Strongly negative branch length clamps to 0.0 and emits warning
    with caplog.at_level(logging.WARNING, logger="pgptracker.inference.tree_io"):
        t_neg = parse_newick("(A:-0.05,B:0.2);")
    assert t_neg.edge_length[t_neg.tip_label_to_node["A"]] == 0.0
    assert any("negative branch length" in r.message for r in caplog.records)

    # Lightweight tip counter matches parse_newick on quoted, commented, unary, and polytomy trees
    for nwk, expected in [
        ("A:0.1;", 1),
        ("((A:0.1):0.2);", 1),
        ("([c1]'A,B(1)':0.1, \"C:2\":0.2, (D:0.1,E:0.2,F:0.3):0.4);", 5),
    ]:
        assert count_newick_tips_str(nwk) == expected
        assert parse_newick(nwk).tip_indices.size == expected


def test_iterative_deep_caterpillar_no_recursion_error():
    """Verify depth > 2,000 parses and solves NSTI + PIC without RecursionError."""
    depth = 2200
    parts = ["R0:0.1"]
    for i in range(1, depth):
        parts = [f"({parts[0]},R{i}:0.1):0.05"]
    nwk = f"({parts[0]},Q_deep:0.2);"

    tree = parse_newick(nwk)
    assert int(tree.depth.max()) >= depth

    ref_labels = [f"R{i}" for i in range(depth)]
    nsti_res = compute_nsti(tree, ref_labels, query_labels=["Q_deep"])
    assert nsti_res.nsti[0] == pytest.approx(0.35, abs=1e-12)
    assert nsti_res.closest_reference_genome[0] == f"R{depth - 1}"

    ref_nodes = np.asarray([tree.tip_label_to_node[r] for r in ref_labels], dtype=np.int32)
    ref_vals = np.linspace(1.0, 10.0, depth, dtype=np.float64)
    q_node = np.asarray([tree.tip_label_to_node["Q_deep"]], dtype=np.int32)
    pred = predict_pic_chunk(tree, ref_nodes, ref_vals, target_node_indices=q_node)[0]
    oracle = _independent_louca_pic_oracle(
        tree, {int(n): float(v) for n, v in zip(ref_nodes, ref_vals)}
    )[int(q_node[0])]
    assert abs(pred - oracle) <= 1e-12


# ---------------------------------------------------------------------------
# 2. Analytical hand-solved PIC & NSTI invariants
# ---------------------------------------------------------------------------

def test_hand_solved_binary_tree_exact_pic_and_nsti():
    """
    Tree: ((R1:1.0, R2:3.0):2.0, (R3:2.0, Q1:1.0):1.0);
    Pass 1 (induced observed subtree):
      - L (parent of R1, R2): W_L = 1/1 + 1/3 = 4/3, v_L = 0.75,
        mu_L = (3*x1 + x2)/4, eff_len_L = 0.75 + 2.0 = 2.75 = 11/4.
      - R (parent of R3, Q1): unary in observed subtree -> carries R3 up with
        eff_len_R = 2.0 + 1.0 = 3.0.
      - Root: W_root = 4/11 + 1/3 = 23/33,
        mu_root = ((4/11)*(3*x1 + x2)/4 + (1/3)*x3) / (23/33)
                = (9*x1 + 3*x2 + 11*x3) / 23.
    Pass 2:
      - Unresolved R inherits mu_root; unobserved Q1 inherits R = mu_root.
    Exact NSTI for Q1:
      min(1.0 + 2.0 = 3.0 [R3], 1.0 + 1.0 + 2.0 + 1.0 = 5.0 [R1]) = 3.0 [R3].
    """
    tree = parse_newick("((R1:1.0,R2:3.0):2.0,(R3:2.0,Q1:1.0):1.0);")
    ref_labels = ["R1", "R2", "R3"]
    ref_nodes = np.asarray([tree.tip_label_to_node[r] for r in ref_labels], dtype=np.int32)
    q_nodes = np.asarray([tree.tip_label_to_node["Q1"]], dtype=np.int32)

    X = np.array(
        [
            [2.0, 0.0, 10.0],
            [5.0, 1.0, -4.0],
            [11.0, 0.0, 3.0],
        ],
        dtype=np.float64,
    )
    expected = (9.0 * X[0] + 3.0 * X[1] + 11.0 * X[2]) / 23.0
    pred = predict_pic_chunk(tree, ref_nodes, X, target_node_indices=q_nodes)[0]
    assert np.max(np.abs(pred - expected)) <= 1e-12

    nsti_res = compute_nsti(tree, ref_labels, query_labels=["Q1", "R1", "R2", "R3"])
    assert nsti_res.nsti[0] == pytest.approx(3.0, abs=1e-12)
    assert nsti_res.closest_reference_genome[0] == "R3"
    assert np.all(nsti_res.nsti[1:] == 0.0)
    assert nsti_res.closest_reference_genome[1:] == ("R1", "R2", "R3")


def test_exact_reference_tip_interpolation():
    tree = parse_newick("(((R1:0.2,Q1:0.3):0.5,(R2:0.4,R3:0.6):0.1):0.2,(Q2:0.8,R4:0.1):0.7);")
    ref_labels = ["R1", "R2", "R3", "R4"]
    ref_nodes = np.asarray([tree.tip_label_to_node[r] for r in ref_labels], dtype=np.int32)
    rng = np.random.default_rng(42)
    vals = rng.uniform(0.0, 50.0, size=(4, 12))

    preds = predict_pic_chunk(tree, ref_nodes, vals, target_node_indices=ref_nodes)
    assert np.max(np.abs(preds - vals)) <= 1e-12


def test_affine_invariance_and_convex_hull_bounds():
    """
    PIC(a*X + b) == a*PIC(X) + b (<= 1e-12) and min(X_ref) <= PIC(X) <= max(X_ref)
    (0 violations) on a multi-clade tree with polytomies and varying branch lengths.
    """
    nwk = (
        "(((R1:0.05,Q1:0.12,R2:0.8):0.3,(Q2:0.01,(R3:0.4,Q3:0.2):0.15):0.25):0.5,"
        "(R4:1.2,Q4:0.07,R5:0.02,Q5:0.9):0.4,"
        "(R6:0.33,Q6:0.66):0.22);"
    )
    tree = parse_newick(nwk)
    ref_labels = [f"R{i}" for i in range(1, 7)]
    q_labels = [f"Q{i}" for i in range(1, 7)]
    ref_nodes = np.asarray([tree.tip_label_to_node[r] for r in ref_labels], dtype=np.int32)
    q_nodes = np.asarray([tree.tip_label_to_node[q] for q in q_labels], dtype=np.int32)

    rng = np.random.default_rng(123)
    X = rng.uniform(-5.0, 25.0, size=(len(ref_labels), 30))
    a = -3.75
    b = 14.2

    pred_X = predict_pic_chunk(tree, ref_nodes, X, target_node_indices=q_nodes)
    pred_affine = predict_pic_chunk(tree, ref_nodes, a * X + b, target_node_indices=q_nodes)

    assert np.max(np.abs(pred_affine - (a * pred_X + b))) <= 1e-12

    col_min = X.min(axis=0)[None, :]
    col_max = X.max(axis=0)[None, :]
    violations = int(np.sum((pred_X < col_min - 1e-12) | (pred_X > col_max + 1e-12)))
    assert violations == 0

    for col in range(5):
        ref_map = {int(n): float(v) for n, v in zip(ref_nodes, X[:, col])}
        oracle = _independent_louca_pic_oracle(tree, ref_map)[q_nodes]
        assert np.max(np.abs(pred_X[:, col] - oracle)) <= 1e-12


def test_zero_length_edge_pic_floor_vs_raw_nsti():
    """
    Verify zero-length branches use raw 0.0 in NSTI but min_edge_length=1e-5 in PIC,
    while strictly positive edges in (0, 1e-5) retain their true length.
    Tree: ((R1:0.0, Q1:0.0):0.0, R2:1.0);
    - NSTI(Q1) = 0.0 (exact raw distance to R1)
    - PIC(Q1): internal node is unary (only R1 observed), eff_len = 1e-5 + 1e-5 = 2e-5;
      root merges R1 (eff_len = 2e-5) and R2 (eff_len = 1.0):
      w1 = 1/(2e-5), w2 = 1/1.0 -> Q1 inherits root!
    """
    tree = parse_newick("((R1:0.0,Q1:0.0):0.0,R2:1.0);")
    nsti_res = compute_nsti(tree, ["R1", "R2"], query_labels=["Q1"])
    assert nsti_res.nsti[0] == 0.0
    assert nsti_res.closest_reference_genome[0] == "R1"

    ref_nodes = np.asarray(
        [tree.tip_label_to_node["R1"], tree.tip_label_to_node["R2"]], dtype=np.int32
    )
    q_nodes = np.asarray([tree.tip_label_to_node["Q1"]], dtype=np.int32)
    vals = np.array([10.0, 100.0], dtype=np.float64)
    pred = predict_pic_chunk(tree, ref_nodes, vals, target_node_indices=q_nodes)[0]

    eps = DEFAULT_MIN_EDGE_LENGTH
    w1 = 1.0 / (2.0 * eps)
    w2 = 1.0 / 1.0
    expected = (w1 * 10.0 + w2 * 100.0) / (w1 + w2)
    assert abs(pred - expected) <= 1e-12


def test_polytomy_variance_and_prefix_suffix_nsti():
    """
    Verify exact k>=3 polytomy weighted PIC variance (v_u = 1 / sum(1/eff_len_c))
    AND prefix/suffix 2-pass NSTI across a 5-way polytomy.
    Tree: ((R1:1,R2:2,R3:4):1,(R4:3,Q1:1):1);
      - Polytomy node N3: W = 1/1 + 1/2 + 1/4 = 7/4, mu = (1 + 2.5 + 3.25)/(7/4) = 27/7,
        eff_len = 4/7 + 1 = 11/7.
      - Unary node N2: carries R4 with eff_len = 3 + 1 = 4.
      - Root: W = 7/11 + 1/4 = 39/44, mu = ((7/11)*(27/7) + 20/4)/(39/44) = 328/39.
      - Q1 = 328/39.
    """
    tree = parse_newick("((R1:1,R2:2,R3:4):1,(R4:3,Q1:1):1);")
    ref_labels = ["R1", "R2", "R3", "R4"]
    ref_nodes = np.asarray([tree.tip_label_to_node[r] for r in ref_labels], dtype=np.int32)
    q_nodes = np.asarray([tree.tip_label_to_node["Q1"]], dtype=np.int32)
    vals = np.array([1.0, 5.0, 13.0, 20.0], dtype=np.float64)
    pred = predict_pic_chunk(tree, ref_nodes, vals, target_node_indices=q_nodes)[0]
    assert abs(pred - (328.0 / 39.0)) <= 1e-12

    # 5-way polytomy NSTI check: Q_mid must find R_near across polytomy siblings
    poly_tree = parse_newick("(R_far:5.0,Q_mid:0.2,R_near:0.3,R_other:2.0,(Q_sub:0.4,Q_sub2:0.6):0.1);")
    nsti_poly = compute_nsti(
        poly_tree, ["R_far", "R_near", "R_other"], query_labels=["Q_mid", "Q_sub", "Q_sub2"]
    )
    assert nsti_poly.nsti[0] == pytest.approx(0.5, abs=1e-12)
    assert nsti_poly.closest_reference_genome[0] == "R_near"
    assert nsti_poly.nsti[1] == pytest.approx(0.8, abs=1e-12)
    assert nsti_poly.closest_reference_genome[1] == "R_near"
    assert nsti_poly.nsti[2] == pytest.approx(1.0, abs=1e-12)
    assert nsti_poly.closest_reference_genome[2] == "R_near"


def test_reference_na_masked_fallback_and_all_na():
    """Verify columns with reference NA values match exact pruned-reference PIC."""
    tree = parse_newick("((R1:0.2,R2:0.5):0.3,((R3:0.4,Q1:0.1):0.2,(R4:0.6,Q2:0.3):0.5):0.1);")
    ref_labels = ["R1", "R2", "R3", "R4"]
    q_labels = ["Q1", "Q2"]
    ref_nodes = np.asarray([tree.tip_label_to_node[r] for r in ref_labels], dtype=np.int32)
    q_nodes = np.asarray([tree.tip_label_to_node[q] for q in q_labels], dtype=np.int32)

    vals = np.array(
        [
            [1.0, np.nan, 5.0, np.nan],
            [2.0, 4.0, np.nan, np.nan],
            [3.0, 8.0, 10.0, np.nan],
            [4.0, 12.0, np.nan, np.nan],
        ],
        dtype=np.float64,
    )
    preds = predict_pic_chunk(tree, ref_nodes, vals, target_node_indices=q_nodes)

    for col in range(3):
        ref_map = {
            int(n): float(v)
            for n, v in zip(ref_nodes, vals[:, col])
            if np.isfinite(v)
        }
        oracle = _independent_louca_pic_oracle(tree, ref_map)[q_nodes]
        assert np.max(np.abs(preds[:, col] - oracle)) <= 1e-12

    assert np.all(np.isnan(preds[:, 3]))


def test_column_and_query_order_independence():
    tree = parse_newick("(((R1:0.1,Q1:0.2):0.3,(R2:0.4,Q2:0.5):0.6):0.2,(R3:0.3,Q3:0.4):0.5);")
    ref_labels = ["R1", "R2", "R3"]
    q_labels = ["Q1", "Q2", "Q3"]
    ref_nodes = np.asarray([tree.tip_label_to_node[r] for r in ref_labels], dtype=np.int32)
    q_nodes = np.asarray([tree.tip_label_to_node[q] for q in q_labels], dtype=np.int32)

    rng = np.random.default_rng(7)
    vals = rng.uniform(0.0, 10.0, size=(3, 8))

    base = predict_pic_chunk(tree, ref_nodes, vals, target_node_indices=q_nodes)

    r_perm = np.array([2, 0, 1])
    c_perm = np.array([5, 2, 7, 0, 4, 1, 6, 3])
    q_perm = np.array([2, 0, 1])

    permuted = predict_pic_chunk(
        tree,
        ref_nodes[r_perm],
        vals[np.ix_(r_perm, c_perm)],
        target_node_indices=q_nodes[q_perm],
    )
    inv_q = np.argsort(q_perm)
    inv_c = np.argsort(c_perm)
    restored = permuted[np.ix_(inv_q, inv_c)]
    assert np.max(np.abs(restored - base)) <= 1e-12


def test_nsti_deterministic_lexicographic_tie_breaking():
    """When two references have identical distance, pick lexicographically smallest label."""
    tree_a = parse_newick("(Z_ref:0.25,Q1:0.10,A_ref:0.25);")
    tree_b = parse_newick("(A_ref:0.25,Q1:0.10,Z_ref:0.25);")

    res_a = compute_nsti(tree_a, ["Z_ref", "A_ref"], query_labels=["Q1"])
    res_b = compute_nsti(tree_b, ["Z_ref", "A_ref"], query_labels=["Q1"])

    assert res_a.nsti[0] == pytest.approx(0.35, abs=1e-12)
    assert res_b.nsti[0] == pytest.approx(0.35, abs=1e-12)
    assert res_a.closest_reference_genome[0] == "A_ref"
    assert res_b.closest_reference_genome[0] == "A_ref"


# ---------------------------------------------------------------------------
# 3. Streaming file writers (marker_nsti_predicted.tsv.gz & KO_predicted.tsv.gz)
# ---------------------------------------------------------------------------

def test_streaming_marker_and_ko_hsp_preserves_ko_prefixes_and_cleans_tmp(tmp_path: Path):
    tree = parse_newick("((R1:1.0,R2:3.0):2.0,(R3:2.0,Q1:1.0):1.0);")
    marker_in = tmp_path / "16S.txt.gz"
    ko_in = tmp_path / "ko.txt.gz"
    marker_out = tmp_path / "marker_nsti_predicted.tsv.gz"
    ko_out = tmp_path / "KO_predicted.tsv.gz"
    work_tmp = tmp_path / "tmp_work"
    work_tmp.mkdir()

    with gzip.open(marker_in, "wt", encoding="utf-8") as fh:
        fh.write("assembly\t16S_rRNA_Count\n")
        fh.write("R1\t2\nR2\t5\nR3\t11\n")

    with gzip.open(ko_in, "wt", encoding="utf-8") as fh:
        fh.write("assembly\tko:K00001\tko:K00002\tko:K00003\n")
        fh.write("R1\t2\t0\t1\n")
        fh.write("R2\t5\t1\t0\n")
        fh.write("R3\t11\t0\tNA\n")

    _, nsti_res = run_marker_and_nsti_hsp(tree, marker_in, marker_out)
    assert nsti_res.query_labels == ("Q1",)

    df_m = pl.read_csv(marker_out, separator="\t")
    assert df_m.columns == [
        "sequence",
        "16S_rRNA_Count",
        "metadata_NSTI",
        "closest_reference_genome",
    ]
    assert df_m["16S_rRNA_Count"].item() == pytest.approx((9 * 2 + 3 * 5 + 11 * 11) / 23.0, abs=1e-12)
    assert df_m["metadata_NSTI"].item() == pytest.approx(3.0, abs=1e-12)
    assert df_m["closest_reference_genome"].item() == "R3"

    _, n_q, n_t, _ = run_ko_hsp_streaming(
        tree=tree,
        ko_trait_path=ko_in,
        output_path=ko_out,
        tmp_dir=work_tmp,
        hsp_chunk_size=2,
    )
    assert (n_q, n_t) == (1, 3)
    assert list(work_tmp.iterdir()) == []

    df_k = pl.read_csv(ko_out, separator="\t")
    assert df_k.columns == ["sequence", "ko:K00001", "ko:K00002", "ko:K00003"]
    assert df_k["ko:K00001"].item() == pytest.approx((9 * 2 + 3 * 5 + 11 * 11) / 23.0, abs=1e-12)
    assert df_k["ko:K00002"].item() == pytest.approx(3.0 / 23.0, abs=1e-12)
    # ko:K00003 has NA on R3 -> only R1 (1.0, edge 1.0) and R2 (0.0, edge 3.0) observed
    # Root has 1 observed child L with mu_L = (3*1 + 1*0)/4 = 0.75 -> Q1 inherits 0.75
    assert df_k["ko:K00003"].item() == pytest.approx(0.75, abs=1e-12)


def test_precompute_pic_structure_rejects_nonpositive_min_edge_length():
    tree = parse_newick("(R1:0.1,Q1:0.2);")
    obs = np.zeros(tree.n_nodes, dtype=bool)
    obs[tree.tip_label_to_node["R1"]] = True
    for bad_eps in (0.0, -1e-5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="min_edge_length"):
            precompute_pic_structure(tree, obs, min_edge_length=bad_eps)


def test_run_ko_hsp_streaming_zero_queries_fails_loudly(tmp_path: Path):
    # Reference-only tree -> 0 query tips remain
    tree = parse_newick("(R1:0.1,R2:0.2);")
    ko_in = tmp_path / "ko.txt.gz"
    with gzip.open(ko_in, "wt", encoding="utf-8") as fh:
        fh.write("assembly\tko:K00001\nR1\t1\nR2\t2\n")
    ko_out = tmp_path / "KO_predicted.tsv.gz"

    with pytest.raises(ValueError, match="No query tips"):
        run_ko_hsp_streaming(
            tree=tree,
            ko_trait_path=ko_in,
            output_path=ko_out,
            tmp_dir=tmp_path / "tmp",
        )
    assert not ko_out.exists()
