"""
Clean-room iterative Newick parser and flat NumPy tree representation.

Avoids Python recursion limits on large phylogenetic trees (tens of thousands
of tips) and eliminates runtime dependencies on R, ``ete3``, and ``dendropy``.
Topology is stored in contiguous NumPy arrays for cache-friendly O(|V|)
post-order and pre-order tree traversals.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)
_NEGATIVE_NOISE_TOL = -1e-6


@dataclass(frozen=True)
class FlatTree:
    """Contiguous array representation of a rooted (or arbitrarily rooted) tree."""

    n_nodes: int
    root: int
    parent: np.ndarray  # int32, shape (n_nodes,), parent[root] == -1
    children_ptr: np.ndarray  # int32, shape (n_nodes + 1,) CSR offsets
    children_idx: np.ndarray  # int32, shape (n_edges,) flat child indices
    edge_length: np.ndarray  # float64, shape (n_nodes,), raw length >= 0.0 (root = 0.0)
    is_tip: np.ndarray  # bool, shape (n_nodes,)
    postorder: np.ndarray  # int32, shape (n_nodes,) children strictly before parent
    preorder: np.ndarray  # int32, shape (n_nodes,) parent strictly before children
    depth: np.ndarray  # int32, shape (n_nodes,) depth from root (root = 0)
    height: np.ndarray  # int32, shape (n_nodes,) max distance to leaf (tip = 0)
    labels: Tuple[str, ...]  # length n_nodes
    tip_indices: np.ndarray  # int32, indices of leaf nodes
    tip_label_to_node: Dict[str, int]

    def children_of(self, node: int) -> np.ndarray:
        """Return slice of direct child node indices for ``node``."""
        return self.children_idx[self.children_ptr[node] : self.children_ptr[node + 1]]


def _parse_label_and_length(
    text: str,
    pos: int,
    n: int,
) -> Tuple[str, float, int]:
    """
    Parse an optional Newick node label (quoted or unquoted) followed by an
    optional ``:branch_length`` starting at ``pos``.
    """
    # Skip leading whitespace or [...] comments
    while pos < n:
        ch = text[pos]
        if ch in " \t\r\n":
            pos += 1
        elif ch == "[":
            end_c = text.find("]", pos + 1)
            if end_c == -1:
                raise ValueError("Unterminated Newick comment '[...]'")
            pos = end_c + 1
        else:
            break

    label = ""
    if pos < n and text[pos] in ("'", '"'):
        quote = text[pos]
        pos += 1
        buf: List[str] = []
        while pos < n:
            ch = text[pos]
            if ch == quote:
                # Handle doubled quote escape inside quoted label
                if pos + 1 < n and text[pos + 1] == quote:
                    buf.append(quote)
                    pos += 2
                else:
                    pos += 1
                    break
            else:
                buf.append(ch)
                pos += 1
        else:
            raise ValueError("Unterminated quoted label in Newick string.")
        label = "".join(buf)
    else:
        start = pos
        while pos < n and text[pos] not in ",():;[] \t\r\n":
            pos += 1
        label = text[start:pos]

    # Skip whitespace/comments between label and optional ':'
    while pos < n:
        ch = text[pos]
        if ch in " \t\r\n":
            pos += 1
        elif ch == "[":
            end_c = text.find("]", pos + 1)
            if end_c == -1:
                raise ValueError("Unterminated Newick comment '[...]'")
            pos = end_c + 1
        else:
            break

    length = 0.0
    if pos < n and text[pos] == ":":
        pos += 1
        while pos < n and text[pos] in " \t\r\n":
            pos += 1
        start = pos
        while pos < n and text[pos] not in ",():;[] \t\r\n":
            pos += 1
        raw_len = text[start:pos]
        if not raw_len:
            raise ValueError(f"Empty branch length after ':' near position {pos}")
        try:
            val = float(raw_len)
        except ValueError as exc:
            raise ValueError(f"Invalid branch length '{raw_len}' near position {pos}") from exc
        if not np.isfinite(val):
            raise ValueError(f"Non-finite branch length '{raw_len}' near position {pos}")
        # Clamp -0.0 or tiny negative floating-point noise silently; warn on larger negatives
        if val < _NEGATIVE_NOISE_TOL:
            logger.warning(
                "Clamping negative branch length %.6g to 0.0 near position %d in Newick string.",
                val,
                pos,
            )
        length = val if val > 0.0 else 0.0

    # Skip trailing whitespace/comments
    while pos < n:
        ch = text[pos]
        if ch in " \t\r\n":
            pos += 1
        elif ch == "[":
            end_c = text.find("]", pos + 1)
            if end_c == -1:
                raise ValueError("Unterminated Newick comment '[...]'")
            pos = end_c + 1
        else:
            break

    return label, length, pos


def parse_newick(newick_text: str) -> FlatTree:
    """
    Iteratively parse a Newick string into a ``FlatTree`` with CSR adjacency
    and precomputed iterative post-order, pre-order, depth, and height arrays.
    """
    text = newick_text.strip()
    if not text:
        raise ValueError("Empty Newick string.")

    n = len(text)
    pos = 0

    def _skip_ws_comments(p: int) -> int:
        while p < n:
            ch = text[p]
            if ch in " \t\r\n":
                p += 1
            elif ch == "[":
                end_c = text.find("]", p + 1)
                if end_c == -1:
                    raise ValueError("Unterminated Newick comment '[...]'")
                p = end_c + 1
            else:
                break
        return p

    pos = _skip_ws_comments(pos)
    if pos >= n:
        raise ValueError("Empty Newick string after stripping comments.")

    parents: List[int] = []
    labels: List[str] = []
    edge_lengths: List[float] = []
    child_lists: List[List[int]] = []

    def _new_node(parent_id: int) -> int:
        nid = len(parents)
        parents.append(parent_id)
        labels.append("")
        edge_lengths.append(0.0)
        child_lists.append([])
        if parent_id >= 0:
            child_lists[parent_id].append(nid)
        return nid

    root = _new_node(-1)
    stack: List[int] = []

    if text[pos] == "(":
        # Standard tree starting with internal root clade
        stack.append(root)
        pos += 1
        pos = _skip_ws_comments(pos)
        expect_child = True
        while pos < n:
            pos = _skip_ws_comments(pos)
            if pos >= n:
                break
            ch = text[pos]
            if expect_child:
                if ch == "(":
                    if not stack:
                        raise ValueError(f"Unexpected '(' at position {pos}")
                    child = _new_node(stack[-1])
                    stack.append(child)
                    pos += 1
                    expect_child = True
                elif ch == ")":
                    if not stack:
                        raise ValueError(f"Unexpected ')' at position {pos}")
                    if not child_lists[stack[-1]]:
                        raise ValueError(f"Empty clade '()' at position {pos} in Newick string.")
                    # Trailing unnamed leaf after comma before ')'
                    _new_node(stack[-1])
                    expect_child = False
                elif ch == ",":
                    # Unnamed empty leaf before comma
                    if not stack:
                        raise ValueError(f"Unexpected ',' at position {pos}")
                    _new_node(stack[-1])
                    expect_child = False
                elif ch == ";":
                    raise ValueError(f"Unexpected ';' while expecting child at position {pos} in Newick string.")
                else:
                    if not stack:
                        raise ValueError(f"Unexpected token at position {pos}")
                    leaf = _new_node(stack[-1])
                    lbl, blen, pos = _parse_label_and_length(text, pos, n)
                    labels[leaf] = lbl
                    edge_lengths[leaf] = blen
                    expect_child = False
            else:
                if ch == ",":
                    pos += 1
                    expect_child = True
                elif ch == ")":
                    if not stack:
                        raise ValueError(f"Unmatched ')' at position {pos}")
                    closed = stack.pop()
                    pos += 1
                    lbl, blen, pos = _parse_label_and_length(text, pos, n)
                    labels[closed] = lbl
                    edge_lengths[closed] = blen
                    expect_child = False
                elif ch == ";":
                    pos += 1
                    break
                else:
                    raise ValueError(
                        f"Unexpected character '{ch}' at position {pos} in Newick string."
                    )

        if stack:
            raise ValueError(f"Unclosed '(' in Newick string ({len(stack)} remaining).")
    else:
        # Single-node tree (e.g. "A:0.1;")
        lbl, blen, pos = _parse_label_and_length(text, pos, n)
        labels[root] = lbl
        edge_lengths[root] = blen
        pos = _skip_ws_comments(pos)
        if pos < n and text[pos] == ";":
            pos += 1

    pos = _skip_ws_comments(pos)
    if pos < n:
        raise ValueError(
            f"Unexpected trailing token '{text[pos]}' after ';' at position {pos} in Newick string."
        )

    # Root has no incoming parent edge
    edge_lengths[root] = 0.0

    n_nodes = len(parents)
    parent_arr = np.asarray(parents, dtype=np.int32)
    edge_arr = np.asarray(edge_lengths, dtype=np.float64)

    # Build CSR child arrays
    children_ptr = np.zeros(n_nodes + 1, dtype=np.int32)
    total_edges = 0
    for u in range(n_nodes):
        total_edges += len(child_lists[u])
        children_ptr[u + 1] = total_edges
    children_idx = np.empty(total_edges, dtype=np.int32)
    is_tip = np.zeros(n_nodes, dtype=bool)
    for u in range(n_nodes):
        ch_u = child_lists[u]
        if not ch_u:
            is_tip[u] = True
        else:
            start = children_ptr[u]
            children_idx[start : start + len(ch_u)] = ch_u

    # Iterative pre-order and post-order traversal (zero recursion)
    preorder = np.empty(n_nodes, dtype=np.int32)
    depth = np.zeros(n_nodes, dtype=np.int32)
    dfs_stack = [root]
    out_i = 0
    while dfs_stack:
        u = dfs_stack.pop()
        preorder[out_i] = u
        out_i += 1
        start = children_ptr[u]
        end = children_ptr[u + 1]
        d_next = depth[u] + 1
        # Push in reverse order so left-to-right child order is preserved in preorder
        for idx in range(end - 1, start - 1, -1):
            c = int(children_idx[idx])
            depth[c] = d_next
            dfs_stack.append(c)

    if out_i != n_nodes:
        raise ValueError(f"Disconnected Newick tree: visited {out_i} of {n_nodes} nodes.")

    # Reverse of preorder is guaranteed to visit every child before its parent
    postorder = preorder[::-1].copy()

    # Compute node heights (tip = 0, internal = 1 + max child height)
    height = np.zeros(n_nodes, dtype=np.int32)
    for u_val in postorder:
        u = int(u_val)
        start = children_ptr[u]
        end = children_ptr[u + 1]
        if start < end:
            max_h = 0
            for idx in range(start, end):
                c = int(children_idx[idx])
                h_c = int(height[c])
                if h_c > max_h:
                    max_h = h_c
            height[u] = max_h + 1

    # Validate tip label uniqueness
    tip_indices = np.flatnonzero(is_tip).astype(np.int32)
    tip_label_to_node: Dict[str, int] = {}
    for t_val in tip_indices:
        t = int(t_val)
        lbl = labels[t]
        if not lbl:
            raise ValueError(f"Tip node {t} has an empty label in Newick tree.")
        if lbl in tip_label_to_node:
            raise ValueError(f"Duplicate tip label '{lbl}' in Newick tree.")
        tip_label_to_node[lbl] = t

    return FlatTree(
        n_nodes=n_nodes,
        root=root,
        parent=parent_arr,
        children_ptr=children_ptr,
        children_idx=children_idx,
        edge_length=edge_arr,
        is_tip=is_tip,
        postorder=postorder,
        preorder=preorder,
        depth=depth,
        height=height,
        labels=tuple(labels),
        tip_indices=tip_indices,
        tip_label_to_node=tip_label_to_node,
    )


def count_newick_tips_str(newick_text: str) -> int:
    """
    Lightweight O(N) tip counter for a Newick string without building
    ``FlatTree`` arrays or tip lookup dictionaries.
    """
    text = newick_text.strip()
    if not text:
        raise ValueError("Empty Newick string.")
    n = len(text)
    pos = 0

    def _skip_ws_comments(p: int) -> int:
        while p < n:
            ch = text[p]
            if ch in " \t\r\n":
                p += 1
            elif ch == "[":
                end_c = text.find("]", p + 1)
                if end_c == -1:
                    raise ValueError("Unterminated Newick comment '[...]'")
                p = end_c + 1
            else:
                break
        return p

    pos = _skip_ws_comments(pos)
    if pos >= n:
        raise ValueError("Empty Newick string after stripping comments.")
    if text[pos] != "(":
        return 1

    n_tips = 0
    depth = 0
    expect_child = False
    while pos < n:
        pos = _skip_ws_comments(pos)
        if pos >= n:
            break
        ch = text[pos]
        if ch == "(":
            depth += 1
            expect_child = True
            pos += 1
        elif ch == ",":
            expect_child = True
            pos += 1
        elif ch == ")":
            if depth <= 0:
                raise ValueError(f"Unmatched ')' at position {pos}")
            depth -= 1
            expect_child = False
            pos += 1
        elif ch == ";":
            break
        elif ch in ("'", '"'):
            if expect_child:
                n_tips += 1
                expect_child = False
            quote = ch
            pos += 1
            while pos < n:
                if text[pos] == quote:
                    if pos + 1 < n and text[pos + 1] == quote:
                        pos += 2
                    else:
                        pos += 1
                        break
                else:
                    pos += 1
            else:
                raise ValueError("Unterminated quoted label in Newick string.")
        else:
            if expect_child:
                n_tips += 1
                expect_child = False
            while pos < n and text[pos] not in ",();[] \t\r\n'\"":
                pos += 1

    if depth != 0:
        raise ValueError(f"Unclosed '(' in Newick string ({depth} remaining).")
    if n_tips == 0:
        raise ValueError("Newick string contains zero tips.")
    return n_tips


def count_newick_tips(tree_path: Path) -> int:
    """Count leaf tips in a Newick file without constructing a full ``FlatTree``."""
    tree_path = Path(tree_path)
    if not tree_path.is_file():
        raise FileNotFoundError(f"Newick tree file not found: {tree_path}")
    return count_newick_tips_str(tree_path.read_text(encoding="utf-8"))


def read_newick_file(tree_path: Path) -> FlatTree:
    """Read and parse a Newick file into a ``FlatTree``."""
    tree_path = Path(tree_path)
    if not tree_path.is_file():
        raise FileNotFoundError(f"Newick tree file not found: {tree_path}")
    text = tree_path.read_text(encoding="utf-8")
    return parse_newick(text)
