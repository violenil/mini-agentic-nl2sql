"""Execution accuracy and Soft-F1 (BIRD Mini-Dev metric)."""
from __future__ import annotations

import re
from collections import Counter

from .executor import ExecResult

_ORDER_BY = re.compile(r"\border\s+by\b", re.IGNORECASE)


def _strip_strings_and_comments(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    return re.sub(r"'(?:[^']|'')*'", "''", sql)


def is_order_sensitive(gold_sql: str) -> bool:
    """True if the gold query's *outermost* SELECT has an ORDER BY.

    An ORDER BY that only appears inside a parenthesised subquery (typically with LIMIT 1)
    does not fix the order of the final result.
    """
    s = _strip_strings_and_comments(gold_sql)
    depth, top = 0, []
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0:
            top.append(ch)
    return bool(_ORDER_BY.search("".join(top)))


def _norm_cell(v, float_digits: int | None):
    if float_digits is not None and isinstance(v, float):
        return round(v, float_digits)
    return v


def _norm_rows(rows, float_digits):
    return [tuple(_norm_cell(v, float_digits) for v in r) for r in rows]


def results_match(
    pred: list[tuple],
    gold: list[tuple],
    order_sensitive: bool = False,
    mode: str = "set",
    float_digits: int | None = None,
) -> bool:
    """Compare two result sets.

    mode="set" reproduces the official BIRD EX metric (set(pred) == set(gold)).
    mode="multiset" also requires duplicate counts to match.
    order_sensitive=True compares row lists in order (used when gold has a top-level ORDER BY).
    float_digits rounds floats before comparing (None = exact, as in the official script).
    """
    p, g = _norm_rows(pred, float_digits), _norm_rows(gold, float_digits)
    if order_sensitive:
        return p == g
    if mode == "multiset":
        return Counter(p) == Counter(g)
    return set(p) == set(g)


# ---- Soft-F1, following bird-bench/mini_dev evaluation/evaluation_f1.py ----------------------
# Note (as in the official code): after de-duplication, predicted row i is compared with gold row i,
# so row ORDER matters even when the question does not ask for one; within a row, a value counts
# if it appears anywhere in the gold row. row_f1 below is the order-insensitive complement.

def _row_match(pred_row: tuple, gold_row: tuple) -> tuple[float, float, float]:
    total = len(gold_row) or 1
    matches = sum(1 for v in pred_row if v in gold_row)
    pred_only = sum(1 for v in pred_row if v not in gold_row)
    gold_only = sum(1 for v in gold_row if v not in pred_row)
    return matches / total, pred_only / total, gold_only / total


def soft_f1(pred: list[tuple], gold: list[tuple]) -> float:
    """Partial credit for overlapping rows/cells. Rows are de-duplicated and matched by position."""
    if not pred and not gold:
        return 1.0
    pred = list(dict.fromkeys(pred))
    gold = list(dict.fromkeys(gold))
    match, pred_only, gold_only = [], [], []
    for i, g in enumerate(gold):
        if i >= len(pred):
            match.append(0.0)
            gold_only.append(1.0)
            continue
        m, p, t = _row_match(pred[i], g)
        match.append(m)
        pred_only.append(p)
        gold_only.append(t)
    for _ in range(len(pred) - len(gold)):
        match.append(0.0)
        pred_only.append(1.0)
        gold_only.append(0.0)
    tp, fp, fn = sum(match), sum(pred_only), sum(gold_only)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def row_f1(pred: list[tuple], gold: list[tuple]) -> dict:
    """Row-level F1, order-insensitive: each distinct result row counts as one item, and a row
    counts as matched only if the whole row (all values, in column order) appears in the other
    result. Same set semantics as EX, so row_f1 == 1 exactly when EX is correct (without ORDER BY).
    Returns precision, recall, F1 and the raw counts (for micro-averaging over questions)."""
    p, g = set(pred), set(gold)
    if not p and not g:
        return {"row_precision": 1.0, "row_recall": 1.0, "row_f1": 1.0, "row_tp": 0, "row_fp": 0, "row_fn": 0}
    tp, fp, fn = len(p & g), len(p - g), len(g - p)
    prec = tp / len(p) if p else 0.0
    rec = tp / len(g) if g else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"row_precision": prec, "row_recall": rec, "row_f1": f1, "row_tp": tp, "row_fp": fp, "row_fn": fn}


def score(pred: ExecResult | None, gold: ExecResult, gold_sql: str, **kw) -> dict:
    """Score one prediction against the (pre-executed) gold result."""
    if not gold.ok:
        return {"correct": None, "soft_f1": None, "valid_sql": pred.ok if pred else False,
                "gold_error": gold.error, **{k: None for k in row_f1([], [])}}
    if pred is None or not pred.ok:
        return {"correct": False, "soft_f1": 0.0, "valid_sql": False, "gold_error": None,
                **row_f1([], gold.rows), "row_f1": 0.0, "row_precision": 0.0, "row_recall": 0.0}
    return {
        "correct": results_match(pred.rows, gold.rows, is_order_sensitive(gold_sql), **kw),
        "soft_f1": soft_f1(pred.rows, gold.rows),
        **row_f1(pred.rows, gold.rows),
        "valid_sql": True,
        "gold_error": None,
    }
