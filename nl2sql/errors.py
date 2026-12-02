"""Automatic error categories (the manual ones are labelled in the notebook).

Automatic: correct, invalid_sql, schema_linking, timeout, tool_misuse, step_limit, gold_failed.
Left for manual labelling: wrong_result -> value_grounding | dirty_data | query_structure |
gold_annotation_error | other.
"""
from __future__ import annotations

import re

AUTO_CATEGORIES = ["correct", "invalid_sql", "schema_linking", "timeout", "tool_misuse",
                   "step_limit", "wrong_result", "gold_failed"]
MANUAL_CATEGORIES = ["value_grounding", "dirty_data", "query_structure", "schema_linking",
                     "gold_annotation_error", "other"]

_SCHEMA = re.compile(r"no such (column|table)|ambiguous column name", re.I)


def categorize(rec: dict) -> tuple[str, str | None]:
    """Return (category, hint). rec is a result record from run_eval. For agent answers the
    runner auto-submitted at the step cap, the hint starts with 'auto-submitted at step cap'."""
    cat, hint = _categorize(rec)
    if rec.get("auto_submitted") and cat != "correct":
        hint = "auto-submitted at step cap" + (f"; {hint}" if hint else "")
    return cat, hint


def _categorize(rec: dict) -> tuple[str, str | None]:
    if rec.get("correct") is None:
        return "gold_failed", rec.get("gold_error")
    if rec["correct"]:
        return "correct", None
    if rec.get("condition") == "C" and not rec.get("submitted", True):
        misuse = (rec.get("malformed_calls", 0) or rec.get("no_tool_turns", 0)
                  or rec.get("llm_errors"))
        if rec.get("pred_sql") is None:
            return ("tool_misuse" if misuse else "step_limit"), "never submitted and ran no query"
    if not rec.get("pred_sql"):
        return "invalid_sql", "no SQL found in the output"
    err = rec.get("exec_error")
    if err:
        if rec.get("timed_out"):
            return "timeout", err
        if _SCHEMA.search(err):
            return "schema_linking", err
        return "invalid_sql", err
    hint = None
    if rec.get("pred_rows_n") == 0 and rec.get("gold_rows_n", 0) > 0:
        hint = "empty result (often a value-grounding error)"
    elif rec.get("pred_cols_n") != rec.get("gold_cols_n"):
        hint = f"column count {rec.get('pred_cols_n')} vs gold {rec.get('gold_cols_n')}"
    elif rec.get("pred_rows_n") != rec.get("gold_rows_n"):
        hint = f"row count {rec.get('pred_rows_n')} vs gold {rec.get('gold_rows_n')}"
    return "wrong_result", hint
