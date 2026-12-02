"""Conditions A (single-shot) and B (single-shot + one retry on execution error)."""
from __future__ import annotations

import time
from pathlib import Path

from . import config, prompts
from .data import Example
from .executor import execute_sql
from .llm import server_timing
from .schema import serialize_schema
from .sql_extract import extract_sql


def run_single_shot(
    ex: Example,
    llm,
    db: str | Path,
    use_evidence: bool,
    retry: bool = False,
    timeout: float = config.QUERY_TIMEOUT_S,
    first=None,
) -> dict:
    """Returns the prediction plus cost and trace fields (scoring happens in the runner).

    first: an LLMResponse to use as the first answer instead of calling the model. Condition B
        passes condition A's answer here, so B differs from A only by the retry. (Ollama is not
        bit-deterministic at temperature 0, so two separate first calls can differ.) Its tokens
        and latency are counted in B's cost.
    """
    t0 = time.perf_counter()
    schema = serialize_schema(str(db))
    messages = [
        {"role": "system", "content": prompts.SINGLE_SHOT_SYSTEM},
        {"role": "user", "content": prompts.SINGLE_SHOT_USER.format(
            schema=schema,
            question_block=prompts.question_block(ex.question, ex.evidence, use_evidence))},
    ]
    calls = []
    resp = first if first is not None else llm.chat(messages)
    calls.append(resp)
    sql = extract_sql(resp.content)
    first_error = None
    retried = False
    # every SQL the model wrote, in order (step = model call)
    sql_history = [{"step": 1, "sql": sql}]

    if retry:
        res = execute_sql(db, sql, timeout=timeout, max_rows=1) if sql else None
        first_error = (res.error if res else "no SQL query found in the answer")
        sql_history[0].update(ok=first_error is None, error=first_error)
        if first_error:
            retried = True
            messages += [resp.message,
                         {"role": "user", "content": prompts.RETRY_USER.format(error=first_error)}]
            resp2 = llm.chat(messages)
            calls.append(resp2)
            sql2 = extract_sql(resp2.content)
            sql_history.append({"step": 2, "sql": sql2})
            sql = sql2 or sql

    return {
        "pred_sql": sql,
        "llm_calls": len(calls),
        "tool_calls": 0,
        "prompt_tokens": sum(c.prompt_tokens for c in calls),
        "completion_tokens": sum(c.completion_tokens for c in calls),
        "prompt_tokens_counted": _sum_counted(calls),
        "llm_latency": sum(c.latency for c in calls),
        **server_timing(calls),
        # a reused first answer adds A's model time to B's wall-clock time
        "latency": time.perf_counter() - t0 + (first.latency if first is not None else 0.0),
        "reused_first_call": first is not None,
        "retried": retried,
        "first_error": first_error,
        "llm_errors": [c.error for c in calls if c.error],
        "reasoning_tokens_leaked": any(c.reasoning for c in calls),
        "schema_chars": len(schema),
        "sql_history": sql_history,
        "trajectory": _trajectory(ex, use_evidence, calls, first_error),
    }


def _trajectory(ex: Example, use_evidence: bool, calls, first_error) -> list[dict]:
    """The conversation as the model saw it. The schema is left out to keep files small (it is
    fixed per database; see schema.serialize_schema)."""
    traj = [{"role": "user", "content": "<schema>\n\n" + prompts.question_block(
        ex.question, ex.evidence, use_evidence)}]
    for i, c in enumerate(calls):
        if i:
            traj.append({"role": "user", "content": prompts.RETRY_USER.format(error=first_error)})
        step = {"step": i + 1, "role": "assistant", "content": c.content,
                "prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens,
                "latency": round(c.latency, 3), "finish_reason": c.finish_reason}
        if c.reasoning:
            step["reasoning"] = c.reasoning
        if c.error:
            step["error"] = c.error
        traj.append(step)
    return traj


def _sum_counted(calls) -> int | None:
    vals = [c.prompt_tokens_counted for c in calls]
    return None if any(v is None for v in vals) else sum(vals)
