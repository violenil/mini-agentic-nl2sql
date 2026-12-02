"""Condition C: tool-using agent. The model explores the database and ends with submit_sql.

One step = one LLM call. A step may contain several tool calls (all are executed).
If the model has not called submit_sql when the step cap is reached, the runner submits for it
(no extra model call): the last run_query SQL that executed without error, or, if none did, the
last run_query SQL it tried. `final_answer_source` records which of these produced the answer.
"""
from __future__ import annotations

import json
import re
import time
import uuid

from . import config, prompts
from .data import Example
from .llm import ToolCall, server_timing
from .sql_extract import clean_sql, extract_sql
from .tools import TOOL_SPECS, ToolError

_REQUIRED = {t["function"]["name"]: t["function"]["parameters"]["required"] for t in TOOL_SPECS}
_TOOL_CALL_BLOCK = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_XML_FN = re.compile(r"<function=([\w\-]+)>(.*?)(?:</function>|$)", re.S)
_XML_PARAM = re.compile(r"<parameter=([\w\-]+)>\s*(.*?)\s*</parameter>", re.S)


def parse_text_tool_calls(content: str) -> list[ToolCall]:
    """Recover tool calls a model wrote into its text instead of the native tool-call field
    (Hermes-style JSON or Qwen XML-style). They are executed but flagged as from_text."""
    calls = []
    for block in _TOOL_CALL_BLOCK.findall(content or ""):
        block = block.strip()
        fn = _XML_FN.search(block)
        if fn:
            args = {k: v for k, v in _XML_PARAM.findall(fn.group(2))}
            calls.append(ToolCall(uuid.uuid4().hex[:8], fn.group(1), args,
                                  json.dumps(args), None, from_text=True))
            continue
        try:
            obj = json.loads(block)
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            calls.append(ToolCall(uuid.uuid4().hex[:8], obj.get("name", ""), args,
                                  json.dumps(args), None, from_text=True))
        except (json.JSONDecodeError, AttributeError) as e:
            calls.append(ToolCall(uuid.uuid4().hex[:8], "", None, block,
                                  f"unparseable tool call: {e}", from_text=True))
    return calls


def _validate(call: ToolCall) -> str | None:
    """Return an error message if the call is malformed, else None."""
    if call.parse_error:
        return call.parse_error
    if call.name not in _REQUIRED:
        return f"unknown tool {call.name!r}. Available tools: {', '.join(_REQUIRED)}"
    missing = [p for p in _REQUIRED[call.name] if not (call.arguments or {}).get(p)]
    if missing:
        return f"missing required argument(s) for {call.name}: {', '.join(missing)}"
    return None


def _truncate(s: str, n: int = 4000) -> str:
    return s if len(s) <= n else s[:n] + f"\n... [{len(s) - n} more characters truncated]"


def run_agent(
    ex: Example,
    llm,
    tools,
    use_evidence: bool,
    max_steps: int = config.MAX_STEPS,
    last_step_warning: bool = True,
    submit_at_cap: bool = True,
) -> dict:
    """Run one agent episode.

    tools: a backend from tool_backends (LocalToolBackend / MCPToolBackend).
    submit_at_cap: if the model has not called submit_sql by the step cap, submit its last
        working run_query SQL (else its last attempted one). With False, no answer = wrong.
    """
    t0 = time.perf_counter()
    messages = [
        {"role": "system", "content": prompts.AGENT_SYSTEM.format(max_steps=max_steps)},
        {"role": "user", "content": prompts.AGENT_USER.format(
            question_block=prompts.question_block(ex.question, ex.evidence, use_evidence))},
    ]
    trajectory = [{"role": "user", "content": messages[1]["content"]}]
    stats = dict(llm_calls=0, tool_calls=0, malformed_calls=0, tool_errors=0, sql_errors=0,
                 repeated_calls=0, text_tool_calls=0, no_tool_turns=0, llm_errors=[])
    prompt_tokens = completion_tokens = 0
    counted: int | None = 0
    llm_latency = tool_latency = 0.0
    seen_calls: set[tuple] = set()
    submitted_sql = None
    last_ok_query = last_query = None
    sql_history: list[dict] = []    # every SQL the model wrote, in order (run_query / submit_sql)
    tools_used: list[str] = []
    responses = []

    for step in range(1, max_steps + 1):
        if last_step_warning and step == max_steps and max_steps > 1:
            messages.append({"role": "user", "content": prompts.AGENT_LAST_STEP})
            trajectory.append({"role": "user", "content": prompts.AGENT_LAST_STEP})
        resp = llm.chat(messages, tools=TOOL_SPECS)
        responses.append(resp)
        stats["llm_calls"] += 1
        prompt_tokens += resp.prompt_tokens
        completion_tokens += resp.completion_tokens
        counted = None if (counted is None or resp.prompt_tokens_counted is None) \
            else counted + resp.prompt_tokens_counted
        llm_latency += resp.latency
        if resp.error:
            stats["llm_errors"].append(resp.error)

        calls = resp.tool_calls
        if not calls:
            calls = parse_text_tool_calls(resp.content)
            stats["text_tool_calls"] += len(calls)
        messages.append(resp.message)
        step_log = {"step": step, "role": "assistant", "content": resp.content,
                    "tool_calls": [], "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "latency": round(resp.latency, 3), "eval_s": resp.eval_s,
                    "finish_reason": resp.finish_reason}
        if resp.reasoning:
            step_log["reasoning"] = resp.reasoning
        if resp.error:
            step_log["error"] = resp.error
        trajectory.append(step_log)

        if not calls:
            stats["no_tool_turns"] += 1
            nudge = prompts.AGENT_NUDGE
            messages.append({"role": "user", "content": nudge})
            trajectory.append({"role": "user", "content": nudge})
            continue

        for call in calls:
            stats["tool_calls"] += 1
            tools_used.append(call.name)
            key = (call.name, json.dumps(call.arguments, sort_keys=True))
            if key in seen_calls:
                stats["repeated_calls"] += 1
            seen_calls.add(key)

            err = _validate(call)
            t_tool = time.perf_counter()
            if err:
                stats["malformed_calls"] += 1
                output = f"ERROR: {err}"
            elif call.name == "submit_sql":
                submitted_sql = clean_sql(str(call.arguments["sql"])) or None
                output = "Submitted."
                sql_history.append({"step": step, "tool": "submit_sql", "sql": submitted_sql})
            else:
                tool_error = False
                try:
                    output = tools.call(call.name, call.arguments)
                except ToolError as e:
                    stats["tool_errors"] += 1
                    output, tool_error = f"ERROR: {e}", True
                if call.name == "run_query":
                    sql = clean_sql(str(call.arguments["sql"]))
                    ok = not output.startswith("ERROR:")
                    last_query = sql
                    if ok:
                        last_ok_query = sql
                    elif not tool_error:
                        stats["sql_errors"] += 1
                    sql_history.append({"step": step, "tool": "run_query", "sql": sql, "ok": ok,
                                        "error": None if ok else output.splitlines()[0]})
            tool_latency += time.perf_counter() - t_tool
            output = _truncate(output)
            step_log["tool_calls"].append({"name": call.name, "arguments": call.arguments,
                                           "raw_arguments": call.raw_arguments if err else None,
                                           "from_text": call.from_text, "output": output})
            # Text-parsed calls have no native id; send results back as a user message instead.
            if call.from_text:
                messages.append({"role": "user", "content": f"Result of {call.name}:\n{output}"})
            else:
                messages.append(llm.tool_message(call, output))
            if submitted_sql is not None:
                break
        if submitted_sql is not None:
            break

    pred, source = submitted_sql, ("submit_sql" if submitted_sql is not None else None)
    if pred is None and submit_at_cap:
        if last_ok_query:
            pred, source = last_ok_query, "auto_last_ok_query"
        elif last_query:
            pred, source = last_query, "auto_last_query"
    if source and source.startswith("auto"):
        trajectory.append({"role": "runner", "content": f"Step cap reached without submit_sql; "
                           f"auto-submitted ({source}):\n{pred}"})
    return {
        "pred_sql": pred,
        "submitted": submitted_sql is not None,          # the model itself called submit_sql
        "auto_submitted": bool(source and source.startswith("auto")),
        "final_answer_source": source,                   # submit_sql | auto_last_ok_query | auto_last_query | None
        "step_limit_hit": submitted_sql is None,         # cap reached without the model submitting
        "steps": stats["llm_calls"],
        "max_steps": max_steps,
        "submit_at_cap": submit_at_cap,
        "last_ok_query": last_ok_query,
        "last_query": last_query,
        "sql_history": sql_history,
        "tools_used": tools_used,
        **{k: v for k, v in stats.items()},
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_tokens_counted": counted,
        "llm_latency": llm_latency,
        **server_timing(responses),
        "tool_latency": tool_latency,
        "latency": time.perf_counter() - t0,
        "trajectory": trajectory,
    }


__all__ = ["run_agent", "parse_text_tool_calls", "extract_sql"]
