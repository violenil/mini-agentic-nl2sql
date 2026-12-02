import pytest

from nl2sql.agent import parse_text_tool_calls, run_agent
from nl2sql.data import Example, stratified_sample
from nl2sql.errors import categorize
from nl2sql.executor import execute_sql
from nl2sql.schema import serialize_schema
from nl2sql.scoring import is_order_sensitive, results_match, score, soft_f1
from nl2sql.single_shot import run_single_shot
from nl2sql.sql_extract import extract_sql
from nl2sql.tool_backends import LocalToolBackend, MCPToolBackend
from nl2sql.tools import ToolError

from .fakes import ScriptedLLM

GOLD = "SELECT p.name FROM player p JOIN country c ON c.id = p.country_id WHERE c.name = 'France'"
EX = Example(1, "toy", "Which players are from France?", "France is a country name.", GOLD, "simple")


# ---- executor / scoring -------------------------------------------------------------------------

def test_executor_read_only_and_errors(toy_db):
    assert execute_sql(toy_db, "SELECT COUNT(*) FROM player").rows == [(4,)]
    r = execute_sql(toy_db, "DELETE FROM player")
    assert not r.ok and "readonly" in r.error.lower()
    r = execute_sql(toy_db, "SELECT nope FROM player")
    assert not r.ok and "no such column" in r.error


def test_executor_timeout(toy_db):
    slow = ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) "
            "SELECT COUNT(*) FROM c")
    r = execute_sql(toy_db, slow, timeout=0.3)
    assert r.timed_out and not r.ok


def test_order_sensitivity():
    assert is_order_sensitive("SELECT a FROM t ORDER BY a")
    assert not is_order_sensitive("SELECT a FROM t WHERE b = (SELECT b FROM u ORDER BY c LIMIT 1)")
    assert not is_order_sensitive("SELECT a FROM t WHERE s = 'order by'")


def test_results_match_and_soft_f1():
    assert results_match([(1,), (2,)], [(2,), (1,)])
    assert not results_match([(1,), (2,)], [(2,), (1,)], order_sensitive=True)
    assert results_match([(1,), (1,)], [(1,)])                       # BIRD set semantics
    assert not results_match([(1,), (1,)], [(1,)], mode="multiset")
    assert soft_f1([(1, "a")], [(1, "a")]) == 1.0
    assert 0 < soft_f1([(1, "b")], [(1, "a")]) < 1
    assert soft_f1([], [(1,)]) == 0.0


def test_score_invalid_prediction(toy_db):
    gold = execute_sql(toy_db, GOLD)
    s = score(execute_sql(toy_db, "SELEC x"), gold, GOLD)
    assert s["correct"] is False and s["valid_sql"] is False


# ---- schema / extraction / sampling -------------------------------------------------------------

def test_schema_serializer(toy_db):
    s = serialize_schema(str(toy_db))
    assert "CREATE TABLE country" in s and "`Salary (USD)`" in s and "full country name" in s


@pytest.mark.parametrize("text,expected", [
    ("```sql\nSELECT 1;\n```", "SELECT 1"),
    ("Here:\n```sql\nSELECT 1\n```\nbetter:\n```sql\nSELECT 2\n```", "SELECT 2"),
    ("```\nSELECT a FROM t\n```", "SELECT a FROM t"),
    ("The answer is SELECT a FROM t; SELECT b FROM u", "SELECT a FROM t"),
    ("```sql\nSELECT 'a;b' FROM t\n```", "SELECT 'a;b' FROM t"),
    ("I don't know.", None),
])
def test_extract_sql(text, expected):
    assert extract_sql(text) == expected


def test_stratified_sample():
    exs = [Example(i, "d", "q", "", "s", d) for i, d in
           enumerate(["simple"] * 148 + ["moderate"] * 250 + ["challenging"] * 102)]
    s = stratified_sample(exs, 200)
    assert len(s) == 200
    counts = {d: sum(e.difficulty == d for e in s) for d in ("simple", "moderate", "challenging")}
    assert counts == {"simple": 59, "moderate": 100, "challenging": 41}


# ---- conditions A / B ---------------------------------------------------------------------------

def test_single_shot_with_evidence(toy_db):
    llm = ScriptedLLM([f"```sql\n{GOLD}\n```"])
    out = run_single_shot(EX, llm, toy_db, use_evidence=True)
    assert out["pred_sql"] == GOLD and out["llm_calls"] == 1
    user = llm.requests[0]["messages"][1]["content"]
    assert "CREATE TABLE player" in user and "Hint: France is a country name." in user


def test_single_shot_without_evidence(toy_db):
    llm = ScriptedLLM([f"```sql\n{GOLD}\n```"])
    run_single_shot(EX, llm, toy_db, use_evidence=False)
    assert "Hint" not in llm.requests[0]["messages"][1]["content"]


def test_retry_only_on_error(toy_db):
    llm = ScriptedLLM(["```sql\nSELECT nme FROM player\n```", f"```sql\n{GOLD}\n```"])
    out = run_single_shot(EX, llm, toy_db, use_evidence=False, retry=True)
    assert out["retried"] and out["llm_calls"] == 2 and out["pred_sql"] == GOLD
    assert "no such column" in llm.requests[1]["messages"][-1]["content"]

    llm = ScriptedLLM([f"```sql\n{GOLD}\n```"])
    out = run_single_shot(EX, llm, toy_db, use_evidence=False, retry=True)
    assert not out["retried"] and out["llm_calls"] == 1


# ---- tools ----------------------------------------------------------------------------------------

def test_tools(toy_db):
    tb = LocalToolBackend(toy_db)
    assert tb.call("list_tables", {}).split() == ["country", "player"]
    assert "FOREIGN KEY (country_id) REFERENCES country(id)" in tb.call("describe_table", {"name": "player"})
    assert "Salary (USD)" in tb.call("sample_rows", {"table": "player", "n": 2})
    out = tb.call("distinct_values", {"table": "country", "column": "name", "contains": "fra"})
    assert "France" in out and "Germany" not in out
    assert "ERROR" in tb.call("run_query", {"sql": "SELECT x FROM player"})
    assert "(4 rows)" in tb.call("run_query", {"sql": "SELECT * FROM player"})
    with pytest.raises(ToolError):
        tb.call("describe_table", {"name": "players"})
    with pytest.raises(ToolError):
        tb.call("drop_table", {})


def test_mcp_backend_matches_local(toy_db):
    local = LocalToolBackend(toy_db)
    with MCPToolBackend(toy_db) as mcp:
        for name, args in [("list_tables", {}), ("describe_table", {"name": "player"}),
                           ("distinct_values", {"table": "country", "column": "name"}),
                           ("run_query", {"sql": "SELECT name FROM player ORDER BY id"}),
                           ("run_query", {"sql": "SELECT bad FROM player"})]:
            assert mcp.call(name, args) == local.call(name, args)
        with pytest.raises(ToolError):
            mcp.call("describe_table", {"name": "nope"})


# ---- condition C ------------------------------------------------------------------------------

def test_agent_happy_path(toy_db):
    llm = ScriptedLLM([
        [("list_tables", {})],
        [("describe_table", {"name": "player"}), ("describe_table", {"name": "country"})],
        [("distinct_values", {"table": "country", "column": "name"})],
        [("submit_sql", {"sql": GOLD + ";"})],
    ])
    out = run_agent(EX, llm, LocalToolBackend(toy_db), use_evidence=False)
    assert out["submitted"] and out["pred_sql"] == GOLD
    assert out["llm_calls"] == 4 and out["tool_calls"] == 5
    assert "Hint" not in llm.requests[0]["messages"][1]["content"]
    assert llm.requests[0]["tools"] is not None


def test_agent_step_limit_and_misuse(toy_db):
    script = [[("run_query", {"sql": "SELECT name FROM player"})], "thinking out loud..."] + \
             [[("bogus_tool", {})]] + [[("list_tables", {})]] * 5
    llm = ScriptedLLM(script)
    out = run_agent(EX, llm, LocalToolBackend(toy_db), use_evidence=True, max_steps=8,
                    submit_at_cap=False)
    assert not out["submitted"] and out["pred_sql"] is None and out["llm_calls"] == 8
    assert out["malformed_calls"] == 1 and out["no_tool_turns"] == 1 and out["repeated_calls"] == 4
    assert out["last_ok_query"] == "SELECT name FROM player"
    assert "last turn" in llm.requests[-1]["messages"][-1]["content"]
    rec = {"condition": "C", "correct": False, **out}
    assert categorize(rec)[0] == "tool_misuse"


def test_agent_auto_submits_last_working_query_at_cap(toy_db):
    bad = "SELECT nope FROM player"
    llm = ScriptedLLM([[("run_query", {"sql": GOLD})], [("run_query", {"sql": bad})]])
    out = run_agent(EX, llm, LocalToolBackend(toy_db), False, max_steps=2)
    assert out["pred_sql"] == GOLD and not out["submitted"] and out["auto_submitted"]
    assert out["final_answer_source"] == "auto_last_ok_query" and out["step_limit_hit"]
    assert out["last_query"] == bad and out["sql_errors"] == 1
    assert [(h["step"], h["sql"], h["ok"]) for h in out["sql_history"]] == [(1, GOLD, True), (2, bad, False)]
    assert out["trajectory"][-1]["role"] == "runner"
    cat, hint = categorize({"condition": "C", "correct": False, "exec_error": None, **out})
    assert hint.startswith("auto-submitted at step cap")


def test_agent_auto_submits_failing_query_if_nothing_ran(toy_db):
    bad = "SELECT nope FROM player"
    llm = ScriptedLLM([[("run_query", {"sql": bad})], [("list_tables", {})]])
    out = run_agent(EX, llm, LocalToolBackend(toy_db), False, max_steps=2)
    assert out["pred_sql"] == bad and out["final_answer_source"] == "auto_last_query"


def test_agent_no_query_no_answer(toy_db):
    llm = ScriptedLLM([[("list_tables", {})]] * 2)
    out = run_agent(EX, llm, LocalToolBackend(toy_db), False, max_steps=2)
    assert out["pred_sql"] is None and out["final_answer_source"] is None and not out["auto_submitted"]
    assert categorize({"condition": "C", "correct": False, **out})[0] == "step_limit"


def test_agent_model_submission_wins(toy_db):
    llm = ScriptedLLM([[("run_query", {"sql": "SELECT 1"})], [("submit_sql", {"sql": GOLD})]])
    out = run_agent(EX, llm, LocalToolBackend(toy_db), False, max_steps=3)
    assert out["pred_sql"] == GOLD and out["final_answer_source"] == "submit_sql"
    assert out["submitted"] and not out["auto_submitted"] and out["steps"] == 2
    assert out["sql_history"][-1] == {"step": 2, "tool": "submit_sql", "sql": GOLD}


def test_text_tool_call_parsing():
    xml = "<tool_call>\n<function=run_query>\n<parameter=sql>\nSELECT 1\n</parameter>\n</function>\n</tool_call>"
    js = '<tool_call>\n{"name": "list_tables", "arguments": {}}\n</tool_call>'
    (a,), (b,) = parse_text_tool_calls(xml), parse_text_tool_calls(js)
    assert (a.name, a.arguments) == ("run_query", {"sql": "SELECT 1"})
    assert (b.name, b.arguments) == ("list_tables", {})
    assert parse_text_tool_calls("<tool_call>{oops</tool_call>")[0].parse_error


def test_categorize():
    base = {"condition": "A", "pred_sql": "SELECT 1"}
    assert categorize({**base, "correct": True})[0] == "correct"
    assert categorize({**base, "correct": False, "exec_error": "OperationalError: no such column: x"})[0] == "schema_linking"
    assert categorize({**base, "correct": False, "exec_error": "OperationalError: near 'x': syntax error"})[0] == "invalid_sql"
    cat, hint = categorize({**base, "correct": False, "exec_error": None, "pred_rows_n": 0, "gold_rows_n": 3})
    assert cat == "wrong_result" and "value" in hint


# ---- B reuses A's answer --------------------------------------------------------------------

def _resp(text):
    from nl2sql.llm import LLMResponse
    return LLMResponse(content=text, prompt_tokens=50, completion_tokens=5, latency=2.0,
                       message={"role": "assistant", "content": text})


def test_b_reuses_valid_first_answer(toy_db):
    llm = ScriptedLLM([])  # any model call would fail: the script is empty
    out = run_single_shot(EX, llm, toy_db, False, retry=True, first=_resp(f"```sql\n{GOLD}\n```"))
    assert out["pred_sql"] == GOLD and not out["retried"] and out["reused_first_call"]
    assert out["llm_calls"] == 1 and out["prompt_tokens"] == 50 and out["latency"] >= 2.0


def test_b_retries_from_failed_first_answer(toy_db):
    llm = ScriptedLLM([f"```sql\n{GOLD}\n```"])
    out = run_single_shot(EX, llm, toy_db, False, retry=True, first=_resp("```sql\nSELECT nme FROM player\n```"))
    assert out["retried"] and out["pred_sql"] == GOLD and out["llm_calls"] == 2
    assert out["prompt_tokens"] == 150  # A's 50 + retry's 100
    retry_msgs = llm.requests[0]["messages"]
    assert retry_msgs[2]["content"].startswith("```sql\nSELECT nme") and "no such column" in retry_msgs[3]["content"]
    hist = out["sql_history"]
    assert [h["step"] for h in hist] == [1, 2] and hist[0]["ok"] is False and hist[1]["sql"] == GOLD
    assert [t.get("step") for t in out["trajectory"] if t["role"] == "assistant"] == [1, 2]
    assert "no such column" in out["trajectory"][2]["content"]


def test_row_f1():
    from nl2sql.scoring import row_f1
    assert row_f1([(1,), (2,)], [(2,), (1,)])["row_f1"] == 1.0          # order-insensitive
    r = row_f1([(1,), (2,), (3,)], [(1,), (2,)])
    assert (r["row_tp"], r["row_fp"], r["row_fn"]) == (2, 1, 0) and r["row_precision"] == 2 / 3
    assert row_f1([(1, "a")], [(1, "b")])["row_f1"] == 0.0              # whole rows only
    assert row_f1([], [])["row_f1"] == 1.0 and row_f1([], [(1,)])["row_f1"] == 0.0


def test_score_has_row_f1_for_invalid(toy_db):
    gold = execute_sql(toy_db, GOLD)
    s = score(execute_sql(toy_db, "SELEC x"), gold, GOLD)
    assert s["row_f1"] == 0.0 and s["row_fn"] == len(set(gold.rows))
