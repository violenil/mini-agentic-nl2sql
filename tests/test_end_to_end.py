"""Runner + analysis on the toy database with a fake model (no server needed)."""
import random

import matplotlib

matplotlib.use("Agg")

from nl2sql import analysis
from nl2sql.data import Example
from nl2sql.llm import LLMResponse, ToolCall
from nl2sql.run_eval import gold_results, run_condition

QUESTIONS = [
    ("How many players are there?", "SELECT COUNT(*) FROM player", "simple"),
    ("Names of French players?", "SELECT p.name FROM player p JOIN country c ON c.id=p.country_id WHERE c.name='France'", "moderate"),
    ("Tallest player?", "SELECT name FROM player ORDER BY height DESC LIMIT 1", "challenging"),
    ("Players by height?", "SELECT name FROM player ORDER BY height", "moderate"),
]


class FakeLLM:
    """Answers correctly with probability p (agent a bit better), otherwise with a broken query."""
    model = "fake"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def _sql(self, messages, p):
        q = next(m["content"] for m in messages if m["role"] == "user")
        gold = next(g for text, g, _ in QUESTIONS if text in q)
        return gold if self.rng.random() < p else "SELECT nme FROM player"

    def chat(self, messages, tools=None):
        kw = dict(prompt_tokens=500, completion_tokens=20, prompt_tokens_counted=600, latency=0.01)
        if not tools:
            text = f"```sql\n{self._sql(messages, 0.5)}\n```"
            return LLMResponse(content=text, message={"role": "assistant", "content": text}, **kw)
        n_assistant = sum(m["role"] == "assistant" for m in messages)
        name, args = (("list_tables", {}) if n_assistant == 0
                      else ("submit_sql", {"sql": self._sql(messages, 0.7)}))
        return LLMResponse(content="", tool_calls=[ToolCall("x", name, args)],
                           message={"role": "assistant", "content": "",
                                    "tool_calls": [{"function": {"name": name, "arguments": args}}]}, **kw)

    def tool_message(self, call, content):
        return {"role": "tool", "content": content, "tool_name": call.name}


def test_runner_and_analysis(toy_db, tmp_path):
    examples = [Example(i, "toy", q, "a hint", g, d) for i, (q, g, d) in enumerate(QUESTIONS)]
    paths = {"toy": toy_db}
    golds = gold_results(examples, paths, tmp_path / "gold.pkl")
    out = tmp_path / "results"
    for model in ("m1", "m2"):
        llm = FakeLLM(seed=hash(model) % 100)
        for cond in "ABC":
            for ev in (False, True):
                run_condition(examples, paths, golds, llm, model, cond, ev, out,
                              tool_backend="local", meta={"llm": "fake"})
    # resume: nothing left to do, file unchanged
    p = run_condition(examples, paths, golds, FakeLLM(), "m1", "A", False, out, tool_backend="local")
    assert len(p.read_text().splitlines()) == 4

    df = analysis.load_results(out)
    assert len(df) == 2 * 6 * 4
    assert set(df["error_category"]) <= {"correct", "schema_linking"}
    analysis.results_table(df)
    analysis.metric_table(df)
    analysis.by_difficulty(df)
    analysis.evidence_interaction(df)
    assert analysis.f1_table(df)["row-F1 % (macro)"].notna().all()
    comp = analysis.all_paired_comparisons(df)
    assert len(comp) == 2 * 2 * 3 and comp["p_holm"].between(0, 1).all()
    analysis.cost_ratio(df)
    analysis.fix_matrix(df, "m1", False)
    analysis.plot_accuracy_by_difficulty(df, "m1")
    analysis.plot_cost_benefit(df)
    if (~df["correct"]).any():
        analysis.plot_error_breakdown(df)
        csv = analysis.export_for_labelling(df, tmp_path / "labels.csv", per_run=2)
        labelled = analysis.merge_labels(df, csv)
        assert "category" in labelled
    analysis.show_trajectory(out, "m1__C__ev-on", 0)
    # every trajectory line is self-contained: the full record plus the conversation
    for run in ("m1__A__ev-off", "m1__B__ev-on", "m1__C__ev-on"):
        t = analysis.load_trajectory(out, run, 1)
        assert {"question", "gold_sql", "pred_sql", "correct", "sql_history", "trajectory",
                "error_category", "soft_f1"} <= set(t)
        assert len(analysis.sql_history(t)) >= 1
    c = analysis.load_trajectory(out, "m1__C__ev-on", 1)
    assert c["final_answer_source"] in ("submit_sql", "auto_last_ok_query", "auto_last_query", None)
    # resuming agent results written with other agent settings is refused
    import pytest
    with pytest.raises(SystemExit):
        run_condition(examples, paths, golds, FakeLLM(), "m1", "C", True, out, tool_backend="local",
                      agent_kw={"submit_at_cap": False})


def test_b_uses_a_answers_from_disk(toy_db, tmp_path):
    examples = [Example(i, "toy", q, "", g, d) for i, (q, g, d) in enumerate(QUESTIONS)]
    paths = {"toy": toy_db}
    golds = gold_results(examples, paths, tmp_path / "gold.pkl")
    out = tmp_path / "r"
    run_condition(examples, paths, golds, FakeLLM(seed=1), "m", "A", False, out, tool_backend="local")
    run_condition(examples, paths, golds, FakeLLM(seed=99), "m", "B", False, out, tool_backend="local")
    import pandas as pd
    a = pd.read_json(out / "m__A__ev-off.jsonl", lines=True).set_index("question_id")
    b = pd.read_json(out / "m__B__ev-off.jsonl", lines=True).set_index("question_id")
    assert b["reused_first_call"].all()
    ok = ~b["retried"]
    assert (a.loc[ok[ok].index, "pred_sql"] == b.loc[ok[ok].index, "pred_sql"]).all()
    assert (b.loc[b["retried"], "llm_calls"] == 2).all()
    assert (b["first_error"].notna() == a["exec_error"].notna()).all()


def test_interleaved_order_and_run(toy_db, tmp_path):
    from nl2sql.run_eval import interleaved_order, run_interleaved
    examples = [Example(i, "toy", q, "hint", g, d) for i, (q, g, d) in enumerate(QUESTIONS)]
    units = [(c, ev) for c in "ABC" for ev in (False, True)]
    order = interleaved_order(examples, units, {u: set() for u in units}, seed=3)
    assert len(order) == 4 * 6
    for k in range(4):  # each question is one contiguous block of 6 units, A before B
        block = order[6 * k:6 * k + 6]
        assert len({ex.question_id for ex, _, _ in block}) == 1
        for ev in (False, True):
            assert block.index(next(u for u in block if u[1:] == ("A", ev))) < \
                   block.index(next(u for u in block if u[1:] == ("B", ev)))

    paths = {"toy": toy_db}
    golds = gold_results(examples, paths, tmp_path / "gold.pkl")
    out = tmp_path / "r"
    run_interleaved(examples[:2], paths, golds, FakeLLM(seed=5), "m", "ABC", [False, True], out,
                    tool_backend="local", meta={"interleaved": True})
    run_interleaved(examples, paths, golds, FakeLLM(seed=6), "m", "ABC", [False, True], out,
                    tool_backend="local", meta={"interleaved": True})  # resume: only q2, q3 remain
    import pandas as pd
    df = analysis.load_results(out)
    assert len(df) == 24 and df.groupby("run").size().eq(4).all()
    assert sorted(df["run_order"]) == list(range(24))
    a = df[df.condition == "A"].set_index(["question_id", "evidence"])
    b = df[df.condition == "B"].set_index(["question_id", "evidence"])
    assert b["reused_first_call"].astype(bool).all()
    keep = b.index[~b["retried"].astype(bool)]
    assert (a.loc[keep, "pred_sql"] == b.loc[keep, "pred_sql"]).all()
    analysis.throughput_by_condition(df)
    analysis.plot_throughput_drift(df, "m")
    assert analysis.steps_summary(df)["n"].sum() == 8
    assert analysis.step_cap_table(df)["questions"].sum() == 8
    analysis.plot_steps_distribution(df, "m")
    analysis.plot_step_cap_tradeoff(df)
