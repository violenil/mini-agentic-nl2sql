"""Prompt templates. Conditions share the same task instructions; only the input differs."""
from __future__ import annotations

TASK_RULES = """\
Rules:
- Write one SQLite SELECT query that answers the question.
- Return exactly the columns the question asks for, in the order asked, and nothing extra.
- Quote identifiers that contain spaces or special characters with backticks or double quotes.
- Use the exact spelling and casing of values as they are stored in the database."""

# ---- Conditions A/B --------------------------------------------------------------------------
SINGLE_SHOT_SYSTEM = f"""\
You are an expert data analyst who translates questions into SQLite queries.
You are given the complete database schema and a question.
{TASK_RULES}
Answer with the final SQL query in a single ```sql code block and nothing else."""

SINGLE_SHOT_USER = """\
Database schema:
{schema}

{question_block}"""

RETRY_USER = """\
Executing your query failed with this error:
{error}

Fix the query. Answer with the corrected SQL in a single ```sql code block and nothing else."""

# ---- Condition C -----------------------------------------------------------------------------
AGENT_SYSTEM = f"""\
You are an expert data analyst who translates questions into SQLite queries.
You do not see the database schema up front. Use the tools to explore the database:
list tables, describe them, look at sample rows and distinct values to find the exact
spelling of values, and test queries with run_query. When you are confident, call
submit_sql with your final query. You have at most {{max_steps}} turns, so explore efficiently;
an answer that is never submitted counts as wrong.
{TASK_RULES}"""

AGENT_USER = "{question_block}"

AGENT_NUDGE = "Continue by calling one of the tools. When you have the final query, call submit_sql."
AGENT_LAST_STEP = "This is your last turn. Call submit_sql now with your best query."


def question_block(question: str, evidence: str, use_evidence: bool) -> str:
    block = f"Question: {question}"
    if use_evidence and evidence:
        block += f"\nHint: {evidence}"
    return block
