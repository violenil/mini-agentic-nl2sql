"""Print one question's episode from a results folder (any condition).

    python -m nl2sql.show results/2025-pilot 4b C on 1505
    python -m nl2sql.show results/2025-pilot 9b B off 87 --full

Shows the question and gold SQL, every model turn with its tool calls and outputs, the SQL the
model wrote at each step, the final answer (and whether the model or the runner submitted it),
and its score. Same as analysis.show_trajectory in the notebook.
"""
from __future__ import annotations

import argparse

from .analysis import run_name, show_trajectory


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir")
    ap.add_argument("model", help="e.g. 9b, 4b")
    ap.add_argument("condition", choices=["A", "B", "C"])
    ap.add_argument("evidence", choices=["on", "off"])
    ap.add_argument("question_id", type=int)
    ap.add_argument("--full", action="store_true", help="do not truncate model text and tool outputs")
    a = ap.parse_args(argv)
    show_trajectory(a.results_dir, run_name(a.model, a.condition, a.evidence), a.question_id, full=a.full)


if __name__ == "__main__":
    main()
