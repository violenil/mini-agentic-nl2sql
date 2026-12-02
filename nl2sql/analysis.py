"""Analysis helpers for the notebook: tables, statistics, charts, error analysis, trajectories."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .sql_extract import extract_sql
from .errors import MANUAL_CATEGORIES

DIFF_ORDER = ["simple", "moderate", "challenging"]
COND_LABEL = {"A": "A single-shot", "B": "B +retry", "C": "C agent"}


# ---- loading ----------------------------------------------------------------------------------

def load_results(results_dir: str | Path) -> pd.DataFrame:
    """All run JSONL files of one results folder in one DataFrame."""
    files = sorted(Path(results_dir).glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no result files in {results_dir}")
    df = pd.concat([pd.read_json(p, lines=True) for p in files], ignore_index=True)
    df["ev"] = np.where(df["evidence"], "with evidence", "without evidence")
    df["cond_label"] = df["condition"].map(COND_LABEL)
    df["tokens"] = df["prompt_tokens_counted"].fillna(df["prompt_tokens"]) + df["completion_tokens"]
    df["tokens_reported"] = df["prompt_tokens"] + df["completion_tokens"]
    df["difficulty"] = pd.Categorical(df["difficulty"], DIFF_ORDER, ordered=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    for c in ("server_prompt_eval_s", "server_eval_s", "server_load_s"):
        if c not in df:  # runs made before server timing was logged
            df[c] = np.nan
    df["server_s"] = df["server_prompt_eval_s"] + df["server_eval_s"]
    for c in ("row_f1", "row_precision", "row_recall", "row_tp", "row_fp", "row_fn"):
        if c not in df:  # runs scored before row-F1 existed: run `python -m nl2sql.rescore <dir>`
            df[c] = np.nan
    df["decode_tok_s"] = df["completion_tokens"] / df["server_eval_s"].where(df["server_eval_s"] > 0)
    # questions whose gold SQL failed to run are excluded from accuracy
    df = df[df["correct"].notna()].copy()
    df["correct"] = df["correct"].astype(bool)
    return df


def complete_questions(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only questions present in every run, so all comparisons are paired."""
    runs = df["run"].nunique()
    counts = df.groupby("question_id")["run"].nunique()
    return df[df["question_id"].isin(counts[counts == runs].index)]


# ---- statistics -------------------------------------------------------------------------------

def bootstrap_ci(x, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return tuple(np.quantile(means, [alpha / 2, 1 - alpha / 2]))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired_comparison(df: pd.DataFrame, model: str, evidence: bool, base: str = "A",
                      other: str = "C") -> dict:
    """Paired accuracy difference other - base on the same questions, with McNemar test."""
    sub = df[(df["model"] == model) & (df["evidence"] == evidence)]
    w = sub.pivot_table(index="question_id", columns="condition", values="correct", aggfunc="first")
    w = w[[base, other]].dropna().astype(bool)
    b = int((w[base] & ~w[other]).sum())   # base right, other wrong
    c = int((~w[base] & w[other]).sum())   # other right, base wrong
    diff = (w[other].astype(int) - w[base].astype(int)).to_numpy()
    lo, hi = bootstrap_ci(diff)
    return {"model": model, "evidence": evidence, "base": base, "other": other, "n": len(w),
            "EX base": 100 * w[base].mean(), "EX other": 100 * w[other].mean(),
            "diff pp": 100 * diff.mean(), "ci low": 100 * lo, "ci high": 100 * hi,
            "only base right": b, "only other right": c, "p_mcnemar": mcnemar_exact(b, c)}


def all_paired_comparisons(df: pd.DataFrame, pairs=(("A", "C"), ("B", "C"), ("A", "B"))) -> pd.DataFrame:
    rows = []
    for model in sorted(df["model"].unique()):
        for ev in (False, True):
            for base, other in pairs:
                have = set(df[(df["model"] == model) & (df["evidence"] == ev)]["condition"])
                if {base, other} <= have:
                    rows.append(paired_comparison(df, model, ev, base, other))
    out = pd.DataFrame(rows)
    if not out.empty:  # Holm correction over all tests in the table
        order = out["p_mcnemar"].argsort().to_numpy()
        m, running = len(out), 0.0
        holm = np.empty(m)
        for rank, idx in enumerate(order):
            running = max(running, min(1.0, (m - rank) * out["p_mcnemar"].iloc[idx]))
            holm[idx] = running
        out["p_holm"] = holm
    return out.round(3)


# ---- tables -----------------------------------------------------------------------------------

def _micro_f1(g: pd.DataFrame) -> float:
    """Row-F1 pooled over all questions: sum TP/FP/FN first, then compute F1. Questions with
    large results weigh more; macro (mean of per-question F1) weighs every question equally."""
    tp, fp, fn = g["row_tp"].sum(min_count=1), g["row_fp"].sum(min_count=1), g["row_fn"].sum(min_count=1)
    if pd.isna(tp) or tp + fp + fn == 0:
        return np.nan
    return 100 * 2 * tp / (2 * tp + fp + fn)


def f1_table(df: pd.DataFrame) -> pd.DataFrame:
    """EX next to the partial-credit metrics, per model x condition x evidence.
    EX: whole result must match. Soft-F1: BIRD's official partial credit (cell overlap, rows
    matched by position). Row-F1: share of whole rows matched, order-insensitive; macro = mean of
    per-question F1, micro = pooled over all rows. 'near misses' = wrong answers with row-F1 > 0."""
    g = df.groupby(["model", "cond_label", "ev"])
    wrong = df[~df["correct"]]
    gw = wrong.groupby(["model", "cond_label", "ev"])
    t = pd.DataFrame({
        "n": g.size(),
        "EX %": 100 * g["correct"].mean(),
        "Soft-F1 %": 100 * g["soft_f1"].mean(),
        "row-F1 % (macro)": 100 * g["row_f1"].mean(),
        "row-F1 % (micro)": g.apply(_micro_f1, include_groups=False),
        "row precision %": 100 * g["row_precision"].mean(),
        "row recall %": 100 * g["row_recall"].mean(),
        "near misses": gw["row_f1"].apply(lambda x: int((x > 0).sum())),
    })
    t["near misses"] = t["near misses"].fillna(0).astype(int)
    return t.round(1)


def results_table(df: pd.DataFrame, value: str = "correct") -> pd.DataFrame:
    """Main table: rows = model x condition, columns = without / with evidence (EX % with 95% CI)."""
    def fmt(x):
        lo, hi = bootstrap_ci(x)
        return f"{100 * x.mean():.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"

    t = df.groupby(["model", "cond_label", "ev"])[value].apply(fmt).unstack("ev")
    return t[[c for c in ("without evidence", "with evidence") if c in t.columns]]


def metric_table(df: pd.DataFrame) -> pd.DataFrame:
    """Every metric per model x condition x evidence."""
    g = df.groupby(["model", "cond_label", "ev"], observed=True)
    t = pd.DataFrame({
        "n": g.size(),
        "EX %": 100 * g["correct"].mean(),
        "Soft-F1 %": 100 * g["soft_f1"].mean(),
        "row-F1 % (macro)": 100 * g["row_f1"].mean(),
        "row-F1 % (micro)": g.apply(_micro_f1, include_groups=False),
        "valid SQL %": 100 * g["valid_sql"].mean(),
        "tokens/q": g["tokens"].mean(),
        "tokens/q (server-reported)": g["tokens_reported"].mean(),
        "completion tok/q": g["completion_tokens"].mean(),
        "sec/q": g["latency"].mean(),
        "server compute sec/q": g["server_s"].mean(),
        "decode tok/s": g["completion_tokens"].sum() / g["server_eval_s"].sum(min_count=1),
        "LLM calls/q": g["llm_calls"].mean(),
        "tool calls/q": g["tool_calls"].mean(),
    })
    if "submitted" in df:
        c = df[df["condition"] == "C"].groupby(["model", "cond_label", "ev"], observed=True)
        t["step-limit %"] = 100 * c["step_limit_hit"].mean()
        if "auto_submitted" in df:
            t["auto-submitted %"] = 100 * c["auto_submitted"].mean()
        t["malformed calls/q"] = c["malformed_calls"].mean()
        t["repeated calls/q"] = c["repeated_calls"].mean()
    return t.round(2)


def cost_ratio(df: pd.DataFrame, base: str = "A",
               cols=("tokens", "latency", "llm_calls")) -> pd.DataFrame:
    """RQ2: mean cost of each condition divided by the base condition's (same model, evidence)."""
    m = df.groupby(["model", "ev", "condition"])[list(cols)].mean()
    ratio = m / m.xs(base, level="condition").reindex(m.droplevel("condition").index).to_numpy()
    return ratio.round(2).add_suffix(f" / {base}")


def by_difficulty(df: pd.DataFrame) -> pd.DataFrame:
    t = (df.groupby(["model", "cond_label", "ev", "difficulty"], observed=True)["correct"].mean()
         .mul(100).unstack("difficulty").round(1))
    n = df.drop_duplicates("question_id")["difficulty"].value_counts()
    t.columns = [f"{c} (n={n.get(c, 0)})" for c in t.columns]
    return t


def evidence_interaction(df: pd.DataFrame) -> pd.DataFrame:
    """RQ4: does evidence shrink the agent's advantage? gap = EX(C) - EX(A), without vs with."""
    acc = df.groupby(["model", "condition", "evidence"])["correct"].mean().mul(100).unstack("evidence")
    acc.columns = ["EX without", "EX with"]
    acc["evidence gain"] = acc["EX with"] - acc["EX without"]
    rows = []
    for model in acc.index.get_level_values(0).unique():
        a = acc.loc[model]
        if {"A", "C"} <= set(a.index):
            rows.append({"model": model,
                         "agent gap without evidence": a.loc["C", "EX without"] - a.loc["A", "EX without"],
                         "agent gap with evidence": a.loc["C", "EX with"] - a.loc["A", "EX with"],
                         "evidence gain A": a.loc["A", "evidence gain"],
                         "evidence gain C": a.loc["C", "evidence gain"],
                         "interaction (gap with - gap without)":
                             (a.loc["C", "EX with"] - a.loc["A", "EX with"])
                             - (a.loc["C", "EX without"] - a.loc["A", "EX without"])})
    return acc.round(1), pd.DataFrame(rows).round(1)


def fix_matrix(df: pd.DataFrame, model: str, evidence: bool, base: str = "A", other: str = "C") -> pd.DataFrame:
    """RQ3: for each error category of the base condition, how often the other condition gets it right.
    Rows = base category, columns = other condition's category."""
    sub = df[(df["model"] == model) & (df["evidence"] == evidence)]
    col = "category" if "category" in sub else "error_category"
    w = sub.pivot_table(index="question_id", columns="condition", values=col, aggfunc="first")
    return pd.crosstab(w[base], w[other], margins=True).rename_axis(index=f"{base}: category",
                                                                    columns=f"{other}: category")


def error_breakdown(df: pd.DataFrame, normalize: bool = True) -> pd.DataFrame:
    col = "category" if "category" in df else "error_category"
    wrong = df[~df["correct"]]
    t = wrong.groupby(["model", "cond_label", "ev"])[col].value_counts(normalize=normalize).unstack(col)
    return (t * 100 if normalize else t).fillna(0).round(1)


# ---- manual error labelling -------------------------------------------------------------------

def export_for_labelling(df: pd.DataFrame, path: str | Path, per_run: int = 30, seed: int = 0) -> Path:
    """Write a CSV of wrong answers (up to per_run per run) with an empty `manual_category` column.
    Allowed labels: errors.MANUAL_CATEGORIES."""
    wrong = df[~df["correct"]]
    sample = wrong.sample(frac=1, random_state=seed).groupby("run").head(per_run)
    cols = ["run", "model", "condition", "evidence", "question_id", "db_id", "difficulty",
            "question", "gold_sql", "pred_sql", "exec_error", "error_category", "error_hint"]
    out = sample[cols].copy()
    out["manual_category"] = ""
    out["notes"] = ""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.sort_values(["question_id", "run"]).to_csv(path, index=False)
    print(f"{len(out)} rows -> {path}. Labels: {', '.join(MANUAL_CATEGORIES)}")
    return path


def merge_labels(df: pd.DataFrame, labels_csv: str | Path) -> pd.DataFrame:
    """Add a `category` column: the manual label where present, else the automatic category."""
    lab = pd.read_csv(labels_csv)[["run", "question_id", "manual_category"]].dropna()
    lab = lab[lab["manual_category"].astype(str).str.strip() != ""]
    unknown = set(lab["manual_category"]) - set(MANUAL_CATEGORIES)
    if unknown:
        print(f"[warn] unknown labels: {unknown}")
    out = df.merge(lab, on=["run", "question_id"], how="left")
    out["category"] = np.where(out["manual_category"].notna(), out["manual_category"], out["error_category"])
    return out


# ---- charts -----------------------------------------------------------------------------------

_COLORS = {"A": "#7a869a", "B": "#3d8bd9", "C": "#e07b39"}


def plot_accuracy_by_difficulty(df: pd.DataFrame, model: str):
    import matplotlib.pyplot as plt

    sub = df[df["model"] == model]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, ev in zip(axes, (False, True)):
        s = sub[sub["evidence"] == ev]
        acc = s.groupby(["difficulty", "condition"], observed=True)["correct"].mean().mul(100).unstack()
        x = np.arange(len(acc.index))
        width = 0.8 / max(1, len(acc.columns))
        for i, cond in enumerate(acc.columns):
            ax.bar(x + i * width - 0.4 + width / 2, acc[cond], width, label=COND_LABEL[cond],
                   color=_COLORS[cond])
        ax.set_xticks(x, acc.index.astype(str))
        ax.set_title(f"{model}, {'with' if ev else 'without'} evidence")
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Execution accuracy (%)")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_cost_benefit(df: pd.DataFrame, cost: str = "tokens"):
    import matplotlib.pyplot as plt

    g = df.groupby(["model", "condition", "evidence"]).agg(acc=("correct", "mean"), cost=(cost, "mean"))
    g = g.reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    markers = {m: k for m, k in zip(sorted(g["model"].unique()), "os^D")}
    for _, r in g.iterrows():
        ax.scatter(r["cost"], 100 * r["acc"], s=70, color=_COLORS[r["condition"]],
                   marker=markers[r["model"]], facecolors=_COLORS[r["condition"]] if r["evidence"] else "white",
                   linewidths=1.8)
        ax.annotate(f"{r['model']} {r['condition']}{'+ev' if r['evidence'] else ''}",
                    (r["cost"], 100 * r["acc"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel({"tokens": "Tokens per question (log)", "latency": "Seconds per question (log)"}.get(cost, cost))
    ax.set_ylabel("Execution accuracy (%)")
    ax.set_title("Accuracy vs. cost (filled = with evidence)")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_error_breakdown(df: pd.DataFrame):
    import matplotlib.pyplot as plt

    t = error_breakdown(df, normalize=False)
    ax = t.plot(kind="barh", stacked=True, figsize=(9, 0.45 * len(t) + 1.5), colormap="tab10", width=0.8)
    ax.set_xlabel("Wrong answers")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.figure.tight_layout()
    return ax.figure


def plot_throughput_drift(df: pd.DataFrame, model: str | None = None):
    """Decode speed (tokens/s, from Ollama's own timing) over wall-clock time, one dot per
    question and condition. A downward trend means the machine slowed down during the run;
    if the conditions ran in separate blocks, that slowdown is confounded with the condition."""
    import matplotlib.pyplot as plt

    sub = df if model is None else df[df["model"] == model]
    sub = sub.dropna(subset=["decode_tok_s"])
    fig, ax = plt.subplots(figsize=(10, 3.8))
    if sub.empty:
        ax.text(0.5, 0.5, "no server timing in these runs", ha="center", transform=ax.transAxes)
        return fig
    t0 = sub["timestamp"].min()
    for cond, g in sub.groupby("condition"):
        hours = (g["timestamp"] - t0).dt.total_seconds() / 3600
        ax.scatter(hours, g["decode_tok_s"], s=12, alpha=0.6, color=_COLORS[cond], label=COND_LABEL[cond])
    ax.set_xlabel("Hours since start of run")
    ax.set_ylabel("Decode speed (tokens/s)")
    ax.set_title(f"Throughput over time{' — ' + model if model else ''}")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def throughput_by_condition(df: pd.DataFrame) -> pd.DataFrame:
    """Decode speed per condition: if conditions ran under the same machine state, these should be
    close (the agent's longer prompts lower it slightly). Large gaps point to drift."""
    g = df.groupby(["model", "cond_label", "ev"])
    return pd.DataFrame({
        "decode tok/s": g["completion_tokens"].sum() / g["server_eval_s"].sum(min_count=1),
        "model reloads": g["server_load_s"].apply(lambda x: int((x > 1).sum())),
        "interleaved": g["interleaved"].first() if "interleaved" in df else False,
    }).round(1)


def _agent_runs(df: pd.DataFrame) -> pd.DataFrame:
    c = df[df["condition"] == "C"].copy()
    if c.empty:
        raise ValueError("no agent (condition C) results")
    if "max_steps" not in c:
        c["max_steps"] = config.MAX_STEPS
    c["max_steps"] = c["max_steps"].fillna(config.MAX_STEPS).astype(int)
    if "auto_submitted" not in c:  # runs made before the runner auto-submitted at the cap
        c["auto_submitted"] = False
    c["auto_submitted"] = c["auto_submitted"].fillna(False).astype(bool)
    c["submitted"] = c["submitted"].astype(bool)
    return c


def steps_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Agent step use, accuracy and cost per model x step cap x evidence. Concatenate results from
    several folders (e.g. 8- and 15-step runs) to compare caps. 'EX % stopped early' vs 'used all
    steps' is descriptive only: harder questions take more steps, so it is not the effect of the cap
    (compare caps on the same questions for that)."""
    c = _agent_runs(df)
    c["all_steps"] = c["steps"] == c["max_steps"]
    c["last_step_submit"] = c["all_steps"] & c["submitted"].astype(bool)
    c["limit_hit"] = c["step_limit_hit"].astype(bool)
    g = c.groupby(["model", "max_steps", "ev"])
    return pd.DataFrame({
        "n": g.size(),
        "mean steps": g["steps"].mean(),
        "median steps": g["steps"].median(),
        "% using all steps": 100 * g["all_steps"].mean(),
        "% submitted on last step": 100 * g["last_step_submit"].mean(),
        "% step limit hit": 100 * g["limit_hit"].mean(),
        "% auto-submitted": 100 * g["auto_submitted"].mean(),
        "EX %": 100 * g["correct"].mean(),
        "EX % auto-submitted": 100 * c[c["auto_submitted"]].groupby(["model", "max_steps", "ev"])["correct"].mean(),
        "EX % stopped early": 100 * c[~c["all_steps"]].groupby(["model", "max_steps", "ev"])["correct"].mean(),
        "EX % used all steps": 100 * c[c["all_steps"]].groupby(["model", "max_steps", "ev"])["correct"].mean(),
        "tokens/q": g["tokens"].mean(),
        "sec/q": g["latency"].mean(),
    }).round(1)


def step_cap_table(df: pd.DataFrame) -> pd.DataFrame:
    """One table for comparing agent step caps, per model x evidence x cap:
    questions, mean steps, EX (correct/n), questions fixed/broken vs. the smallest cap on the same
    questions, EX for episodes that stopped early vs. used all steps (with group sizes), cost.
    The early/all-steps split is descriptive (harder questions take more steps); the paired
    'vs. smallest cap' column is the effect of the cap."""
    c = _agent_runs(df)
    c["all_steps"] = c["steps"] == c["max_steps"]

    def frac(x: pd.Series) -> str:
        return f"{int(x.sum())}/{len(x)} ({100 * x.mean():.0f}%)" if len(x) else "–"

    rows = []
    for (model, ev), g in c.groupby(["model", "evidence"]):
        caps = sorted(g["max_steps"].unique())
        base = g[g["max_steps"] == caps[0]].set_index("question_id")["correct"]
        for cap in caps:
            sub = g[g["max_steps"] == cap]
            if cap == caps[0]:
                delta = "(reference)"
            else:
                cur = sub.set_index("question_id")["correct"]
                common = base.index.intersection(cur.index)
                b, k = base[common].astype(bool), cur[common].astype(bool)
                fixed, broken = int((~b & k).sum()), int((b & ~k).sum())
                delta = f"+{fixed} / -{broken} (net {fixed - broken:+d}, n={len(common)})"
            early, full = sub[~sub["all_steps"]], sub[sub["all_steps"]]
            rows.append({
                "model": model, "evidence": "with" if ev else "without", "step cap": cap,
                "questions": len(sub),
                "mean steps": round(sub["steps"].mean(), 1),
                "EX": frac(sub["correct"]),
                f"vs. {caps[0]} steps: fixed / broken": delta,
                "EX stopped early": frac(early["correct"]),
                "EX used all steps": frac(full["correct"]),
                "EX auto-submitted": frac(sub[sub["auto_submitted"]]["correct"]),
                "tokens/q": round(sub["tokens"].mean()),
                "sec/q": round(sub["latency"].mean(), 1),
            })
    return pd.DataFrame(rows).set_index(["model", "evidence", "step cap"])


def plot_steps_distribution(df: pd.DataFrame, model: str | None = None):
    """Share of questions by the step on which the agent's episode ended, one panel per evidence
    setting and one bar per step cap. Each bar is split into correct (dark) and wrong (light);
    hatched parts are episodes where the model never called submit_sql (the runner auto-submitted
    its last query, or there was none). The dark parts of all bars of one cap add up to its EX.
    Dashed lines mark the caps."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    c = _agent_runs(df)
    if model is not None:
        c = c[c["model"] == model]
    caps = sorted(c["max_steps"].unique())
    evs = [e for e in (False, True) if e in set(c["evidence"])]
    fig, axes = plt.subplots(1, len(evs), figsize=(6.5 * len(evs), 4), sharey=True, squeeze=False)
    palette = ["#3d8bd9", "#e07b39", "#4aa564", "#8e6bbf"]
    width = 0.8 / len(caps)
    steps = np.arange(1, max(caps) + 1)
    for ax, ev in zip(axes[0], evs):
        for i, cap in enumerate(caps):
            sub = c[(c["max_steps"] == cap) & (c["evidence"] == ev)]
            if sub.empty:
                continue
            n = len(sub)
            own, ok = sub["submitted"], sub["correct"]
            # correct (solid) before wrong (light); hatched = the model did not call submit_sql
            # (auto-submitted by the runner, or no answer at all)
            parts = [(own & ok, 1.0, None), (~own & ok, 1.0, "///"),
                     (own & ~ok, 0.3, None), (~own & ~ok, 0.3, "///")]
            x = steps + (i - (len(caps) - 1) / 2) * width
            color = palette[i % len(palette)]
            bottom = np.zeros(len(steps))
            for mask, alpha, hatch in parts:
                h = np.array([sub[mask]["steps"].eq(s).sum() for s in steps]) / n * 100
                ax.bar(x, h, width, bottom=bottom, color=color, alpha=alpha, hatch=hatch,
                       edgecolor="white" if hatch else None, lw=0)
                bottom += h
            ax.axvline(cap + 0.5, color=color, ls="--", lw=1)
            ax.annotate(f"cap {cap}: EX {100 * sub['correct'].mean():.0f}%", xy=(0.98, 0.95 - 0.08 * i),
                        xycoords="axes fraction", ha="right", color=color, fontsize=9)
        ax.set_xticks(steps)
        ax.set_xlabel("Step on which the episode ended")
        ax.set_title(f"{'with' if ev else 'without'} evidence" + (f" — {model}" if model else ""))
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Questions (%)")
    handles = [Patch(color=palette[i % len(palette)], label=f"cap {cap}") for i, cap in enumerate(caps)]
    handles += [Patch(color="grey", label="correct"), Patch(color="grey", alpha=0.3, label="wrong"),
                Patch(facecolor="grey", edgecolor="white", hatch="///",
                      label="not submitted by the model (auto-submitted / none)")]
    axes[0][0].legend(handles=handles, frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def plot_step_cap_tradeoff(df: pd.DataFrame):
    """EX against tokens per question for each step cap (one line per model and evidence setting).
    Rising to the right = the extra budget buys accuracy; flat = it only costs tokens."""
    import matplotlib.pyplot as plt

    c = _agent_runs(df)
    g = c.groupby(["model", "ev", "max_steps"]).agg(ex=("correct", "mean"), tokens=("tokens", "mean"),
                                                    n=("correct", "size")).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    styles = {"without evidence": ("#7a869a", "o"), "with evidence": ("#e07b39", "s")}
    for (model, ev), line in g.groupby(["model", "ev"]):
        color, marker = styles.get(ev, ("black", "o"))
        line = line.sort_values("max_steps")
        ax.plot(line["tokens"], 100 * line["ex"], marker=marker, color=color, label=f"{model}, {ev}")
        for _, r in line.iterrows():
            ax.annotate(f"{r['max_steps']} steps", (r["tokens"], 100 * r["ex"]),
                        textcoords="offset points", xytext=(6, -12), fontsize=8, color=color)
    ax.set_xlabel("Tokens per question")
    ax.set_ylabel("Execution accuracy (%)")
    lo, hi = int(g["n"].min()), int(g["n"].max())
    ax.set_title(f"Agent: accuracy vs. cost by step cap (n={lo if lo == hi else f'{lo}–{hi}'} per point)")
    ax.margins(x=0.08, y=0.12)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# ---- trajectories -----------------------------------------------------------------------------

def run_name(model: str, condition: str, evidence: bool | str) -> str:
    """File stem of one run, e.g. run_name('4b', 'C', True) -> '4b__C__ev-on'."""
    ev = evidence if isinstance(evidence, str) else ("on" if evidence else "off")
    return f"{model}__{condition}__ev-{ev}"


def load_trajectory(results_dir: str | Path, run: str, question_id: int) -> dict | None:
    """One question of one run: the full record (scores, costs, prediction, ...) plus 'trajectory'.
    Trajectory files written before the record was copied into them hold fewer fields; the
    record is then merged in from the run file."""
    results_dir = Path(results_dir)
    found = None
    for line in (results_dir / "trajectories" / f"{run}.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if rec["question_id"] == question_id:
            found = rec  # keep the last line (a rerun question appears once per attempt)
    if found is not None and "condition" not in found:
        for line in (results_dir / f"{run}.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["question_id"] == question_id:
                found = {**r, **found}
    return found


def sql_history(rec: dict) -> pd.DataFrame:
    """Every SQL the model wrote in one episode, in order, with whether it ran. Uses the logged
    sql_history, or rebuilds it from the trajectory for older runs."""
    hist = rec.get("sql_history")
    if hist is None:
        hist = []
        for t in rec["trajectory"]:
            if t.get("role") != "assistant":
                continue
            for c in t.get("tool_calls", []):
                if c["name"] in ("run_query", "submit_sql") and c.get("arguments"):
                    out = c.get("output", "")
                    hist.append({"step": t.get("step"), "tool": c["name"], "sql": c["arguments"].get("sql"),
                                 "ok": None if c["name"] == "submit_sql" else not out.startswith("ERROR:")})
            if rec.get("condition") in ("A", "B"):
                hist.append({"step": t.get("step"), "sql": extract_sql(t.get("content", ""))})
    return pd.DataFrame(hist)


def show_trajectory(results_dir: str | Path, run: str, question_id: int, max_output: int = 600,
                    full: bool = False) -> None:
    """Print one episode: question, gold SQL, every model turn and tool result, the SQL history and
    the final answer with its score. full=True prints tool outputs untruncated."""
    rec = load_trajectory(results_dir, run, question_id)
    if rec is None:
        print("not found")
        return
    clip = (lambda x: x) if full else (lambda x: x[:max_output] + (" ..." if len(x) > max_output else ""))
    print(f"=== {run} | question {question_id} | {rec.get('db_id', '')} | {rec.get('difficulty', '')} "
          f"| correct={rec['correct']} ===")
    if rec.get("question"):
        print(f"question: {rec['question']}\ngold SQL: {rec.get('gold_sql')}")
    for t in rec["trajectory"]:
        if t["role"] != "assistant":
            print(f"\n[{t['role']}] {t['content']}")
            continue
        head = f"\n[assistant step {t.get('step', '')}]"
        if t.get("reasoning"):
            print(f"{head} <reasoning> {clip(t['reasoning'])}")
            head = ""
        if t.get("content"):
            print(f"{head} {clip(t['content'])}")
            head = ""
        for c in t.get("tool_calls", []):
            print(f"{head} -> {c['name']}({json.dumps(c['arguments'], ensure_ascii=False)})")
            head = ""
            print("   " + clip(c["output"]).replace("\n", "\n   "))
        if t.get("error"):
            print(f"   [LLM error] {t['error']}")
    hist = sql_history(rec)
    if len(hist):
        print("\n--- SQL history ---")
        with pd.option_context("display.max_colwidth", None, "display.width", 200):
            print(hist.to_string(index=False))
    src = rec.get("final_answer_source")
    print(f"\nprediction{f' ({src})' if src else ''}: {rec['pred_sql']}")
    if "error_category" in rec:
        print(f"category: {rec['error_category']}" + (f" ({rec['error_hint']})" if rec.get("error_hint") else ""))
    if rec.get("soft_f1") is not None:
        print(f"Soft-F1: {rec['soft_f1']:.2f}  row-F1: {rec.get('row_f1')}")


def interesting_cases(df: pd.DataFrame, model: str, evidence: bool = False) -> dict[str, list[int]]:
    """Question ids for picking example trajectories: agent fixes, agent breaks, both wrong."""
    sub = df[(df["model"] == model) & (df["evidence"] == evidence)]
    w = sub.pivot_table(index="question_id", columns="condition", values="correct", aggfunc="first")
    if not {"A", "C"} <= set(w.columns):
        return {}
    w = w.dropna().astype(bool)
    return {"agent_fixes": w.index[~w["A"] & w["C"]].tolist(),
            "agent_breaks": w.index[w["A"] & ~w["C"]].tolist(),
            "both_wrong": w.index[~w["A"] & ~w["C"]].tolist()}
