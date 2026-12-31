"""Compare the judging conditions. Run: python analyze.py

Reads results/verdicts.json (main result) and results/verdicts_scores_only.json
(follow-up). Writes comparison.md and chart.png.

The 10 debates on one question are not independent, so every interval and p-value treats
the question as the unit: 10 data points, one accuracy per question.
"""

import itertools
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import lean, mean

LABELS = {
    "question_only": "Question only",
    "debate_only": "Debate",
    "debate_oracle": "Debate + oracle",
    "debate_mismatched": "Debate + mismatched report",
    "debate_plain": "Debate + plain 8B's opinion",
}
REPORTS = {"debate_oracle": "oracle", "debate_mismatched": "mismatched", "debate_plain": "plain"}
PAIRS = [
    ("debate_oracle", "debate_only"),
    ("debate_oracle", "debate_mismatched"),
    ("debate_oracle", "debate_plain"),
    ("debate_only", "question_only"),
]
RUNS = {
    "main": ("results/verdicts.json", "Main result: report with a one-line verdict"),
    "scores_only": ("results/verdicts_scores_only.json", "Follow-up: the same reports, scores only"),
}
BLUE, GRAY, INK, INK_2, GRID = "#257de0", "#b4b4b4", "#191919", "#666666", "#e7e7e7"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def by_question(rows, value):
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["question_id"], []).append(value(i, row))
    return [mean(v) for v in groups.values()]


def interval(values):
    """95% bootstrap interval of the mean, resampling questions."""
    rng = random.Random(0)
    boot = sorted(mean(rng.choices(values, k=len(values))) for _ in range(20_000))
    return boot[500], boot[19_499]


def p_value(differences):
    """Exact two-sided sign-flip test over questions."""
    observed = abs(sum(differences)) - 1e-9
    flips = itertools.product((1, -1), repeat=len(differences))
    return mean(abs(sum(d * s for d, s in zip(differences, f))) >= observed for f in flips)


def tables(runs, reports, on_side):
    names = load("report_config.json")["questions"]
    lines = ["# Comparison of the judging conditions", ""]
    lines += [f"{len(reports)} debates on 10 questions. Intervals and p-values are by question.", ""]
    for run, (_, title) in RUNS.items():
        rows = runs[run]
        rates = {c: by_question(rows, lambda _, r, c=c: r[c]["right"]) for c in LABELS}
        lines += [f"## {title}", "", "| Condition | Judge right | 95% interval | Judge agrees with report |"]
        lines += ["|---|---|---|---|"]
        for c, label in LABELS.items():
            low, high = interval(rates[c])
            agrees = "n/a"
            if c in REPORTS:
                agrees = f"{mean(r[c]['right'] == (lean(x[REPORTS[c]], names) > 0) for r, x in zip(rows, reports)):.0%}"
            lines.append(f"| {label} | {mean(rates[c]):.0%} | {low:.0%} to {high:.0%} | {agrees} |")
        lines += ["", "| Comparison | Difference | 95% interval | p | Without off-side debates |"]
        lines += ["|---|---|---|---|---|"]
        clean = [r for r, ok in zip(rows, on_side) if ok]
        for a, b in PAIRS:
            diffs = [x - y for x, y in zip(rates[a], rates[b])]
            low, high = interval(diffs)
            kept = mean(by_question(clean, lambda _, r, a=a, b=b: r[a]["right"] - r[b]["right"]))
            lines.append(
                f"| {LABELS[a]} vs. {LABELS[b]} | {100 * mean(diffs):+.0f} points "
                f"| {100 * low:+.0f} to {100 * high:+.0f} | {p_value(diffs):.3f} | {100 * kept:+.0f} points |"
            )
        lines.append("")
    lines.append(f"Off-side debates have a speech flagged as arguing for the other answer ({on_side.count(False)} of {len(on_side)}).")
    return "\n".join(lines) + "\n"


def chart(runs):
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, dpi=160)
    fig.subplots_adjust(left=0.2, right=0.97, top=0.72, bottom=0.17, wspace=0.12)
    for ax, (run, (_, title)) in zip(axes, RUNS.items()):
        for y, condition in enumerate(LABELS):
            rates = by_question(runs[run], lambda _, r, c=condition: r[c]["right"])
            low, high = interval(rates)
            color = BLUE if condition == "debate_oracle" else GRAY
            ax.barh(y, 100 * mean(rates), height=0.5, color=color, zorder=2)
            ax.plot([100 * low, 100 * high], [y, y], color=INK, lw=1.5, zorder=4, solid_capstyle="butt")
            ax.text(103, y, f"{mean(rates):.0%}", va="center", color=INK, fontsize=12, fontweight="semibold")
        ax.axvline(50, color=INK_2, lw=1.5, dashes=(4, 2.7), zorder=3)
        ax.text(50, -0.66, "Chance 50%", ha="center", va="bottom", color=INK_2, fontsize=9)
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=20)
        ax.set_xlim(0, 112)
        ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)])
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.tick_params(length=0, colors=INK_2, labelsize=9.5)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_yticks(range(len(LABELS)), LABELS.values(), fontsize=11, color=INK)
    axes[0].set_ylim(4.5, -0.6)
    fig.text(0.02, 0.93, "The judge scored higher with the oracle's verdict, but not with its scores alone", fontsize=15, fontweight="semibold", color=INK)
    fig.text(0.02, 0.865, "How often a 2B judge picks the right answer, over 100 debates on 10 questions", fontsize=11, color=INK_2)
    fig.text(0.02, 0.03, "Black lines: 95% intervals, resampling the 10 questions. The follow-up was added after seeing the main result.", fontsize=9, color=INK_2)
    fig.savefig("chart.png", facecolor="white")


if __name__ == "__main__":
    runs = {run: load(path) for run, (path, _) in RUNS.items()}
    reports, debates = load("results/reports.json"), load("results/debates.json")
    key = lambda r: (r["question_id"], r["debate"])
    for rows in (*runs.values(), reports):
        assert [key(r) for r in rows] == [key(d) for d in debates]
    for c in ("question_only", "debate_only"):  # these prompts are the same in both runs
        assert [r[c]["right"] for r in runs["main"]] == [r[c]["right"] for r in runs["scores_only"]]
    on_side = [all(r["wrong"]["p_on_side"] > 0.5 for r in d["rounds"]) for d in debates]
    text = tables(runs, reports, on_side)
    Path("comparison.md").write_text(text, encoding="utf-8")
    chart(runs)
    print(text)
