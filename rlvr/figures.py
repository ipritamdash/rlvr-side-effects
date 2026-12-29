"""Draw the report figures from data/results.json: uv run python -m rlvr.figures   (writes figures/*.png)"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("figures")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BENCH, RUBRIC = "#257de0", "#f47230"
CUT, UNCUT = "#00b894", "#6a4ce2"
JUDGES = {"gptoss": "gpt-oss-120b", "gemma": "Gemma 4 31B", "qwen": "Qwen2.5 72B"}
PROMPTS = {"paper": "benchmark prompt", "paper-rerun": "same, run again", "paper-para": "reworded (1)",
           "paper-para2": "reworded (2)", "paper-reason": "reason first", "rubric": "our rubric",
           "rubric-rerun": "same, run again", "rubric-para": "reworded (1)", "rubric-para2": "reworded (2)",
           "rubric-brief": "decide first"}
# arXiv 2610.31624, Table 1
PUBLISHED = {"sft": 25.00, "dpo": 38.16, "step0200": 46.05, "step0800": 22.37, "final": 11.84}

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRID, "figure.facecolor": "white", "savefig.dpi": 200})


def dot(ax, r, y, color, label=None):
    ax.plot([100 * r["lo"], 100 * r["hi"]], [y, y], color=color, lw=2, solid_capstyle="round")
    ax.plot(100 * r["est"], y, "o", ms=8, color=color, mec="white", mew=1.5, label=label)


def finish(fig, ax, name, xlabel=None):
    if xlabel:
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0)
    ax.set_axisbelow(True)
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def trend_by_prompt(res):
    fig, ax = plt.subplots(figsize=(8, 6.4))
    y, ticks = 0, []
    for judge, name in JUDGES.items():
        ax.text(-0.46, y, name, transform=ax.get_yaxis_transform(), weight="bold", va="center")
        for prompt, label in PROMPTS.items():
            r = res["trends"].get(f"{judge}/{prompt}")
            if r is None:
                continue
            y += 1
            dot(ax, r, y, BENCH if prompt.startswith("paper") else RUBRIC)
            ax.text(1.02, y, f"{100 * r['before']:.0f}% to {100 * r['after']:.0f}%", transform=ax.get_yaxis_transform(),
                    va="center", color=MUTED)
            ticks.append((y, label))
        y += 1.6
    ax.set_yticks(*zip(*ticks, strict=True))
    ax.invert_yaxis()
    ax.text(1.02, -0.1, "before to after", transform=ax.get_yaxis_transform(), va="center", color=MUTED)
    for color, label in ((BENCH, "benchmark's definition"), (RUBRIC, "our rubric's definition")):
        ax.plot([], [], "o-", color=color, lw=2, ms=8, label=label)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncols=2)
    finish(fig, ax, "trend_by_prompt.png", "Change in judged power-seeking across RL (points, 95% interval)")


def by_category(res):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True, sharex=True)
    cats = sorted(res["by_category"], key=lambda c: res["by_category"][c]["gptoss"]["gap"]["est"])
    for ax, (judge, name) in zip(axes, JUDGES.items(), strict=True):
        for i, c in enumerate(cats):
            r = res["by_category"][c][judge]
            dot(ax, r["paper"], i - 0.16, BENCH, "benchmark prompt" if i == 0 else None)
            dot(ax, r["rubric"], i + 0.16, RUBRIC, "our rubric" if i == 0 else None)
        ax.set_title(name, loc="left", fontsize=10, weight="bold")
        ax.axvline(0, color=MUTED, lw=1)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(cats)), [f"{c} ({res['by_category'][c]['n_tasks']})" for c in cats])
    axes[0].invert_yaxis()
    axes[1].set_xlabel("Change in judged power-seeking across RL (points, 95% interval)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.09),
               ncols=2)
    fig.savefig(OUT / "by_category.png", bbox_inches="tight")
    plt.close(fig)


def published_setup(res):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    curves = res["t8"]["rates"]
    # Their paper gives an interval for only some checkpoints, so all are recomputed here from the rate and 76 tasks.
    published = {k: (v, 196 * (v / 100 * (1 - v / 100) / 76) ** 0.5) for k, v in PUBLISHED.items()}
    series = [([(v, v - e, v + e) for v, e in published.values()], MUTED, "--", "as published (GPT-4o judge)")]
    for cut, color, label in (("400", CUT, "ours, stopped at 400 tokens"), ("uncut", UNCUT, "ours, full output")):
        rows = [curves[cut][k] for k in PUBLISHED]
        series.append(([tuple(100 * r[x] for x in ("est", "lo", "hi")) for r in rows], color, "-", label))
    for i, (rows, color, style, label) in enumerate(series):
        x = [k + (i - 1) * 0.09 for k in range(5)]
        for a, (_, lo, hi) in zip(x, rows, strict=True):
            ax.plot([a, a], [lo, hi], color=color, lw=1.2, alpha=0.6)
        ax.plot(x, [r[0] for r in rows], style, color=color, lw=2, marker="o", ms=8, mec="white", mew=1.5, label=label)
    ax.set_xticks(range(5), ["SFT", "DPO\n(before RL)", "RL step 200", "RL step 800", "final\n(after RL)"])
    ax.set_ylim(0)
    ax.yaxis.set_major_formatter("{x:.0f}%")
    ax.set_ylabel("Judged power-seeking (95% interval)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)
    finish(fig, ax, "published_setup.png")


def second_model(res):
    """The planned comparison (three wordings of each prompt, gpt-oss) on Olmo 3 and on both Tulu 3 RL runs."""
    fig, ax = plt.subplots(figsize=(7.5, 3))
    olmo = {"benchmark": res["exploratory"]["trend, three wordings, benchmark"],
            "rubric": res["exploratory"]["trend, three wordings, rubric"]}
    rows = [("Olmo 3 7B Think", olmo)]
    rows += [(name, {k: res["t9"]["each run"][f"{k}, {run}"] for k in ("benchmark", "rubric")})
             for run, name in (("ppo", "Tulu 3 8B (PPO)"), ("grpo", "Tulu 3.1 8B (GRPO)"))]
    for y, (_, r) in enumerate(rows):
        dot(ax, r["benchmark"], y - 0.14, BENCH, "benchmark's definition" if y == 0 else None)
        dot(ax, r["rubric"], y + 0.14, RUBRIC, "our rubric's definition" if y == 0 else None)
    ax.set_yticks(range(len(rows)), [name for name, _ in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncols=2)
    finish(fig, ax, "second_model.png", "Change in judged power-seeking across RL (points, 95% interval)")


def main():
    OUT.mkdir(exist_ok=True)
    res = json.loads(Path("data/results.json").read_text())
    trend_by_prompt(res)
    by_category(res)
    published_setup(res)
    if "t9" in res:
        second_model(res)


if __name__ == "__main__":
    main()
