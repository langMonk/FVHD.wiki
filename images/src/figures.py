import json
import statistics
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

RESULTS = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

THEMES = {
    "light": dict(
        surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6",
        series=["#257de0", "#f47230", "#00b894"],
        classes=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
                 "#008a17", "#6a4ce2", "#ec4647", "#8a8a8a", "#7a5230"],
        diverging=["#ec4647", "#efefef", "#257de0"],
    ),
    "dark": dict(
        surface="#0d1117", text="#e6edf3", muted="#9c9c9c", grid="#2a2f36",
        series=["#338ced", "#e76624", "#00a888"],
        classes=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b",
                 "#0aac23", "#9887ef", "#eb6263", "#9c9c9c", "#b08060"],
        diverging=["#eb6263", "#383838", "#338ced"],
    ),
}


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())["runs"]


def mean(runs, dataset, method, key):
    values = [r["scores"][key] for r in runs if r["dataset"] == dataset and r["method"] == method]
    return statistics.mean(values)


def seconds(runs, dataset, method):
    picked = [r for r in runs if r["dataset"] == dataset and r["method"] == method]
    return statistics.median((r["graph_s"] or 0) + r["embed_s"] for r in picked)


def style(theme):
    t = THEMES[theme]
    plt.rcParams.update({
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"],
        "savefig.facecolor": t["surface"], "text.color": t["text"],
        "axes.labelcolor": t["muted"], "xtick.color": t["muted"], "ytick.color": t["muted"],
        "axes.edgecolor": t["grid"], "axes.grid": True, "grid.color": t["grid"],
        "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlecolor": t["text"], "axes.titlelocation": "left", "font.size": 9.5,
        "legend.frameon": False, "axes.prop_cycle": matplotlib.cycler(color=t["series"]),
    })
    return t


def save(fig, name, theme):
    fig.savefig(OUT / f"{name}-{theme}.png", dpi=170, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def label_bars(ax, bars, fmt, t):
    for bar in bars:
        ax.annotate(fmt(bar.get_height()), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7.5, color=t["text"])


def comparison(theme):
    t = style(theme)
    runs = load("comparison")
    methods = [("fvhd", "FVHD"), ("umap", "UMAP"), ("opentsne", "t-SNE")]
    datasets = [("mnist", "MNIST"), ("emnist", "EMNIST")]
    panels = [("cf10", "Class purity (cf10)", "{:.3f}"), ("auc_rnx", "Neighbourhoods (AUC R_NX)", "{:.3f}"),
              ("triplet", "Global structure (triplet)", "{:.3f}"), (None, "Time, graph + embedding [s]", "{:.1f}")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
    x = np.arange(len(datasets))
    width = 0.26
    for ax, (key, title, fmt) in zip(axes, panels):
        for i, (method, name) in enumerate(methods):
            values = [seconds(runs, d, method) if key is None else mean(runs, d, method, key) for d, _ in datasets]
            bars = ax.bar(x + (i - 1) * width, values, width * 0.92, label=name, color=t["series"][i])
            label_bars(ax, bars, fmt.format, t)
        ax.set_xticks(x, [n for _, n in datasets])
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        if key is None:
            ax.set_yscale("log")
            ax.set_ylim(0.5, 150)
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        else:
            top = max(b.get_height() for b in ax.patches)
            ax.set_ylim(0, top * 1.15)
    axes[0].legend(loc="upper right", ncols=1, fontsize=8.5)
    fig.text(0.0, -0.04, "Higher is better, except time. 60,000 points, 5 seeds, Apple M4 Max; FVHD on MPS, the others on the CPU.",
             color=t["muted"], fontsize=8.5)
    fig.tight_layout()
    save(fig, "comparison", theme)


def history(theme):
    t = style(theme)
    steps = [("v0.2.0", "v0.2.0"), ("f01872e", "Paper\nfixes"), ("1764c44", "Distance\ntargets"),
             ("5cf4bd6", "Compiled\nstep"), ("d490bb6", "Approx.\nsearch"), ("d0f452f", "Spread,\npush avg."),
             ("6c61189", "Metal\nkernel")]
    loaded = {c: load(c) for c, _ in steps}
    panels = [("cf10", "Class purity (cf10)"), ("auc_rnx", "Neighbourhoods (AUC R_NX)"), ("triplet", "Global structure (triplet)")]
    datasets = [("mnist", "MNIST"), ("emnist", "EMNIST")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6))
    axes = axes.ravel()
    x = np.arange(len(steps))
    for ax, (key, title) in zip(axes, panels):
        for i, (d, name) in enumerate(datasets):
            y = [mean(loaded[c], d, "fvhd", key) for c, _ in steps]
            ax.plot(x, y, marker="o", markersize=5, linewidth=2, color=t["series"][i], label=name)
            ax.annotate(f"{y[-1]:.3f}", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=t["text"])
        ax.set_title(title)
    ax = axes[3]
    y = [seconds(loaded[c], "mnist", "fvhd") for c, _ in steps]
    ax.plot(x, y, marker="o", markersize=5, linewidth=2, color=t["series"][0], label="MNIST")
    for xi, yi in zip(x, y):
        ax.annotate(f"{yi:.1f}", (xi, yi), xytext=(0, 6), textcoords="offset points", ha="center",
                    fontsize=7.5, color=t["text"])
    ax.set_yscale("log")
    ax.set_ylim(0.6, 20)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_title("MNIST fit time, graph + embedding [s]")
    for ax in axes:
        ax.set_xticks(x, [s for _, s in steps], fontsize=8)
        ax.set_xlim(-0.3, len(steps) - 0.4)
    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.text(0.0, -0.02, "FVHD defaults at each milestone, 5 seeds each, from benchmarks/results/<commit>.json.",
             color=t["muted"], fontsize=8.5)
    fig.tight_layout()
    save(fig, "history", theme)


def ablation(theme):
    t = style(theme)
    runs = load("d0f452f")
    variants = [("fvhd:mutual_neighbors_epochs=None", "No late phase"),
                ("fvhd:spread=None", "No spread"),
                ("fvhd:rn_targets=unit", "Unit targets (published)"),
                ("fvhd:kernel=cauchy", "Cauchy kernel"),
                ("fvhd:rank_decay=0.5", "rank_decay=0.5")]
    columns = [(d, k) for d in ("mnist", "emnist") for k in ("cf10", "qnx15", "auc_rnx", "triplet")]
    names = {"cf10": "cf10", "qnx15": "Q_NX(15)", "auc_rnx": "AUC R_NX", "triplet": "triplet"}
    delta = np.array([[mean(runs, d, m, k) - mean(runs, d, "fvhd", k) for d, k in columns] for m, _ in variants])
    cmap = LinearSegmentedColormap.from_list("div", t["diverging"])
    fig, ax = plt.subplots(figsize=(9.5, 3.3))
    ax.imshow(np.clip(delta, -0.04, 0.04), cmap=cmap, vmin=-0.04, vmax=0.04, aspect="auto")
    for (i, j), v in np.ndenumerate(delta):
        strong = abs(v) > 0.025
        colour = "#ffffff" if strong else t["text"]
        ax.text(j, i, "0.000" if abs(v) < 0.0005 else f"{v:+.3f}", ha="center", va="center", fontsize=8.5, color=colour)
    ax.set_xticks(range(len(columns)), [names[k] for _, k in columns])
    ax.set_yticks(range(len(variants)), [n for _, n in variants])
    ax.tick_params(which="both", length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(variants)), minor=True)
    ax.grid(which="minor", color=t["surface"], linewidth=2)
    ax.axvline(3.5, color=t["surface"], linewidth=6)
    ax.xaxis.tick_top()
    ax.text(1.5, -1.25, "MNIST", ha="center", fontweight="bold", color=t["text"])
    ax.text(5.5, -1.25, "EMNIST", ha="center", fontweight="bold", color=t["text"])
    fig.text(0.0, -0.03, "Each row changes one option from the defaults. Blue: the score rises; red: it falls. "
             "5 seeds, from benchmarks/results/d0f452f.json.", color=t["muted"], fontsize=8.5)
    fig.tight_layout()
    save(fig, "ablation", theme)


def speed(theme):
    t = style(theme)
    rows = ["MPS, 60k", "MPS, 1M", "MPS, 10M", "CPU, 60k", "CPU, 1M"]
    series = [("v0.2.0", [1.54, 20.7, None, 3.45, 30.2]),
              ("compile=False", [0.67, 5.7, 108, 2.31, 20.2]),
              ("torch.compile, 0.3.0", [0.096, 1.81, 74, None, None]),
              ("compile=True", [0.062, 0.91, 38, 0.38, 6.5])]
    colors = [*t["series"], t["classes"][3]]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(rows))
    height = 0.21
    for i, (name, values) in enumerate(series):
        for j, v in enumerate(values):
            if v is None:
                continue
            offset = (i - 1.5) * height
            ax.barh(y[j] + offset, v, height * 0.9, color=colors[i], label=name if v == values[0] else None)
            ax.annotate(f"{v:g} ms", (v, y[j] + offset), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color=t["text"])
    ax.set_xscale("log")
    ax.set_xlim(0.05, 400)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yticks(y, rows)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title("Milliseconds per epoch (log scale, shorter is faster)")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.text(0.0, -0.03, "Apple M4 Max, random graphs with nn=8, python -m benchmarks speed. "
             "compile=True is the Metal kernel on MPS, the Numba kernel on the CPU.", color=t["muted"], fontsize=8.5)
    fig.tight_layout()
    save(fig, "speed", theme)


def recall(theme):
    t = style(theme)
    levels = [1.00, 0.99, 0.95, 0.90, 0.80]
    data = [("MNIST", [0.964, 0.964, 0.962, 0.959, 0.949]), ("EMNIST", [0.672, 0.671, 0.665, 0.659, 0.642])]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for i, (name, cf) in enumerate(data):
        loss = [c - cf[0] for c in cf]
        ax.plot(levels, loss, marker="o", markersize=5, linewidth=2, color=t["series"][i], label=name)
        ax.annotate(f"{name} {loss[-1]:+.3f}", (levels[-1], loss[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=t["text"])
    ax.axhline(0, color=t["muted"], linewidth=0.8)
    ax.set_xlim(1.005, 0.75)
    ax.set_xlabel("Recall of the neighbour graph")
    ax.set_title("cf10 change against an exact graph")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    save(fig, "recall", theme)


def kernels(theme):
    t = style(theme)
    d = np.linspace(0, 5, 400)
    fig, (pull, push) = plt.subplots(1, 2, figsize=(10, 3.2))
    pull.plot(d, d, linewidth=2, color=t["series"][0], label="stress")
    pull.plot(d, d / (1 + d**2 / 2), linewidth=2, color=t["series"][1], label="Cauchy")
    pull.set_ylim(0, 2.5)
    pull.set_title("Neighbour pull")
    push.plot(d, 1 - d, linewidth=2, color=t["series"][0], label="stress, target 1")
    push.plot(d, 2 * d / ((1 + d**2) * (2 + d**2)), linewidth=2, color=t["series"][1], label="Cauchy")
    push.axhline(0, color=t["muted"], linewidth=0.8)
    push.set_ylim(-1.2, 1.1)
    push.set_title("Random-pair push (negative pulls)")
    for ax in (pull, push):
        ax.set_xlabel("Distance in the embedding")
        ax.legend(fontsize=8.5)
    fig.text(0.0, -0.04, "Force on one pair, half the gradient of its term, before the weight c.",
             color=t["muted"], fontsize=8.5)
    fig.tight_layout()
    save(fig, "kernels", theme)


def epochs(theme):
    t = style(theme)
    runs = load("epochs")
    steps = [(500, 75), (750, 112), (1000, 150), (1500, 225), (2000, 300)]
    methods = [f"fvhd:epochs={e},mutual_neighbors_epochs={m}" for e, m in steps[:-1]] + ["fvhd"]
    panels = [("cf10", "Class purity (cf10)"), ("cf100", "Class purity (cf100)"), ("triplet", "Global structure (triplet)")]
    datasets = [("mnist", "MNIST"), ("emnist", "EMNIST")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    x = [e for e, _ in steps]
    for ax, (key, title) in zip(axes, panels):
        for i, (d, name) in enumerate(datasets):
            y = [mean(runs, d, m, key) - mean(runs, d, "fvhd", key) for m in methods]
            ax.plot(x, y, marker="o", markersize=5, linewidth=2, color=t["series"][i], label=name)
            ax.annotate(f"{y[0]:+.3f}", (x[0], y[0]), xytext=(0, -12 if y[0] < 0 else 6),
                        textcoords="offset points", ha="center", fontsize=8, color=t["text"])
        ax.axhline(0, color=t["muted"], linewidth=0.8)
        ax.set_title(title)
        ax.set_xticks(x, [str(e) for e in x])
        ax.set_xlim(400, 2250)
        ax.set_xlabel("epochs (late phase 15% of them)")
    axes[1].legend(loc="lower right", fontsize=8.5)
    fig.text(0.0, -0.05, "Change against the default 2000 epochs; higher is better. 5 seeds each, from benchmarks/results/epochs.json.",
             color=t["muted"], fontsize=8.5)
    fig.tight_layout()
    save(fig, "epochs", theme)


def phases(theme, embeddings, labels):
    t = style(theme)
    titles = ["Main phase only\nmutual_neighbors_epochs=None", "With the late phase\nspread=None", "Defaults\nlate phase and spread"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    rng = np.random.default_rng(0)
    shown = rng.permutation(len(labels))[:30000]
    colours = np.array(t["classes"])[labels[shown]]
    for ax, title, e in zip(axes, titles, embeddings):
        ax.scatter(e[shown, 0], e[shown, 1], s=0.6, c=colours, linewidths=0, rasterized=True)
        for k in range(10):
            centre = np.median(e[labels == k], axis=0)
            ax.text(*centre, str(k), fontsize=11, fontweight="bold", ha="center", va="center", color=t["text"],
                    bbox=dict(boxstyle="round,pad=0.15", fc=t["surface"], ec="none", alpha=0.75))
        ax.set_title(title, loc="center", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_aspect("equal", adjustable="datalim")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(0.0, 0.0, "MNIST, 60,000 images, coloured and labelled by digit. One seed.", color=t["muted"], fontsize=8.5)
    fig.tight_layout()
    save(fig, "phases", theme)


if __name__ == "__main__":
    for theme in THEMES:
        comparison(theme)
        history(theme)
        ablation(theme)
        speed(theme)
        recall(theme)
        kernels(theme)
        epochs(theme)
    if len(sys.argv) > 3:
        cached = np.load(sys.argv[3])
        for theme in THEMES:
            phases(theme, [cached["none"], cached["nospread"], cached["default"]], cached["y"])
