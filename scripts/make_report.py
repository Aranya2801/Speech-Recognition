"""Collect runs/*/eval.json into results/ and draw the README figures.

    python scripts/make_report.py
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS, RES = ROOT / "runs", ROOT / "results"
FIG = RES / "figures"

MAIN = ["bigru_clean", "bigru_sa", "bigru_mct", "bigru_matched", "conformer_mct", "gru_mct", "gru_mct_long"]
PLOT = ["bigru_clean", "bigru_sa", "bigru_mct", "conformer_mct", "bigru_matched"]
LABEL = {
    "bigru_clean": "BiGRU, no aug",
    "bigru_sa": "BiGRU + speed/SpecAug",
    "bigru_mct": "BiGRU + speed/SpecAug + noise",
    "gru_mct": "GRU (streaming) + speed/SpecAug + noise",
    "gru_mct_long": "same GRU, 2x training",
    "conformer_mct": "Conformer + speed/SpecAug + noise",
    "bigru_matched": "BiGRU, babble + reverb also in training",
    "bigru_short": "BiGRU short recipe",
}
COLOR = {"bigru_clean": "#257de0", "bigru_sa": "#f47230", "bigru_mct": "#00b894",
         "conformer_mct": "#ec4647", "bigru_matched": "#6a4ce2", "gru_mct": "#f2a600", "gru_mct_long": "#008a17"}
SPEAKERS = ["george", "jackson", "lucas", "nicolas", "theo", "yweweler"]
SNRS = [20, 10, 5, 0]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 130, "savefig.bbox": "tight",
})


def load():
    evals = {}
    for p in sorted(RUNS.glob("*/eval.json")):
        evals[p.parent.name] = json.loads(p.read_text())
    return evals


def wer(e, cond):
    return e["conditions"][cond]["wer"]


def fig_snr(evals):
    models = [m for m in PLOT if m in evals]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, kind in zip(axes, ["white", "pink", "babble"]):
        xs = ["clean"] + [str(s) for s in SNRS]
        for m in models:
            ys = [wer(evals[m], "clean")] + [wer(evals[m], f"{kind}@{s}") for s in SNRS]
            ax.plot(xs, ys, marker="o", ms=5, lw=2, color=COLOR[m], label=LABEL[m],
                    ls="--" if m == "bigru_matched" else "-")
        title = f"{kind} noise" + ("  (unseen, except the dashed line)" if kind == "babble" else "")
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("SNR (dB)")
    axes[0].set_ylabel("digit error rate (%)")
    axes[0].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.16), fontsize=9)
    fig.savefig(FIG / "wer_vs_snr.png")
    plt.close(fig)


def fig_curves():
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for m in ["bigru_mct", "conformer_mct", "gru_mct", "gru_mct_long"]:
        h = RUNS / m / "history.csv"
        if not h.exists():
            continue
        rows = list(csv.DictReader(h.open()))
        ax.plot([int(r["epoch"]) for r in rows], [float(r["val_wer"]) for r in rows], lw=2,
                color=COLOR[m], label=LABEL[m])
    ax.set_yscale("log")
    ax.set_xlabel("epoch (4000 synthetic utterances each)")
    ax.set_ylabel("validation digit error rate (%)")
    ax.legend(fontsize=8)
    fig.savefig(FIG / "training_curves.png")
    plt.close(fig)


def fig_loso(evals):
    spk = [s for s in SPEAKERS if f"loso_{s}" in evals]
    if not spk:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    x = range(len(spk))
    w = 0.38
    clean = [wer(evals[f"loso_{s}"], "clean") for s in spk]
    noisy = [wer(evals[f"loso_{s}"], "babble@10") for s in spk]
    ax.bar([i - w / 2 - 0.01 for i in x], clean, w, color="#257de0", label="clean")
    ax.bar([i + w / 2 + 0.01 for i in x], noisy, w, color="#f47230", label="babble, 10 dB")
    if "bigru_short" in evals:
        ax.axhline(wer(evals["bigru_short"], "clean"), color=INK2, lw=1, ls="--")
        ax.text(len(spk) - 0.5, wer(evals["bigru_short"], "clean"), "  seen speakers, clean",
                color=INK2, fontsize=8, va="bottom", ha="right")
    ax.set_xticks(list(x), spk)
    ax.set_ylabel("digit error rate (%)")
    ax.set_title("held-out speaker", color=INK, fontsize=10, loc="left")
    ax.legend(fontsize=9)
    fig.savefig(FIG / "loso.png")
    plt.close(fig)


def fig_errors(evals, model="bigru_mct"):
    if model not in evals:
        return
    e = evals[model]
    conds = ["clean"] + [f"babble@{s}" for s in SNRS]
    parts = {"sub": "#257de0", "del": "#f47230", "ins": "#00b894"}
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    bottom = [0.0] * len(conds)
    for key, col in parts.items():
        vals = [100 * e["conditions"][c][key] / e["conditions"][c]["words"] for c in conds]
        ax.bar(conds, vals, 0.6, bottom=bottom, color=col, label={"sub": "substitutions", "del": "deletions",
                                                                   "ins": "insertions"}[key],
               edgecolor="white", linewidth=1)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylabel("% of reference digits")
    ax.set_title(f"{LABEL[model]}: error types under babble", color=INK, fontsize=10, loc="left")
    ax.legend(fontsize=9)
    fig.savefig(FIG / "error_types.png")
    plt.close(fig)


def fig_confusion(evals, model="conformer_mct"):
    if model not in evals:
        return
    import numpy as np

    e = evals[model]
    noisy = [c for c in e["conditions"] if c != "clean"]
    C = sum(np.array(e["conditions"][c]["confusion"], dtype=float) for c in noisy)
    rate = 100 * C / C.sum(1, keepdims=True)
    np.fill_diagonal(rate, np.nan)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    im = ax.imshow(rate, cmap="Blues", vmin=0)
    ax.grid(False)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("recognised as")
    ax.set_ylabel("spoken digit")
    for i in range(10):
        for j in range(10):
            if i != j and rate[i, j] >= 2:
                ax.text(j, i, f"{rate[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if rate[i, j] > np.nanmax(rate) * 0.6 else INK)
    ax.set_title(f"{LABEL[model]}\nsubstitutions pooled over all 15 corrupted conditions (% of spoken digit)",
                 color=INK, fontsize=9, loc="left")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(FIG / "confusions.png")
    plt.close(fig)


def tables(evals) -> str:
    out = []
    models = [m for m in MAIN if m in evals]
    head = ["model", "params", "clean"] + [f"white {s}" for s in (10, 0)] + [f"pink {s}" for s in (10, 0)] + \
           [f"babble {s}" for s in (10, 0)] + ["reverb 0.6 s", "RTF"]
    out.append("| " + " | ".join(head) + " |")
    out.append("|" + "---|" * len(head))
    for m in models:
        e = evals[m]
        lo, hi = e["conditions"]["clean"]["wer_ci95"]
        cells = [LABEL[m], f"{e['params'] / 1e6:.2f}M", f"{wer(e, 'clean'):.2f} ({lo:.2f}-{hi:.2f})"]
        for kind in ("white", "pink", "babble"):
            cells += [f"{wer(e, f'{kind}@{s}'):.2f}" for s in (10, 0)]
        cells += [f"{wer(e, 'reverb@0.6'):.2f}", f"{e['rtf_1thread']:.3f}"]
        out.append("| " + " | ".join(cells) + " |")

    out.append("\nFull grid (digit error rate %, SER % in brackets)\n")
    conds = list(evals[models[0]]["conditions"]) if models else []
    out.append("| condition | " + " | ".join(LABEL[m] for m in models) + " |")
    out.append("|---|" + "---|" * len(models))
    for c in conds:
        out.append(f"| {c} | " + " | ".join(
            f"{evals[m]['conditions'][c]['wer']:.2f} ({evals[m]['conditions'][c]['ser']:.1f})" for m in models) + " |")

    out.append("\nBeam vs greedy\n")
    out.append("| model | greedy clean | beam clean | greedy babble 5 | beam babble 5 |")
    out.append("|---|---|---|---|---|")
    for m in models:
        e = evals[m]
        if "beam" in e:
            out.append(f"| {LABEL[m]} | {wer(e, 'clean'):.2f} | {e['beam']['clean']['wer']:.2f} | "
                       f"{wer(e, 'babble@5'):.2f} | {e['beam']['babble@5']['wer']:.2f} |")

    spk = [s for s in SPEAKERS if f"loso_{s}" in evals]
    if spk:
        out.append("\nLeave-one-speaker-out\n")
        cols = ["clean", "white@10", "babble@10", "reverb@0.6"]
        out.append("| held-out speaker | " + " | ".join(cols) + " |")
        out.append("|---|" + "---|" * len(cols))
        rows = []
        for s in spk:
            vals = [wer(evals[f"loso_{s}"], c) for c in cols]
            rows.append(vals)
            out.append(f"| {s} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
        mean = [sum(r[i] for r in rows) / len(rows) for i in range(len(cols))]
        out.append("| mean | " + " | ".join(f"{v:.2f}" for v in mean) + " |")
        if "bigru_short" in evals:
            out.append("| (control: all speakers seen) | " +
                       " | ".join(f"{wer(evals['bigru_short'], c):.2f}" for c in cols) + " |")
    return "\n".join(out) + "\n"


def main():
    evals = load()
    FIG.mkdir(parents=True, exist_ok=True)
    (RES / "eval").mkdir(parents=True, exist_ok=True)
    for name in evals:
        shutil.copy(RUNS / name / "eval.json", RES / "eval" / f"{name}.json")
        for extra in ("history.csv", "train_summary.json"):
            if (RUNS / name / extra).exists():
                shutil.copy(RUNS / name / extra, RES / "eval" / f"{name}.{extra}")
    fig_snr(evals)
    fig_curves()
    fig_loso(evals)
    fig_errors(evals)
    fig_confusion(evals)
    (RES / "tables.md").write_text(tables(evals))
    print((RES / "tables.md").read_text())


if __name__ == "__main__":
    main()
