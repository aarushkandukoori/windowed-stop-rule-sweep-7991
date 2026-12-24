"""Toy illustration on synthetic data: window length of a stop rule.

Sweeps the window length W of a windowed entropy-stability stopping rule
over simulated active-learning sessions and reports, per W:
- mean post-warm-start labels bought per session,
- labels bought after the hindsight earliest safe stop,
- labels spent on sessions that were already converged at iteration 0,
- fraction of sessions stopped while still disagreeing with the final model.

Inspired by Koul et al., Learning When to Stop: A Convergence-Predictor
Cascade with Cold-Start Exits for Industrial Active Learning
(arXiv:2612.37991). The toy does not reproduce or test any result of
that paper. It only shows what this small synthetic setup does.

Dependencies: Python 3 standard library only. If matplotlib is installed
it is used for the figure; otherwise a built-in PNG renderer is used.
results.json does not depend on which renderer draws the figure.

Run from the repo root:  python3 src/run_demo.py
"""

import json
import math
import os

from al_toy import AGREE, BATCH, T_MAX, simulate_session, windowed_stop

N_SESSIONS = 60
WINDOWS = list(range(1, 9))
FIG_TITLE = "Synthetic data toy: window length of an entropy-stability stop rule"


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def sweep(sessions):
    """Apply the windowed rule for every W and collect summary metrics."""
    t_conv = [s["t_conv"] for s in sessions]
    conv0 = [t == 0 for t in t_conv]
    rows = {}
    for W in WINDOWS:
        stops = [windowed_stop(s["ents"], W) for s in sessions]
        agree_at_stop = [s["agree"][t] for s, t in zip(sessions, stops)]
        c0_stops = [t for t, c in zip(stops, conv0) if c]
        rows[W] = {
            "labels": mean(stops) * BATCH,
            "excess": mean(max(t - tc, 0) for t, tc in zip(stops, t_conv)) * BATCH,
            "false_stop": mean(1.0 if a < AGREE else 0.0 for a in agree_at_stop),
            "conv0_labels": mean(c0_stops) * BATCH if c0_stops else None,
        }
    return rows, t_conv, conv0


def make_figure_mpl(rows, hindsight_labels, path):
    """Two-panel black and white figure via matplotlib (raises ImportError if absent)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ws = WINDOWS
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 5.0))

    ax1.plot(Ws, [rows[w]["labels"] for w in Ws], "k-o", label="mean labels bought")
    ax1.plot(Ws, [rows[w]["excess"] for w in Ws], "k--s", mfc="white",
             label="bought after hindsight convergence")
    c0 = [rows[w]["conv0_labels"] for w in Ws]
    if c0[0] is not None:
        ax1.plot(Ws, c0, "k-.d", mfc="white", label="sessions converged at iter 0")
    ax1.plot(Ws, [w * BATCH for w in Ws], "k:", label="floor (W batches)")
    ax1.axhline(hindsight_labels, color="0.5", ls="-", lw=1,
                label="hindsight earliest safe stop")
    ax1.set_xlabel("window length W (iterations)")
    ax1.set_ylabel("post-warm-start labels per session")
    ax1.set_title("Labeling cost", fontsize=10)
    ax1.legend(fontsize=7, loc="upper left")

    fs = [rows[w]["false_stop"] for w in Ws]
    ax2.plot(Ws, fs, "k-^")
    ax2.set_ylim(0.0, min(1.0, max(0.05, max(fs) + 0.05)))
    ax2.set_xlabel("window length W (iterations)")
    ax2.set_ylabel(f"fraction stopped with agreement < {AGREE}")
    ax2.set_title("Early stops", fontsize=10)

    fig.suptitle(FIG_TITLE, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_figure_png(rows, hindsight_labels, path):
    """Same two-panel figure drawn with the standard-library PNG renderer."""
    from png_plot import Axes, Canvas, nice_step, ticks_and_labels

    cv = Canvas(1200, 800)
    cv.text_centered(600, 18, FIG_TITLE, 2)
    xlim = (0.5, 8.5)
    xt = WINDOWS
    xl = [str(w) for w in WINDOWS]

    # Left panel: labeling cost.
    series = [
        ("mean labels bought", [rows[w]["labels"] for w in WINDOWS], None, "o", True),
        ("bought after hindsight convergence", [rows[w]["excess"] for w in WINDOWS],
         (12, 6), "s", False),
    ]
    c0 = [rows[w]["conv0_labels"] for w in WINDOWS]
    if c0[0] is not None:
        series.append(("sessions converged at iter 0", c0, (12, 5, 3, 5), "d", False))
    series.append(("floor (W batches)", [w * BATCH for w in WINDOWS], (3, 5), None, True))

    hi = 1.08 * max([hindsight_labels] + [v for s in series for v in s[1]])
    step = nice_step(hi)
    top = step * math.ceil(hi / step)
    ax1 = Axes(cv, (120, 90, 560, 550), xlim, (0.0, top))
    ax1.hline(hindsight_labels, v=128, width=1)
    for _, ys, dash, mk, filled in series:
        ax1.plot(WINDOWS, ys, dash=dash, marker=mk, filled=filled)
    ax1.frame()
    ax1.xticks(xt, xl)
    ax1.yticks(*ticks_and_labels(0.0, top, step))
    ax1.set_title("Labeling cost")
    ax1.set_xlabel("window length W (iterations)")
    ax1.set_ylabel("post-warm-start labels per session")

    # Legend below the left panel.
    entries = [(lab, dash, mk, filled, 0, 2) for lab, _, dash, mk, filled in series]
    entries.append(("hindsight earliest safe stop", None, None, True, 128, 1))
    for k, (lab, dash, mk, filled, v, width) in enumerate(entries):
        ly = 640 + 28 * k
        cv.polyline([(120, ly + 7), (170, ly + 7)], v, width, dash)
        if mk:
            cv.marker(145, ly + 7, mk, 6, filled, v)
        cv.text(182, ly, lab, 2)

    # Right panel: early stops.
    fs = [rows[w]["false_stop"] for w in WINDOWS]
    top2 = min(1.0, max(0.05, max(fs) + 0.05))
    ax2 = Axes(cv, (720, 90, 1160, 550), xlim, (0.0, top2))
    ax2.plot(WINDOWS, fs, marker="^", filled=True)
    ax2.frame()
    ax2.xticks(xt, xl)
    ax2.yticks(*ticks_and_labels(0.0, top2, nice_step(top2)))
    ax2.set_title("Early stops")
    ax2.set_xlabel("window length W (iterations)")
    ax2.set_ylabel(f"fraction stopped with agreement < {AGREE}")

    cv.save(path)


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "results")
    os.makedirs(out_dir, exist_ok=True)

    # Fixed seeds, one per session.
    sessions = [simulate_session(1000 + s) for s in range(N_SESSIONS)]
    rows, t_conv, conv0 = sweep(sessions)
    hindsight_labels = mean(t_conv) * BATCH
    frac_conv0 = mean(1.0 if c else 0.0 for c in conv0)

    print("Toy illustration on synthetic data (not a reproduction of any paper).")
    print(f"sessions={N_SESSIONS}  batch={BATCH}  budget={T_MAX} iterations")
    print(f"fraction converged at iteration 0 (hindsight): {frac_conv0:.2f}")
    print(f"mean labels to hindsight earliest safe stop: {hindsight_labels:.1f}")
    print(" W  labels  after_conv  conv0_labels  false_stop")
    for W in WINDOWS:
        r = rows[W]
        c0 = "n/a" if r["conv0_labels"] is None else f"{r['conv0_labels']:.1f}"
        print(f"{W:2d}  {r['labels']:6.1f}  {r['excess']:10.1f}  {c0:>12}  {r['false_stop']:10.2f}")

    def rnd(v):
        return "n/a" if v is None else round(v, 3)

    results = {
        "n_sessions": N_SESSIONS,
        "batch_size": BATCH,
        "frac_conv_iter0": round(frac_conv0, 3),
        "hindsight_labels": round(hindsight_labels, 2),
        "labels_w1": rnd(rows[1]["labels"]),
        "false_stop_w1": rnd(rows[1]["false_stop"]),
        "labels_w5": rnd(rows[5]["labels"]),
        "false_stop_w5": rnd(rows[5]["false_stop"]),
        "excess_w5": rnd(rows[5]["excess"]),
        "conv0_labels_w5": rnd(rows[5]["conv0_labels"]),
        "labels_w8": rnd(rows[8]["labels"]),
        "false_stop_w8": rnd(rows[8]["false_stop"]),
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    fig_path = os.path.join(out_dir, "figure.png")
    try:
        make_figure_mpl(rows, hindsight_labels, fig_path)
        renderer = "matplotlib"
    except ImportError:
        make_figure_png(rows, hindsight_labels, fig_path)
        renderer = "built-in PNG renderer (matplotlib not installed)"
    print(f"wrote results/results.json and results/figure.png [{renderer}]")


if __name__ == "__main__":
    main()
