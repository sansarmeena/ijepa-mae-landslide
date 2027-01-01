"""Figures for the JGR: Machine Learning and Computation submission (19 Dec 2026).

Every value is read from the same files the manuscript numbers come from:
  probe JSONs            ../../preprint_compare/probe_results_v3/<encoder>/pXX_sY.json (162 registered runs)
  five-seed counts       ../../ijepa_seeds34/results/counts, ../../external_baselines/results_760638/transfer
  Landslide70K masks     ../transfer_check/corrected_l70k.py (loader, class swap, shared-event flag)
  benchmark split        ../../item5_wall2wall/tile_assignment.tsv
Run: python make_figures.py   (deepL env). Writes figs/fig1..fig5 (.pdf and .png) and figs/fig_values.txt.
Figure standard: at most 17 x 16 cm, no text inside the axes.
"""
import contextlib, glob, io, json, os, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))           # ijepa_retrain
TC = os.path.join(ROOT, "paper_comparison", "transfer_check")
RES = os.path.join(ROOT, "preprint_compare", "probe_results_v3")
S34 = os.path.join(ROOT, "ijepa_seeds34", "results")
XB = os.path.join(ROOT, "external_baselines", "results_760638")
OUT = os.path.join(HERE, "figs"); os.makedirs(OUT, exist_ok=True)
CM = 1 / 2.54
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
FR = ["p01", "p05", "p10", "p25", "p50", "p100"]; FX = [1, 5, 10, 25, 50, 100]
ENC = [("ijepa_gpuh2165", "I-JEPA (primary)", "#1f5fa8", "o", "-"),
       ("mae_eff304k", "MAE (primary)", "#c4452d", "s", "-"),
       ("mae_eff226k", "MAE, earlier study", "#e39b6b", "s", "--"),
       ("jepafv_162k", "JEPA-FV 162k", "#7a9fcf", "^", "--"),
       ("mae_matched", "MAE, recipe-matched (A1)", "#8c6d31", "D", ":"),
       ("random", "Random encoder", "#7f7f7f", "v", ":")]
LOG = []


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=400, bbox_inches="tight")
    plt.close(fig)


def probe(e, f, s):
    return json.load(open(os.path.join(RES, e, f"{f}_s{s}.json")))


# ---------------------------------------------------------------- Figure 1: benchmark split map
def fig1():
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(ROOT, "item5_wall2wall", "tile_assignment.tsv"))][1:]
    sp = np.array([r[2] for r in rows]); x = np.array([float(r[4]) for r in rows]) / 1e3
    y = np.array([float(r[5]) for r in rows]) / 1e3; pos = np.array([r[6] == "1" for r in rows])
    blk = sorted({r[3] for r in rows if r[2] == "test"})
    col = {"train": "#bdbdbd", "val": "#6baed6", "buffer_excluded": "#fdae6b", "test": "#d62728"}
    lab = {"train": "Training", "val": "Validation", "buffer_excluded": "Buffer (excluded)", "test": "Test"}
    fig, ax = plt.subplots(figsize=(17 * CM, 9.5 * CM))
    for k in ("train", "val", "buffer_excluded", "test"):
        m = sp == k
        ax.scatter(x[m], y[m], s=1.2, marker="s", lw=0, c=col[k], label=f"{lab[k]} ({m.sum():,} tiles)")
    for b in blk:
        bx, by = (int(v) for v in b.replace("bx_", "").split("_by_"))
        ax.add_patch(plt.Rectangle((bx * 6, by * 6), 6, 6, fill=False, ec="k", lw=0.5))
    ax.set_aspect("equal"); ax.set_xlabel("Easting (km, EPSG:25832)"); ax.set_ylabel("Northing (km)")
    h, l = ax.get_legend_handles_labels()
    h = [Patch(color=c.get_facecolor()[0]) for c in h] + [Patch(fill=False, ec="k", lw=0.5)]
    l = l + [f"Test blocks, 6 km ({len(blk)})"]
    ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    save(fig, "fig1_split_map")
    LOG.append(f"fig1: tiles {len(sp)}, test blocks {len(blk)}, test polygon tiles {int((pos & (sp == 'test')).sum())}, "
               f"split counts " + ", ".join(f"{k} {int((sp == k).sum())}" for k in col))


# ---------------------------------------------------------------- Figure 2: label efficiency
def fig2():
    fig, axs = plt.subplots(1, 2, figsize=(17 * CM, 7.5 * CM), sharey=True)
    for ax, key, ttl in ((axs[0], "test_final", "(a) Final decoder epoch (pre-registered)"),
                         (axs[1], "test_bestval", "(b) Best validation epoch (optimistic)")):
        for e, name, c, mk, ls in ENC:
            v = np.array([[probe(e, f, s)[key]["iou"] for s in range(3)] for f in FR])
            for j in range(3):
                ax.scatter(FX, v[:, j], s=7, color=c, marker=mk, lw=0, alpha=0.55)
            ax.plot(FX, v.mean(1), color=c, ls=ls, lw=1.1, label=name)
            LOG.append(f"fig2 {key} {e}: " + " ".join(f"{m:.3f}" for m in v.mean(1)))
        ax.set_xscale("log"); ax.set_xticks(FX); ax.set_xticklabels([str(v) for v in FX])
        ax.set_xlabel("Training labels used (%)"); ax.set_title(ttl, fontsize=8, loc="left")
        ax.set_ylim(0.1, 0.56); ax.grid(alpha=0.25, lw=0.4)
    axs[0].set_ylabel("Test-area IoU (landslide class)")
    axs[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.2), ncol=3, frameon=False)
    save(fig, "fig2_label_efficiency")


# ---------------------------------------------------------------- Figure 3: validation curves
def fig3():
    fig, axs = plt.subplots(1, 3, figsize=(17 * CM, 6.5 * CM), sharey=True)
    for ax, f, t in zip(axs, ("p01", "p10", "p100"), ("(a) 1 % of labels", "(b) 10 % of labels", "(c) 100 % of labels")):
        for e, name, c, mk, ls in ENC[:2]:
            for s in range(3):
                h = probe(e, f, s)["val_history"]
                ax.plot([r["epoch"] + 1 for r in h], [r["iou"] for r in h], color=c, lw=0.9,
                        ls=["-", "--", ":"][s])
        ax.set_title(t, fontsize=8, loc="left"); ax.set_xlabel("Decoder epoch"); ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(alpha=0.25, lw=0.4)
    axs[0].set_ylabel("Validation IoU")
    h = [Line2D([], [], color=ENC[0][2], lw=1.2), Line2D([], [], color=ENC[1][2], lw=1.2)] + \
        [Line2D([], [], color="k", lw=0.9, ls=l) for l in ("-", "--", ":")]
    axs[1].legend(h, ["I-JEPA", "MAE", "Seed 0", "Seed 1", "Seed 2"], loc="upper center",
                  bbox_to_anchor=(0.5, -0.24), ncol=5, frameon=False)
    save(fig, "fig3_validation_curves")


# ---------------------------------------------------------------- Figure 5: transfer per seed
def fig5():
    src = open(os.path.join(TC, "corrected_l70k.py"), encoding="utf-8").read().replace(
        "os.path.abspath(__file__)", "os.path.abspath(r'%s')" % os.path.join(TC, "corrected_l70k.py"))
    n = {}; cwd = os.getcwd(); os.chdir(TC)
    with contextlib.redirect_stdout(io.StringIO()):
        exec(src, n)
    os.chdir(cwd)
    ld, fix, iou, ood, sh = (n[k] for k in ("ld", "fix", "iou", "ood", "sh"))
    TX = os.path.join(XB, "transfer")
    sets = {"ijepa": lambda d: ld(os.path.join(S34, "counts"), "ijepa_gpuh2165", d),
            "mae": lambda d: ld(TX, "mae_eff304k", d),
            "dinov3": lambda d: ld(TX, "dinov3_sat_vitl", d),
            "eodino": lambda d: ld(TX, "eodino_rgb", d),
            "random": lambda d: ld(os.path.join(TC, "counts"), "random", d)}
    names = {"ijepa": ("I-JEPA", "#1f5fa8", "o"), "mae": ("MAE", "#c4452d", "s"),
             "random": ("Random encoder", "#7f7f7f", "v"), "dinov3": ("DINOv3 ViT-L (sat)", "#2ca02c", "D"),
             "eodino": ("EO-DINO ViT-L (RGB)", "#9467bd", "P")}
    vals = {}
    for k, f in sets.items():
        l7 = fix(f("l70k"))
        ir = (np.array([probe("random", "p100", s)["test_final"]["iou"] for s in range(3)]) if k == "random"
              else iou(f("inregion")))
        vals[k] = {"In-region test area": ir, "GDCLD": iou(f("gdcld")),
                   "Landslide70K,\nshared earthquakes": iou(l7[ood & sh]),
                   "Landslide70K,\nother events": iou(l7[ood & ~sh])}
    panels = list(vals["ijepa"])
    fig = plt.figure(figsize=(17 * CM, 7 * CM)); gs = fig.add_gridspec(1, 4, wspace=0.12)
    a0 = fig.add_subplot(gs[0]); a1 = fig.add_subplot(gs[1]); axs = [a0, a1, fig.add_subplot(gs[2], sharey=a1),
                                                                  fig.add_subplot(gs[3], sharey=a1)]
    a0.set_position(a0.get_position().translated(-0.035, 0))
    order = ["ijepa", "mae", "random", "dinov3", "eodino"]
    for ax, p in zip(axs, panels):
        for i, k in enumerate(order):
            v = vals[k][p]; nm, c, mk = names[k]
            xs = i + np.linspace(-0.16, 0.16, len(v))
            for j, (xx, vv) in enumerate(zip(xs, v)):
                later = k in ("ijepa", "mae") and j >= 3
                ax.scatter(xx, vv, s=14, marker=mk, color="white" if later else c, edgecolor=c, lw=0.8, zorder=3)
            ax.hlines(v.mean(), i - 0.3, i + 0.3, color=c, lw=1.4, zorder=2)
            LOG.append(f"fig5 {p.replace(chr(10), ' ')} {k}: n={len(v)} mean {v.mean():.3f} seeds " +
                       " ".join(f"{a:.3f}" for a in v))
        ax.set_xticks(range(len(order))); ax.set_xticklabels([]); ax.set_title(p, fontsize=8)
        ax.set_xlim(-0.6, len(order) - 0.4); ax.grid(axis="y", alpha=0.25, lw=0.4)
        ax.set_ylim(0, 0.56 if p.startswith("In") else 0.36)
        if p.startswith("Landslide"):
            plt.setp(ax.get_yticklabels(), visible=False)
    axs[0].set_ylabel("IoU, final epoch, 100 % of labels")
    h = [Line2D([], [], ls="", marker=names[k][2], color=names[k][1], ms=5) for k in order] + \
        [Line2D([], [], ls="", marker="o", mfc="white", mec="k", ms=5)]
    axs[1].legend(h, [names[k][0] for k in order] + ["Later decoder seed (3, 4)"], loc="upper center",
                  bbox_to_anchor=(1.1, -0.06), ncol=3, frameon=False)
    save(fig, "fig5_transfer_seeds")


def fig4():
    src = os.path.join(ROOT, "fig_examples", "fig_seg_examples.pdf")
    shutil.copy(src, os.path.join(OUT, "fig4_seg_examples.pdf"))
    shutil.copy(src.replace(".pdf", ".png"), os.path.join(OUT, "fig4_seg_examples.png"))
    LOG.append("fig4: copied from fig_examples/fig_seg_examples (rule-selected patches, see its CAPTION.md)")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5()
    open(os.path.join(OUT, "fig_values.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")
    print("\n".join(LOG))
