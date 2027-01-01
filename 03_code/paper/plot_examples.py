"""Figure: landslide segmentation examples, I-JEPA (gpuh2165) vs MAE (eff304k), 1 % and 100 % labels.
Reads out/examples.npz + out/examples.json (from fig_examples_infer.py on the DGX)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).parent
OUT = HERE / "out"
z = np.load(OUT / "examples.npz")
J = json.load(open(OUT / "examples.json"))
CM = 1 / 2.54
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.4})

ENC = [("ijepa_gpuh2165", "I-JEPA"), ("mae_eff304k", "MAE")]
FR = [("p01", "1 %"), ("p100", "100 %")]
COLS = [("img", "Image"), ("ref", "Reference")] + [((e, f), n) for f, fl in FR for e, n in ENC]
TP, FP, FN = np.array([0, 158, 115]) / 255, np.array([213, 94, 0]) / 255, np.array([86, 180, 233]) / 255
GSD = 0.2  # m per pixel

def overlay(img, pred, ref):
    g = img.mean(2, keepdims=True) / 255.0
    base = np.repeat(0.35 + 0.55 * g, 3, 2)
    out = base.copy()
    for m, c in ((pred & ref, TP), (pred & ~ref, FP), (~pred & ref, FN)):
        out[m] = 0.25 * base[m] + 0.75 * c
    return np.clip(out, 0, 1)

def ref_panel(img, ref):
    base = img / 255.0
    out = base.copy()
    out[ref] = 0.45 * base[ref] + 0.55 * np.array([1.0, 0.85, 0.0])
    return out

n = len(z["keys"]); nc = len(COLS)
P, GX, GY, L, TOPH, LAB = 2.05, 0.08, 0.34, 0.75, 0.95, 0.30   # cm
W = L + nc * P + (nc - 1) * GX + 0.15
BOT = 0.45
H = TOPH + n * (P + GY) + BOT
fig = plt.figure(figsize=(W * CM, H * CM), dpi=600)

def ax_at(r, c):
    x0 = L + c * (P + GX); y0 = H - TOPH - r * (P + GY) - P
    return fig.add_axes([x0 / W, y0 / H, P / W, P / H])

for r in range(n):
    row = J["rows"][r]; img = z["images"][r]; ref = z["masks"][r]
    for c, (k, title) in enumerate(COLS):
        ax = ax_at(r, c); ax.set_xticks([]); ax.set_yticks([])
        if k == "img":
            ax.imshow(img, interpolation="lanczos")
            if r == n - 1:   # scale bar, 20 m
                px = 20 / GSD; y = img.shape[0] * 0.93; x = img.shape[1] * 0.06
                ax.add_patch(Rectangle((x, y - 6), px, 12, color="white", lw=0))
                ax.text(x + px / 2, y - 14, "20 m", color="white", ha="center", va="bottom", fontsize=6)
            ax.set_xlabel(f"{100 * row['pos_frac']:.0f} % mapped", fontsize=6, labelpad=1.5)
        elif k == "ref":
            ax.imshow(ref_panel(img, ref), interpolation="nearest")
        else:
            e, f = k
            pred = z[f"pred__{e}__{f}"][r]
            ax.imshow(overlay(img, pred, ref), interpolation="nearest")
            ax.set_xlabel(f"IoU {row[f'{e}|{f}']['iou_here']:.2f}", fontsize=6, labelpad=1.5)
        if r == 0:
            ax.set_title(title, fontsize=7, pad=3)
        if c == 0:
            ax.set_ylabel(f"({chr(97 + r)})", rotation=0, fontsize=7, labelpad=10, va="center")

# group headers over the prediction columns
for gi, (f, fl) in enumerate(FR):
    c0 = 2 + 2 * gi
    x0 = (L + c0 * (P + GX)) / W; x1 = (L + (c0 + 1) * (P + GX) + P) / W
    yh = (H - TOPH + 0.62) / H
    fig.add_artist(plt.Line2D([x0 + 0.004, x1 - 0.004], [yh - 0.006, yh - 0.006], color="0.3", lw=0.5))
    fig.text((x0 + x1) / 2, yh, f"{fl} labels", ha="center", va="bottom", fontsize=7)
# legend in the header strip
handles = [Patch(color=(1, 0.85, 0), label="Mapped landslide"), Patch(color=TP, label="Correct"),
           Patch(color=FP, label="False positive"), Patch(color=FN, label="Missed")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=6.5,
           bbox_to_anchor=(0.5 + (L / 2) / W, 0.0), handlelength=1.2, columnspacing=1.4, borderaxespad=0.2)
name = sys.argv[1] if len(sys.argv) > 1 else "fig_seg_examples"
fig.savefig(HERE / f"{name}.png", dpi=600)
fig.savefig(HERE / f"{name}.pdf")
print(f"{W:.1f} x {H:.1f} cm")
