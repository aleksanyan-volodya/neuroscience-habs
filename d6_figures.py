"""D6 figures for the PDF (discovery, target t2). Numbers are copied from the result files:
d6h_results.csv, d6t_results.csv, d6w_results.csv, E2_E3.txt, 98_Xgboost.txt (R2 with 95 % bootstrap interval),
the windows results (d6w) and d6t_comparisons.csv (paired differences). The logs are in logs/d6/.
Usage: python d6_figures.py OUT_DIR  -> fig_d6_r2.pdf/.png/.svg, fig_d6_diff.pdf/.png/.svg
Needs matplotlib. Version of 4 Dec 2026. Figures are drawn at the size they have in the PDF
(figure 1: full text width 17 cm; figure 2: 0.9 of it), so the font sizes below are the printed sizes.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
EEG, BODY, FUSION, BASE = "#257de0", "#f47230", "#00b894", "#666666"  # categorical slots 1-3, neutral
TEXT, GRID = "#191919", "#e6e6e6"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT,
                     "xtick.color": TEXT, "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 3})  # Type 3: Inter is an OpenType-CFF font, which matplotlib cannot embed as Type 42

TEXT_WIDTH_IN = 17.0 / 2.54  # \linewidth with a margin of 2 cm on A4

# ---------------- Figure D6-1: R2 per model ----------------
# (label, group, R2, low, high), top to bottom
MODELS = [
    ("Body, 5 measures", "body", 0.0185, 0.0053, 0.0277),
    ("GSR only", "body", 0.0133, 0.0010, 0.0207),
    ("Respiration only", "body", 0.0043, -0.0057, 0.0078),
    ("Heart rate only", "body", -0.0000, -0.0093, -0.0000),
    ("EEG, 5 measures", "eeg", 0.0005, -0.0085, 0.0016),
    ("EEG, 310 numbers", "eeg", 0.0057, -0.0056, 0.0110),
    ("EEG, Riemannian", "eeg", -0.0002, -0.0098, 0.0013),
    ("EEG, LaBraM", "eeg", 0.0077, -0.0039, 0.0137),
    ("EEG, 310, RBF", "eeg", 0.0050, -0.0071, 0.0119),
    ("EEG, 310, XGBoost", "eeg", 0.0027, -0.0081, 0.0072),  # full grid, job of 1 Dec 2026
    ("EEG 310 + body", "fusion", 0.0203, 0.0042, 0.0319),
    ("LaBraM + body", "fusion", 0.0222, 0.0065, 0.0335),
]
STYLE = {"body": (BODY, "s", "Body"), "eeg": (EEG, "o", "EEG"), "fusion": (FUSION, "D", "EEG + body")}

fig, (ax, axv) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.8), gridspec_kw={"width_ratios": [4, 1.25]})
ys = list(range(len(MODELS)))[::-1]
seen = set()
for y, (lab, g, r2, lo, hi) in zip(ys, MODELS):
    color, marker, name = STYLE[g]
    ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
    ax.plot(r2, y, marker=marker, ms=6, color=color, mec="white", mew=1.5, zorder=3,
            label=None if g in seen else name, ls="none")
    seen.add(g)
ax.axvline(0, color="#999999", lw=1, zorder=1)
ax.set_yticks(ys, [m[0] for m in MODELS])
ax.set_xlabel("Out-of-fold R$^2$ [95 % interval]")
ax.set_xlim(-0.012, 0.036)
ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
ax.legend(loc="center right", frameon=False, fontsize=8)
ax.set_title("Models", fontsize=8.5, color=TEXT, loc="left")

r2, lo, hi = 0.2414, 0.1733, 0.3012
axv.plot([lo, hi], [0, 0], color=BASE, lw=2, solid_capstyle="round")
axv.plot(r2, 0, "o", ms=6, color=BASE, mec="white", mew=1.5)
axv.set_yticks([0], ["video_mean"])
axv.set_ylim(-1, 1)
axv.set_xlim(0, 0.35)
axv.set_xticks([0, 0.1, 0.2, 0.3])
axv.grid(axis="x", color=GRID, lw=0.8, zorder=0)
axv.set_xlabel("R$^2$ (other scale)")
axv.set_title("Baseline", fontsize=8.5, color=TEXT, loc="left")
fig.tight_layout()
for ext in ("pdf", "png", "svg"):
    fig.savefig(OUT / f"fig_d6_r2.{ext}", dpi=200)
plt.close(fig)

# ---------------- Figure D6-2: paired differences ----------------
# body added to EEG = R2(fusion) - R2(EEG); EEG added to body = R2(fusion) - R2(body). Target t2.
# Groups: (title, rows); a row = (label, diff, low, high) or None when the model does not exist on that side.
GROUPS_BODY_TO_EEG = [
    ("Windows, z-score per participant", [("EEG 0-10 s + body 10 s", 0.0146, 0.0048, 0.0240), ("EEG 1-10 s + body 10 s", 0.0143, 0.0049, 0.0234),
                                          ("EEG 1-10 s + body halves", 0.0130, 0.0034, 0.0226)]),
    ("Windows, z-score per session", [("EEG 0-10 s + body 10 s", 0.0173, 0.0083, 0.0255), ("EEG 1-10 s + body 10 s", 0.0169, 0.0080, 0.0252),
                                      ("EEG 1-10 s + body halves", 0.0165, 0.0067, 0.0255)]),
    ("EEG representation + body", [("5 measures + body", 0.0185, 0.0085, 0.0289), ("Riemannian + body", 0.0174, 0.0074, 0.0274),
                                   ("LaBraM + body", 0.0145, 0.0048, 0.0239)]),
]
GROUPS_EEG_TO_BODY = [
    ("Windows, z-score per participant", [("EEG 0-10 s + body 10 s", 0.0018, -0.0052, 0.0078), ("EEG 1-10 s + body 10 s", 0.0015, -0.0055, 0.0074),
                                          ("EEG 1-10 s + body halves", 0.0011, -0.0057, 0.0068), ("3 windows + body halves", 0.0031, -0.0041, 0.0096)]),
    ("Windows, z-score per session", [("EEG 0-10 s + body 10 s", 0.0038, -0.0025, 0.0099), ("EEG 1-10 s + body 10 s", 0.0034, -0.0028, 0.0094),
                                      ("EEG 1-10 s + body halves", 0.0035, -0.0026, 0.0092), ("3 windows + body halves", 0.0046, -0.0014, 0.0106)]),
    ("EEG representation + body", [("5 measures + body", 0.0005, -0.0013, 0.0020), ("Riemannian + body", -0.0013, -0.0036, 0.0008),
                                   ("LaBraM + body", 0.0037, -0.0027, 0.0096)]),
]


def layout(groups):
    """y positions top to bottom with a header line per group: (rows with y, headers with y, n lines)."""
    rows, heads, y = [], [], 0
    for title, items in groups:
        heads.append((title, y)); y += 1
        for it in items:
            rows.append((it, y)); y += 1
    return rows, heads, y


FS2 = 7
W2 = TEXT_WIDTH_IN * 0.9
fig = plt.figure(figsize=(W2, 2.5))
LABEL, AXW, GAP = 0.285, 0.19, 0.01   # fractions of the figure width: label zone, axes, gap
x_left = LABEL
x_right = LABEL + AXW + GAP + LABEL
ax0 = fig.add_axes([x_left, 0.18, AXW, 0.71])
ax1 = fig.add_axes([x_right, 0.18, AXW, 0.71], sharex=ax0)
for ax, groups, color, marker, title in ((ax0, GROUPS_BODY_TO_EEG, BODY, "s", "Body added to EEG"),
                                         (ax1, GROUPS_EEG_TO_BODY, EEG, "o", "EEG added to body")):
    rows, heads, n = layout(groups)
    for (lab, d, lo, hi), y in rows:
        ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(d, y, marker=marker, ms=5, color=color, mec=color, mew=0, zorder=3)  # no white ring: it cut the short intervals
    ax.axvline(0, color="#999999", lw=1, zorder=1)
    ax.set_yticks([y for _, y in rows], [r[0] for r, _ in rows], fontsize=FS2)
    for t, y in heads:
        ax.text(-0.02, y, t, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=FS2,
                fontweight="bold", color=TEXT)
    ax.set_ylim(n - 0.5, -0.7)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=FS2)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.set_title(title, fontsize=8, color=TEXT, loc="left")
    ax.set_xlabel("Difference of R$^2$", fontsize=FS2)
ax0.set_xlim(-0.006, 0.031)
ax0.set_xticks([0.0, 0.02])
for ext in ("pdf", "png", "svg"):
    fig.savefig(OUT / f"fig_d6_diff.{ext}", dpi=200)
plt.close(fig)
print("written:", sorted(p.name for p in OUT.glob("fig_d6_*")))
