"""Exploratory data analysis of the local HABS sample (P001, day 1).

Regenerates every figure in figures/ and writes figures/numbers.json with the
numbers quoted in data_report.md and the slides.

Only uses what ships in sample/ (resting-state + artefact, CURATED and
PREPROCESSED) plus the per-session metadata JSON. No emotion-video recording
and no labels_train.csv were available locally.

Run from the repository root:
    .venv/bin/python meeting_2026-11-11/eda.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import butter, sosfiltfilt, welch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "starting_notebooks"))
from bdf_loader import load_bdf  # noqa: E402

SAMPLE = REPO / "sample"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
FS = 1000.0
NUMBERS: dict = {}

# ---- style: large fonts for a projector, validated categorical slots --------
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SHADE = "#f0efec"
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#2a78d6", "#f0efec", "#e34948"])
plt.rcParams.update(
    {
        "font.size": 18,
        "axes.titlesize": 20,
        "axes.labelsize": 18,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 15,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "lines.linewidth": 2,
        "figure.facecolor": "white",
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    }
)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=150)
    plt.close(fig)
    print(f"  wrote figures/{name}.pdf/.png")


def load(level: str, task: str):
    """Load one sample recording; columns renamed to the full record-map names
    (BDF labels are truncated to 16 characters, e.g. 'pupildiameter_le')."""
    path = SAMPLE / level / "P001" / f"P001_day-1_task-{task}_multimodal.bdf"
    raw, df, ch = load_bdf(path)
    df = df.rename(columns={r.bdf_label: r.map_name for r in ch.itertuples() if r.map_name})
    ann = [(float(a["onset"]), int(a["description"])) for a in raw.annotations]
    eeg = [r.map_name for r in ch.itertuples() if str(r.modality).lower() == "eeg"]
    return df, ann, eeg, ch


def bandpass(x, lo, hi, order=3):
    sos = butter(order, [lo, hi], "bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=0)


markers = pd.read_csv(REPO / "starting_notebooks" / "markers.csv")
MARKER_NAME = dict(zip(markers["Start Marker"], markers["Emotion or task"]))
MARKER_NAME.update(dict(zip(markers["End Marker"], "end: " + markers["Emotion or task"])))

# =============================================================================
print("Loading sample recordings ...")
rs_pre, rs_ann, eeg62, rs_ch = load("PREPROCESSED", "resting-state")
rs_cur, _, eeg64, _ = load("CURATED", "resting-state")
af_pre, af_ann, _, _ = load("PREPROCESSED", "artefact")
af_cur, _, _, _ = load("CURATED", "artefact")
meta = json.loads((SAMPLE / "CURATED/P001/P001_day-1_metadata.json").read_text())

NUMBERS["recordings"] = {}
for name, df in [
    ("resting-state CURATED", rs_cur),
    ("resting-state PREPROCESSED", rs_pre),
    ("artefact CURATED", af_cur),
    ("artefact PREPROCESSED", af_pre),
]:
    NUMBERS["recordings"][name] = {
        "n_samples_1kHz": int(len(df)),
        "duration_s": round(len(df) / FS, 3),
        "gaze_nan_fraction_on_1kHz_grid": round(float(df["gaze_x"].isna().mean()), 4),
        "n_columns": int(df.shape[1] - 1),
    }
gaze_rows = rs_pre.dropna(subset=["gaze_x"])
NUMBERS["gaze_effective_rate_hz"] = round(len(gaze_rows) / (len(rs_pre) / FS), 2)
NUMBERS["gaze_nan_fraction_native_samples"] = float(
    rs_pre.loc[rs_pre["gaze_x"].notna(), ["pupildiameter_left", "pupildiameter_right"]].isna().mean().max()
)
NUMBERS["resting_state_markers"] = [(round(t, 3), m, MARKER_NAME.get(m)) for t, m in rs_ann]
NUMBERS["artefact_markers"] = [(round(t, 3), m, MARKER_NAME.get(m)) for t, m in af_ann]

# =============================================================================
print("Figure 1: session timeline (metadata JSON)")
ev = pd.DataFrame(meta["events"])
seg = meta["dataset_export"]["segments"]
vids = ev[ev.trial_type == "emotion_video"].sort_values("onset_s").reset_index(drop=True)
ioi = np.diff(vids.onset_s.values)
NUMBERS["emotion_video"] = {
    "n_videos": int(len(vids)),
    "segment_duration_min": round(seg["emotion-video"]["duration_s"] / 60, 2),
    "video_onset_interval_s_median": round(float(np.median(ioi)), 2),
    "video_onset_interval_s_min": round(float(ioi.min()), 2),
    "video_onset_interval_s_max": round(float(ioi.max()), 2),
    "first_interval_s": round(float(ioi[0]), 2),
}
NUMBERS["segments_s"] = {
    k: {"start": v["source_start_s"], "end": v["source_end_s"], "requested_end": v["requested_end_s"]}
    for k, v in seg.items()
}

fig, (ax, ax2) = plt.subplots(
    1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [2.3, 1]}
)
rows = [("resting-state", BLUE, "in sample/"), ("emotion-video", ORANGE, "NOT in sample/"), ("artefact", AQUA, "in sample/")]
for i, (k, col, note) in enumerate(rows):
    s, e = seg[k]["source_start_s"] / 60, seg[k]["source_end_s"] / 60
    ax.barh(i, e - s, left=s, height=0.55, color=col, edgecolor="white", linewidth=2)
    ax.text(e + 0.4, i, f"{k}\n{(e - s):.1f} min, {note}", va="center", fontsize=14, color=INK)
for t in vids.onset_s / 60:
    ax.plot([t, t], [1 - 0.42, 1 - 0.3], color=INK, lw=1)
ax.set_yticks([])
ax.set_ylim(2.6, -0.6)
ax.set_xlim(0, 52)
ax.set_xlabel("time since session start (min)")
ax.set_title("P001 day 1: what the metadata describes", loc="left")
ax.grid(axis="y", visible=False)
ax.text(seg["emotion-video"]["source_start_s"] / 60, 0.45, "36 video onsets", fontsize=13, color=INK2)
ax2.hist(ioi, bins=np.arange(14, 40, 1.5), color=ORANGE, edgecolor="white", linewidth=2)
ax2.set_xlabel("onset-to-onset (s)")
ax2.set_ylabel("count")
ax2.set_title("video + rating cycle", loc="left")
ax2.axvline(10, color=INK2, ls="--", lw=1.5)
ax2.text(10.4, ax2.get_ylim()[1] * 0.9, "10 s video", fontsize=13, color=INK2)
ax2.set_xlim(8, 40)
ax2.text(39, ax2.get_ylim()[1] * 0.75, f"not shown:\n1 interval\nof {ioi.max():.0f} s", ha="right", fontsize=13, color=INK2)
save(fig, "fig1_session_timeline")

# =============================================================================
print("Figure 2: multimodal snapshot around eyes-closed onset")
t0, t1 = 26.0, 42.0
w = rs_pre[(rs_pre.time_s >= t0) & (rs_pre.time_s < t1)]
fig, axes = plt.subplots(
    5, 1, figsize=(15, 9.2), sharex=True, gridspec_kw={"height_ratios": [2.6, 1, 1, 1, 1.1]}
)
show = ["Fp1", "Fz", "Pz", "O1", "O2"]
off = 80
for k, c in enumerate(show):
    axes[0].plot(w.time_s, w[c] - k * off, color=BLUE, lw=0.9)
axes[0].set_yticks([-k * off for k in range(len(show))], show)
axes[0].set_ylabel("EEG\n(80 µV/row)")
axes[0].grid(axis="y", visible=False)
ecg = w.ECG - w.ECG.median()
axes[1].plot(w.time_s, ecg, color=INK, lw=1)
axes[1].set_ylabel("ECG\n(mV*)")
axes[2].plot(w.time_s, w.Resp, color=INK, lw=1.5)
axes[2].set_ylabel("Resp.\n(a.u.)")
axes[3].plot(w.time_s, w.GSR, color=INK, lw=1.5)
axes[3].set_ylabel("GSR\n(µS)")
g = w.dropna(subset=["pupildiameter_left"])
axes[4].plot(g.time_s, g.pupildiameter_left, color=ORANGE, lw=1.2, label="left")
axes[4].plot(g.time_s, g.pupildiameter_right, color=AQUA, lw=1.2, label="right")
axes[4].set_ylabel("pupil\n(mm)")
axes[4].text(t1 + 0.1, g.pupildiameter_left.iloc[-1] + 0.2, "left", color=INK, fontsize=13, va="center")
axes[4].text(t1 + 0.1, g.pupildiameter_right.iloc[-1] - 0.3, "right", color=INK, fontsize=13, va="center")
axes[4].set_xlabel("time in resting-state recording (s)")
for ax in axes:
    for t, m in rs_ann:
        if t0 <= t <= t1:
            ax.axvline(t, color=INK2, ls="--", lw=1.5)
for t, m in rs_ann:
    if t0 <= t <= t1:
        lab = {10003: "end of still rest\n(eyes open)", 10004: "eyes closed\n(marker 10004)"}.get(m, str(m))
        axes[0].text(t + 0.15, off * 0.9, lab, fontsize=13, color=INK2, va="bottom")
axes[0].set_ylim(-len(show) * off + off * 0.3, off * 2.0)
axes[0].set_title("P001 day 1, PREPROCESSED resting-state: all modalities on one clock", loc="left")
axes[1].text(t1, ecg.max(), "*stored unit; median (≈ −9454) removed", fontsize=12, color=INK2, ha="right", va="top")
fig.align_ylabels(axes)
save(fig, "fig2_multimodal_snapshot")

# =============================================================================
print("Figure 3: EEG spectrum eyes open vs eyes closed")
EO = (0.0, 30.0)  # marker 10002 -> 10003: "quiet rest without blinking or moving"
EC = (35.08, 95.08)  # marker 10004 -> 10005: "quiet rest, eyes closed"


def psd(df, chans, span):
    x = df[(df.time_s >= span[0]) & (df.time_s < span[1])][chans].values
    f, p = welch(x, fs=FS, nperseg=4000, noverlap=2000, axis=0)
    return f, p  # p: freqs x channels, µV²/Hz


occ = ["O1", "O2", "POz"]
f, p_eo = psd(rs_pre, eeg62, EO)
_, p_ec = psd(rs_pre, eeg62, EC)
idx = [eeg62.index(c) for c in occ]
eo_occ, ec_occ = p_eo[:, idx].mean(1), p_ec[:, idx].mean(1)
band = (f >= 8) & (f <= 12)
srch = (f >= 7) & (f <= 13)
alpha_ratio = p_ec[band].mean(0) / p_eo[band].mean(0)
NUMBERS["alpha"] = {
    "channels": occ,
    "peak_hz_eyes_closed": float(f[srch][np.argmax(ec_occ[srch])]),
    "peak_hz_eyes_open": float(f[srch][np.argmax(eo_occ[srch])]),
    "alpha_power_ratio_EC_over_EO_occipital": round(float(ec_occ[band].mean() / eo_occ[band].mean()), 2),
    "alpha_ratio_median_all_channels": round(float(np.median(alpha_ratio)), 2),
    "n_channels_ratio_above_1": int((alpha_ratio > 1).sum()),
    "top5_channels_ratio": sorted(zip(eeg62, alpha_ratio.round(2).tolist()), key=lambda x: -x[1])[:5],
    "bottom3_channels_ratio": sorted(zip(eeg62, alpha_ratio.round(2).tolist()), key=lambda x: x[1])[:3],
}
fig = plt.figure(figsize=(15, 6.2))
ax = fig.add_axes([0.06, 0.13, 0.55, 0.75])
m = (f >= 1) & (f <= 40)
ax.axvspan(8, 12, color=SHADE, zorder=0)
ax.text(10, eo_occ[m].min() * 1.3, "8–12 Hz", ha="center", fontsize=14, color=INK2)
ax.semilogy(f[m], eo_occ[m], color=BLUE, label="eyes open (still rest, 30 s)")
ax.semilogy(f[m], ec_occ[m], color=ORANGE, label="eyes closed (60 s)")
ax.text(40.5, eo_occ[m][-1], "eyes open", color=INK, fontsize=14, va="center")
ax.text(40.5, ec_occ[m][-1] * 1.6, "eyes closed", color=INK, fontsize=14, va="center")
ax.set_xlabel("frequency (Hz)")
ax.set_ylabel("power (µV²/Hz, log)")
ax.set_xlim(1, 40)
ax.set_title(f"Occipital EEG ({', '.join(occ)}), PREPROCESSED", loc="left")
ax.legend(loc="lower left", frameon=False)
ax2 = fig.add_axes([0.70, 0.12, 0.26, 0.72])
info = mne.create_info(eeg62, FS, "eeg")
info.set_montage("colin27_1005", on_missing="ignore")
lim = np.abs(np.log2(alpha_ratio)).max()
im, _ = mne.viz.plot_topomap(
    np.log2(alpha_ratio), info, axes=ax2, show=False, cmap=DIVERGING, vlim=(-lim, lim), contours=0
)
ax2.set_title("alpha EC / EO per channel", fontsize=18)
cax = fig.add_axes([0.72, 0.06, 0.22, 0.03])
cb = fig.colorbar(im, cax=cax, orientation="horizontal")
ticks = [t for t in [-4, -2, 0, 2, 4] if abs(t) <= lim]
cb.set_ticks(ticks, labels=[f"×{2.0**t:g}" for t in ticks])
cb.ax.tick_params(labelsize=13)
save(fig, "fig3_alpha_eo_ec")

# =============================================================================
print("Figure 4: EEG alpha vs pupil over the resting-state recording (alignment check)")
g = rs_pre.dropna(subset=["pupildiameter_left"])
win = 2.0
wins = np.arange(0, rs_pre.time_s.iloc[-1] - win, win)
alpha_t, pupil_low = [], []
for a in wins:
    x = rs_pre[(rs_pre.time_s >= a) & (rs_pre.time_s < a + win)][["O1", "O2"]].values
    ff, pp = welch(x, fs=FS, nperseg=1000, axis=0)
    alpha_t.append(pp[(ff >= 8) & (ff <= 12)].mean())
    gg = g[(g.time_s >= a) & (g.time_s < a + win)].pupildiameter_left
    pupil_low.append(float((gg < 2.5).mean()))
alpha_t, pupil_low = np.array(alpha_t), np.array(pupil_low)
# first window after the eyes-closed marker where each signal changes state
thr_alpha = 3 * np.median(alpha_t[wins + win <= EO[1]])
first_alpha = float(wins[np.argmax(alpha_t > thr_alpha)])
first_pupil = float(wins[np.argmax(pupil_low > 0.5)])
span = lambda a, b: g[(g.time_s >= a) & (g.time_s < b)].pupildiameter_left
NUMBERS["pupil"] = {
    "nan_in_native_gaze_samples_whole_recording": int(g.pupildiameter_left.isna().sum()),
    "eyes_closed_marker_s": EC[0],
    "first_2s_window_alpha_above_3x_eyes_open_median_s": first_alpha,
    "first_2s_window_pupil_mostly_below_2_5mm_s": first_pupil,
    "frac_pupil_below_2_5mm_0_30s": round(float((span(0, 30) < 2.5).mean()), 3),
    "frac_pupil_below_2_5mm_35_70s": round(float((span(35.08, 70) < 2.5).mean()), 3),
    "frac_pupil_below_2_5mm_70_95s": round(float((span(70, 95.08) < 2.5).mean()), 3),
    "alpha_O1O2_median_uV2Hz_0_30s": round(float(np.median(alpha_t[wins + win <= 30])), 2),
    "alpha_O1O2_median_uV2Hz_36_70s": round(float(np.median(alpha_t[(wins >= 36) & (wins + win <= 70)])), 2),
}
fig, (ax1, ax) = plt.subplots(2, 1, figsize=(15, 7.4), sharex=True, gridspec_kw={"height_ratios": [1, 1.25]})
for a_ in (ax1, ax):
    a_.axvspan(*EC, color=SHADE, zorder=0)
    a_.axvline(EC[0], color=INK2, ls="--", lw=1.5)
ax1.step(wins + win / 2, alpha_t, where="mid", color=BLUE, lw=2.5)
ax1.set_ylabel("O1/O2 alpha\n(µV²/Hz)")
ax1.text(EC[0] + 0.8, ax1.get_ylim()[1] * 0.97, "eyes-closed marker", fontsize=14, color=INK2, va="top")
ax1.set_title("EEG alpha rises at the eyes-closed marker; the pupil signal changes ~35 s later", loc="left")
ax.plot(g.time_s, g.pupildiameter_left, color=ORANGE, lw=0.8)
ax.axvline(first_pupil, color=ORANGE, ls=":", lw=2.5)
ax.text(first_pupil + 0.8, 4.75, "pupil pattern\nchanges here", fontsize=14, color=INK2, va="top")
ax.set_ylim(1.2, 4.9)
ax.set_ylabel("left pupil\ndiameter (mm)")
ax.set_xlabel("time in PREPROCESSED resting-state recording (s); shaded = instructed eyes closed")
fig.align_ylabels([ax1, ax])
save(fig, "fig4_alpha_vs_pupil_alignment")

# =============================================================================
print("Figure 5: artefact task, which signal sees which artefact; what preprocessing removes")
ART = {10006: "blink", 10008: "eyes left-right", 10010: "eyes up-down", 10012: "head left-right",
       10014: "head up-down", 10016: "clench jaw", 10018: "swallow"}
starts = {m: t for t, m in af_ann if m in ART}
rest_t = [t for t, m in af_ann if m == 10000][0]  # first 60 s eyes-open rest = reference


def features(df, a, b):
    s = df[(df.time_s >= a) & (df.time_s < b)]
    lo = bandpass(s[["Fp1", "Fp2", "F7", "F8", "T7", "T8"]].values, 1, 15)
    hi = bandpass(s[["T7", "T8"]].values, 20, 45)
    gz = s.dropna(subset=["gaze_x"])
    rms = lambda x: float(np.sqrt(np.mean(x**2)))
    return {
        "Fp1/Fp2\n1–15 Hz": rms(lo[:, :2]),
        "F7−F8\n1–15 Hz": rms(lo[:, 2] - lo[:, 3]),
        "T7/T8\n20–45 Hz": rms(hi),
        "gaze x\nSD": float(gz.gaze_x.std()),
        "gaze y\nSD": float(gz.gaze_y.std()),
        "pupil\nSD": float(gz.pupildiameter_left.std()),
        "resp.\nSD": float(bandpass(s.Resp.values, 0.05, 2, order=2).std()),
    }


def table(df):
    rest = pd.DataFrame([features(df, rest_t + k, rest_t + k + 5) for k in range(5, 55, 5)]).median()
    rows = {ART[m]: features(df, t, t + 5) for m, t in starts.items()}
    return pd.DataFrame(rows).T, rest


feat_cur, rest_cur = table(af_cur)
ratio = np.log2(feat_cur / rest_cur)
NUMBERS["artefact_fold_vs_rest_CURATED"] = (2 ** ratio).round(2).to_dict(orient="index")

fig, ax = plt.subplots(figsize=(15, 6.6))
lim = 5
im = ax.imshow(ratio.values, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
ax.set_xticks(range(ratio.shape[1]), ratio.columns, fontsize=15)
ax.set_yticks(range(ratio.shape[0]), ratio.index, fontsize=16)
ax.grid(False)
for i in range(ratio.shape[0]):
    for j in range(ratio.shape[1]):
        v = 2 ** ratio.values[i, j]
        ax.text(j, i, f"×{v:.1f}" if v < 10 else f"×{v:.0f}", ha="center", va="center", fontsize=14,
                color="white" if abs(ratio.values[i, j]) > 3 else INK)
ax.set_title("Instructed artefacts, CURATED (raw) signals: change vs 5-s windows of still rest", loc="left")
cb = fig.colorbar(im, ax=ax, fraction=0.03)
cb.set_ticks([-4, -2, 0, 2, 4], labels=["×1/16", "×1/4", "×1", "×4", "×16"])
save(fig, "fig5_artefact_signatures")

# ---- the instructed block as time courses: EEG-EOG vs eye tracker ----------
# Visual check only. Two quantitative lag estimates (blink/pupil-dip matching,
# envelope cross-correlation) gave unstable answers, so no lag is claimed.
s = af_cur[(af_cur.time_s >= 70) & (af_cur.time_s < 150)]
gz = s.dropna(subset=["gaze_x"])
fig, axes = plt.subplots(4, 1, figsize=(15, 8.6), sharex=True)
panels = [
    (s.time_s, bandpass(s.Fp1.values, 0.3, 15), "Fp1\n(µV)", BLUE),
    (s.time_s, bandpass(s.F7.values - s.F8.values, 0.3, 15), "F7−F8\n(µV)", BLUE),
    (gz.time_s, gz.gaze_x, "gaze x\n(px)", ORANGE),
    (gz.time_s, gz.gaze_y, "gaze y\n(px)", ORANGE),
]
for ax, (tt, yy, lab, col) in zip(axes, panels):
    ax.plot(tt, yy, color=col, lw=1)
    ax.set_ylabel(lab)
    for m, t in starts.items():
        if m in (10008, 10010):
            ax.axvspan(t, t + 5, color=SHADE, zorder=0)
for m, t in starts.items():
    axes[0].text(t + 2.5, 1.02, ART[m].replace(" ", "\n", 1), transform=axes[0].get_xaxis_transform(),
                 ha="center", va="bottom", fontsize=11, color=INK2)
axes[-1].set_xlabel("time in artefact recording (s); shaded = instructed eye movements")
axes[0].set_title("CURATED artefact task: EEG shows eye movements in the instructed window, gaze ~6–8 s later (by eye)",
                  loc="left", pad=62, fontsize=18)
fig.align_ylabels(axes)
save(fig, "fig5b_artefact_timecourse")

# ---- what preprocessing removes: EEG RMS ratio PREPROCESSED / CURATED ------
common = [c for c in eeg62 if c in eeg64]


def eeg_rms(df, a, b, avgref):
    x = df[(df.time_s >= a) & (df.time_s < b)][common].values
    x = bandpass(x, 1, 40)
    if avgref:
        x = x - x.mean(1, keepdims=True)
    return np.sqrt((x**2).mean(0))  # per channel


ret = {}
segs = {"still rest (eyes open)": rest_t + 5, **{ART[m]: t for m, t in starts.items()}}
for lab, t in segs.items():
    dur = 50 if lab.startswith("still") else 5
    r = eeg_rms(af_pre, t, t + dur, False) / eeg_rms(af_cur, t, t + dur, True)
    ret[lab] = {"median": float(np.median(r)), "Fp1": float(r[common.index("Fp1")]),
                "T7": float(r[common.index("T7")]), "O1": float(r[common.index("O1")])}
NUMBERS["eeg_rms_retained_PRE_over_CUR_avgref_1_40Hz"] = {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in ret.items()}
retdf = pd.DataFrame(ret).T
fig, ax = plt.subplots(figsize=(15, 6.2))
y = np.arange(len(retdf))
ax.barh(y, retdf["Fp1"], height=0.6, color=BLUE, edgecolor="white", linewidth=2)
for i, v in enumerate(retdf["Fp1"]):
    ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=15, color=INK)
ax.set_yticks(y, retdf.index, fontsize=16)
ax.invert_yaxis()
ax.set_xlim(0, max(1.05, retdf["Fp1"].max() + 0.12))
ax.axvline(1, color=INK2, ls="--", lw=1.5)
ax.set_xlabel("Fp1 amplitude kept after preprocessing (RMS, 1–40 Hz, PREPROCESSED / CURATED)")
ax.set_title("Fp1 amplitude kept after preprocessing, per instructed artefact", loc="left")
ax.grid(axis="y", visible=False)
save(fig, "fig6_preprocessing_retained")

# =============================================================================
print("Figure 7: P001 valence/arousal from the metadata JSON (not labels_train.csv)")
EN = {"peur": "fear", "colere": "anger", "degout": "disgust", "tristesse": "sadness", "joie": "joy",
      "surprise": "surprise", "excitation": "excitement", "relaxation": "relaxation",
      "culpabilite": "guilt", "sensualite": "sensuality", "curiosite": "curiosity", "neutre": "neutral"}
v = vids.copy()
v["emotion"] = v.emotion_label.map(EN)
r = float(np.corrcoef(v.valence_score, v.arousal_score)[0, 1])
NUMBERS["p001_metadata_ratings"] = {
    "n": int(len(v)),
    "pearson_r_valence_arousal": round(r, 2),
    "valence_mean": round(float(v.valence_score.mean()), 2),
    "arousal_mean": round(float(v.arousal_score.mean()), 2),
    "n_rating_tool_default": int((v.rating_tool == "default").sum()),
    "videos_per_label": v.emotion.value_counts().to_dict(),
    "n_unique_valence_values": int(v.valence_score.nunique()),
    "valence_counts_1_or_9": int(v.valence_score.isin([1, 9]).sum()),
}
rng = np.random.default_rng(0)
jx, jy = rng.uniform(-0.18, 0.18, len(v)), rng.uniform(-0.18, 0.18, len(v))
fig, ax = plt.subplots(figsize=(11.5, 7.2))
emo = v.rating_tool == "emotinder"
ax.scatter(v.valence_score[emo] + jx[emo], v.arousal_score[emo] + jy[emo], s=110, color=BLUE,
           edgecolor="white", linewidth=2, label="rating_tool = emotinder", zorder=3)
ax.scatter(v.valence_score[~emo] + jx[~emo], v.arousal_score[~emo] + jy[~emo], s=110, facecolor="white",
           edgecolor=ORANGE, linewidth=2.5, label="rating_tool = default", zorder=3)
cm = v.groupby("emotion")[["valence_score", "arousal_score"]].mean()
nudge = {"sadness": (0, -0.45), "anger": (0.25, 0.4), "fear": (0.3, -0.35), "disgust": (0.2, 0.35),
         "guilt": (-0.2, 0.45), "neutral": (0.25, -0.45), "curiosity": (-0.2, -0.5),
         "surprise": (0.3, 0.4), "sensuality": (0.0, -0.5), "relaxation": (-0.3, -0.4),
         "joy": (-0.2, 0.45), "excitement": (0.2, 0.45)}
for e, row in cm.iterrows():
    dx, dy = nudge.get(e, (0, 0.4))
    ax.text(row.valence_score + dx, row.arousal_score + dy, e, fontsize=13, color=INK2, ha="center")
ax.set_xlim(0.3, 9.7)
ax.set_ylim(0.3, 9.9)
ax.set_xticks(range(1, 10))
ax.set_yticks(range(1, 10))
ax.set_xlabel("valence (1 = unpleasant, 9 = pleasant)")
ax.set_ylabel("arousal (1 = calm, 9 = excited)")
ax.set_title(f"P001 day 1, 36 videos (metadata JSON), r = {r:.2f}", loc="left")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.12), ncol=2)
save(fig, "fig7_p001_ratings")

# =============================================================================
print("Figure 8: combined gaze-timing figure for the short deck")
fig = plt.figure(figsize=(15, 6.4))
gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[1, 1.15], wspace=0.28, hspace=0.18)
axA = fig.add_subplot(gs[0, 0])
axP = fig.add_subplot(gs[1, 0], sharex=axA)
axR = fig.add_subplot(gs[:, 1])
for a_ in (axA, axP):
    a_.axvspan(*EC, color=SHADE, zorder=0)
    a_.axvline(EC[0], color=INK2, ls="--", lw=1.5)
axA.step(wins + win / 2, alpha_t, where="mid", color=BLUE, lw=2.5)
axA.set_ylabel("EEG alpha\nO1/O2 (µV²/Hz)", fontsize=15)
axA.tick_params(labelbottom=False)
axA.set_title("Resting state: eyes closed at marker", loc="left", fontsize=17)
axA.text(EC[0] - 1, axA.get_ylim()[1] * 0.95, "eyes-closed\nmarker", fontsize=13, color=INK2, va="top", ha="right")
axP.plot(g.time_s, g.pupildiameter_left, color=ORANGE, lw=0.7)
axP.axvline(first_pupil, color=ORANGE, ls=":", lw=2.5)
axP.text(first_pupil - 1, 4.75, "pupil\nchanges", fontsize=13, color=INK2, va="top", ha="right")
axP.set_ylim(1.2, 4.9)
axP.set_ylabel("pupil\ndiameter (mm)", fontsize=15)
axP.set_xlabel("time (s)")
z = lambda x: (x - np.mean(x)) / np.std(x)
s8 = af_cur[(af_cur.time_s >= 80) & (af_cur.time_s < 103)]
g8 = s8.dropna(subset=["gaze_x"])
t_lr = starts[10008]
axR.axvspan(t_lr, t_lr + 5, color=SHADE, zorder=0)
axR.plot(s8.time_s, z(bandpass(s8.F7.values - s8.F8.values, 0.3, 15)) + 3, color=BLUE, lw=1.5)
axR.plot(g8.time_s, z(g8.gaze_x.values) - 3, color=ORANGE, lw=1.5)
axR.set_yticks([3, -3], ["EEG\nF7−F8", "gaze x"], fontsize=15)
axR.grid(axis="y", visible=False)
axR.set_ylim(-7.5, 7.8)
axR.text(t_lr + 2.5, 7.6, "instructed:\neyes left-right", ha="center", va="top", fontsize=13, color=INK2)
axR.set_xlabel("time (s)")
axR.set_title("Artefact task (z-scored)", loc="left", fontsize=17)
fig.align_ylabels([axA, axP])
save(fig, "fig8_gaze_timing")

(FIG / "numbers.json").write_text(json.dumps(NUMBERS, indent=2, ensure_ascii=False, default=str))
print("  wrote figures/numbers.json")
