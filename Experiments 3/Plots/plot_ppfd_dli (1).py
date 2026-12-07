"""
plot_ppfd_dli.py
================
Generates two publication-quality figures from All_adjusted.xlsx.

Figure 1 – Smart LED strategies (Prediction / Heuristic / Perfect Knowledge)
Figure 2 – Benchmark strategies (Peak 11 / Peak 430 / Always On / Always Off)

Each figure has two sub-plots:
  • Sub-plot 1 : PPFD (values directly from file, no extra sun addition)
  • Sub-plot 2 : Cumulative DLI

Place this script in the same folder as All_adjusted.xlsx.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

# ─── 0. Configuration ────────────────────────────────────────────────────────

# X-axis limits — set per figure. None = full data range.
# Format: "YYYY-MM-DD HH:MM"
FIG1_XLIM_START = "2026-03-03 04:30"   # Figure 1 start
FIG1_XLIM_END   ="2026-03-04 03:00"   # Figure 1 end

FIG2_XLIM_START = "2026-03-03 04:30"   # Figure 2 start
FIG2_XLIM_END   = "2026-03-04 03:00"   # Figure 2 end (next day)"

# Reference lines
PPFD_MAX   = 500           # µmol m⁻² s⁻¹ – max plant absorption cap
DLI_TARGET = 17            # mol m⁻²        – daily light integral target

# Output resolution
OUTPUT_DPI = 200

# ─── 1. Load & clean data ────────────────────────────────────────────────────
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "All_adjusted.xlsx")

df = pd.read_excel(DATA_FILE, sheet_name="Sheet1", header=1)
t  = df["timestamp"]

# Sun (background shading only – not added to any strategy column)
sun_meas = df["ppfd_sun_measured"]
sun_pred = df["ppfd_sun_predicted"]

# ── PPFD: use file columns directly ──────────────────────────────────────────
# Peak 11 / Peak 430 → ppfd_total_* already includes sun contribution.
# Baseline / Prediction / Heuristic / Always On / Off → LED-only columns.
# NaN after photoperiod ends → 0 (LEDs off, run finished).
for col in ["led_ppfd_alpha_other", "led_ppfd_alpha_other.1",
            "led_ppfd_baseline", "led_ppfd_prediction", "led_ppfd_heuristic",
            "Always on ppfd", "Always off ppfd"]:
    df[col] = df[col].fillna(0)

ppfd_peak11      = df["led_ppfd_alpha_other"]         # Peak 11  (LED only)
ppfd_peak430     = df["led_ppfd_alpha_other.1"]       # Peak 430 (LED only)
ppfd_baseline    = df["led_ppfd_baseline"]            # Perfect Knowledge (LED only)
ppfd_prediction  = df["led_ppfd_prediction"]          # Prediction (LED only)
ppfd_heuristic   = df["led_ppfd_heuristic"]           # Heuristic (LED only)
ppfd_always_on   = df["Always on ppfd"]               # Always On  (constant LED)
ppfd_always_off  = df["Always off ppfd"]              # Always Off (= 0)

# ── DLI: forward-fill after photoperiod ends (hold last achieved value) ──────
for col in ["dli_cum_baseline", "dli_cum_prediction", "dli_cum_heuristic",
            "dli_cum_alpha_other.1", "dli_cum_Always on", "dli_cum_Always off"]:
    df[col] = df[col].ffill()

dli_baseline    = df["dli_cum_baseline"]
dli_prediction  = df["dli_cum_prediction"]
dli_heuristic   = df["dli_cum_heuristic"]
dli_peak11      = df["dli_cum_alpha_other"]
dli_peak430     = df["dli_cum_alpha_other.1"]
dli_always_on   = df["dli_cum_Always on"]
dli_always_off  = df["dli_cum_Always off"]

# ─── 2. Style constants ───────────────────────────────────────────────────────
STYLE = {
    "Perfect Knowledge": dict(color="#1f77b4", ls="-",            lw=1.8),
    "Prediction":        dict(color="#2ca02c", ls="--",           lw=1.8),
    "Heuristic":         dict(color="#d62728", ls="-.",           lw=1.8),
    "Peak 11":           dict(color="#9467bd", ls="-",            lw=1.8),
    "Peak 430":          dict(color="#e377c2", ls="--",           lw=1.8),
    "Always On":         dict(color="#8c564b", ls=":",            lw=2.0),
    "Always Off":        dict(color="#7f7f7f", ls=(0,(3,1,1,1)), lw=1.8),
    "ref":               dict(color="#17becf", ls="--",           lw=1.4),
}

DATE_FMT = mdates.DateFormatter("%m-%d %H:%M")


# ─── 3. Helper functions ─────────────────────────────────────────────────────
def _apply_xlim(ax, xlim_start, xlim_end):
    lo = pd.Timestamp(xlim_start) if xlim_start is not None else t.iloc[0]
    hi = pd.Timestamp(xlim_end)   if xlim_end   is not None else t.iloc[-1]
    ax.set_xlim(lo, hi)


def _format_ax(ax, xlim_start, xlim_end, xlabel=False):
    ax.xaxis.set_major_formatter(DATE_FMT)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=8)
    ax.tick_params(axis="y", labelsize=9)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.5)
    ax.grid(axis="x", linestyle=":", linewidth=0.4, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if xlabel:
        ax.set_xlabel("Time", fontsize=10)
    _apply_xlim(ax, xlim_start, xlim_end)


def _sun_background(ax):
    """Show sun measured as a filled area and sun predicted as a dashed line."""
    # Filled area under measured solar irradiance
    ax.fill_between(t, 0, sun_meas,
                    color="#FFD580", alpha=0.45, zorder=0,
                    label="_nolegend_")
    # Measured solar – solid warm-orange line
    ax.plot(t, sun_meas,
            color="#E07B00", lw=1.2, ls="-", alpha=0.85, zorder=1,
            label="Sun (measured)")
    # Predicted solar – dashed darker line, clearly distinct
    ax.plot(t, sun_pred,
            color="#8B4513", lw=1.2, ls="--", alpha=0.80, zorder=1,
            label="Sun (predicted)")


def _ppfd_ref(ax):
    ax.axhline(PPFD_MAX, **STYLE["ref"],
               label=f"Max plant absorption")


def _dli_ref(ax):
    ax.axhline(DLI_TARGET, **STYLE["ref"],
               label=f"DLI target ({DLI_TARGET} mol m⁻²)")


# ─── 4. Figure 1 : Smart strategies ─────────────────────────────────────────
fig1, (ax1a, ax1b) = plt.subplots(2, 1, figsize=(10, 7),
                                   gridspec_kw={"hspace": 0.44})
# fig1.suptitle("Smart LED Control Strategies — PPFD and Cumulative DLI",
#               fontsize=12, fontweight="bold", y=0.98)

# Sub-plot 1a : PPFD
_sun_background(ax1a)
ax1a.plot(t, ppfd_baseline,   **STYLE["Perfect Knowledge"], label="Perfect Knowledge", zorder=2)
ax1a.plot(t, ppfd_prediction, **STYLE["Prediction"],        label="Prediction (LED)",        zorder=2)
ax1a.plot(t, ppfd_heuristic,  **STYLE["Heuristic"],         label="Heuristic (LED)",         zorder=2)
_ppfd_ref(ax1a)
ax1a.set_title("PPFD", fontsize=10, pad=4)
ax1a.set_ylabel(r"PPFD ($\mu$mol m$^{-2}$ s$^{-1}$)", fontsize=10)
ax1a.legend(loc="upper right", fontsize=8, framealpha=0.85, ncol=2)
_format_ax(ax1a, FIG1_XLIM_START, FIG1_XLIM_END)

# Sub-plot 1b : Cumulative DLI
ax1b.plot(t, dli_baseline,   **STYLE["Perfect Knowledge"], label="Perfect Knowledge")
ax1b.plot(t, dli_prediction, **STYLE["Prediction"],        label="Prediction")
ax1b.plot(t, dli_heuristic,  **STYLE["Heuristic"],         label="Heuristic")
_dli_ref(ax1b)
ax1b.set_title("Cumulative DLI", fontsize=10, pad=4)
ax1b.set_ylabel(r"Cumulative DLI (mol m$^{-2}$)", fontsize=10)
ax1b.legend(loc="upper left", fontsize=8, framealpha=0.85)
_format_ax(ax1b, FIG1_XLIM_START, FIG1_XLIM_END, xlabel=True)

fig1.savefig("figure1_smart_strategies.png", dpi=OUTPUT_DPI, bbox_inches="tight")
print("Saved: figure1_smart_strategies.png")


# ─── 5. Figure 2 : Benchmark strategies ─────────────────────────────────────
fig2, (ax2a, ax2b) = plt.subplots(2, 1, figsize=(10, 7),
                                   gridspec_kw={"hspace": 0.44})
# fig2.suptitle("Benchmark LED Control Strategies — PPFD and Cumulative DLI",
#               fontsize=12, fontweight="bold", y=0.98)

# Sub-plot 2a : PPFD
_sun_background(ax2a)
ax2a.plot(t, ppfd_peak11,     **STYLE["Peak 11"],    label="Peak shift start 11:00",    zorder=2)
ax2a.plot(t, ppfd_peak430,    **STYLE["Peak 430"],   label="Peak shift start 4:30", zorder=2)
ax2a.plot(t, ppfd_always_on,  **STYLE["Always On"],  label="Always On",                   zorder=2)
ax2a.plot(t, ppfd_always_off, **STYLE["Always Off"], label="Always Off",                  zorder=2)
_ppfd_ref(ax2a)
ax2a.set_title("Total PPFD (Sun + LED) with Solar Background", fontsize=10, pad=4)
ax2a.set_ylabel(r"PPFD ($\mu$mol m$^{-2}$ s$^{-1}$)", fontsize=10)
ax2a.legend(loc="upper right", fontsize=8, framealpha=0.85, ncol=2)
_format_ax(ax2a, FIG2_XLIM_START, FIG2_XLIM_END)

# Sub-plot 2b : Cumulative DLI
ax2b.plot(t, dli_peak11,     **STYLE["Peak 11"],    label="Peak shift start 11:00")
ax2b.plot(t, dli_peak430,    **STYLE["Peak 430"],   label="Peak shift start 4:30")
ax2b.plot(t, dli_always_on,  **STYLE["Always On"],  label="Always On")
ax2b.plot(t, dli_always_off, **STYLE["Always Off"], label="Always Off")
_dli_ref(ax2b)
ax2b.set_title("Cumulative DLI", fontsize=10, pad=4)
ax2b.set_ylabel(r"Cumulative DLI (mol m$^{-2}$)", fontsize=10)
ax2b.legend(loc="upper left", fontsize=8, framealpha=0.85)
_format_ax(ax2b, FIG2_XLIM_START, FIG2_XLIM_END, xlabel=True)

fig2.savefig("figure2_benchmark_strategies.png", dpi=OUTPUT_DPI, bbox_inches="tight")
print("Saved: figure2_benchmark_strategies.png")

plt.show()