import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import NullLocator

# ── Parameters ────────────────────────────────────────────────────────────────
t_sr = 6.0          # sunrise  (hours)
t_ss = 18.0         # sunset   (hours)
day_len = t_ss - t_sr                     # 12 h
zone_dur = day_len / 4                    # 3 h per zone
zone_edges = [t_sr + i * zone_dur for i in range(5)]   # [6,9,12,15,18]
t_noon = 12.0

PPFD_peak = 2000    # µmol m⁻² s⁻¹  (arbitrary units for the plot)

# ── Time grid ─────────────────────────────────────────────────────────────────
t = np.linspace(0, 24, 2000)

def ppfd_profile(t):
    """Smooth sinusoidal PPFD bell, zero at night."""
    p = np.zeros_like(t)
    mask = (t >= t_sr) & (t <= t_ss)
    p[mask] = PPFD_peak * np.sin(np.pi * (t[mask] - t_sr) / day_len)
    return p

ppfd = ppfd_profile(t)

# ── Zone colour palette ────────────────────────────────────────────────────────
night_color  = "#b0c4de"   # steel-blue-ish for z = -1
zone_colors  = [           # z = 0 … 3
    "#ffd580",   # warm yellow  – morning ramp
    "#ffa040",   # orange       – pre-noon
    "#ff6b6b",   # coral-red    – afternoon
    "#c77dff",   # violet       – evening decay
]
alpha_fill  = 0.25
alpha_shade = 0.18

# ── Figure setup ──────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

y_max = PPFD_peak * 1.18

# ── Night shading (z_t = −1) ──────────────────────────────────────────────────
for x0, x1 in [(0, t_sr), (t_ss, 24)]:
    ax.axvspan(x0, x1, color=night_color, alpha=alpha_shade, lw=0)

# ── Daylight zone shading (z_t = 0 … 3) ──────────────────────────────────────
for k, col in enumerate(zone_colors):
    ax.axvspan(zone_edges[k], zone_edges[k + 1], color=col,
               alpha=alpha_fill, lw=0)

# ── Zone boundary dashed lines ────────────────────────────────────────────────
for xe in zone_edges:
    ax.axvline(xe, color="gray", lw=1.1, ls="--", alpha=0.7, zorder=3)

# ── PPFD curve ────────────────────────────────────────────────────────────────
ax.fill_between(t, ppfd, color="#2c7bb6", alpha=0.12)
ax.plot(t, ppfd, color="#1a5276", lw=2.2, zorder=5)

# ── Zone labels inside each strip ─────────────────────────────────────────────
label_y = y_max * 0.88
label_kw = dict(ha="center", va="center", fontsize=12, fontweight="bold",
                fontfamily="DejaVu Sans")

# Night labels
for cx, lbl in [((0 + t_sr) / 2, r"$z_t=-1$"),
                ((t_ss + 24) / 2, r"$z_t=-1$")]:
    ax.text(cx, label_y, lbl, color="#34495e", **label_kw)

# Daylight zone labels
for k in range(4):
    cx = (zone_edges[k] + zone_edges[k + 1]) / 2
    ax.text(cx, label_y, rf"$z_t={k}$", color=zone_colors[k],
            **label_kw)

# ── Annotations: sunrise, sunset, noon ────────────────────────────────────────
ann_kw = dict(fontsize=9, color="#555", ha="center")
ax.annotate("", xy=(t_sr, 0), xytext=(t_sr, -y_max * 0.10),
            arrowprops=dict(arrowstyle="->", color="#888", lw=1))
ax.text(t_sr, -y_max * 0.14, r"$t_q^{\mathrm{sr}}$",
        fontsize=10, ha="center", color="#555")

ax.annotate("", xy=(t_ss, 0), xytext=(t_ss, -y_max * 0.10),
            arrowprops=dict(arrowstyle="->", color="#888", lw=1))
ax.text(t_ss, -y_max * 0.14, r"$t_q^{\mathrm{ss}}$",
        fontsize=10, ha="center", color="#555")

ax.text(t_noon, PPFD_peak * 1.04, "Noon",
        fontsize=9, ha="center", color="#888", style="italic")

# ── Axis labels ───────────────────────────────────────────────────────────────
ax.set_xlabel("Time of Day  (h)", fontsize=12, labelpad=8)
ax.set_ylabel("PPFD  (µmol m$^{-2}$ s$^{-1}$)", fontsize=12, labelpad=8)

# ── Axis ticks & limits ───────────────────────────────────────────────────────
ax.set_xlim(0, 24)
ax.set_ylim(-y_max * 0.20, y_max)
ax.set_xticks([0, 3, 6, 9, 12, 15, 18, 21, 24])
ax.set_xticklabels(["0", "3", r"$t_q^{\mathrm{sr}}$", "9", "12",
                     "15", r"$t_q^{\mathrm{ss}}$", "21", "24"],
                   fontsize=9)
ax.yaxis.set_minor_locator(NullLocator())
ax.set_yticks([0, 500, 1000, 1500, 2000])

# ── Spines ────────────────────────────────────────────────────────────────────
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
ax.spines["left"].set_color("#aaa")
ax.spines["bottom"].set_color("#aaa")
ax.tick_params(colors="#555")

# ── Legend ────────────────────────────────────────────────────────────────────
legend_handles = [
    mpatches.Patch(color=night_color, alpha=0.6, label=r"Night  ($z_t=-1$)"),
    *[mpatches.Patch(color=zone_colors[k], alpha=0.55,
                     label=rf"Zone $z_t={k}$  "
                            + [r"(morning)", r"(pre-noon)",
                               r"(afternoon)", r"(evening)"][k])
      for k in range(4)],
]
ax.legend(handles=legend_handles, loc="upper left",
          fontsize=8.5, framealpha=0.9, edgecolor="#ccc",
          handlelength=1.4, handleheight=1.0)

ax.set_title("PPFD Profile with Markov-Chain Daylight Zone Partitioning",
             fontsize=13, pad=12, color="#222")

plt.tight_layout()
plt.savefig("ppfd_zones.pdf", dpi=200, bbox_inches="tight")
plt.savefig("ppfd_zones.png", dpi=200, bbox_inches="tight")
plt.savefig("ppfd_zones.eps", format="eps", dpi=200, bbox_inches="tight")
print("Saved.")
