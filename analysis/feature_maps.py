"""Figures 5 and 6 of the paper: t-SNE maps of the features and feature distributions by age.

    python feature_maps.py --out /path/to/FAW_Transfer --figs figures

Reads <OUT>/features.csv (written by notebook 01). Uses laboratory males of all days and the field clips.
"""
import argparse, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import kruskal
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

PHYS = ["f0_hz", "f0_acf_hz", "f0_width_hz", "n_f0_peaks", "h2_h1_db", "h3_h1_db", "harmonic_frac", "periodicity",
        "flatness_20_1k", "centroid_20_1k", "snr_db", "level_db", "bandfrac_lt20", "bandfrac_20_200",
        "bandfrac_200_1k", "bandfrac_1k_8k"]
CLASSIC = [f"mfcc_{i}" for i in range(1, 21)] + ["centroid", "bandwidth", "rolloff", "zcr", "rms"]
BAND_LIMITED = ["f0_acf_hz", "harmonic_frac", "centroid_20_1k", "flatness_20_1k", "bandfrac_1k_8k",
                "h2_h1_db", "periodicity", "f0_hz"]
DAY_COLOURS = {"Day 1": "#9ecae1", "Day 2": "#6baed6", "Day 3": "#3182bd", "Day 4": "#08519c",
               "Day 5": "#08214a", "Field": "#e3622c"}


def load(out):
    f = pd.read_csv(f"{out}/features.csv")
    f = f[(f.domain == "field") | ((f.domain == "lab") & (f.sex == "male"))].copy()
    f["group"] = np.where(f.domain == "field", "Field", "Day " + f.day.fillna(0).astype(int).astype(str))
    f = f[f[PHYS + CLASSIC].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)]
    return f.reset_index(drop=True)


def eta_squared_h(lab, col):
    groups = [lab.loc[lab.day == d, col].dropna() for d in range(1, 6)]
    h = kruskal(*groups).statistic
    n = sum(len(g) for g in groups)
    return (h - 5 + 1) / (n - 5)


def tsne_figure(f, path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})
    groups = f.group.to_numpy(dtype=object)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5))
    for ax, cols, title in zip(axes, [PHYS + CLASSIC, BAND_LIMITED],
                               ["(a) All 41 features", "(b) Eight band-limited features"]):
        z = StandardScaler().fit_transform(f[cols].values)
        emb = TSNE(2, perplexity=40, init="pca", random_state=0, learning_rate="auto").fit_transform(z)
        for g, c in DAY_COLOURS.items():
            m = groups == g
            ax.scatter(emb[m, 0], emb[m, 1], s=6 if g == "Field" else 3, c=c, alpha=0.9 if g == "Field" else 0.7,
                       label=g, linewidths=0, rasterized=True)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
        ax.set_title(title, fontsize=9, loc="left")
        _, idx = NearestNeighbors(n_neighbors=11).fit(emb).kneighbors(emb[groups == "Field"])
        nb = groups[idx[:, 1:]]
        print(title, "- share of field neighbours:", round((nb == "Field").mean(), 3),
              {d: round((nb == d).mean(), 3) for d in list(DAY_COLOURS)[:5]})
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, markerscale=3, fontsize=8, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(path); plt.close(fig)


def violin_figure(f, path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#666", "axes.linewidth": 0.6,
                         "xtick.color": "#444", "ytick.color": "#444", "axes.labelcolor": "#222", "savefig.dpi": 300})
    lab, field = f[f.domain == "lab"], f[f.domain == "field"]
    colours = ["#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c", "#e3622c"]
    feats = [("f0_acf_hz", "Wingbeat fundamental", "Frequency (Hz)", False),
             ("harmonic_frac", "Harmonic energy share", "Share of energy", False),
             ("centroid_20_1k", "Spectral centroid, 20–1000 Hz", "Frequency (Hz)", False),
             ("rms", "RMS amplitude, full band", "Amplitude (log scale)", True)]
    pos = [1, 2, 3, 4, 5, 6.4]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2))
    for k, (ax, (col, title, ylabel, logy)) in enumerate(zip(axes.flat, feats)):
        data = [lab.loc[lab.day == d, col].dropna().values for d in range(1, 6)] + [field[col].dropna().values]
        if logy:
            data = [np.log10(x[x > 0]) for x in data]
        data = [x[(x >= np.percentile(x, 1)) & (x <= np.percentile(x, 99))] for x in data]
        parts = ax.violinplot(data, positions=pos, showextrema=False, widths=0.82, bw_method=0.3)
        for body, c in zip(parts["bodies"], colours):
            body.set_facecolor(c); body.set_edgecolor("white"); body.set_linewidth(0.8); body.set_alpha(0.95)
        for p, x in zip(pos, data):
            q1, med, q3 = np.percentile(x, [25, 50, 75])
            ax.vlines(p, q1, q3, color="#1f1f1f", lw=3.2, zorder=3)
            ax.scatter([p], [med], s=16, color="white", edgecolor="#1f1f1f", linewidth=0.7, zorder=4)
        ax.axvline(5.7, color="#bbbbbb", lw=0.6, ls=(0, (3, 3)))
        ax.set_xticks(pos); ax.set_xticklabels(["1", "2", "3", "4", "5", "Field"]); ax.set_xlim(0.4, 7.0)
        ax.yaxis.grid(True, color="#eeeeee", lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=2.5, width=0.6)
        if logy:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(
                lambda y, _: f"$10^{{{int(round(y))}}}$" if abs(y - round(y)) < 1e-6 else ""))
        ax.set_ylabel(ylabel)
        if k >= 2:
            ax.set_xlabel("Laboratory age (days)")
        ax.set_title(f"({'abcd'[k]}) {title}", loc="left", fontsize=9, fontweight="bold", color="#222", pad=16)
        ax.text(0.0, 1.025, f"Age effect across days 1–5: $\\eta^2_H$ = {eta_squared_h(lab, col):.2f}",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, color="#555")
    fig.tight_layout(h_pad=1.6, w_pad=2.0); fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="output folder of the notebooks (contains features.csv)")
    p.add_argument("--figs", default="figures")
    a = p.parse_args()
    os.makedirs(a.figs, exist_ok=True)
    f = load(a.out)
    tsne_figure(f, f"{a.figs}/Fig5_tsne.png")
    violin_figure(f, f"{a.figs}/Fig6_violins.png")
    print("Figures written to", a.figs)
