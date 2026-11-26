"""Lab-field shift and laboratory age information for every acoustic feature.

Compares laboratory day 3-4 males with field males (Cliff's delta, KS, Mann-Whitney) and
measures age information across laboratory days 1-5 (eta-squared from Kruskal-Wallis H).
Also writes the eight physical features with the smallest shift (stable_features.json).

    python lab_field_shift.py --out /path/to/FAW_Transfer
"""
import argparse, json, os
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, kruskal, ks_2samp

PHYS = ["f0_hz", "f0_acf_hz", "f0_width_hz", "n_f0_peaks", "h2_h1_db", "h3_h1_db", "harmonic_frac", "periodicity",
        "flatness_20_1k", "centroid_20_1k", "snr_db", "level_db", "bandfrac_lt20", "bandfrac_20_200", "bandfrac_200_1k", "bandfrac_1k_8k"]
CLASSIC = [f"mfcc_{i}" for i in range(1, 21)] + ["centroid", "bandwidth", "rolloff", "zcr", "rms"]


def cliffs_delta(a, b):
    """Cliff's delta of b relative to a (positive: b tends to be larger)."""
    u = mannwhitneyu(b, a).statistic
    return 2 * u / (len(a) * len(b)) - 1


def main(out):
    f = pd.read_csv(f"{out}/features.csv")
    male = f[f.sex == "male"]
    lab = male[male.domain == "lab"]
    lab34 = lab[lab.day.isin([3, 4])]
    fld = male[male.domain == "field"]
    rows = []
    for c in PHYS + CLASSIC:
        a, b = lab34[c].values, fld[c].values
        H, _ = kruskal(*[lab[lab.day == k][c].values for k in range(1, 6)])
        rows.append(dict(
            feature=c, set="physical" if c in PHYS else "classic",
            lab_d3_median=lab34[lab34.day == 3][c].median(), lab_d4_median=lab34[lab34.day == 4][c].median(),
            field_median=fld[c].median(),
            cliffs_delta_field_vs_lab=cliffs_delta(a, b), KS=ks_2samp(a, b).statistic, p_mannwhitney=mannwhitneyu(a, b).pvalue,
            age_eta2H_lab=(H - 5 + 1) / (len(lab) - 5),
            day4_vs_day3_delta=cliffs_delta(lab34[lab34.day == 3][c].values, lab34[lab34.day == 4][c].values)))
    T = pd.DataFrame(rows)
    T["abs_delta"] = T.cliffs_delta_field_vs_lab.abs()
    T["shift"] = pd.cut(T.abs_delta, [-1, 0.147, 0.33, 0.474, 1.01], labels=["negligible", "small", "medium", "large"])
    T = T.sort_values("abs_delta")
    os.makedirs(f"{out}/analysis", exist_ok=True)
    T.to_csv(f"{out}/analysis/lab_field_shift.csv", index=False)
    stable = list(T[T.set == "physical"].feature.head(8))
    json.dump({"stable_physical_8": stable}, open(f"{out}/stable_features.json", "w"), indent=1)
    print(T[["feature", "set", "cliffs_delta_field_vs_lab", "shift", "age_eta2H_lab"]].round(3).to_string(index=False))
    print("stable features:", stable)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); main(ap.parse_args().out)
