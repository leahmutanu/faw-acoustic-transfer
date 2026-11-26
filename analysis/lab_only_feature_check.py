"""Rank physical features by their shift under added trap noise in laboratory clips only.

For laboratory test males of days 3-4, each physical feature is compared between the clean clips
and the same clips with held-out trap noise at 20, 10, 5 and 0 dB (|Cliff's delta|). The eight
least affected features are compared with the field-informed stable set, and a random forest is
refitted on them when the sets differ.

    python lab_only_feature_check.py --out /path/to/FAW_Transfer
"""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from lab_field_shift import PHYS, cliffs_delta

SNRS = [20, 10, 5, 0]


def main(out):
    S2 = f"{out}/step2"
    inv = pd.read_csv(f"{out}/inventory.csv").sort_values("clip_id").reset_index(drop=True)
    feat = pd.read_csv(f"{out}/features.csv").set_index("clip_id").loc[inv.clip_id].reset_index()
    stable = json.load(open(f"{out}/stable_features.json"))["stable_physical_8"]
    male = inv.sex.eq("male")
    lab_test = inv.index[male & inv.domain.eq("lab") & inv.split.eq("test")].values
    field = inv.index[inv.domain.eq("field")].values
    sp = pd.read_csv(f"{S2}/split.csv"); tr = sp[sp.part == "train"].row.values
    y_of = lambda r: (inv.day.values[r] - 1).astype(int)

    rows34 = lab_test[np.isin(inv.day.values[lab_test], [3, 4])]
    clean = feat.loc[rows34, PHYS]
    res = {}
    for s in SNRS:
        noisy = pd.read_csv(f"{S2}/feat_test_snr{s}.csv").set_index("row").loc[rows34, PHYS]
        res[f"abs_delta_{s}dB"] = {c: abs(cliffs_delta(clean[c].dropna().values, noisy[c].dropna().values)) for c in PHYS}
    T = pd.DataFrame(res); T["mean_abs_delta"] = T.mean(axis=1); T = T.sort_values("mean_abs_delta")
    lab8 = list(T.index[:8]); T["lab_only_top8"] = T.index.isin(lab8); T["field_informed_stable8"] = T.index.isin(stable)
    os.makedirs(f"{out}/analysis", exist_ok=True); T.round(4).to_csv(f"{out}/analysis/lab_only_stability.csv")
    print(T.round(3).to_string()); print("overlap with stable set:", len(set(lab8) & set(stable)), "of 8")

    if set(lab8) != set(stable):
        aug = pd.read_csv(f"{S2}/feat_train_aug.csv").set_index("row")
        X = np.vstack([feat.loc[tr, lab8].values, aug.loc[tr, lab8].values]); y = np.r_[y_of(tr), y_of(tr)]
        out_rows = []
        for seed in [42, 43, 44]:
            rf = RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=seed).fit(X, y)
            pf = rf.predict(feat.loc[field, lab8].values) + 1
            out_rows.append(dict(seed=seed, lab_macro_f1=f1_score(y_of(lab_test), rf.predict(feat.loc[lab_test, lab8].values), average="macro"),
                                 field_d34=np.isin(pf, [3, 4]).mean(), **{f"field_day{d}": (pf == d).mean() for d in range(1, 6)}))
        R = pd.DataFrame(out_rows); R.to_csv(f"{out}/analysis/lab_only_rf.csv", index=False); print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); main(ap.parse_args().out)
