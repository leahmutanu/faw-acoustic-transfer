"""Per-model summary used for Table 3 and Figure 7 of the paper.

Reads every prediction file written by notebooks 02, 04 and 05, and the summaries of notebooks
06 and 07. For each model (mean over seeds):
  lab_f1          macro-F1 on the clean laboratory test set
  noisy_lab_f1    mean macro-F1 with held-out trap noise at 20 to -5 dB
  field_d34       share of field moths assigned to days 3-4
  faint_d12_d34   share of faint laboratory test clips of day 1-2 moths (SNR proxy < 8 dB) assigned to days 3-4
  faint_control   field_d34 minus faint_d12_d34
  noise_only_d34  share of moth-free trap noise assigned to days 3-4 (notebook 06)
  sep_*           separation of days 3-4 from other days at field-matched quality and 6-20 dB (notebooks 06, 07)

    python model_summary.py --out /path/to/FAW_Transfer
"""
import argparse, glob, os, re
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

FAINT_DB = 8.0


def run_name(path):
    b = os.path.basename(path)[:-4]
    m = re.match(r"(.+?)_s(\d+)$", b)
    name, seed = (m.group(1), int(m.group(2))) if m else (b, 42)
    return name.replace("_base", "_aug"), seed


def main(out):
    feat = pd.read_csv(f"{out}/features.csv").set_index("clip_id")
    files = sum([glob.glob(f"{out}/{d}/*.csv") for d in ["step2/preds", "step4/preds", "step4/B/preds", "step4/C/preds"]], [])
    rows = []
    for fp in files:
        if "fixed15" in fp: continue
        name, seed = run_name(fp)
        P = pd.read_csv(fp); pc = [c for c in P.columns if re.fullmatch(r"p\d", c)]
        P["pred"] = P[pc].values.argmax(1) + 1
        lt, fd = P[P["eval"] == "lab_test"], P[P["eval"] == "field"]
        noisy = [f1_score(g.true_day, g.pred, average="macro") for e, g in P.groupby("eval") if e.startswith("lab_test_snr")]
        snr = feat.loc[lt.row, "snr_db"].values
        faint = lt[(snr < FAINT_DB) & lt.true_day.isin([1, 2]).values]
        rows.append(dict(model=name, seed=seed, lab_f1=f1_score(lt.true_day, lt.pred, average="macro"), noisy_lab_f1=np.mean(noisy),
                         field_d34=fd.pred.isin([3, 4]).mean(), faint_d12_d34=faint.pred.isin([3, 4]).mean()))
    R = pd.DataFrame(rows).drop_duplicates(["model", "seed"])
    R["faint_control"] = R.field_d34 - R.faint_d12_d34
    S = R.groupby("model").agg(n_seeds=("seed", "count"), lab_f1=("lab_f1", "mean"), lab_f1_sd=("lab_f1", "std"),
                               noisy_lab_f1=("noisy_lab_f1", "mean"), field_d34=("field_d34", "mean"), field_d34_sd=("field_d34", "std"),
                               faint_d12_d34=("faint_d12_d34", "mean"), faint_control=("faint_control", "mean"))
    g = pd.read_csv(f"{out}/step5/G4_summary.csv").set_index("model")
    S = S.join(g[["noise_only_d34", "sep_matched", "sep_sd"]].rename(columns={"sep_sd": "sep_matched_sd"}))
    h = f"{out}/step6/H4_summary.csv"
    if os.path.exists(h):
        H = pd.read_csv(h).set_index("model")
        S = S.join(H[[c for c in ["6", "10", "15", "20"] if c in H]].add_prefix("sep_").add_suffix("dB"))
    os.makedirs(f"{out}/analysis", exist_ok=True)
    S.round(4).to_csv(f"{out}/analysis/model_summary.csv")
    pd.set_option("display.width", 250); print(S.round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); main(ap.parse_args().out)
