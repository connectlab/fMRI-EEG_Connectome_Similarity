"""Reconstruct Appendix 2 tables 2–4 from the saved participant estimates."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
from settings import base_mount

stats = base_mount / "Stat/New_Code"
contexts = stats / "Stat_TaskBased_IndBySession"
control = base_mount / "covariates"
bands = ["delta", "theta", "alpha", "beta", "narrow gamma"]
ids = (contexts / "EEG_order.txt").read_text().splitlines()
if ids != sorted(set(ids)) or ids != (contexts / "fMRI_order.txt").read_text().splitlines():
    raise ValueError("Check participant order before pairing data")
index = [s[-3:] for s in ids]
fd = pd.read_csv(base_mount / "fMRI/FD_Stats_SessionLevel_Cleaned.csv")
fd = fd.groupby("Subject")["Session_Overall_MeanFD_Scrubbed"]
if not fd.count().loc[list(map(int, index))].eq(2).all():
    raise ValueError("Two session means are required for FD")
motion = fd.mean().loc[list(map(int, index))].to_numpy()
panas = pd.read_csv(control / "PANAS.csv")
panas.index = panas.iloc[:, 0].astype(str).str[-3:]
panas = panas.reindex(index)
variables = {
    "displacement": np.load(control / "Aux_cap_coor_deviation.npy"),
    "impedance": np.load(control / "impedance.npy"),
    "positive": panas.positive_change.to_numpy(),
    "negative": panas.negative_change.to_numpy(),
}


def correlate(metric, band, variable, x, y):
    if x.shape != y.shape or len(x) != len(ids):
        raise ValueError("Participant counts do not match")
    keep = np.isfinite(x) & np.isfinite(y)
    r, p = spearmanr(x[keep], y[keep])
    if not np.isfinite(p):
        raise ValueError(f"Cannot estimate correlation for {variable}")
    return dict(metric=metric, band=band, variable=variable, n=keep.sum(), rho=r, p=p)


def adjust(rows):
    table = pd.DataFrame(rows)
    table["p_FDR"] = multipletests(table.p, method="fdr_bh")[1]
    return table


fd_rows, others = [], []
for metric in ("fMRI", "EEG_Amp", "EEG_Phase"):
    # Table 3 uses the whole-brain category contrast across all contexts.
    sim = np.load(stats / f"{metric}_FCS.npy")
    effect = np.atleast_2d(sim[..., 3] - sim[..., 2])
    labels = ["infraslow"] if metric == "fMRI" else bands
    for band, values in zip(labels, effect, strict=True):
        fd_rows.append(correlate(metric, band, "FD", values, motion))
    if metric == "fMRI":
        continue
    # Tables 2 and 4 use the mean of the four Fig. 8 context estimates.
    context = np.load(contexts / f"{metric}_task-based_individual-by-session_effect.npy")
    if context.shape != (5, len(ids), 4):
        raise ValueError("Expected five bands and four contexts")
    rows = [correlate(metric, band, name, values, covariate)
            for name, covariate in variables.items()
            for band, values in zip(bands, context.mean(axis=-1), strict=True)]
    others.append(adjust(rows))
adjust(fd_rows).to_csv(stats / "table3.csv", index=False)
combined = pd.concat(others)
cap = combined.variable.isin(["displacement", "impedance"])
combined[cap].to_csv(stats / "table2.csv", index=False)
combined[~cap].to_csv(stats / "table4.csv", index=False)
