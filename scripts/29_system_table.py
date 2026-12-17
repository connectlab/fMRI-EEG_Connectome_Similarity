"""Appendix 2 table 1. One BH family per metric across all included bands."""
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests
from settings import base_mount

folder = base_mount / "Stat/New_Code"
factors = ["Group", "Task", "Individual", "Individual-by-Session", "Individual-by-Task"]
tables = []
for metric in ("fMRI", "EEG_Amp", "EEG_Phase"):
    data = np.load(folder / f"{metric}_FCS_ASaxis.npy")
    bands = ["delta", "theta", "alpha", "beta", "narrow gamma"]
    if metric == "fMRI":
        data = data[None, ...]
        bands = ["infraslow"]
    values = data.copy()
    values[..., 1:3] -= data[..., [0]]
    values[..., 3:5] -= data[..., [2]]
    t, p = ttest_rel(values[:, 0], values[:, 1], axis=1, nan_policy="omit")
    frame = pd.DataFrame(dict(metric=metric, band=np.repeat(bands, 5),
                              factor=factors * len(bands), t=t.ravel(), p=p.ravel()))
    frame["p_FDR"] = multipletests(frame.p, method="fdr_bh")[1]
    frame["direction"] = np.where(frame.p_FDR >= .05, "ns",
                                  np.where(frame.t > 0, "A > SM", "SM > A"))
    tables.append(frame)
pd.concat(tables).to_csv(folder / "table1.csv", index=False)
