"""Section 3.5. One-way repeated measures with Greenhouse–Geisser correction."""
import numpy as np
import pandas as pd
from scipy.stats import f
from settings import base_mount

folder = base_mount / "Stat/New_Code/Stat_TaskBased_IndBySession"
rows = []
for metric in ("fMRI", "EEG_Amp", "EEG_Phase"):
    x = np.load(folder / f"{metric}_task-based_individual-by-session_effect.npy")
    residual_ss = np.square(x - x.mean(axis=-2, keepdims=True)).sum()
    if metric != "fMRI":
        x = x.mean(axis=0)  # average the five bands within participant and context
    n, k = x.shape
    if k != 4 or not np.isfinite(x).all():
        raise ValueError("Expected four complete contexts")
    within = x - x.mean(axis=1, keepdims=True)
    cov = np.cov(within.T)
    eps = np.trace(cov)**2 / ((k - 1) * np.square(cov).sum())
    df1 = eps * (k - 1)
    df2 = df1 * (n - 1)
    ss = n * np.square(within.mean(axis=0)).sum()
    statistic = ss / np.trace(cov)
    # Retain band as a repeated factor for the EEG generalized effect size.
    ss_context = ss * (1 if metric == "fMRI" else 5)
    eta_g2 = ss_context / (ss_context + residual_ss)
    rows.append(dict(metric=metric, n=n, F=statistic, epsilon=eps, df1=df1, df2=df2,
                     p_GG=f.sf(statistic, df1, df2), eta_g2=eta_g2))
pd.DataFrame(rows).to_csv(folder / "context_anova.csv", index=False)
