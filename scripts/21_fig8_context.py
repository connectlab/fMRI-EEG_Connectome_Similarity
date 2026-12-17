"""Figure 8 and Section 3.5: context-specific Individual-by-Session effects.

For fMRI, AECc and ciPLV (five bands), this script:
1. tests each context's increment against zero with two-sided one-sample
   t-tests, BH-FDR across 4 tests (fMRI) or 20 band x context tests (EEG);
2. compares contexts with two-sided paired t-tests, BH-FDR across 6 tests
   (fMRI) or 30 band x pair tests (EEG);
3. exports quick-look plots with SEM and the combined Figure 8 with 95%
   t confidence intervals.
The RM-ANOVA printed here is uncorrected and per band; the Greenhouse-Geisser
corrected F tests reported in the manuscript come from 27_context_anova.py.
Array context order: Rest, Pretask (Pretrial), Arrow (WM), Visual (Emotion).
"""
from settings import base_mount
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t, ttest_rel, ttest_1samp
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.anova import AnovaRM
from pathlib import Path

# --- 1. Configuration & Data Loading ---
stat_dir = base_mount / "Stat/New_Code/Stat_TaskBased_IndBySession"
plots_dir = base_mount / "Plot/New_Code/Plot_TaskBased_IndBySession"

# Construct paths
path_ciplv = stat_dir / "EEG_Phase_task-based_individual-by-session_effect.npy"
path_aecc  = stat_dir / "EEG_Amp_task-based_individual-by-session_effect.npy"
path_fmri  = stat_dir / "fMRI_task-based_individual-by-session_effect.npy"

# --- Output Directory Setup ---
stats_dir = stat_dir / "stats"

# Create the directories (parents=True ensures all intermediate folders are created)
stats_dir.mkdir(parents=True, exist_ok=True)
plots_dir.mkdir(parents=True, exist_ok=True)

print(f"Results will be saved to: {stat_dir}")

# Safely load Data
for path in [path_ciplv, path_aecc, path_fmri]:
    if not path.exists():
        raise FileNotFoundError(f"Could not find the file: {path}")

ciPLV_data = np.load(path_ciplv)
AECc_data = np.load(path_aecc)
fmri_data = np.load(path_fmri)

tasks = ['Rest', 'Pretask', 'Arrow', 'Visual']
eeg_freqs = ['delta', 'theta', 'alpha', 'beta', 'narrow gamma']

# --- 2. Core Analysis Function ---
def run_analysis_and_plot(data, modality_name, freq_names, context_labels, alpha=0.05, save_paths=None):
    print(f"\n{'='*60}\n=== ANALYSIS FOR: {modality_name} ===\n{'='*60}")

    # Standardize data to 3D: (Frequencies, Subjects, Tasks)
    if data.ndim == 2:
        data = data[np.newaxis, :, :]  # Expand fMRI to pseudo-3D

    n_freqs, n_sub, n_ctx = data.shape

    # ---------------------------------------------------------
    # 1. One-Sample T-Tests vs 0 (two-sided) with FDR Correction
    # ---------------------------------------------------------
    one_sample_info = []
    for f_idx, freq in enumerate(freq_names):
        for i, label in enumerate(context_labels):
            data_cond = data[f_idx, :, i]
            t_stat, p_val = ttest_1samp(data_cond, 0)  # two-sided
            one_sample_info.append({
                'Frequency': freq, 'Condition': label,
                'Mean': data_cond.mean(), 't-stat': t_stat, 'p-uncorrected': p_val
            })

    # FDR Correction across all frequencies and tasks
    p_raw_1samp = [d['p-uncorrected'] for d in one_sample_info]
    _, p_corr_1samp, _, _ = multipletests(p_raw_1samp, alpha=alpha, method='fdr_bh')

    for k, d in enumerate(one_sample_info):
        d['p-corrected'] = p_corr_1samp[k]
        d['Significance'] = '***' if p_corr_1samp[k] < 0.001 else ('**' if p_corr_1samp[k] < 0.01 else ('*' if p_corr_1samp[k] < 0.05 else ''))

    df_1samp = pd.DataFrame(one_sample_info)
    print("\n[ One-Sample T-Tests vs 0, two-sided ]")
    print(df_1samp.to_string(index=False))

    # ---------------------------------------------------------
    # 2. RM-ANOVA (uncorrected, printed only; see 27_context_anova.py)
    #    & two-sided paired t-tests between contexts with FDR correction
    # ---------------------------------------------------------
    paired_info = []
    pairs = [(i, j) for i in range(n_ctx) for j in range(i+1, n_ctx)]

    for f_idx, freq in enumerate(freq_names):
        # A. Repeated Measures ANOVA
        df_long = pd.DataFrame({
            'subj': np.repeat(np.arange(n_sub), n_ctx),
            'context': np.tile(context_labels, n_sub),
            'value': data[f_idx, :, :].flatten()
        })
        aov = AnovaRM(df_long, depvar='value', subject='subj', within=['context']).fit()
        print(f"\n[ RM-ANOVA: {freq} ]")
        print(aov.summary().tables[0])

        # B. Paired comparisons setup
        for i, j in pairs:
            data_i = data[f_idx, :, i]
            data_j = data[f_idx, :, j]
            t_stat, p_val = ttest_rel(data_i, data_j)
            paired_info.append({
                'Frequency': freq,
                'Comparison': f"{context_labels[i]} vs {context_labels[j]}",
                'Mean 1': data_i.mean(), 'Mean 2': data_j.mean(),
                'Mean Diff': data_i.mean() - data_j.mean(),
                't-stat': t_stat, 'p-uncorrected': p_val
            })

    # FDR Correction across all paired comparisons
    p_raw_paired = [d['p-uncorrected'] for d in paired_info]
    _, p_corr_paired, _, _ = multipletests(p_raw_paired, alpha=alpha, method='fdr_bh')

    for k, d in enumerate(paired_info):
        d['p-corrected'] = p_corr_paired[k]
        d['Significance'] = '***' if p_corr_paired[k] < 0.001 else ('**' if p_corr_paired[k] < 0.01 else ('*' if p_corr_paired[k] < 0.05 else ''))

    df_paired = pd.DataFrame(paired_info)
    print("\n[ Post-Hoc Paired T-Tests (FDR Corrected) ]")
    print(df_paired.to_string(index=False))

    # --- Save Statistics to CSV ---
    if save_paths:
        s_dir, p_dir = save_paths
        df_1samp.to_csv(s_dir / f"{modality_name}_1samp_tests.csv", index=False)
        df_paired.to_csv(s_dir / f"{modality_name}_paired_tests.csv", index=False)

    # ---------------------------------------------------------
    # 3. Visualization: group means with SEM error bars (quick-look plot)
    # ---------------------------------------------------------
    mean_arr = data.mean(axis=1)
    sem_arr = data.std(axis=1, ddof=1) / np.sqrt(data.shape[1])

    # Slightly increased height to accommodate a 2-line title
    plt.figure(figsize=(8, 3))

    for f_idx in range(n_freqs):
        plt.errorbar(
            x=range(n_ctx),
            y=mean_arr[f_idx],
            yerr=sem_arr[f_idx],
            label=freq_names[f_idx],
            marker='o',
            markersize=3.5,      # Smaller markers for a cleaner look
            linewidth=1.2,
            elinewidth=0.8,
            capsize=0,
            alpha=0.85
        )

    plt.axhline(0, color='black', linestyle='--', alpha=0.3, zorder=0)

    # --- Fine-tuned Label Sizes ---
    plt.xticks(ticks=range(n_ctx), labels=context_labels, fontsize=9)
    plt.yticks(fontsize=9)

    plt.xlabel("Contexts", fontweight='bold', fontsize=10)
    plt.ylabel(r"$\Delta z(r)$", fontsize=10)

    # Title: Split into two lines and reduced font size
    wrapped_title = f"Within-Session Increment in Cross-Context Correlation\n({modality_name})"
    plt.title(wrapped_title, fontweight='bold', fontsize=10, pad=12)

    # --- Legend Adjustment ---
    if n_freqs > 1:
        plt.legend(
            title="Frequency",
            title_fontsize='9',
            fontsize='8',
            bbox_to_anchor=(1.02, 1),
            loc='upper left',
            frameon=False,
            handletextpad=0.5
        )

    # Use bbox_inches='tight' in savefig to prevent the external legend from being clipped
    plt.tight_layout()

    # --- Save ---
    if save_paths:
        _, p_dir = save_paths
        plt.savefig(p_dir / f"{modality_name}_effect_plot.png", dpi=600, bbox_inches='tight')

    plt.show()

    return df_1samp, df_paired

def plot_figure8(fmri, aecc, ciplv, output_path):
    """Draw the three-panel manuscript figure with 95% t confidence intervals."""
    bands = ["Delta", "Theta", "Alpha", "Beta", "Narrow gamma"]
    panels = [
        ("Infraslow functional connectivity", np.asarray(fmri)[None, ...], ["fMRI"]),
        ("EEG amplitude coupling (AECc)", aecc, bands),
        ("EEG phase coupling (ciPLV)", ciplv, bands),
    ]
    # Arrays are ordered Rest, Pretrial, WM, Emotion.
    contexts = [
        (0, "Rest", "#777777"),
        (1, "Pretrial", "#e69f00"),
        (3, "Emotion", "#0072b2"),
        (2, "WM", "#cc79a7"),
    ]
    fig, axes = plt.subplots(
        3, 1, figsize=(9.5, 10), sharex=True,
        gridspec_kw={"height_ratios": [1, 2.6, 2.6]},
    )
    for letter, ax, (title, values, labels) in zip("ABC", axes, panels):
        n = values.shape[1]
        if values.shape != (len(labels), n, 4) or n < 2 or not np.isfinite(values).all():
            raise ValueError(f"Expected complete band × participant × context data for {title}")
        mean = values.mean(axis=1)
        ci = t.ppf(0.975, df=n - 1) * values.std(axis=1, ddof=1) / np.sqrt(n)
        y = np.arange(len(labels))
        offsets = np.linspace(-0.24, 0.24, len(contexts))
        for offset, (i, label, color) in zip(offsets, contexts):
            ax.errorbar(
                mean[:, i], y + offset, xerr=ci[:, i], fmt="o", ms=5.5,
                color=color, markeredgecolor="white", markeredgewidth=0.65,
                elinewidth=1.35, capsize=2.7, label=label, zorder=3,
            )
        ax.set(yticks=y, yticklabels=labels, ylim=(len(labels) - 0.35, -0.65))
        ax.set_title(title, loc="left", weight="bold", fontsize=14, pad=9)
        ax.text(-0.065, 1.03, letter, transform=ax.transAxes,
                fontsize=14, weight="bold", va="bottom")
        ax.axvline(0, color="#999999", lw=0.9, ls="--", zorder=2)
        ax.grid(axis="x", color="#dddddd", lw=0.8)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=5, labelsize=11)
        ax.tick_params(axis="x", labelsize=11)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Context-Specific Individual-by-Session Effects",
                 fontsize=17, weight="bold", y=0.986)
    fig.legend(handles, labels, ncol=4, loc="upper center",
               bbox_to_anchor=(0.56, 0.945), frameon=False, fontsize=11)
    axes[-1].set_xlabel("Context-specific Individual-by-Session Effect, Δ Fisher z(r)", fontsize=11)
    axes[-1].set_xticks(np.arange(0, 0.81, 0.2))
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.07, top=0.84, hspace=0.62)
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(fig)


# --- 3. Execute Pipeline ---
# Pass the paths tuple to the function calls
paths_tuple = (stats_dir, plots_dir)

# 1. ciPLV Analysis
df_ciplv_1samp, df_ciplv_paired = run_analysis_and_plot(ciPLV_data, "ciPLV", eeg_freqs, tasks, save_paths=paths_tuple)

# 2. AECc Analysis
df_aecc_1samp, df_aecc_paired = run_analysis_and_plot(AECc_data, "AECc", eeg_freqs, tasks, save_paths=paths_tuple)

# 3. fMRI Analysis (Passed with a single frequency label to match dimensions)
df_fmri_1samp, df_fmri_paired = run_analysis_and_plot(fmri_data, "fMRI", ['Broadband'], tasks, save_paths=paths_tuple)

plot_figure8(fmri_data, AECc_data, ciPLV_data, plots_dir / "Figure_8.png")

print(f"\nAll operations complete. Data and plots have been saved to {stat_dir}")
