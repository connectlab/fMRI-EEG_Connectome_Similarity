from settings import base_mount
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.patches as mpatches
from scipy import stats
from statsmodels.stats.multitest import multipletests
from itertools import combinations
import pandas as pd

# --- 1. Path Configuration ---
input_dir  = base_mount / "Stat/New_Code"
output_dir = base_mount / "Plot/New_Code"
stat_output_dir = base_mount / "Stat/New_Code"

output_dir.mkdir(parents=True, exist_ok=True)
stat_output_dir.mkdir(parents=True, exist_ok=True)

# Configuration Variables
freq_bands = ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma']
timescales = freq_bands + ['fMRI']
inc_labels = ['Task\n(vs Group)', 'Individual\n(vs Group)', 'Ind&Sess\n(vs Ind)', 'Ind&Task\n(vs Ind)']

# New colors: Gradient of blues for EEG bands, gold for fMRI
ts_colors = ['#9ecae1', '#6baed6', '#4292c6', '#2171b5', '#084594', '#fec44f']

# --- 2. Data Loading & Normalization ---
def load_and_normalize(path, is_eeg=True):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    data = np.load(path)
    if is_eeg:
        norm_data = np.zeros_like(data)
        for i in range(5):
            max_mean = np.max(np.nanmean(data[i], axis=0))
            norm_data[i] = data[i] / max_mean
        return norm_data
    else:
        max_mean = np.max(np.nanmean(data, axis=0))
        return data / max_mean

fmri_norm  = load_and_normalize(input_dir / "fMRI_FCS.npy", is_eeg=False)
amp_norm   = load_and_normalize(input_dir / "EEG_Amp_FCS.npy", is_eeg=True)
phase_norm = load_and_normalize(input_dir / "EEG_Phase_FCS.npy", is_eeg=True)
n_subj = fmri_norm.shape[0]

# --- 3. Calculate Relative Increments ---
def get_increments(data_norm):
    inc_task     = data_norm[:, 1] - data_norm[:, 0]
    inc_ind      = data_norm[:, 2] - data_norm[:, 0]
    inc_indsess  = data_norm[:, 3] - data_norm[:, 2]
    inc_indtask  = data_norm[:, 4] - data_norm[:, 2]
    return np.stack([inc_task, inc_ind, inc_indsess, inc_indtask], axis=1)

fmri_inc = get_increments(fmri_norm) # (N, 4)
amp_inc  = np.array([get_increments(amp_norm[i]) for i in range(5)]) # (5, N, 4)
phase_inc = np.array([get_increments(phase_norm[i]) for i in range(5)]) # (5, N, 4)

# --- 4. Main Processing Loop (Stats & Plotting) ---
fig, axes = plt.subplots(2, 1, figsize=(16, 14))
plt.subplots_adjust(hspace=0.35)
plt.rcParams.update({'font.family': 'serif', 'font.size': 14})

all_stats_records = []
all_possible_pairs = list(combinations(range(6), 2)) # 15 pairs for the 6 timescales

for plot_idx, (mod_title, eeg_inc) in enumerate([("EEG Amplitude (AECc) vs fMRI", amp_inc),
                                                 ("EEG Phase (ciPLV) vs fMRI", phase_inc)]):
    ax = axes[plot_idx]

    # Combine EEG and fMRI: shape (6 timescales, N, 4 increments)
    combined_inc = np.concatenate((eeg_inc, fmri_inc[np.newaxis, :, :]), axis=0)
    means = np.nanmean(combined_inc, axis=1) # (6, 4)
    sems  = np.nanstd(combined_inc, axis=1, ddof=1) / np.sqrt(n_subj) # (6, 4)

    # --- Statistical Testing: All 6x2 Pairs (Kept for CSV export) ---
    p_vals_raw = []
    test_meta = []

    for c_idx in range(4): # For each increment type
        for t1, t2 in all_possible_pairs:
            t_stat, p = stats.ttest_rel(combined_inc[t1, :, c_idx], combined_inc[t2, :, c_idx], nan_policy='omit')
            p_vals_raw.append(p)
            test_meta.append({'inc_idx': c_idx, 't1': t1, 't2': t2, 't_stat': t_stat})

    # Global FDR across all 60 tests (4 increments * 15 pairs) for this modality
    _, p_corr, _, _ = multipletests(p_vals_raw, alpha=0.05, method='fdr_bh')

    sig_map = {}
    for i, meta in enumerate(test_meta):
        p = p_corr[i]
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        sig_map[(meta['inc_idx'], meta['t1'], meta['t2'])] = sig

        all_stats_records.append({
            'Modality': mod_title.split(' ')[1],
            'Increment': inc_labels[meta['inc_idx']].replace('\n', ' '),
            'Comparison': f"{timescales[meta['t1']]} vs {timescales[meta['t2']]}",
            'Mean_1': np.nanmean(combined_inc[meta['t1'], :, meta['inc_idx']]),
            'Mean_2': np.nanmean(combined_inc[meta['t2'], :, meta['inc_idx']]),
            'T_Stat': meta['t_stat'],
            'Raw_P': p_vals_raw[i],
            'FDR_Corr_P': p,
            'Significance': sig
        })

    # --- Plotting Grouped Bars (Flipped Logic) ---
    x_pos = np.arange(len(inc_labels))
    bar_width = 0.13
    offsets = np.arange(-2.5, 3.0, 1.0) * bar_width

    # Variables to track highest and lowest points for dynamic y-limits
    plot_y_max = np.nanmax(means + sems)
    plot_y_min = np.nanmin(means - sems)
    plot_y_min = min(0, plot_y_min) # Make sure 0 is always included

    for c_idx in range(4): # Iterate through factors
        for t_idx in range(6): # Iterate through timescales

            t_mean = means[t_idx, c_idx]
            t_sem  = sems[t_idx, c_idx]

            # Draw the bar and errorbar
            ax.bar(x_pos[c_idx] + offsets[t_idx], t_mean, width=bar_width, color=ts_colors[t_idx],
                   edgecolor='black', lw=1.5, zorder=3)
            ax.errorbar(x_pos[c_idx] + offsets[t_idx], t_mean, yerr=t_sem, fmt='none', ecolor='black', capsize=3, zorder=4)

            # --- Significance Asterisk Logic ---
            is_diff_fmri = False

            # Check against all other timescales
            for other_t in range(6):
                if other_t == t_idx: continue

                t1, t2 = min(t_idx, other_t), max(t_idx, other_t)
                sig = sig_map.get((c_idx, t1, t2), 'ns')

                if other_t == 5 and sig != 'ns':
                    is_diff_fmri = True

            # fMRI cannot be 'different from fMRI'
            if t_idx == 5:
                is_diff_fmri = False

            # --- Draw the Asterisks ---
            y_base = t_mean + t_sem + 0.02
            valign = 'bottom'
            y_step = 0.08

            if t_mean < 0:
                y_base = t_mean - t_sem - 0.02
                valign = 'top'
                y_step = -0.08

            current_y = y_base

            # Significant difference from fMRI (black asterisk)
            if is_diff_fmri:
                ax.text(x_pos[c_idx] + offsets[t_idx], current_y, '*', ha='center', va=valign,
                        color='black', fontsize=20, fontweight='bold')
                current_y += y_step


            # Track bounds to dynamically adjust y-axis
            if current_y > plot_y_max:
                plot_y_max = current_y
            if current_y < plot_y_min:
                plot_y_min = current_y

    # Aesthetics & Dynamic Bounds
    y_range = plot_y_max - plot_y_min
    ax.set_ylim(plot_y_min - (y_range * 0.15) if plot_y_min < 0 else 0, plot_y_max + (y_range * 0.15))

    ax.set_title(mod_title, fontsize=18, weight='bold', pad=15)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(inc_labels, fontsize=15, fontweight='bold')
    ax.set_ylabel("Normalized Similarity Increment", fontsize=16)
    ax.axhline(0, color='black', linewidth=1.2, zorder=2)
    ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)

    # Legend: timescale colors and black significance marker
    legend_elements = [mpatches.Patch(facecolor=ts_colors[i], edgecolor='black', label=timescales[i]) for i in range(6)]
    legend_elements.append(plt.Line2D([0], [0], marker=r'$\ast$', color='w', markerfacecolor='black', markeredgecolor='black', markersize=12, label='vs fMRI'))

    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=12, frameon=True, title="Timescales & Significance", title_fontsize=13)

fig.suptitle("Cross Timescales Connectome Similarity Increments Comparison",
             fontsize=22, weight='bold', y=0.96)
fig.text(0.5, 0.04, "Comparative Factors", ha='center', fontsize=18, fontweight='bold')
fig.text(0.98, 0.02, f'N = {n_subj}', ha='right', fontsize=14, fontweight='bold', alpha=0.7)

plt.savefig(output_dir / "Plot_CrossModalComparison.png", dpi=600, bbox_inches='tight')
plt.show()

# --- 5. Export All 6x2 Pairwise Stats to CSV ---
df_stats = pd.DataFrame(all_stats_records)
csv_filename = stat_output_dir / "Stats_CrossModalComparison.csv"
df_stats.to_csv(csv_filename, index=False)
print(f"Comprehensive pairwise stats successfully saved to: {csv_filename}")
print(f"Plot successfully saved to: {output_dir / 'Plot_CrossModalComparison.png'}")
