from settings import base_mount
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.patches as mpatches
from scipy import stats
from statsmodels.stats.multitest import multipletests
import pandas as pd

# --- 1. Path Configuration ---
input_dir  = base_mount / "Stat/New_Code"
output_dir = base_mount / "Plot/New_Code/Plot_EEG_System_Comparison_Waterfall"
stat_output_dir = base_mount / "Stat/New_Code/Stat_EEG_SystemComparison"
output_dir.mkdir(parents=True, exist_ok=True)
stat_output_dir.mkdir(parents=True, exist_ok=True)

# --- 2. Load Data ---
eeg_path = input_dir / "EEG_Phase_FCS_ASaxis.npy"
if not eeg_path.exists():
    raise FileNotFoundError(f"EEG Phase file not found: {eeg_path}")

# Shape: (5_freqs, 2_nets, n_subj, 5_effects)
all_raw_data = np.load(eeg_path)
n_freqs, n_nets, n_subj, n_effects = all_raw_data.shape

canonical_freq = ['delta', 'theta', 'alpha', 'beta', 'narrow gamma']
labels = ['Group', 'Task', 'Individual', 'Ind&Sess', 'Ind&Task']
systems = ['Association', 'Sensorimotor']
sys_colors = ['red', 'blue']

# --- 2b. FDR correction across all 25 tests per coupling measure ---
# (5 comparisons x 5 bands), as in Appendix 2 table 1 (29_system_table.py)
# and the Figure 7 legend. Raw-value tests are corrected the same way.
def _increments(raw):
    inc = raw.copy()
    inc[..., 1] = raw[..., 1] - raw[..., 0]
    inc[..., 2] = raw[..., 2] - raw[..., 0]
    inc[..., 3] = raw[..., 3] - raw[..., 2]
    inc[..., 4] = raw[..., 4] - raw[..., 2]
    return inc

_all_inc = _increments(all_raw_data)
_, _p_inc_all = stats.ttest_rel(_all_inc[:, 0], _all_inc[:, 1], axis=1, nan_policy='omit')  # (5 bands, 5 effects)
_, _p_raw_all = stats.ttest_rel(all_raw_data[:, 0], all_raw_data[:, 1], axis=1, nan_policy='omit')
p_fdr_inc_all = multipletests(np.ravel(_p_inc_all), alpha=0.05, method='fdr_bh')[1].reshape(n_freqs, n_effects)
p_fdr_raw_all = multipletests(np.ravel(_p_raw_all), alpha=0.05, method='fdr_bh')[1].reshape(n_freqs, n_effects)

# --- 3. Main Loop Over Frequencies ---
for freq_idx, freq_name in enumerate(canonical_freq):
    print(f"\nProcessing Frequency Band: {freq_name.upper()}")

    # Extract data for the current frequency: Shape becomes (2, n_subj, 5)
    raw_data = all_raw_data[freq_idx]

    # Calculate subject-level increments based on the waterfall logic
    inc_data = np.zeros_like(raw_data)
    inc_data[:, :, 0] = raw_data[:, :, 0]                                # Group (Baseline)
    inc_data[:, :, 1] = raw_data[:, :, 1] - raw_data[:, :, 0]            # Task vs Group
    inc_data[:, :, 2] = raw_data[:, :, 2] - raw_data[:, :, 0]            # Individual vs Group
    inc_data[:, :, 3] = raw_data[:, :, 3] - raw_data[:, :, 2]            # Ind&Sess vs Individual
    inc_data[:, :, 4] = raw_data[:, :, 4] - raw_data[:, :, 2]            # Ind&Task vs Individual

    # --- 4. Statistical Testing (Comparing BOTH Raw and Increments Between Systems) ---
    p_values_inc, t_stats_inc = [], []
    p_values_raw, t_stats_raw = [], []

    for i in range(n_effects):
        # Increment T-tests
        vec_assoc_inc = inc_data[0, :, i]
        vec_somato_inc = inc_data[1, :, i]
        t_inc, p_inc = stats.ttest_rel(vec_assoc_inc, vec_somato_inc, nan_policy='omit')
        p_values_inc.append(p_inc)
        t_stats_inc.append(t_inc)

        # Raw Value T-tests
        vec_assoc_raw = raw_data[0, :, i]
        vec_somato_raw = raw_data[1, :, i]
        t_raw, p_raw = stats.ttest_rel(vec_assoc_raw, vec_somato_raw, nan_policy='omit')
        p_values_raw.append(p_raw)
        t_stats_raw.append(t_raw)

    # FDR-corrected p-values from the 25-test family computed above
    p_corrected_inc = p_fdr_inc_all[freq_idx]
    p_corrected_raw = p_fdr_raw_all[freq_idx]

    stats_rows = []
    for i in range(n_effects):
        # Increment Significance
        p_inc_fdr = p_corrected_inc[i]
        sig_inc = '***' if p_inc_fdr < 0.001 else '**' if p_inc_fdr < 0.01 else '*' if p_inc_fdr < 0.05 else 'ns'

        # Raw Significance
        p_raw_fdr = p_corrected_raw[i]
        sig_raw = '***' if p_raw_fdr < 0.001 else '**' if p_raw_fdr < 0.01 else '*' if p_raw_fdr < 0.05 else 'ns'

        stats_rows.append({
            'Effect': labels[i],
            'Assoc_Raw_Mean': np.nanmean(raw_data[0, :, i]),
            'Sensorimotor_Raw_Mean': np.nanmean(raw_data[1, :, i]),
            'Raw_T_Stat': t_stats_raw[i],
            'Raw_p_FDR': p_raw_fdr,
            'Raw_Sig': sig_raw,
            'Assoc_Inc_Mean': np.nanmean(inc_data[0, :, i]),
            'Sensorimotor_Inc_Mean': np.nanmean(inc_data[1, :, i]),
            'Inc_T_Stat': t_stats_inc[i],
            'Inc_p_FDR': p_inc_fdr,
            'Inc_Sig': sig_inc
        })

    csv_name = stat_output_dir / f"Stats_EEGPhase_{freq_name}_SystemComparison.csv"
    pd.DataFrame(stats_rows).to_csv(csv_name, index=False)
    print(f"Saved stats to: {csv_name.name}")

    # --- 5. Plotting Configuration ---
    means = np.nanmean(raw_data, axis=1) # Shape: (2, 5)
    max_val = np.max(means)

    # Check for empty or zero data to avoid divide-by-zero errors in normalization
    if max_val == 0 or np.isnan(max_val):
        print(f"Skipping plot for {freq_name} due to zero/NaN max value.")
        continue

    norm = means / max_val

    baselines = np.zeros((2, 5))
    baselines[:, 0] = 0
    baselines[:, 1] = norm[:, 0]
    baselines[:, 2] = norm[:, 0]
    baselines[:, 3] = norm[:, 2]
    baselines[:, 4] = norm[:, 2]

    fig, ax = plt.subplots(figsize=(15, 11))
    plt.rcParams.update({'font.family': 'serif', 'font.size': 14})
    x_pos = np.arange(len(labels))
    bar_width = 0.35

    # --- Draw Waterfall Grouped Bars ---
    for sys_idx in range(2):
        for i in range(len(labels)):
            curr = norm[sys_idx, i]
            base = baselines[sys_idx, i]
            delta = curr - base

            x = x_pos[i] - bar_width/2 if sys_idx == 0 else x_pos[i] + bar_width/2

            if i == 0 or delta >= 0:
                ax.bar(x, max(0.01, delta), bottom=base, color=sys_colors[sys_idx],
                       edgecolor='black', width=bar_width, lw=1.5, zorder=3)
                top = curr
                # Only draw increment text if there is an actual increment
                if i > 0 and abs(delta) >= 0.005:
                    ax.text(x, base + (max(0.01, delta)/2), f"+{delta:.2f}", ha='center', va='center',
                            color='white', fontweight='bold', fontsize=11)
            else:
                ax.bar(x, abs(delta), bottom=curr, color='white', edgecolor=sys_colors[sys_idx],
                       hatch='//', width=bar_width, lw=1.5, zorder=3)
                top = base
                # Only draw drop text if there is an actual drop
                if i > 0 and abs(delta) >= 0.005:
                    ax.text(x, curr + (abs(delta)/2), f"{delta:.2f}", ha='center', va='center',
                            color='black', fontweight='bold', fontsize=11)

            ax.text(x, top + 0.015, f"{curr:.2f}", ha='center', fontsize=11, fontweight='bold')

            if i > 0:
                src = 0 if i <= 2 else 2
                x_start = x_pos[src] - bar_width/2 if sys_idx == 0 else x_pos[src] + bar_width/2
                ax.plot([x_start, x], [base, base], color=sys_colors[sys_idx], ls='--', lw=1.5, alpha=0.6, zorder=1)

    # --- Draw Significance Brackets Between Systems (INCREMENTS ONLY) ---
    def draw_bracket(ax, x1, x2, h, text):
        h_line = h + 0.06
        ax.plot([x1, x1, x2, x2], [h_line-0.01, h_line+0.01, h_line+0.01, h_line-0.01], color='black', lw=1.5)
        ax.text((x1+x2)/2, h_line + 0.02, text, ha='center', va='bottom', fontsize=16, fontweight='bold', color='black')

    max_heights_per_effect = np.maximum(norm[0], norm[1])

    for i in range(n_effects):
        # We explicitly use Inc_Sig here, so Raw_Sig never plots
        sig = stats_rows[i]['Inc_Sig']
        if sig != 'ns':
            h = max_heights_per_effect[i]
            draw_bracket(ax, x_pos[i] - bar_width/2, x_pos[i] + bar_width/2, h, sig)

    # --- Aesthetics ---
    ax.set_xticks(x_pos)
    custom_labels = ["Group\n(Baseline)", "Task\n(vs Group)", "Individual\n(vs Group)",
                     "Individual-by-Session\n(vs Individual)", "Individual-by-Task\n(vs Individual)"]
    ax.set_xticklabels(custom_labels, fontsize=12)
    ax.set_ylabel("Normalized Similarity Increment", fontsize=18, labelpad=15)
    ax.set_xlabel("Effects", fontsize=16, fontweight='bold', labelpad=20)

    # Added frequency band to the title so the plots are distinguishable
    ax.set_title(f"System Comparison (Phase): Association vs. Sensorimotor \n(EEG Phase {freq_name.capitalize()} Band)",
                 fontsize=20, weight='bold', pad=20)

    ax.set_ylim(0, np.max(max_heights_per_effect) + 0.25)
    ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)

    legend_elements = [mpatches.Patch(color=sys_colors[0], label=systems[0]),
                       mpatches.Patch(color=sys_colors[1], label=systems[1]),
                       plt.Line2D([0], [0], marker=r'$\ast$', color='w', markerfacecolor='black',
                                  markeredgecolor='black', markersize=12, label='Increment Sig Diff (FDR)', linestyle='None')]

    ax.legend(handles=legend_elements, loc='upper left', fontsize=12, frameon=True, fancybox=True)

    plt.tight_layout()
    plot_name = output_dir / f"Plot_EEGPhase_{freq_name}_System_Comparison_Waterfall.png"
    plt.savefig(plot_name, dpi=600, bbox_inches='tight')
    plt.close(fig) # Close the figure to free up memory before the next loop iteration
    print(f"Saved plot to: {plot_name.name}\n")

print("All EEG Phase frequency plots and stats generated successfully!")
