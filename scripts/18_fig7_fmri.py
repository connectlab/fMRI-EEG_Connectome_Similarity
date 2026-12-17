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
output_dir = base_mount / "Plot/New_Code"
stat_output_dir = base_mount / "Stat/New_Code/Stat_SystemComparison"
output_dir.mkdir(parents=True, exist_ok=True)
stat_output_dir.mkdir(parents=True, exist_ok=True)

# --- 2. Load Data & Calculate Increments ---
fmri_path = input_dir / "fMRI_FCS_ASaxis.npy"
if not fmri_path.exists():
    raise FileNotFoundError(f"fMRI file not found: {fmri_path}")

raw_data = np.load(fmri_path)
n_nets, n_subj, n_effects = raw_data.shape
labels = ['Group', 'Task', 'Individual', 'Ind&Sess', 'Ind&Task']
systems = ['Association', 'Sensorimotor']

# Calculate subject-level increments based on the waterfall logic
inc_data = np.zeros_like(raw_data)
inc_data[:, :, 0] = raw_data[:, :, 0]                                # Group (Baseline)
inc_data[:, :, 1] = raw_data[:, :, 1] - raw_data[:, :, 0]            # Task vs Group
inc_data[:, :, 2] = raw_data[:, :, 2] - raw_data[:, :, 0]            # Individual vs Group
inc_data[:, :, 3] = raw_data[:, :, 3] - raw_data[:, :, 2]            # Ind&Sess vs Individual
inc_data[:, :, 4] = raw_data[:, :, 4] - raw_data[:, :, 2]            # Ind&Task vs Individual

# --- 3. Statistical Testing (Comparing INCREMENTS Between Systems) ---
p_values_raw, t_stats, mean_diffs = [], [], []

for i in range(n_effects):
    vec_assoc = inc_data[0, :, i]
    vec_somato = inc_data[1, :, i]

    t, p = stats.ttest_rel(vec_assoc, vec_somato, nan_policy='omit')
    p_values_raw.append(p)
    t_stats.append(t)
    mean_diffs.append(np.nanmean(vec_assoc - vec_somato))

# FDR Correction across the 5 tests
_, p_corrected, _, _ = multipletests(p_values_raw, alpha=0.05, method='fdr_bh')

stats_rows = []
for i in range(n_effects):
    p = p_corrected[i]
    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
    stats_rows.append({
        'Effect': labels[i],
        'Assoc_Inc_Mean': np.nanmean(inc_data[0, :, i]),
        'Somato_Inc_Mean': np.nanmean(inc_data[1, :, i]),
        'T_Stat': t_stats[i],
        'p_FDR': p,
        'Sig': sig
    })

pd.DataFrame(stats_rows).to_csv(stat_output_dir / "Stats_fMRI_SystemComparison.csv", index=False)

# --- 4. Plotting Configuration ---
means = np.nanmean(raw_data, axis=1) # Shape: (2, 5)
max_val = np.max(means)
norm = means / max_val # Normalize relative to the absolute max value across both systems

# Calculate baselines for the waterfall effect for each system
baselines = np.zeros((2, 5))
baselines[:, 0] = 0
baselines[:, 1] = norm[:, 0] # Task baseline is Group
baselines[:, 2] = norm[:, 0] # Ind baseline is Group
baselines[:, 3] = norm[:, 2] # Ind&Sess baseline is Individual
baselines[:, 4] = norm[:, 2] # Ind&Task baseline is Individual

sys_colors = ['red', 'blue']

fig, ax = plt.subplots(figsize=(15, 11))
plt.rcParams.update({'font.family': 'serif', 'font.size': 14})
x_pos = np.arange(len(labels))
bar_width = 0.35

# --- 5. Draw Waterfall Grouped Bars ---
for sys_idx in range(2):
    for i in range(len(labels)):
        curr = norm[sys_idx, i]
        base = baselines[sys_idx, i]
        delta = curr - base

        # Calculate x position offset based on system
        x = x_pos[i] - bar_width/2 if sys_idx == 0 else x_pos[i] + bar_width/2

        # Plot solid bar for positive delta or base, hatched bar for negative drop
        if i == 0 or delta >= 0:
            ax.bar(x, max(0.01, delta), bottom=base, color=sys_colors[sys_idx],
                   edgecolor='black', width=bar_width, lw=1.5, zorder=3)
            top = curr
            # Text inside the bar for positive increments (removed the > 0.05 limit)
            if i > 0:
                ax.text(x, base + (max(0.01, delta)/2), f"+{delta:.2f}", ha='center', va='center',
                        color='white', fontweight='bold', fontsize=11)
        else:
            ax.bar(x, abs(delta), bottom=curr, color='white', edgecolor=sys_colors[sys_idx],
                   hatch='//', width=bar_width, lw=1.5, zorder=3)
            top = base
            # Text inside the bar for negative increments
            if i > 0:
                ax.text(x, curr + (abs(delta)/2), f"{delta:.2f}", ha='center', va='center',
                        color='black', fontweight='bold', fontsize=11)

        # Text on top of the bar for current value
        ax.text(x, top + 0.015, f"{curr:.2f}", ha='center', fontsize=11, fontweight='bold')

        # Draw connecting dashed lines to show waterfall logic
        if i > 0:
            src = 0 if i <= 2 else 2
            x_start = x_pos[src] - bar_width/2 if sys_idx == 0 else x_pos[src] + bar_width/2
            ax.plot([x_start, x], [base, base], color=sys_colors[sys_idx], ls='--', lw=1.5, alpha=0.6, zorder=1)

# --- 6. Draw Significance Brackets Between Systems ---
def draw_bracket(ax, x1, x2, h, text):
    h_line = h + 0.06
    ax.plot([x1, x1, x2, x2], [h_line-0.01, h_line+0.01, h_line+0.01, h_line-0.01], color='black', lw=1.5)
    ax.text((x1+x2)/2, h_line + 0.02, text, ha='center', va='bottom', fontsize=16, fontweight='bold', color='black')

# Determine max height per effect to position brackets nicely
max_heights_per_effect = np.maximum(norm[0], norm[1])

for i in range(n_effects):
    sig = stats_rows[i]['Sig']
    if sig != 'ns':
        h = max_heights_per_effect[i]
        draw_bracket(ax, x_pos[i] - bar_width/2, x_pos[i] + bar_width/2, h, sig)

# --- 7. Aesthetics ---
ax.set_xticks(x_pos)
custom_labels = ["Group\n(Baseline)", "Task\n(vs Group)", "Individual\n(vs Group)",
                 "Individual-by-Session\n(vs Individual)", "Individual-by-Task\n(vs Individual)"]
ax.set_xticklabels(custom_labels, fontsize=12)
ax.set_ylabel("Normalized Similarity Increment", fontsize=18, labelpad=15)
ax.set_xlabel("Effects", fontsize=16, fontweight='bold', labelpad=20)

ax.set_title("System Comparison: Association vs. Sensorimotor (fMRI)",
             fontsize=20, weight='bold', pad=20)

ax.set_ylim(0, np.max(max_heights_per_effect) + 0.25) # Clearance for brackets
ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)

# Legend Configuration
legend_elements = [mpatches.Patch(color=sys_colors[0], label=systems[0]),
                   mpatches.Patch(color=sys_colors[1], label=systems[1]),
                   plt.Line2D([0], [0], marker=r'$\ast$', color='w', markerfacecolor='black',
                              markeredgecolor='black', markersize=12, label='Increment Sig Diff (FDR)', linestyle='None')]

ax.legend(handles=legend_elements, loc='upper left', fontsize=12, frameon=True, fancybox=True)

plt.tight_layout()
plt.savefig(output_dir / "Plot_fMRI_System_Comparison_Waterfall.png", dpi=600, bbox_inches='tight')
print(f"Plot saved to: {output_dir / 'Plot_fMRI_System_Comparison_Waterfall.png'}")
plt.show()
