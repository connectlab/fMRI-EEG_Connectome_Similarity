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

# --- 2. Load Data ---
fmri_path = input_dir / "fMRI_FCS.npy"
if not fmri_path.exists():
    raise FileNotFoundError(f"fMRI file not found: {fmri_path}")

raw_data = np.load(fmri_path)
n_subj = raw_data.shape[0]
means = np.nanmean(raw_data, axis=0)
labels = ['Group', 'Task', 'Individual', 'Ind&Sess', 'Ind&Task']

# --- 3. Statistical Testing (ALL PAIRS) ---
all_possible_pairs = list(combinations(range(5), 2))
p_values_raw, t_stats, mean_diffs, cohens_ds = [], [], [], []

for idx_a, idx_b in all_possible_pairs:
    vec_a, vec_b = raw_data[:, idx_a], raw_data[:, idx_b]
    t, p = stats.ttest_rel(vec_a, vec_b, nan_policy='omit')
    diff = vec_a - vec_b
    md, sd = np.mean(diff), np.std(diff, ddof=1)

    p_values_raw.append(p)
    t_stats.append(t)
    mean_diffs.append(md)
    cohens_ds.append(md / sd if sd != 0 else 0)

_, p_corrected, _, _ = multipletests(p_values_raw, alpha=0.05, method='fdr_bh')

res_map, stats_rows = {}, []
for i, (idx_a, idx_b) in enumerate(all_possible_pairs):
    p = p_corrected[i]
    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
    res_map[(idx_a, idx_b)] = res_map[(idx_b, idx_a)] = sig
    stats_rows.append({'Comparison': f"{labels[idx_a]} vs {labels[idx_b]}", 'T_Stat': t_stats[i], 'p_FDR': p, 'Sig': sig})

pd.DataFrame(stats_rows).to_csv(stat_output_dir / "Stats_fMRI_FCS.csv", index=False)

# --- 4. Plotting Configuration ---
max_val = np.max(means)
norm = means / max_val
baselines = [0, norm[0], norm[0], norm[2], norm[2]]
colors = ['#d9d9d9', 'darkorange', 'forestgreen', 'firebrick', 'mediumpurple']

fig, ax = plt.subplots(figsize=(14, 11))
plt.rcParams.update({'font.family': 'serif', 'font.size': 14})
x_pos, bar_width, max_heights = np.arange(len(labels)), 0.6, []

# --- 5. Draw Bars & Baseline Stars ---
for i in range(len(labels)):
    curr, base, color = norm[i], baselines[i], colors[i]
    delta = curr - base

    if i == 0 or delta >= 0:
        ax.bar(x_pos[i], max(0.01, delta), bottom=base, color=color, edgecolor='black', width=bar_width, lw=1.5, zorder=3)
        top = curr
        if i > 0 and delta > 0.05:
            ax.text(x_pos[i], base + (delta/2), f"+{delta:.2f}", ha='center', va='center', color='white', fontweight='bold')
    else:
        ax.bar(x_pos[i], abs(delta), bottom=curr, color='white', edgecolor=color, hatch='//', width=bar_width, lw=1.5, zorder=3)
        top = base

    ax.text(x_pos[i], top + 0.02, f"{curr:.2f}", ha='center', fontweight='bold')

    parent_map = {1:0, 2:0, 3:2, 4:2}
    if i in parent_map:
        sig = res_map.get((i, parent_map[i]), 'ns')
        if sig != 'ns':
            ax.text(x_pos[i], top + 0.06, sig, ha='center', va='bottom', fontsize=18, color='red', fontweight='bold')
            top += 0.12 # Clearance for blue brackets
    max_heights.append(top)
    if i > 0:
        src = 0 if i <= 2 else 2
        ax.plot([x_pos[src], x_pos[i]], [baselines[i], baselines[i]], color='black', ls='--', lw=1.5, alpha=0.5, zorder=1)

# --- 6. Draw Selected Brackets (Raised) ---
def draw_bracket(ax, x1, x2, h, text):
    h_line = h + 0.08
    ax.plot([x1, x1, x2, x2], [h_line-0.01, h_line+0.01, h_line+0.01, h_line-0.01], color='black', lw=1.5)
    ax.text((x1+x2)/2, h_line + 0.02, text, ha='center', va='bottom', fontsize=14, fontweight='bold', color='blue')

for pair in [(2,1), (3,4)]:
    sig = res_map.get(pair, 'ns')
    if sig != 'ns':
        h = max(max_heights[pair[0]], max_heights[pair[1]])
        draw_bracket(ax, x_pos[pair[0]], x_pos[pair[1]], h, sig)

# --- 7. Aesthetics ---
ax.set_xticks(x_pos)
custom_labels = ["Group\n(Baseline)", "Task\n(vs Group)", "Individual\n(vs Group)",
                 "Individual-by-Session\n(vs Individual)", "Individual-by-Task\n(vs Individual)"]
ax.set_xticklabels(custom_labels, fontsize=12)
ax.set_ylabel("Normalized Similarity Increment", fontsize=16, labelpad=15)

# X-axis label added here
ax.set_xlabel("Effects", fontsize=16, fontweight='bold', labelpad=20)

ax.set_title(f"fMRI Functional Connectome Similarity Increment \n (N={n_subj}, Max z(r)={max_val:.2f})",
             fontsize=18, weight='bold', pad=20)

ax.set_ylim(0, 1.6) # Increased for bracket clearance
ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)

# Legend Configuration
legend_elements = [mpatches.Patch(color=c, label=l) for c, l in zip(colors, labels)]
legend_elements.append(plt.Line2D([0], [0], marker=r'$\ast$', color='w', markerfacecolor='red',
                                  markeredgecolor='red', markersize=12, label='vs Baseline', linestyle='None'))
legend_elements.append(plt.Line2D([0], [0], marker=r'$\ast$', color='w', markerfacecolor='blue',
                                  markeredgecolor='blue', markersize=12, label='Pairwise', linestyle='None'))

ax.legend(handles=legend_elements, loc='upper left', fontsize=11, frameon=True, fancybox=True)

plt.tight_layout()
plt.savefig(output_dir / "Plot_fMRI_Waterfall.png", dpi=600, bbox_inches='tight')
print(f"Plot saved to: {output_dir / 'Plot_fMRI_Waterfall.png'}")
plt.show()
