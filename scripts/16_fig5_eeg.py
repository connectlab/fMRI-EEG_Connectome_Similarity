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

freq_bands = ['Delta', 'Theta', 'Alpha', 'Beta', 'Narrow gamma']
labels     = ['Group', 'Task', 'Individual', 'Ind&Sess', 'Ind&Task']
colors     = ['#d9d9d9', 'darkorange', 'forestgreen', 'firebrick', 'mediumpurple']

# --- 2. Integrated Execution Loop ---
for mod_title, npy_file in [("EEG Amplitude (AECc)", "EEG_Amp_FCS.npy"), ("EEG Phase (ciPLV)", "EEG_Phase_FCS.npy")]:
    npy_path = input_dir / npy_file
    if not npy_path.exists():
        print(f"File not found, skipping: {npy_path}")
        continue

    data = np.load(npy_path)
    n_subj = data.shape[1]
    means_all = np.nanmean(data, axis=1)
    sems_all  = np.nanstd(data, axis=1, ddof=1) / np.sqrt(n_subj)

    # ==========================================
    # PART A: GLOBAL FDR CALCULATION (50 Tests)
    # ==========================================
    all_pairs = list(combinations(range(5), 2))
    raw_p_values = []
    test_meta = []

    for f_idx in range(5):
        raw_vals = data[f_idx, :, :]
        for a, b in all_pairs:
            _, p = stats.ttest_rel(raw_vals[:, a], raw_vals[:, b], nan_policy='omit')
            raw_p_values.append(p)
            test_meta.append({'f_idx': f_idx, 'pair': (a, b)})

    _, p_corr_global, _, _ = multipletests(raw_p_values, alpha=0.05, method='fdr_bh')

    global_sig_maps = [{} for _ in range(5)]
    for i, meta in enumerate(test_meta):
        p = p_corr_global[i]
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        global_sig_maps[meta['f_idx']][meta['pair']] = global_sig_maps[meta['f_idx']][meta['pair'][::-1]] = sig

    # ==========================================
    # PART B: WATERFALL PLOT
    # ==========================================
    fig_wf, axes = plt.subplots(1, 5, figsize=(22, 9))
    plt.subplots_adjust(wspace=0.05, left=0.05, right=0.98, top=0.85, bottom=0.22)
    plt.rcParams.update({'font.family': 'serif', 'font.weight': 'medium'})

    for f_idx, (ax, band) in enumerate(zip(axes, freq_bands)):
        res_map = global_sig_maps[f_idx]
        max_val = np.max(means_all[f_idx, :])
        norm_vals = means_all[f_idx, :] / max_val
        baselines = [0, norm_vals[0], norm_vals[0], norm_vals[2], norm_vals[2]]
        max_heights = []

        for i in range(5):
            curr, base = norm_vals[i], baselines[i]
            delta = curr - base

            # 1. Draw the Bar
            if i == 0 or delta >= 0:
                ax.bar(i, max(0.01, delta), bottom=base, color=colors[i], edgecolor='black', width=0.65, lw=2, zorder=3)
                top = curr
            else:
                ax.bar(i, abs(delta), bottom=curr, color='white', edgecolor=colors[i], hatch='//', width=0.65, lw=2, zorder=3)
                top = base

            # 2. Text: Absolute Value (at the top)
            ax.text(i, top + 0.02, f"{curr:.2f}", ha='center', fontweight='bold', fontsize=13)

            # 3. Text: Increment Value (The change from baseline)
            # Only show if it's not the first bar AND the change is 0.05 or greater (positive or negative)
            if i > 0 and abs(delta) >= 0.05:
                inc_text = f"{'+' if delta >= 0 else ''}{delta:.2f}"
                text_y = base + (delta / 2)
                ax.text(i, text_y, inc_text, ha='center', va='center',
                        fontsize=10, fontweight='bold', color='white')

            # 4. Baseline Stars (Red)
            p_map = {1:0, 2:0, 3:2, 4:2}
            if i in p_map:
                sig = res_map.get((i, p_map[i]), 'ns')
                if sig != 'ns':
                    ax.text(i, top + 0.07, sig, ha='center', va='bottom', fontsize=22, color='red', fontweight='bold')
                    top += 0.12
            max_heights.append(top)

            if i > 0:
                src = 0 if i <= 2 else 2
                ax.plot([src, i], [baselines[i], baselines[i]], color='black', ls='--', lw=2, alpha=0.5, zorder=1)

        # 5. Pairwise Stars (Blue)
        for s1, s2 in [(2,1), (3,4)]:
            sig = res_map.get((s1, s2), 'ns')
            if sig != 'ns':
                h = max(max_heights[s1], max_heights[s2]) + 0.08
                ax.plot([s1, s1, s2, s2], [h, h+0.02, h+0.02, h], color='black', lw=2)
                ax.text((s1+s2)/2, h+0.025, sig, ha='center', va='bottom', fontsize=16, fontweight='bold', color='blue')

        ax.set_title(f"{band}\n(Max z(r)={max_val:.2f})", fontweight='bold', fontsize=18, pad=15)
        ax.set_xticks(range(5))
        ax.set_xticklabels(["Group", "Task", "Ind", "Ind-Sess", "Ind-Task"], rotation=45, ha='right', fontsize=15)
        ax.set_ylim(0, 1.7)
        ax.yaxis.grid(True, linestyle='--', alpha=0.5)

        if f_idx == 0:
            ax.set_ylabel("Normalized Similarity Increment", fontsize=18)
        else:
            ax.set_yticklabels([])

    axes[-1].text(0.95, 0.05, f'N = {n_subj}', transform=axes[-1].transAxes, ha='right', fontsize=14, fontweight='bold', alpha=0.7)

    # Global Title
    fig_wf.suptitle(f"{mod_title}: Functional Connectome Similarity Increment", fontsize=24, weight='bold', y=0.98)

    # Aligned Legend
    legend_patches = [mpatches.Patch(color=c, label=l) for c, l in zip(colors, labels)]
    legend_patches.append(plt.Line2D([0], [0], marker=r'$\ast$', color='w', markerfacecolor='red', markersize=15, label='vs Baseline', linestyle='None'))
    legend_patches.append(plt.Line2D([0], [0], marker=r'$\ast$', color='w', markerfacecolor='blue', markersize=15, label='Pairwise', linestyle='None'))

    fig_wf.legend(handles=legend_patches, loc='lower center', ncol=4, fontsize=14, bbox_to_anchor=(0.5, 0.02), frameon=True)
    fig_wf.savefig(output_dir / f"Plot_{npy_file.replace('.npy', '_Waterfall.png')}", dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig_wf)

    # ==========================================
    # PART D: SAVE STATISTICAL RESULTS
    # ==========================================
    stats_records = []

    # 1. Summary Stats
    for f_idx, band in enumerate(freq_bands):
        for l_idx, label in enumerate(labels):
            stats_records.append({
                'Modality': mod_title, 'FreqBand': band, 'Factor': label, 'Comparison': 'N/A',
                'Mean_z_r': means_all[f_idx, l_idx], 'SEM': sems_all[f_idx, l_idx],
                'Mean_1': np.nan, 'Mean_2': np.nan, # Blank for summary
                'Raw_P': np.nan, 'FDR_Corr_P': np.nan, 'Significance': 'N/A', 'MetricType': 'Summary_Stats'
            })

    # 2. Pairwise BETWEEN FACTORS (from Part A Waterfall)
    for i, meta in enumerate(test_meta):
        f_idx = meta['f_idx']
        a, b = meta['pair']
        stats_records.append({
            'Modality': mod_title, 'FreqBand': freq_bands[f_idx], 'Factor': 'Across_Factors',
            'Comparison': f"{labels[a]} vs {labels[b]}",
            'Mean_z_r': np.nan, 'SEM': np.nan,
            'Mean_1': means_all[f_idx, a], 'Mean_2': means_all[f_idx, b],
            'Raw_P': raw_p_values[i], 'FDR_Corr_P': p_corr_global[i],
            'Significance': global_sig_maps[f_idx][(a, b)], 'MetricType': 'Pairwise_Factors_within_Band'
        })

    # Convert to DataFrame and Save
    df_stats = pd.DataFrame(stats_records)
    csv_filename = f"Stats_{npy_file.replace('.npy', '.csv')}"
    df_stats.to_csv(stat_output_dir / csv_filename, index=False)

    print(f"Finished processing and saving data for: {mod_title}")

print("All processing complete.")
