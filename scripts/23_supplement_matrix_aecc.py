from settings import base_mount, private_list, eeg_fc_root
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import pandas as pd
from pathlib import Path

# %% ================= USER CONFIGURATION =================
# 1. SETUP PATHS
data_dir = base_mount / "fMRI" # Used for CSV location
analysis_output_dir = eeg_fc_root / "Amp" # EEG Output
cleaned_csv = data_dir / "FD_Stats_SessionLevel_Cleaned.csv"
plot_output_dir = base_mount / "Plot/New_Code/matrices"
plot_output_dir.mkdir(parents=True, exist_ok=True)

# 2. SELECT SUBJECTS MANUALLY
id_selected = private_list("matrix_ids", 9)
selected_subjects = [f"sub-{int(i):03d}" for i in id_selected]

# 3. TASKS & SESSIONS & BANDS
# Note: 'pretask' is used here to match filename, but mapped to 'Pre-trial' for plotting
tasks = ['rest', 'pretask', 'arrow', 'visual']
sessions = ['ses-02', 'ses-03']
canonical_bands = ['delta', 'theta', 'alpha', 'beta', 'narrow gamma']
# ========================================================

# %% LOAD SUBJECTS
if selected_subjects:
    print(f"Using manually selected subjects: {selected_subjects}")
    subjects = selected_subjects
else:
    if cleaned_csv.exists():
        df_clean = pd.read_csv(cleaned_csv)
        valid_ids = sorted(df_clean['Subject'].unique())
        subjects = [f"sub-{int(s):03d}" for s in valid_ids]
        print(f"Loaded {len(subjects)} subjects from CSV.")
    else:
        print(f"Warning: CSV not found at {cleaned_csv}")
        subjects = []

# %% HELPER FUNCTIONS
def fisher_z_matrix(corr_matrix):
    return np.arctanh(np.clip(corr_matrix, -0.99999, 0.99999))

def get_task_colors(labels):
    task_color_map = {
        'Rest': '#F39C12',       # Orange
        'Pretrial': '#8E44AD',   # Purple
        'Emotion': '#D35400',    # Darker Orange
        'WM': '#16A085',         # Teal
    }

    label_tasks, colors = [], []
    for label in labels:
        if isinstance(label, list): label = label[0]

        parts = label.replace("'", "").split("_")

        # Identify task from parts
        task_str = "unknown"
        for part in parts:
            if part in ['arrow', 'visual', 'pretask', 'pre', 'rest']:
                task_str = part
                break

        # Mapping EEG filenames to fMRI standard names
        mapping = {
            'arrow': 'WM',
            'visual': 'Emotion',
            'pretask': 'Pretrial', # Maps 'pretask' -> Purple
            'pre': 'Pretrial',
            'rest': 'Rest'
        }
        task = mapping.get(task_str, task_str)

        label_tasks.append(task)
        colors.append(task_color_map.get(task, "#aaaaaa"))

    return label_tasks, colors, task_color_map

# %% PLOTTING FUNCTION (Consistent with fMRI)
def plot_corr_with_bottom_colorbar(corr, title, labels, figure_filename, robust=True):
    # 1. Setup Data
    z_matrix = fisher_z_matrix(np.asarray(corr))
    np.fill_diagonal(z_matrix, np.nan)

    vmin, vmax = np.nanpercentile(z_matrix, [2, 98]) if robust else (np.nanmin(z_matrix), np.nanmax(z_matrix))

    # 2. Setup Figure
    fig, ax = plt.subplots(figsize=(16, 15))
    plt.subplots_adjust(left=0.18, bottom=0.18, right=0.90, top=0.92)

    # 3. Plot Matrix
    masked_matrix = np.ma.masked_invalid(z_matrix)
    cax = ax.imshow(masked_matrix, cmap="RdYlBu_r", vmin=vmin, vmax=vmax,
                    aspect='equal', interpolation='nearest', origin='upper')

    # 4. Colorbar
    cbar = fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("Spatial Similarity z(r)", fontsize=20, labelpad=20, rotation=270)
    cbar.ax.tick_params(labelsize=13)

    # 5. Grid Lines & Grouping
    processed_tasks, task_colors, task_color_map = get_task_colors(labels)
    num_vars = len(labels)

    current_sub = None
    sub_starts = []

    for i, label in enumerate(labels):
        sub = label.split('_')[0]
        if sub != current_sub:
            if i > 0:
                ax.axvline(x=i-0.5, color='black', linewidth=0.8, alpha=0.5)
                ax.axhline(y=i-0.5, color='black', linewidth=0.8, alpha=0.5)
            sub_starts.append((i, sub))
            current_sub = sub

    sub_starts.append((num_vars, "END"))

    # 6. Add Task Bars
    bar_thickness = 0.8
    gap_matrix_to_bar = 0.5
    block_size = 0.9
    gap_offset = (1.0 - block_size) / 2

    for i, color in enumerate(task_colors):
        # Bottom Bar
        rect_b = Rectangle((i - 0.5 + gap_offset, num_vars - 0.5 + gap_matrix_to_bar),
                           block_size, bar_thickness,
                           facecolor=color, clip_on=False, edgecolor='none')
        ax.add_patch(rect_b)

        # Left Bar
        rect_l = Rectangle((-0.5 - bar_thickness - gap_matrix_to_bar, i - 0.5 + gap_offset),
                           bar_thickness, block_size,
                           facecolor=color, clip_on=False, edgecolor='none')
        ax.add_patch(rect_l)

    # 7. Add Labels (Sequential S01, S02...)
    gap_bar_to_text = 1.5

    for i in range(len(sub_starts) - 1):
        start_idx, _ = sub_starts[i]
        end_idx = sub_starts[i+1][0]

        center = start_idx + (end_idx - start_idx)/2.0 - 0.5
        sequential_label = f"S{i+1:02d}"

        # Left
        ax.text(0.2 - bar_thickness - gap_matrix_to_bar - gap_bar_to_text, center, sequential_label,
                fontsize=18, fontweight='bold', ha='right', va='center')

        # Bottom
        text_y_pos = num_vars - 1.5 + gap_matrix_to_bar + bar_thickness + gap_bar_to_text
        ax.text(center, text_y_pos, sequential_label,
                fontsize=18, fontweight='bold', ha='center', va='top', rotation=45)

    # 8. Legend
    legend_elements = [Line2D([0], [0], color=c, lw=8, label=t) for t, c in task_color_map.items()]

    ax.legend(handles=legend_elements, loc='upper center',
              bbox_to_anchor=(0.5, -0.07), ncol=len(legend_elements),
              frameon=False, fontsize=14, title="Task Type", title_fontproperties={'weight':'bold', 'size':15})

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title(title, fontsize=20, fontweight='bold', pad=20)
    figure_path = plot_output_dir / figure_filename
    fig.savefig(figure_path, dpi=600, bbox_inches="tight")
    print(f"Plot saved to: {figure_path}")
    plt.show()
    plt.close(fig)

# %% DATA LOADING & EXECUTION
n_rois = 68  # EEG ROI count
n_edges = int(n_rois * (n_rois - 1) / 2)
num_entries = len(subjects) * len(tasks) * len(sessions)

if num_entries == 0:
    print("Subject list is empty or invalid.")
else:
    # --- Loop through bands to generate one plot per band ---
    for band in canonical_bands:
        print(f"\n--- Processing Band: {band.upper()} ---")

        corr_matrices = np.zeros((num_entries, n_edges))
        labels = []
        corr_idx = 0

        for sub in subjects:
            subj_dir = analysis_output_dir / sub

            for task in tasks:
                for sess in sessions:
                    # Construct specific EEG filename
                    # Example: ses-02_rest_alpha_corrected.npy
                    filename = f"{sess}_{task}_{band}_corrected.npy"
                    file_path = subj_dir / filename

                    if file_path.exists():
                        try:
                            # Load
                            corr = np.load(file_path)

                            # Ensure zero diagonal and handle shape
                            if corr.ndim == 1:
                                # If saved as 1D vector, reshape (unlikely based on your prev code, but safe)
                                pass
                            else:
                                np.fill_diagonal(corr, 0)

                            # Fisher Z & Extract Triangle
                            z_corr = fisher_z_matrix(corr)

                            if z_corr.ndim == 2:
                                vector = z_corr[np.triu_indices(n_rois, k=1)]
                            else:
                                vector = z_corr

                            corr_matrices[corr_idx, :] = vector

                            # Create label consistent with parsing logic
                            labels.append(f"{sub}_{task}_{sess}")
                            corr_idx += 1

                        except Exception as e:
                            print(f"Error loading {filename}: {e}")
                    else:
                        # Handle missing files (fill NaN to keep alignment or skip)
                        # Here we fill NaN to maintain subject grid alignment
                        corr_matrices[corr_idx, :] = np.nan
                        labels.append(f"{sub}_{task}_{sess}")
                        corr_idx += 1
                        print(f"Missing: {filename}")

        # Remove rows that are fully NaN (if any subject was totally missing)
        # However, to keep the grid perfect, usually better to keep them as NaNs
        # But corrcoef can't handle NaNs well.
        # Strategy: We only plot valid rows for correlation calculation.

        valid_mask = ~np.isnan(corr_matrices).all(axis=1)

        if np.sum(valid_mask) > 1:
            clean_matrix = corr_matrices[valid_mask]
            clean_labels = [labels[i] for i in range(len(labels)) if valid_mask[i]]

            # Compute Similarity
            similarity_matrix = np.corrcoef(clean_matrix)

            # Plot
            plot_title = f"EEG Amplitude-Coupling Functional Connectome Similarity Matrix: {band.capitalize()} Band"
            figure_filename = f"Plot_EEG_Amp_FC_{band.replace(' ', '_')}.png"
            plot_corr_with_bottom_colorbar(similarity_matrix, plot_title, clean_labels, figure_filename, robust=True)
        else:
            print(f"Not enough data to plot for {band}.")
