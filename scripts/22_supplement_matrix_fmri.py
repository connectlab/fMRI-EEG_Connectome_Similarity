from settings import base_mount, private_list
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import pandas as pd
from pathlib import Path

# %% ================= USER CONFIGURATION =================
# 1. SETUP PATHS
data_dir = base_mount / "fMRI"
analysis_output_dir = base_mount / "FC results/New_Code/fMRI"
cleaned_csv = data_dir / "FD_Stats_SessionLevel_Cleaned.csv"
plot_output_dir = base_mount / "Plot/New_Code/matrices"
plot_output_dir.mkdir(parents=True, exist_ok=True)

# 2. SELECT SUBJECTS MANUALLY
id_selected = private_list("matrix_ids", 9)
selected_subjects = [f"sub-{int(i):03d}" for i in id_selected]

# 3. TASKS & SESSIONS
tasks = ['rest', 'pre', 'arrow', 'visual']
sessions = ['ses-02', 'ses-03']
# ========================================================

# %% LOAD SUBJECTS
if selected_subjects:
    print(f"Using manually selected subjects: {selected_subjects}")
    subjects = selected_subjects
else:
    # Load from CSV if manual list is empty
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
    # Clip to avoid infinity in arctanh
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

        # Robust parsing of 'sub-XXX_task_ses'
        parts = label.replace("'", "").split("_")

        # Safely get task part (it might be index 1 or 2 depending on filename)
        task_str = "unknown"
        for part in parts:
            if part in ['arrow', 'visual', 'pre', 'rest']:
                task_str = part
                break

        mapping = {'arrow': 'WM', 'visual': 'Emotion', 'pre': 'Pretrial', 'rest': 'Rest'}
        task = mapping.get(task_str, task_str)

        label_tasks.append(task)
        colors.append(task_color_map.get(task, "#aaaaaa"))

    return label_tasks, colors, task_color_map

# %% PLOTTING FUNCTION
def plot_corr_with_bottom_colorbar(corr, title, labels, robust=True):
    # 1. Setup Data
    subj_ids = [l.split('_')[0] for l in labels]

    # Process Matrix (Fisher Z)
    z_matrix = fisher_z_matrix(np.asarray(corr))
    np.fill_diagonal(z_matrix, np.nan)

    # Robust scaling
    vmin, vmax = np.nanpercentile(z_matrix, [2, 98]) if robust else (np.nanmin(z_matrix), np.nanmax(z_matrix))

    # 2. Setup Figure
    fig, ax = plt.subplots(figsize=(16, 15))
    # Adjusted margins to accommodate larger fonts
    plt.subplots_adjust(left=0.18, bottom=0.18, right=0.90, top=0.92)

    # 3. Plot Matrix
    masked_matrix = np.ma.masked_invalid(z_matrix)
    cax = ax.imshow(masked_matrix, cmap="RdYlBu_r", vmin=vmin, vmax=vmax,
                    aspect='equal', interpolation='nearest', origin='upper')

    # 4. Colorbar (Vertical Right)
    cbar = fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.02)
    # INCREASED FONT: Label 12 -> 15, Ticks 10 -> 13
    cbar.set_label("Spatial Similarity z(r)", fontsize=20, labelpad=20, rotation=270)
    cbar.ax.tick_params(labelsize=13)

    # 5. Grid Lines (Subject Separation)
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

    # 6. Add Task/Session Bars with SPLIT
    bar_thickness = 0.8
    gap_matrix_to_bar = 0.5

    # Gap Logic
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

    # 7. Add Labels (CHANGED to 1-N Sequential)
    gap_bar_to_text = 1.5

    for i in range(len(sub_starts) - 1):
        start_idx, _ = sub_starts[i] # Ignore the original name
        end_idx = sub_starts[i+1][0]

        # Calculate center position
        center = start_idx + (end_idx - start_idx)/2.0 - 0.5

        # --- NEW LOGIC: Generate S01, S02... sequentially ---
        sequential_label = f"S{i+1:02d}"

        # Left labels
        ax.text( 0.2 - bar_thickness - gap_matrix_to_bar - gap_bar_to_text, center, sequential_label,
                fontsize=18, fontweight='bold', ha='right', va='center')

        # Bottom labels
        text_y_pos = num_vars - 1.5 + gap_matrix_to_bar + bar_thickness + gap_bar_to_text
        ax.text(center, text_y_pos, sequential_label,
                fontsize=18, fontweight='bold', ha='center', va='top', rotation=45)

    # 8. Legend
    legend_elements = [Line2D([0], [0], color=c, lw=8, label=t) for t, c in task_color_map.items()]

    # INCREASED FONT: 12 -> 14
    ax.legend(handles=legend_elements, loc='upper center',
              bbox_to_anchor=(0.5, -0.07), ncol=len(legend_elements),
              frameon=False, fontsize=14, title="Task Type", title_fontproperties={'weight':'bold', 'size':15})

    # Clean axes
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Title size kept at 18 (or slightly larger 20 if needed)
    ax.set_title(title, fontsize=20, fontweight='bold', pad=20)

    figure_path = plot_output_dir / "Plot_fMRI_FC.png"
    fig.savefig(figure_path, dpi=600, bbox_inches="tight")
    print(f"Plot saved to: {figure_path}")
    plt.show()
# %% DATA LOADING
out_put_path = analysis_output_dir

# Pre-allocate
num_entries = len(subjects) * len(tasks) * len(sessions)
n_rois = 400
n_edges = int(n_rois * (n_rois - 1) / 2)

if num_entries > 0:
    corr_matrices = np.zeros((num_entries, n_edges))
    labels = []
    corr_idx = 0

    print(f"Processing {len(subjects)} subjects...")

    for sub in subjects:
        # Construct path to subject subfolder
        # .../FC results/fMRI/sub-XXX/
        subj_dir = out_put_path / sub

        if not subj_dir.exists():
            # Try checking the parent dir just in case structure varies
            subj_dir = out_put_path

        for task in tasks:
            for sess in sessions:
                # Search using glob (flexible naming)
                # Looks for filenames containing both task and session
                matches = list(subj_dir.glob(f"[!.]*{sess}*{task}*concatenated_FC.npy"))

                if matches:
                    try:
                        # Load file
                        corr = np.load(matches[0])

                        # Reshape
                        if corr.ndim == 1:
                            corr = corr.reshape(n_rois, n_rois)

                        # Process
                        z_corr = fisher_z_matrix(corr)
                        corr_matrices[corr_idx, :] = z_corr[np.triu_indices(n_rois, k=1)]
                        labels.append(f"{sub}_{task}_{sess}")
                        corr_idx += 1
                    except Exception as e:
                        print(f"Error loading {matches[0].name}: {e}")

    # Generate Similarity Matrix
    if corr_idx > 0:
        filled_matrices = corr_matrices[:corr_idx, :]
        similarity_matrix = np.corrcoef(filled_matrices)

        plot_corr_with_bottom_colorbar(similarity_matrix, 'fMRI Functional Connectome Similarity Matrix', labels, robust=True)
    else:
        print("No valid matrices found.")
else:
    print("Subject list is empty.")
