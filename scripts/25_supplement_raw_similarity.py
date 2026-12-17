from settings import base_mount
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# --- 1. Path Configuration ---
input_dir = base_mount / "Stat/New_Code"
output_dir = base_mount / "Plot/New_Code"
output_dir.mkdir(parents=True, exist_ok=True)

# --- 2. Simplified Subject-Wise Plotting Function ---
def plot_fcs_subjectwise(data, method_labels, freq_labels, title,
                         figsize=(18, 10), save_path=None):
    """
    Plots a grouped bar chart directly from subject-wise data.

    Args:
        data (np.ndarray): Shape (N_freq, N_subjects, N_methods)
                           OR (N_subjects, N_methods) for fMRI
    """
    # Font & Style settings
    plt.rcParams.update({
        'font.family': 'serif',
        'axes.labelsize': 22,
        'xtick.labelsize': 20,
        'ytick.labelsize': 20,
        'legend.fontsize': 18,
        'axes.titlesize': 26
    })

    # Ensure data is 3D: (Freq, Subjects, Effects)
    if data.ndim == 2:
        # If fMRI is (Subjects, Effects), add a freq dimension
        data = data[np.newaxis, :, :]

    n_freq, n_subj, n_meth = data.shape
    print(f"Plotting '{title}': {n_freq} Freqs, {n_subj} Subjects, {n_meth} Effects")

    # --- Statistical Calculations ---
    # Calculate Mean and SEM across the Subject dimension (axis=1)
    means = np.nanmean(data, axis=1)
    stds  = np.nanstd(data, axis=1, ddof=1)
    sems  = stds / np.sqrt(n_subj)

    # --- Plotting ---
    x = np.arange(n_freq)
    bar_width = 0.8 / n_meth
    colors = ['royalblue', 'darkorange', 'forestgreen', 'firebrick', 'mediumpurple']

    plt.figure(figsize=figsize)
    ax = plt.gca()

    for i in range(n_meth):
        y = means[:, i]
        err = sems[:, i]
        xpos = x + i * bar_width
        ax.bar(xpos, y, yerr=err, width=bar_width, capsize=6,
               label=method_labels[i], color=colors[i],
               edgecolor='black', linewidth=1, zorder=3)

    # Aesthetics
    ax.yaxis.grid(True, linestyle='--', alpha=0.7, zorder=0)
    for spine in ax.spines.values():
        spine.set_linewidth(2)

    plt.xlabel("Frequency Bands / Modality", labelpad=15)
    plt.ylabel("Spatial Similarity: z(r)", labelpad=15)
    plt.title(title, weight='bold', pad=20)

    tick_shift = (n_meth - 1) * bar_width / 2
    plt.xticks(x + tick_shift, freq_labels)

    legend = plt.legend(title="Factors", bbox_to_anchor=(1.02, 1), loc='upper left')
    legend.get_title().set_weight('bold')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f"Successfully saved to: {save_path.name}")
    else:
        plt.show()

# --- 3. Execution ---

effect_names = ['Group', 'Task', 'Individual', 'Ind&Sess', 'Ind&Task']
freq_bands   = ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma']

# Define the file mapping
files_to_plot = [
    ("fMRI_FCS.npy", "Functional Connectome Similarity (fMRI)", ["fMRI"]),
    ("EEG_Amp_FCS.npy", "EEG Amplitude Similarity (AECc)", freq_bands),
    ("EEG_Phase_FCS.npy", "EEG Phase Similarity (ciPLV)", freq_bands)
]

for filename, title, labels in files_to_plot:
    path = input_dir / filename
    if path.exists():
        data = np.load(path)
        out_name = f"Plot_{filename.replace('.npy', '.png')}"

        # Adjust figsize for fMRI vs EEG
        f_size = (8, 10) if "fMRI" in filename else (18, 10)

        plot_fcs_subjectwise(
            data=data,
            method_labels=effect_names,
            freq_labels=labels,
            title=title,
            figsize=f_size,
            save_path=output_dir / out_name
        )
    else:
        print(f"Skipping {filename}: File not found.")
