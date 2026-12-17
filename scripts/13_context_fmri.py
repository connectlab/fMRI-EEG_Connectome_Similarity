from settings import base_mount, source_eeg_dir
import pandas as pd
from pathlib import Path
import numpy as np
import os

# --- 1. Path Configuration ---

# Constructing the specific paths based on your previous structure
root_path = base_mount / "FC results/New_Code/fMRI"
save_dir = base_mount / "Stat/New_Code/Stat_TaskBased_IndBySession"

# Ensure save directory exists
save_dir.mkdir(parents=True, exist_ok=True)

# *** Validation Paths (Update these if necessary) ***
fd_free_csv = base_mount / "fMRI/FD_Stats_SessionLevel_Cleaned.csv"

# --- 2. Subject Filtering & Validation ---
print("Validating subjects from CSV and EEG directories...")

if fd_free_csv.exists():
    valid_ids = sorted(pd.read_csv(fd_free_csv)['Subject'].unique())
    csv_subjects  = [f"sub-{int(s):03d}" for s in valid_ids]
else:
    print(f"Warning: {fd_free_csv.name} not found.")
    csv_subjects  = []

if source_eeg_dir.exists():
    eeg_folders = {p.name for p in source_eeg_dir.iterdir() if p.is_dir() and 'sub' in p.name and len(list(p.glob("[!.]*.npy"))) == 8}
else:
    print(f"Warning: {source_eeg_dir.name} not found.")
    eeg_folders = set()

# Find intersection of CSV valid subjects and fully-populated EEG folders
common_subjects = sorted(list(set(csv_subjects) & eeg_folders))
print(f"Found {len(common_subjects)} valid subjects in both CSV and EEG folder.")

# --- 3. Data Discovery ---
# Filter fMRI subjects to only include those in your common_subjects list
subjects = [f for f in os.listdir(root_path) if (root_path / f).is_dir() and f in common_subjects]
subjects.sort()
(save_dir / "fMRI_order.txt").write_text("\n".join(subjects))

tasks = ['rest', 'pre', 'arrow', 'visual']
sessions = ['ses-02', 'ses-03']

# Using glob with pathlib - optimized to only search valid folders!
corr_files = []
for sub in subjects:
    sub_dir = root_path / sub
    if sub_dir.is_dir():
        # Convert Path objects to strings as in your original script
        corr_files.extend([str(p) for p in sub_dir.rglob("[!.]*.npy")])

corr_files.sort() # Good practice to sort these just in case
print(f"Found {len(corr_files)} total .npy files across the valid subjects.")

effect_fmri = np.zeros((len(subjects), len(tasks)))

# --- 4. Processing Loop ---
# Cleaned up counter using enumerate
for sub_idx, sub in enumerate(subjects):
    task_results = {t: np.array([]) for t in tasks}

    for sess in sessions:
        for task in tasks:
            # 1. Reference: Same subject, session, and task
            ref_idx = [i for i, f in enumerate(corr_files)
                       if sub in f and task in f and sess in f]

            if not ref_idx:
                continue

            # Loading and vectorizing the 400x400 matrix
            ref_corr = np.load(corr_files[ref_idx[0]]).reshape((400, 400))

            # Extract upper triangle (No arctanh here, data is likely already transformed)
            ref_vals = ref_corr[np.triu_indices(400, k=1)]

            # ---------------------------------------------------------
            # UPDATED: Ordered matching for Target and Partial
            # ---------------------------------------------------------
            target_idxs = []
            partial_idxs = []

            # Explicitly iterate through the other tasks to lock the order
            other_tasks = [t for t in tasks if t != task]

            for other_task in other_tasks:
                # 2. Target: Same sub, same sess, SPECIFIC other task
                t_match = [i for i, f in enumerate(corr_files)
                           if sub in f and sess in f and other_task in f]

                # 3. Partial: Same sub, diff sess, SPECIFIC other task
                p_match = [i for i, f in enumerate(corr_files)
                           if sub in f and sess not in f and other_task in f]

                # Only append if BOTH files exist to maintain perfect 1:1 alignment
                if t_match and p_match:
                    target_idxs.append(t_match[0])
                    partial_idxs.append(p_match[0])
            # ---------------------------------------------------------

            for t_idx, p_idx in zip(target_idxs, partial_idxs):
                t_corr = np.load(corr_files[t_idx]).reshape((400, 400))
                t_vals = t_corr[np.triu_indices(400, k=1)]

                p_corr = np.load(corr_files[p_idx]).reshape((400, 400))
                p_vals = p_corr[np.triu_indices(400, k=1)]

                # Correlation of Connectivity Matrices (Pearson r)
                within_sim = np.corrcoef(ref_vals, t_vals)[0, 1]
                between_sim = np.corrcoef(ref_vals, p_vals)[0, 1]

                # Clip the final correlations before applying Fisher-Z
                within_sim = np.clip(within_sim, -0.9999, 0.9999)
                between_sim = np.clip(between_sim, -0.9999, 0.9999)

                # Fingerprint effect: Delta of Fisher-Z transformed spatial similarities
                diff_effect = np.arctanh(within_sim) - np.arctanh(between_sim)
                task_results[task] = np.append(task_results[task], diff_effect)

    for t_idx, task in enumerate(tasks):
        if task_results[task].size > 0:
            effect_fmri[sub_idx, t_idx] = np.mean(task_results[task])

# --- 5. Save Results ---
save_name = "fMRI_task-based_individual-by-session_effect.npy"
np.save(save_dir / save_name, effect_fmri)
print(f"Success! Saved to: {save_dir / save_name}")
