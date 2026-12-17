from settings import base_mount, source_eeg_dir
import numpy as np
import pandas as pd
from pathlib import Path

# --- 1. Path Configurations ---

fMRI_root_path = base_mount / 'FC results/New_Code/fMRI'
fd_free_csv    = base_mount / "fMRI/FD_Stats_SessionLevel_Cleaned.csv"

# --- 2. Experimental Parameters ---
tasks       = ['rest','pre','arrow','visual']
sessions    = ['ses-02', 'ses-03']
effect_name = ['Group', 'Task', 'Individual', 'Ind&Sess', 'Ind&Task']

# --- 3. Subject Filtering & Validation ---
if fd_free_csv.exists():
    valid_ids = sorted(pd.read_csv(fd_free_csv)['Subject'].unique())
    subjects  = [f"sub-{int(s):03d}" for s in valid_ids]
else:
    subjects  = []

eeg_folders = {p.name for p in source_eeg_dir.iterdir() if p.is_dir() and 'sub' in p.name and len(list(p.glob("[!.]*.npy"))) == 8}
common_subjects = sorted(list(set(subjects) & eeg_folders))

# --- 4. fMRI Data Discovery & Initialization ---
corr_files = []
for sub in common_subjects:
    sub_dir = fMRI_root_path / sub
    # Check if the folder actually exists in the fMRI directory before searching
    if sub_dir.is_dir():
        corr_files.extend(list(sub_dir.rglob('[!.]*.npy')))

corr_files.sort()

data_cache = {}
print("Step 1: Pre-loading and vectorizing data...")

for f_path in corr_files:
    f_str = str(f_path)

    curr_sub = next((s for s in common_subjects if s in f_str), None)
    curr_sess = next((s for s in sessions if s in f_str), None)
    curr_task = next((t for t in tasks if t in f_str), None)

    if curr_sub and curr_sess and curr_task:
        try:
            mat = np.load(f_path)
            if mat.shape != (400, 400):
                mat = mat.reshape((400, 400))

            # Extract upper triangle only (Data is ALREADY Fisher-Z transformed from upstream)
            vec = mat[np.triu_indices_from(mat, k=1)]
            data_cache[(curr_sub, curr_sess, curr_task)] = vec

        except Exception as e:
            print(f"Error loading {f_path.name}: {e}")

print(f"Data loaded. Cached {len(data_cache)} files.\n")

# --- 5. Calculate Effects ---
# Matrix updated to 5 columns
fMRI_effect = np.zeros((len(common_subjects), 5))
print("Step 2: Calculating Functional Connectivity Similarities (FCS)...")

for i, sub in enumerate(common_subjects):
    # Accumulators for all 5 effects
    eff_accum = {0: [], 1: [], 2: [], 3: [], 4: []}

    for sess in sessions:
        for task in tasks:
            key_ref = (sub, sess, task)
            if key_ref not in data_cache:
                continue

            ref_vec = data_cache[key_ref]

            for key_target, target_vec in data_cache.items():
                if key_target == key_ref:
                    continue

                t_sub, t_sess, t_task = key_target

                # Calculate spatial similarity (Pearson's r) -> Convert to Z
                r = np.corrcoef(ref_vec, target_vec)[0, 1]
                r = np.clip(r, -0.9999, 0.9999)
                z_score = np.arctanh(r)

                # --- Effect Logic ---

                # 0. Group Effect: Different Sub, Diff Task, Diff Sess (matches EEG scripts 08-09)
                if (t_sub != sub) and (t_task != task) and (t_sess != sess):
                    eff_accum[0].append(z_score)

                # 1. Task Effect: Different Sub, Same Task
                elif (t_sub != sub) and (t_task == task):
                    eff_accum[1].append(z_score)

                # 2. Individual Effect: Same Sub, Diff Task, Diff Sess
                elif (t_sub == sub) and (t_task != task) and (t_sess != sess):
                    eff_accum[2].append(z_score)

                # 3. Ind&Sess Effect (Individual by Session): Same Sub, Diff Task, Same Sess
                elif (t_sub == sub) and (t_task != task) and (t_sess == sess):
                    eff_accum[3].append(z_score)

                # 4. Ind&Task Effect (Individual by Task): Same Sub, Same Task, Diff Sess
                elif (t_sub == sub) and (t_task == task) and (t_sess != sess):
                    eff_accum[4].append(z_score)

    # Calculate Mean for each effect for this subject
    for eff_idx in range(5):
        if eff_accum[eff_idx]:
            fMRI_effect[i, eff_idx] = np.mean(eff_accum[eff_idx])
        else:
            fMRI_effect[i, eff_idx] = np.nan

    # Print progress
    if (i + 1) % 10 == 0 or (i + 1) == len(common_subjects):
        print(f"Processed {i + 1}/{len(common_subjects)} subjects.")

# --- 6. Save Results ---
output_dir = base_mount / "Stat/New_Code"
output_dir.mkdir(parents=True, exist_ok=True)

save_path = output_dir / 'fMRI_FCS.npy'
np.save(save_path, fMRI_effect)
print(f"Analysis complete. Results saved to: {save_path}")
