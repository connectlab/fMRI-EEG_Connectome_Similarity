# -*- coding: utf-8 -*-
"""
Reorganized and Optimized Script for EEG ciPLV Analysis
"""

from settings import base_mount, eeg_fc_root
import numpy as np
from pathlib import Path

# --- 1. Path Configurations ---
# Use pathlib for robust cross-platform compatibility

# Input/Output Paths
EEG_root_path = eeg_fc_root / "Phase"
if not EEG_root_path.is_dir():
    raise FileNotFoundError(EEG_root_path)
output_dir = base_mount / "Stat/New_Code"

# Ensure output directory exists
output_dir.mkdir(parents=True, exist_ok=True)
save_path_stats = output_dir / 'EEG_Phase_FCS.npy'

# --- 2. Experimental Parameters ---
tasks           = ['rest', 'pretask', 'arrow', 'visual']
effect_name     = ['Group', 'Task', 'Individual', 'Ind&Sess', 'Ind&task']
sessions        = ['ses-02', 'ses-03']
cannonical_freq = ['delta', 'theta', 'alpha', 'beta', 'narrow gamma']
correct_method  = ['ciplv'] # Filter for this method string

# --- 3. Subject Filtering & Validation ---
# Scan directory for subject folders
# (This replaces the manual list definition to ensure we only process existing data)
if EEG_root_path.exists():
    subjects = sorted([p.name for p in EEG_root_path.iterdir() if p.is_dir() and 'sub' in p.name])
else:
    print(f"Warning: Root path {EEG_root_path} does not exist.")
    subjects = []

# Find all .npy files recursively
corr_files = list(EEG_root_path.rglob('[!.]*.npy'))
corr_files.sort()
print(f"Found {len(corr_files)} files for {len(subjects)} subjects.")
# %%
# --- 4. Setup & Data Loading ---
# Cache Structure: { freq: { (sub, sess, task): vector_data } }
data_cache = {freq: {} for freq in cannonical_freq}

print("Step 1: Pre-loading and vectorizing ciPLV data...")
for f_path in corr_files:
    f_str = str(f_path)

    # 1. Filter by Method
    if correct_method[0] not in f_str:
        continue

    # 2. Identify Frequency (Sorted by length to prevent 'gamma' stealing from 'narrow gamma')
    curr_freq = next((f for f in sorted(cannonical_freq, key=len, reverse=True) if f in f_str), None)
    if not curr_freq:
        continue

    # 3. Identify Metadata
    curr_sub = next((s for s in subjects if s in f_str), None)
    curr_sess = next((s for s in sessions if s in f_str), None)

    # THE FIX: Pad the task with underscores for an exact match.
    # This prevents 'arrow' from falsely matching inside 'narrow gamma'
    curr_task = next((t for t in tasks if f"_{t}_" in f_str), None)

    if curr_sub and curr_sess and curr_task:
        try:
            mat = np.load(f_path)
            # Reshape if necessary
            if mat.shape != (68, 68): # Assuming 68x68 for Source EEG
                 mat = mat.reshape((68, 68))

            # Extract Upper Triangle
            vec = mat[np.triu_indices_from(mat, k=1)]

            # NOTE: NO Fisher Z-transform for raw ciPLV data (per your original code)
            data_cache[curr_freq][(curr_sub, curr_sess, curr_task)] = vec

        except Exception as e:
            print(f"Error loading {f_path.name}: {e}")

total_cached = sum(len(v) for v in data_cache.values())
print(f"Data loaded. Cached {total_cached} files.")
# %%
# --- 5. Calculate Effects ---
# Output Matrix: [Frequency x Subject x 5 Effects]
effect = np.zeros((len(cannonical_freq), len(subjects), 5))

print("Step 2: Calculating correlations...")

for freq_idx, freq in enumerate(cannonical_freq):
    print(f"--> Processing Frequency: {freq}")
    freq_cache = data_cache[freq]

    for sub_idx, sub in enumerate(subjects):
        eff_accum = {0: [], 1: [], 2: [], 3: [], 4: []}

        # Iterate Reference
        for sess in sessions:
            for task in tasks:
                key_ref = (sub, sess, task)

                if key_ref not in freq_cache:
                    continue

                ref_vec = freq_cache[key_ref]

                # Iterate Targets
                for key_target, target_vec in freq_cache.items():
                    t_sub, t_sess, t_task = key_target

                    if key_target == key_ref:
                        continue

                    # Calculate Correlation
                    # Note: We DO apply arctanh to the correlation coefficient itself
                    r_val = np.corrcoef(ref_vec, target_vec)[0, 1]
                    r_val = np.clip(r_val, -0.9999, 0.9999)
                    z_val = np.arctanh(r_val)

                    # --- Categorize ---
                    # 0. Group Effect
                    if (t_sub != sub) and (t_task != task) and (t_sess != sess):
                        eff_accum[0].append(z_val)

                    # 1. Task Effect
                    elif (t_sub != sub) and (t_task == task):
                        eff_accum[1].append(z_val)

                    # 2. Individual Effect
                    elif (t_sub == sub) and (t_task != task) and (t_sess != sess):
                        eff_accum[2].append(z_val)

                    # 3. Ind&Sess Effect
                    elif (t_sub == sub) and (t_task != task) and (t_sess == sess):
                        eff_accum[3].append(z_val)

                    # 4. Ind&Task Effect
                    elif (t_sub == sub) and (t_task == task) and (t_sess != sess):
                        eff_accum[4].append(z_val)

        # Compute Means
        for eff_i in range(5):
            if eff_accum[eff_i]:
                effect[freq_idx, sub_idx, eff_i] = np.mean(eff_accum[eff_i])
            else:
                effect[freq_idx, sub_idx, eff_i] = np.nan

# --- 6. Save Summary Statistics ---
output_dir = base_mount / "Stat/New_Code"
output_dir.mkdir(parents=True, exist_ok=True)

# Define path for subject-wise data
save_path_subjects = output_dir / 'EEG_Phase_FCS.npy'

# The 'effect' variable already has the shape:
# (len(cannonical_freq), len(common_subjects), 5)
# So we simply save it directly.
np.save(save_path_subjects, effect)

print(f"Subject-wise data saved to: {save_path_subjects}")
print(f"Final shape: {effect.shape} (Freq x Subjects x Effects)")
