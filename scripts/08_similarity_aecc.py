from settings import base_mount, eeg_fc_root
import numpy as np
import pandas as pd
from pathlib import Path

# --- 1. Path Configurations ---

EEG_root_path = eeg_fc_root / "Amp"

# --- 2. Experimental Parameters ---
tasks       = ['rest', 'pretask', 'arrow', 'visual']
effect_name = ['Group', 'Task', 'Individual', 'Ind&Sess', 'Ind&task']
sessions    = ['ses-02', 'ses-03']
cannonical_freq = ['delta', 'theta', 'alpha', 'beta', 'narrow gamma']

# --- 3. Read Subjects from EEG_root_path ---
# Gathers all directories containing 'sub', then sorts them alphabetically.
common_subjects = sorted([
    p.name for p in EEG_root_path.iterdir()
    if p.is_dir() and 'sub' in p.name
])

print(f"Found {len(common_subjects)} subjects in {EEG_root_path.name}")

# --- 4. EEG Data Discovery & Initialization ---
# Search for .npy files recursively
corr_files = list(EEG_root_path.rglob('[!.]*.npy'))
corr_files.sort()
# %%
# --- 1. Setup & Data Loading ---
# Assumes 'subjects', 'sessions', 'tasks', 'cannonical_freq', 'correct_method',

# Cache Structure: { freq: { (sub, sess, task): z_transformed_vector } }
data_cache = {freq: {} for freq in cannonical_freq}

print("Step 1: Pre-loading and vectorizing EEG data...")

for f_path in corr_files:
    f_str = str(f_path)

    # 1. Identify Frequency (Critical Step)
    # Checks if 'delta', 'theta', etc. is in the filename
    curr_freq = next((f for f in cannonical_freq if f in f_str), None)

    # Skip file if it doesn't match a known frequency band
    if not curr_freq:
        continue

    # 2. Identify Metadata
    curr_sub = next((s for s in common_subjects if s in f_str), None)
    curr_sess = next((s for s in sessions if s in f_str), None)
    curr_task = next((t for t in tasks if f"_{t}_" in f_str), None)

    # Only process if all metadata components are found
    if curr_sub and curr_sess and curr_task:
        try:
            mat = np.load(f_path)
            # Reshape if necessary (handles flat arrays)
            if mat.shape != (68, 68):
                 mat = mat.reshape((68, 68))

            # Extract Upper Triangle (k=1 drops diagonal)
            vec = mat[np.triu_indices_from(mat, k=1)]

            # Apply Fisher Z-transform immediately
            # (Done once here to avoid recalculating inside the loops)
            data_cache[curr_freq][(curr_sub, curr_sess, curr_task)] = np.arctanh(vec)

        except Exception as e:
            print(f"Error loading {f_path}: {e}")

total_files = sum(len(v) for v in data_cache.values())
print(f"Data loaded. Cached {total_files} files across {len(cannonical_freq)} frequencies.")
# %%
# --- 3. Calculate Effects ---
# Output Matrix: [Frequency x Subject x 5 Effects]
# Col 0: Group | Col 1: Task | Col 2: Individual | Col 3: Ind&Sess | Col 4: Ind&Task
effect = np.zeros((len(cannonical_freq), len(common_subjects), 5))

print("Step 2: Calculating correlations...")

for freq_idx, freq in enumerate(cannonical_freq):
    print(f"--> Processing Frequency: {freq}")

    # Get the specific cache for this frequency
    freq_cache = data_cache[freq]

    for sub_idx, sub in enumerate(common_subjects):
        # Accumulators for this subject's z-values
        # 0: Group, 1: Task, 2: Individual, 3: Ind&Sess, 4: Ind&Task
        eff_accum = {0: [], 1: [], 2: [], 3: [], 4: []}

        # Iterate Reference (sess, task)
        for sess in sessions:
            for task in tasks:
                key_ref = (sub, sess, task)

                # Skip if reference file is missing
                if key_ref not in freq_cache:
                    continue

                ref_vec = freq_cache[key_ref]

                # Iterate Targets (compare against all other available files in this freq)
                for key_target, target_vec in freq_cache.items():
                    t_sub, t_sess, t_task = key_target

                    # Skip self-correlation
                    if key_target == key_ref:
                        continue

                    # Calculate correlation once
                    r_val = np.corrcoef(ref_vec, target_vec)[0, 1]
                    r_val = np.clip(r_val, -0.9999, 0.9999)
                    z_val = np.arctanh(r_val)

                    # --- Categorize the correlation ---

                    # 0. Group Effect: Diff Sub, Diff Task, Diff Sess
                    if (t_sub != sub) and (t_task != task) and (t_sess != sess):
                        eff_accum[0].append(z_val)

                    # 1. Task Effect: Diff Sub, Same Task
                    elif (t_sub != sub) and (t_task == task):
                        eff_accum[1].append(z_val)

                    # 2. Individual Effect: Same Sub, Diff Task, Diff Sess
                    elif (t_sub == sub) and (t_task != task) and (t_sess != sess):
                        eff_accum[2].append(z_val)

                    # 3. Ind&Sess Effect: Same Sub, Diff Task, Same Sess
                    elif (t_sub == sub) and (t_task != task) and (t_sess == sess):
                        eff_accum[3].append(z_val)

                    # 4. Ind&Task Effect: Same Sub, Same Task, Diff Sess
                    elif (t_sub == sub) and (t_task == task) and (t_sess != sess):
                        eff_accum[4].append(z_val)

        # Average the accumulated values for this subject/freq
        for eff_i in range(5):
            if eff_accum[eff_i]:
                effect[freq_idx, sub_idx, eff_i] = np.mean(eff_accum[eff_i])
            else:
                effect[freq_idx, sub_idx, eff_i] = np.nan

# --- 4. Save Results ---
output_dir = base_mount / "Stat/New_Code"
output_dir.mkdir(parents=True, exist_ok=True)

# Define path for subject-wise data
save_path_subjects = output_dir / 'EEG_Amp_FCS.npy'

# The 'effect' variable already has the shape:
# (len(cannonical_freq), len(common_subjects), 5)
# So we simply save it directly.
np.save(save_path_subjects, effect)

print(f"Subject-wise data saved to: {save_path_subjects}")
print(f"Final shape: {effect.shape} (Freq x Subjects x Effects)")
# %%
