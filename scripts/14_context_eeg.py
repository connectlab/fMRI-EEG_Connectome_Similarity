from settings import base_mount, eeg_fc_root
from pathlib import Path
import numpy as np
import os

# --- 1. Path Configuration ---

modalities = ["Amp", "Phase"]
save_dir = base_mount / "Stat/New_Code/Stat_TaskBased_IndBySession"
save_dir.mkdir(parents=True, exist_ok=True)

# --- 2. Shared Constants ---
cannonical_freq = ['delta', 'theta', 'alpha', 'beta', 'narrow gamma']
tasks = ['rest', 'pretask', 'arrow', 'visual'] # Fixed invisible space character
sessions = ['ses-02', 'ses-03']

# --- 3. Processing Loop ---
amp_order = None
for modality in modalities:
    print(f"\n--- Starting Modality: {modality} ---")
    root_path = eeg_fc_root / modality

    if not root_path.exists():
        print(f"Warning: Directory {root_path} does not exist. Skipping {modality}...")
        continue

    subjects = [f for f in os.listdir(root_path) if (root_path / f).is_dir()]
    subjects.sort()
    if modality == "Amp":
        amp_order = subjects.copy()
    elif subjects != amp_order:
        raise ValueError("The two EEG metrics must use identical participants")
    (save_dir / "EEG_order.txt").write_text("\n".join(subjects))

    # Gather all .npy files for this specific modality
    corr_files = [str(p) for p in root_path.rglob("[!.]*.npy")]
    corr_files.sort()

    # =========================================================================
    # OPTIMIZATION: Pre-Load and Transform Data Cache
    # =========================================================================
    print("  Pre-loading and transforming data into memory...")
    data_cache = {}
    for f in corr_files:
        try:
            mat = np.load(f)

            # Handle potential 1D vs 2D shapes
            if mat.ndim == 1:
                n = int(np.sqrt(len(mat)))
                mat = mat.reshape((n, n))

            # Extract upper triangle
            triu_vec = mat[np.triu_indices_from(mat, k=1)]

            # MATH FIX: Apply clipping and arctanh ONLY to Amplitude data during caching
            if modality == "Amp":
                triu_vec = np.clip(triu_vec, -0.9999, 0.9999)
                triu_vec = np.arctanh(triu_vec)

            data_cache[f] = triu_vec

        except Exception as e:
            print(f"Error loading {f}: {e}")

    # Initialize 3D array: (Freq, Sub, Task)
    effect_eeg = np.zeros((len(cannonical_freq), len(subjects), len(tasks)))

    # =========================================================================
    # MAIN STATISTICAL LOOP
    # =========================================================================
    for f_idx, freq in enumerate(cannonical_freq):
        print(f"  Processing Frequency: {freq}")

        for sub_idx, sub in enumerate(subjects):
            task_results = {t: [] for t in tasks}

            for sess in sessions:
                # FIX: Explicitly define the other session for safer file matching
                other_sess = sessions[1] if sess == sessions[0] else sessions[0]

                for task in tasks:
                    # 1. Reference Match
                    ref_idx = [i for i, f in enumerate(corr_files)
                               if f"_{freq}_" in f and sub in f and f"_{task}_" in f and sess in f]

                    if not ref_idx:
                        continue

                    # Pull directly from RAM Cache
                    ref_vec = data_cache[corr_files[ref_idx[0]]]

                    # 2. Target and Partial Match
                    target_idxs = []
                    partial_idxs = []
                    other_tasks = [t for t in tasks if t != task]

                    for other_task in other_tasks:
                        # Target: Same Sub, Same Sess, Diff Task
                        t_match = [i for i, f in enumerate(corr_files)
                                   if f"_{freq}_" in f and sub in f and sess in f and f"_{other_task}_" in f]

                        # Partial: Same Sub, DIFF Sess, Diff Task (Using explicit other_sess)
                        p_match = [i for i, f in enumerate(corr_files)
                                   if f"_{freq}_" in f and sub in f and other_sess in f and f"_{other_task}_" in f]

                        if t_match and p_match:
                            target_idxs.append(t_match[0])
                            partial_idxs.append(p_match[0])

                    # Calculate Fingerprints
                    for t_idx, p_idx in zip(target_idxs, partial_idxs):
                        t_vec = data_cache[corr_files[t_idx]]
                        p_vec = data_cache[corr_files[p_idx]]

                        # Spatial Similarity (Pearson r) + Clipping constraint
                        within_sim = np.clip(np.corrcoef(ref_vec, t_vec)[0, 1], -0.9999, 0.9999)
                        between_sim = np.clip(np.corrcoef(ref_vec, p_vec)[0, 1], -0.9999, 0.9999)

                        # Calculate Effect Size
                        diff_effect = np.arctanh(within_sim) - np.arctanh(between_sim)
                        task_results[task].append(diff_effect)

            # Average results for this subject
            for t_idx, task in enumerate(tasks):
                if len(task_results[task]) > 0:
                    effect_eeg[f_idx, sub_idx, t_idx] = np.mean(task_results[task])
                else:
                    effect_eeg[f_idx, sub_idx, t_idx] = np.nan

    # --- 4. Save Modality Results ---
    save_name = f"EEG_{modality}_task-based_individual-by-session_effect.npy"
    np.save(save_dir / save_name, effect_eeg)
    print(f"Successfully saved {modality} to: {save_dir / save_name}")
