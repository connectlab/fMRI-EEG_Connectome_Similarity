from settings import base_mount, resources, eeg_fc_root
import numpy as np
from pathlib import Path

# --- 1. Path Configuration ---

# Masks
EEG_control_mask = np.loadtxt(resources / "control_system_desikan.csv", dtype=str, delimiter=",")
EEG_somatomotor_mask = np.loadtxt(resources / "somatomotor_system_desikan.csv", dtype=str, delimiter=",")

mask_name = ['control', 'somatomotor']
EEG_mask = np.column_stack((EEG_control_mask[:, 1], EEG_somatomotor_mask[:, 1])).astype(int).astype(bool)

# Data paths
eeg_root_path = eeg_fc_root / "Phase"
stat_out_dir = base_mount / "Stat/New_Code"
stat_out_dir.mkdir(parents=True, exist_ok=True)

# Configuration Variables
if eeg_root_path.exists():
    subjects = [f.name for f in eeg_root_path.iterdir() if f.is_dir()]
    subjects.sort()
else:
    print(f"Warning: Directory {eeg_root_path} not found.")
    subjects = []

canonical_freq = ['delta', 'theta', 'alpha', 'beta', 'narrow gamma']
tasks = ['rest', 'pretask', 'arrow', 'visual']
sessions = ['ses-02', 'ses-03']
effect_names = ['Group', 'Task', 'Individual', 'Ind&Sess', 'Ind&Task']

# Recursively get all .npy files
all_eeg_corr_files = list(eeg_root_path.rglob("[!.]*.npy"))
eeg_spatial_effect = np.zeros((len(canonical_freq), len(mask_name), len(subjects), len(effect_names)))

# --- 2. Pre-Load Data Cache (Performance Boost) ---
print("Step 1: Pre-loading phase data into memory...")

# Dictionary structure: data_cache[frequency][network_index][full_path_string] = vector_array
data_cache = {freq: {0: {}, 1: {}} for freq in canonical_freq}

for f_path in all_eeg_corr_files:
    fname = f_path.name

    # FIX: Use underscore padding for exact frequency matching
    freq = next((f for f in canonical_freq if f"_{f}_" in fname), None)

    if freq:
        try:
            mat = np.load(f_path)

            for net_idx in range(len(mask_name)):
                # Subset to specific network mask
                net_mat = mat[EEG_mask[:, net_idx]][:, EEG_mask[:, net_idx]]

                # Extract upper triangle
                net_vec = net_mat[np.triu_indices_from(net_mat, k=1)]

                # NOTE: No Z-transform for phase coupling data here!
                # Store using FULL PATH
                data_cache[freq][net_idx][str(f_path)] = net_vec

        except Exception as e:
            print(f"Error loading {fname}: {e}")

# Calculate actual cached items
total_cached = sum(len(d[0]) for d in data_cache.values())
print(f"Successfully cached {total_cached} files.\n")

# --- 3. Target File Mapping Function ---
def get_target_files(ref_sub, ref_task, ref_sess, current_freq_files):
    """Categorizes target files into the 5 effect bins based on filename presence."""
    targets = {0: [], 1: [], 2: [], 3: [], 4: []}

    for f in current_freq_files:
        # Use str(f) for the subject check because it lives in the folder path
        is_same_sub = ref_sub in str(f)

        # FIX: Use underscore padding for exact task matching
        is_same_task = f"_{ref_task}_" in f.name

        is_same_sess = ref_sess in f.name

        # Skip the exact reference file itself
        if is_same_sub and is_same_task and is_same_sess:
            continue

        # 0: Group Effect (Diff sub, diff task, diff sess; matches scripts 08-09)
        if not is_same_sub and not is_same_task and not is_same_sess:
            targets[0].append(f)
        # 1: Task Effect (Diff sub, same task)
        elif not is_same_sub and is_same_task:
            targets[1].append(f)
        # 2: Individual Effect (Same sub, diff task, diff sess)
        elif is_same_sub and not is_same_task and not is_same_sess:
            targets[2].append(f)
        # 3: Ind&Sess Effect (Same sub, diff task, same sess)
        elif is_same_sub and not is_same_task and is_same_sess:
            targets[3].append(f)
        # 4: Ind&Task Effect (Same sub, same task, diff sess)
        elif is_same_sub and is_same_task and not is_same_sess:
            targets[4].append(f)

    return targets

# --- 4. Main Processing Loop ---
print("Step 2: Starting EEG Phase spatial effect calculation...")

for freq_idx, freq in enumerate(canonical_freq):
    print(f"\n================ Processing Frequency: {freq.upper()} ================")

    # FIX: Use underscore padding when filtering frequency files
    freq_files = [f for f in all_eeg_corr_files if f"_{freq}_" in f.name]

    for network_index, network_name in enumerate(mask_name):
        print(f"--- Now working on Network: {network_name} ---")

        for sub_idx, sub in enumerate(subjects):
            sub_z_corrs = {0: [], 1: [], 2: [], 3: [], 4: []}

            for sess in sessions:
                for task in tasks:
                    # Find reference file (FIX: use underscore for task)
                    ref_files = [f for f in freq_files if sub in str(f) and f"_{task}_" in f.name and sess in f.name]
                    if not ref_files:
                        continue
                    ref_file = ref_files[0]

                    # Pull raw phase vector from memory
                    ref_vec = data_cache[freq][network_index].get(str(ref_file))
                    if ref_vec is None:
                        continue

                    target_dict = get_target_files(sub, task, sess, freq_files)

                    for effect_idx, target_files in target_dict.items():
                        for t_file in target_files:

                            # Pull target phase vector from memory
                            target_vec = data_cache[freq][network_index].get(str(t_file))
                            if target_vec is None:
                                continue

                            # Calculate Spatial Similarity (Pearson r)
                            corr = np.corrcoef(ref_vec, target_vec)[0, 1]

                            # MATHEMATICAL FIX: Clip before final arctanh to prevent inf/NaN
                            corr = np.clip(corr, -0.9999, 0.9999)
                            sub_z_corrs[effect_idx].append(np.arctanh(corr))

            # Calculate the mean for this subject for each of the 5 effects
            for effect_idx in range(5):
                if sub_z_corrs[effect_idx]:
                    eeg_spatial_effect[freq_idx, network_index, sub_idx, effect_idx] = np.nanmean(sub_z_corrs[effect_idx])

            # Simple progress tracker
            if (sub_idx + 1) % 10 == 0 or (sub_idx + 1) == len(subjects):
                print(f"    Processed Subject: {sub_idx + 1}/{len(subjects)}")

# --- 5. Save Output ---
output_file = stat_out_dir / "EEG_Phase_FCS_ASaxis.npy"
np.save(output_file, eeg_spatial_effect)
print(f"\nSuccessfully saved consolidated EEG Phase spatial effect array to: {output_file}")
