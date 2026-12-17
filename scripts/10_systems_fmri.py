from settings import base_mount, resources, source_eeg_dir
import numpy as np
import pandas as pd
from pathlib import Path

# --- 1. Path Configuration ---

# Masks
fMRI_control_mask = np.loadtxt(resources / "control_system_schaefer.csv", dtype=str, delimiter=",")
fMRI_somatomotor_mask = np.loadtxt(resources / "somatomotor_system_schaefer.csv", dtype=str, delimiter=",")

mask_name = ['control', 'somatomotor']
fMRI_mask = np.column_stack((fMRI_control_mask[:, 1], fMRI_somatomotor_mask[:, 1])).astype(int).astype(bool)

# Data paths
fMRI_root_path = base_mount / "FC results/New_Code/fMRI"
stat_out_dir = base_mount / "Stat/New_Code"
stat_out_dir.mkdir(parents=True, exist_ok=True)

# *** ADD YOUR ACTUAL PATHS FOR THESE TWO VARIABLES ***
fd_free_csv = base_mount / "fMRI/FD_Stats_SessionLevel_Cleaned.csv"

# --- 2. Subject Filtering & Validation ---
print("Validating subjects from CSV and EEG directories...")

if fd_free_csv.exists():
    valid_ids = sorted(pd.read_csv(fd_free_csv)['Subject'].unique())
    # Renamed to csv_subjects to avoid conflict with the final fMRI subjects list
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

# --- 3. Final fMRI Configuration ---
# Filter fMRI subjects to only include those in your common_subjects list
subjects = [f.name for f in fMRI_root_path.iterdir() if f.is_dir() and f.name in common_subjects]
subjects.sort()

tasks = ['rest', 'pre', 'arrow', 'visual']
sessions = ['ses-02', 'ses-03']
effect_names = ['Group', 'Task', 'Individual', 'Ind&Sess', 'Ind&Task']

# --- 4. fMRI Data Discovery & Initialization ---
fMRI_corr_files = []
for sub in subjects:
    sub_dir = fMRI_root_path / sub
    # Check if the folder actually exists in the fMRI directory before searching
    if sub_dir.is_dir():
        fMRI_corr_files.extend(list(sub_dir.rglob('[!.]*.npy')))

fMRI_corr_files.sort()

fMRI_spatial_effect = np.zeros((len(mask_name), len(subjects), len(effect_names)))

# --- 5. Pre-Load Data Cache (Massive Performance Boost) ---
print("\nPre-loading and vectorizing data into memory...")
# Dictionary structure: data_cache[network_index][filename] = vector_array
data_cache = {0: {}, 1: {}}

for f_path in fMRI_corr_files:
    try:
        mat = np.load(f_path)
        if mat.shape != (400, 400):
            mat = mat.reshape((400, 400))

        for net_idx in range(len(mask_name)):
            # Subset to specific network mask
            net_mat = mat[fMRI_mask[:, net_idx]][:, fMRI_mask[:, net_idx]]
            # Extract upper triangle (NO arctanh here, data is already Fisher-Z from upstream)
            net_vec = net_mat[np.triu_indices_from(net_mat, k=1)]
            data_cache[net_idx][f_path.name] = net_vec
    except Exception as e:
        print(f"Error loading {f_path.name}: {e}")

print(f"Cached {len(fMRI_corr_files)} files successfully.")

# --- 6. Target File Mapping Function ---
def get_target_files(ref_sub, ref_task, ref_sess, all_files):
    """Categorizes target files into the 5 effect bins based on filename presence."""
    targets = {0: [], 1: [], 2: [], 3: [], 4: []}

    for f in all_files:
        fname = f.name
        is_same_sub = ref_sub in fname
        is_same_task = ref_task in fname
        is_same_sess = ref_sess in fname

        # Skip the exact reference file itself
        if is_same_sub and is_same_task and is_same_sess:
            continue

        # 0: Group Effect (Diff sub, diff task, diff sess; matches EEG scripts 08-09)
        if not is_same_sub and not is_same_task and not is_same_sess:
            targets[0].append(f)
        # 1: Task Effect (Diff sub, same task) - Session doesn't matter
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

# --- 7. Main Processing Loop ---
print("\nStarting spatial effect calculation...")

for network_index, network_name in enumerate(mask_name):
    print(f"\n--- Now working on Network: {network_name} ---")

    for sub_idx, sub in enumerate(subjects):
        # Dictionary to store correlations for the current subject across the 5 effects
        sub_z_corrs = {0: [], 1: [], 2: [], 3: [], 4: []}

        for sess in sessions:
            for task in tasks:
                # Find the reference file for this sub/sess/task combination
                ref_files = [f for f in fMRI_corr_files if sub in f.name and task in f.name and sess in f.name]
                if not ref_files:
                    continue
                ref_file = ref_files[0]

                # Fetch pre-loaded vector from cache
                ref_vec = data_cache[network_index][ref_file.name]

                # Retrieve the mapped target files for this specific reference
                target_dict = get_target_files(sub, task, sess, fMRI_corr_files)

                # Correlate across all 5 conditions simultaneously
                for effect_idx, target_files in target_dict.items():
                    for t_file in target_files:

                        # Fetch target vector from cache
                        target_vec = data_cache[network_index][t_file.name]

                        # Calculate Spatial Correlation (Pearson r)
                        corr = np.corrcoef(ref_vec, target_vec)[0, 1]

                        # Fisher-Z Transform the Spatial Correlation for averaging
                        corr = np.clip(corr, -0.9999, 0.9999)
                        sub_z_corrs[effect_idx].append(np.arctanh(corr))

        # Calculate the mean for this subject for each of the 5 effects
        for effect_idx in range(5):
            if sub_z_corrs[effect_idx]:
                fMRI_spatial_effect[network_index, sub_idx, effect_idx] = np.nanmean(sub_z_corrs[effect_idx])

        # Simple progress tracker instead of printing every single correlation
        if (sub_idx + 1) % 5 == 0 or (sub_idx + 1) == len(subjects):
            print(f"Processed Subject: {sub_idx + 1}/{len(subjects)}")

# --- 8. Save Output ---
output_file = stat_out_dir / "fMRI_FCS_ASaxis.npy"
np.save(output_file, fMRI_spatial_effect)
print(f"\nSuccessfully saved consolidated fMRI spatial effect array to: {output_file}")
