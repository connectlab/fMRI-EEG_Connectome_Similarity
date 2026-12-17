#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Neuroimaging Pipeline: Task and Resting State Parcellation (Schaefer 400)
Features: Motion Scrubbing (Censoring) + Memory Optimization
"""

from settings import base_mount, private_list, source_eeg_dir
import os
import gc
import glob
import numpy as np
import pandas as pd
import nibabel as nib
import scipy.io as sio
from nilearn import datasets, image as nimg, maskers as input_data

# %%
# =============================================================================
# 1. HELPER FUNCTIONS
# =============================================================================

def extract_confounds(confound_tsv, confounds_list, dt=True):
    """Loads fMRIPrep tsv, extracts columns, and optionally adds derivatives."""
    if dt:
        dt_names = [f'{c}_derivative1' for c in confounds_list]
        confounds_list = confounds_list + dt_names

    df = pd.read_csv(confound_tsv, delimiter='\t')
    return df[confounds_list].values

def get_indices_from_vol_range(vol_range, max_vols):
    """Converts a [start, stop] volume matrix into a flat index list."""
    indices = []
    # Ensure indices don't exceed actual data length
    valid_ranges = vol_range[vol_range[:, 1] <= max_vols]
    for start, stop in valid_ranges:
        indices.extend(range(int(start), int(stop)))
    return list(map(int, indices))

# %%
# =============================================================================
# 2. PATH & CONFIGURATION
# =============================================================================

paths = {
    "fmriprep": os.path.join(base_mount, "raw/fmriprep_test"),
    "output":    os.path.join(base_mount, "fMRI"),
    "behavior":  os.path.join(base_mount, "raw/tfs_fMRI_behav_raw/Sub_behav"),
    "SUBLIST": str(source_eeg_dir)
}

# Scan Parameters
TR = 0.5
TRIAL_DUR = 17.0
DUMMY_SCANS = 3
EXPECTED_VOLS = 2256

# --- MOTION THRESHOLD ---
# Volumes with FD > this value will be dropped.
FD_THRESHOLD = 0.2

# Load Schaefer Atlas
schaefer = datasets.fetch_atlas_schaefer_2018(n_rois=400, yeo_networks=7)

# =============================================================================
# NEW: ALL-IN-ONE MASKER (Detrend, Standardize, Bandpass Filter)
# =============================================================================
masker = input_data.NiftiLabelsMasker(
    labels_img=schaefer.maps,
    standardize='zscore_sample',
    memory=str(base_mount / "memory_cache"),
    memory_level=1,
    detrend=True,
    high_pass=0.009,  # Replaces clean_img lower bound
    low_pass=0.08,    # Replaces clean_img upper bound
    t_r=TR
)

target_confounds = ['trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z', 'global_signal', 'csf', 'white_matter']

# %%
# =============================================================================
# 3. SUBJECT DISCOVERY
# =============================================================================

# Define the subjects you want to exclude (using the same 3-character format)
exclude_subjects = private_list("exclude_fmri")

if os.path.exists(paths["SUBLIST"]):
    # Added 'and i[-3:] not in exclude_subjects' to filter out specific subjects
    subjects = [i[-3:] for i in os.listdir(paths["SUBLIST"]) if 'sub' in i and i[-3:] not in exclude_subjects]
    subjects.sort()
else:
    # Quick fix: Changed paths['output'] to paths['SUBLIST'] so the error message matches the check
    print(f"Error: {paths['SUBLIST']} not found.")
    subjects = []
# %%
# --- QC & LOGGING INITIALIZATION ---

for sub_id in subjects:
    sub_str = f"{int(sub_id):03d}"

    print("\n===================================================")
    print(f"PROCESSING SUBJECT: {sub_str}")
    print("===================================================")

    sub_fmriprep = os.path.join(paths["fmriprep"], f"sub-{sub_str}")
    sub_out      = os.path.join(paths["output"], f"sub-{sub_str}")
    sub_beh      = os.path.join(paths["behavior"], f"sub-{sub_str}")

    all_func      = glob.glob(f"{sub_fmriprep}/**/*MNI152NLin2009cAsym_desc-preproc_bold.nii.gz", recursive=True)
    all_confounds = glob.glob(f"{sub_fmriprep}/**/*desc-confounds_timeseries.tsv", recursive=True)

    sessions = ['ses-02', 'ses-03']

    # -------------------------------------------------------------------------
    # PART A: TASK RUNS
    # -------------------------------------------------------------------------
    for s_idx, ses_label in enumerate(sessions):
        save_dir = os.path.join(sub_out, ses_label)
        os.makedirs(save_dir, exist_ok=True)
        for run in range(1, 4):
            gc.collect()

            # --- HIGH VISIBILITY HEADER ---
            print("   ------------------------------------------------")
            print(f"   >>> TARGET: {ses_label} | Task Run {run}")

            # File Matching
            run_match = f"run{run}"
            t_files = [f for f in all_func if ses_label in f and run_match in f.lower() and 'task-RS' not in f]
            c_files = [f for f in all_confounds if ses_label in f and run_match in f.lower() and 'task-RS' not in f]

            if not t_files or not c_files: continue

            save_path_pre = os.path.join(sub_out, ses_label, f'{ses_label}_Run{run}_pre_scheafer_0.2FDNaN.npy')

            # # Check output existence
            if os.path.exists(save_path_pre.replace('pre_scheafer', 'visual_scheafer')):
                print(f"  -> Skipping {ses_label} Run{run} (Exists)")
                continue

            # Load Confounds First (Lightweight Check for QC)
            conf_df = pd.read_csv(c_files[0], sep='\t')
            FD = conf_df['framewise_displacement'].values[DUMMY_SCANS:]
            FD = np.nan_to_num(FD, nan=0.0)

            # --- QC METRICS (Identify Bad Indices) ---
            total_vols = len(FD)
            bad_vol_indices = np.where(FD > FD_THRESHOLD)[0]
            bad_vols_count = len(bad_vol_indices)

            # Load Image (Float32)
            img = nib.load(t_files[0])

            # --- MISSING VOLUME CHECK ---
            is_truncated = False
            if img.shape[3] != EXPECTED_VOLS:
                print(f"  [WARN] Volume Mismatch: {img.shape[3]} (Expected {EXPECTED_VOLS})")
                is_truncated = True

            # Slice Image (Drop Dummies)
            func_img_sliced = img.slicer[:, :, :, DUMMY_SCANS:]

            # Prepare Confounds
            conf_mat = extract_confounds(c_files[0], target_confounds)
            conf_mat = conf_mat[DUMMY_SCANS:, :]
            # ---------------------------------------------------------
            # Add FD volumes as regressor
            # ---------------------------------------------------------
            # 1. Generate a One-hot Spike Regressor for every bad volume
            if bad_vols_count > 0:
                spike_regressors = np.zeros((total_vols, bad_vols_count))
                for i, bad_idx in enumerate(bad_vol_indices):
                    spike_regressors[bad_idx, i] = 1.0

                # Horizontally stack the spike regressors to your existing fMRIPrep confounds
                # The GLM inside the Masker will now regress out these motion spikes
                conf_mat = np.hstack((conf_mat, spike_regressors))

            print("  -> Parcellating, filtering, and regressing full time series...")
            # 2. Feed it to the Masker (filtering will no longer cause spectral bleed)
            full_ts = masker.fit_transform(func_img_sliced, confounds=conf_mat)

            # 3. Optional: Set those specific volumes to NaN AFTER filtering
            # (to ensure they aren't included in your trial windows or correlation matrices)
            if bad_vols_count > 0:
                full_ts[bad_vol_indices, :] = np.nan
            # ---------------------------------------------------------
            # =================================================================
            # 1. APPLY MASKER DIRECTLY TO SLICED NIFTI
            # =================================================================
            print("  -> Parcellating, filtering, and regressing full time series...")
            full_ts = masker.fit_transform(func_img_sliced, confounds=conf_mat)

            # Globally censor high-motion volumes with NaN
            if bad_vols_count > 0:
                full_ts[bad_vol_indices, :] = np.nan

            # Behavior & Windows
            beh_pattern = os.path.join(sub_beh, f'ses-{(s_idx+2):02d}', f'*Run{run}_Results.mat')
            beh_files = glob.glob(beh_pattern)
            if not beh_files:
                alt_label = 'B' if s_idx == 0 else 'C'
                beh_files = glob.glob(os.path.join(sub_beh, alt_label, f'*Run{run}_Results.mat'))

            if not beh_files: continue

            beh_info = sio.loadmat(beh_files[0])['subjectData']

            # Truncation Handling for Behavior
            if is_truncated:
                max_sec = len(conf_mat) / 2 # Approx TR time available
                beh_info = beh_info[beh_info[:, 2] <= max_sec]

            vis_mask = np.isin(beh_info[:, 1], [3, 4, 5]) & (beh_info[:, 5] != 0)
            arr_mask = np.isin(beh_info[:, 1], [6, 7]) & (beh_info[:, 5] != 0)

            def get_vol_windows(onsets):
                starts = np.ceil(onsets / TR)
                stops = starts + (TRIAL_DUR / TR)
                return np.stack([starts, stops], axis=1)

            vis_windows = get_vol_windows(beh_info[vis_mask, 2])
            arr_windows = get_vol_windows(beh_info[arr_mask, 2])

            vis_voi = get_indices_from_vol_range(vis_windows, full_ts.shape[0])
            arr_voi = get_indices_from_vol_range(arr_windows, full_ts.shape[0])

            # =================================================================
            # 2. SLICE AND CONCATENATE USING FAST NUMPY INDEXING
            # =================================================================
            def slice_and_save(full_ts, indices, name_mod):
                if indices is None or len(indices) == 0:
                    return
                # Extract the specified volumes directly from the fully processed array
                voi_ts = full_ts[indices, :]
                np.save(save_path_pre.replace('pre_scheafer', f'{name_mod}_scheafer'), voi_ts)

            # Process Tasks
            if len(vis_voi) > 5:
                slice_and_save(full_ts, vis_voi, 'visual')

            if len(arr_voi) > 5:
                slice_and_save(full_ts, arr_voi, 'arrow')

            # Part B: Baseline
            # -----------------------------------------------------------------
            start_pre = beh_info[:, 2] + TRIAL_DUR
            stop_pre  = beh_info[1:, 2]

            if len(start_pre) > 0 and len(stop_pre) > 0:
                # Check if final Pre stage will last longer than the data
                if start_pre[-1] > full_ts.shape[0] * TR:
                    start_pre = start_pre[:-1]
                else:
                    stop_pre = np.append(stop_pre, start_pre[-1] + TRIAL_DUR)

                while len(stop_pre) > 0 and stop_pre[-1] > full_ts.shape[0] * TR:
                    start_pre, stop_pre = start_pre[:-1], stop_pre[:-1]

                # --- NEW: Filter baselines to only include those > 10 seconds ---
                if len(start_pre) > 0:
                    durations = stop_pre - start_pre
                    valid_mask = durations >= 10.0 # Keep only windows 10s or longer

                    start_pre = start_pre[valid_mask]
                    stop_pre = stop_pre[valid_mask]
                # ----------------------------------------------------------------

                if len(start_pre) > 0:
                    pre_idx_window = np.stack([np.ceil(start_pre/TR), np.floor(stop_pre/TR)], axis=1)
                    pre_voi = get_indices_from_vol_range(pre_idx_window, full_ts.shape[0])

                    if len(pre_voi) > 5:
                        slice_and_save(full_ts, pre_voi, 'pre')

            # Cleanup
            del img, conf_mat, full_ts, func_img_sliced
            gc.collect()

    # -------------------------------------------------------------------------
    # PART C: RESTING STATE
    # -------------------------------------------------------------------------
    for ses_label in sessions:
        gc.collect()

        # --- HIGH VISIBILITY HEADER ---
        print("   ------------------------------------------------")
        print(f"   >>> TARGET: {ses_label} | Resting State")

        rs_img_files = [f for f in all_func if ses_label in f and 'task-RS' in f]
        rs_conf_files = [f for f in all_confounds if ses_label in f and 'task-RS' in f]

        rest_save_path = os.path.join(sub_out, ses_label, f'{ses_label}_rest_scheafer_0.2FDNaN.npy')
        # Check output existence
        if os.path.exists(rest_save_path):
            print(f"  -> Skipping {ses_label} rest_save_path (Exists)")
            continue

        if rs_img_files and rs_conf_files:
            # Load Confounds & FD
            rs_conf_df = pd.read_csv(rs_conf_files[0], sep='\t')
            rs_FD = rs_conf_df['framewise_displacement'].values[DUMMY_SCANS:]
            rs_FD = np.nan_to_num(rs_FD, nan=0.0)

            # --- QC METRICS ---
            total_vols_rs = len(rs_FD)
            bad_vol_indices_rs = np.where(rs_FD > FD_THRESHOLD)[0]
            bad_vols_count_rs = len(bad_vol_indices_rs)

            print(f"  -> Processing Rest: {ses_label}")

            # Load Image (Float32)
            rs_img = nimg.load_img(rs_img_files[0]).slicer[:,:,:,DUMMY_SCANS:]
            rs_conf_mat = extract_confounds(rs_conf_files[0], target_confounds)
            rs_conf_mat = rs_conf_mat[DUMMY_SCANS:, :]

            # 1. Extract EVERYTHING (Now includes high/low pass filtering too!)
            rest_ts = masker.fit_transform(rs_img, confounds=rs_conf_mat)

            # 2. Overwrite bad rows with NaN
            if bad_vols_count_rs > 0:
                rest_ts[bad_vol_indices_rs, :] = np.nan

            np.save(rest_save_path, rest_ts)

            del rs_img, rest_ts, rs_conf_mat
            gc.collect()

print("\n--- Pipeline Complete ---")
