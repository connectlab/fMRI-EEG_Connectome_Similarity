#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from settings import input_path, base_mount, source_eeg_dir
import glob
import numpy as np
import pandas as pd
from pathlib import Path
from nilearn.connectome import ConnectivityMeasure

# =============================================================================
# 1. PATH CONFIGURATION
# =============================================================================
data_dir = input_path("fMRI_timeseries", "fMRI")
cleaned_csv = base_mount / "fMRI/FD_Stats_SessionLevel_Cleaned.csv"
eeg_sub = source_eeg_dir

analysis_output_dir = base_mount / "FC results/New_Code/fMRI"
analysis_output_dir.mkdir(parents=True, exist_ok=True)

# =============================================================================
# 2. LOAD SUBJECT LIST
# =============================================================================
subjects = []

if data_dir.exists() and cleaned_csv.exists():
    # 1. Get subjects from disk (subfolders containing 'sub')
    folder_subjects = [f.name for f in data_dir.iterdir() if f.is_dir() and 'sub' in f.name]

    # 2. Get subjects from the cleaned CSV
    df_clean = pd.read_csv(cleaned_csv)
    valid_ids = df_clean['Subject'].unique()
    # Assuming the CSV has integer IDs like 1, 2, 3 that need to map to 'sub-XXX'
    csv_subjects = [f"sub-{int(s):03d}" for s in valid_ids]
    eeg_subjects = [p.name for p in eeg_sub.iterdir() if p.is_dir() and "sub" in p.name]

    # 3. Find the intersection using Python sets
    subjects = sorted(list(set(folder_subjects).intersection(csv_subjects).intersection(eeg_subjects)))

    print(f"Data directory: {data_dir}")
    print(f"Results will be saved to: {analysis_output_dir}\n")
    print(f"Subjects found on disk: {len(folder_subjects)}")
    print(f"Subjects found in CSV: {len(csv_subjects)}")
    print(f"Total subjects for analysis (Intersection): {len(subjects)}\n")

else:
    print(f"Error: Make sure both the data directory ({data_dir}) and the CSV ({cleaned_csv}) exist.")

# =============================================================================
# 3. FC ANALYSIS CONFIGURATION
# =============================================================================
tasks = ['rest', 'pre', 'arrow', 'visual']
sessions = ['ses-02', 'ses-03']

# We can turn standardize back on here, as it will now process run-by-run safely
correlation_measure = ConnectivityMeasure(kind='correlation', standardize='zscore_sample')

# =============================================================================
# 4. PROCESSING LOOP
# =============================================================================
for sub in subjects:
    for sess in sessions:
        for task in tasks:

            glob_pattern = str(data_dir / sub / sess / f"*{task}_scheafer_0.2FDNaN*")
            run_files = sorted(glob.glob(glob_pattern))

            if not run_files:
                continue

            print(f"-> Processing {sub} | {sess} | {task} ({len(run_files)} runs found)")

            run_z_matrices = []

            # Process Each Run Independently
            for run_file in run_files:
                run_ts = np.load(run_file)

                # Remove scrubbed volumes (NaNs)
                clean_run_ts = run_ts[~np.isnan(run_ts).any(axis=1)]

                # Minimum volume check (Ensure enough data remains in THIS run)
                if clean_run_ts.shape[0] > 10:

                    # 1. Calculate Correlation for this specific run
                    corr_matrix = correlation_measure.fit_transform([clean_run_ts])[0]
                    np.fill_diagonal(corr_matrix, 0)

                    # 2. Fisher's Z-transform THIS run
                    # We MUST transform to Z before averaging, as Pearson's r is not additive
                    corr_matrix = np.clip(corr_matrix, -0.9999, 0.9999)
                    z_matrix = np.arctanh(corr_matrix)

                    run_z_matrices.append(z_matrix)

            if not run_z_matrices:
                print(f"   [WARN] Skipping {sub}_{sess}_{task}: No valid data across all runs.")
                continue

            # =================================================================
            # 5. AVERAGE ACROSS RUNS & SAVE
            # =================================================================
            # Average the Z-transformed matrices across all valid runs
            mean_z_matrix = np.mean(run_z_matrices, axis=0)
            print(f"   Averaged {len(run_z_matrices)} runs into final FC matrix.")

            out_put_path = analysis_output_dir / sub
            out_put_path.mkdir(parents=True, exist_ok=True)

            # Update naming convention to reflect the averaging
            save_path = out_put_path / f"{sub}_{sess}_{task}_concatenated_FC.npy"
            np.save(save_path, mean_z_matrix)

print("\n=== FC Pipeline Complete ===")
