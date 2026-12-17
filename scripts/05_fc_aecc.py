#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Important Note: The output here is not arctanh-ed.
"""
from settings import base_mount, resources, source_eeg_dir, eeg_fc_root
import numpy as np
import pandas as pd
from pathlib import Path
from eeg_pretrial import EEG_SAMPLE_RATE, PRETRIAL_SAMPLES, prepare_pretrial
import mne
from mne.filter import filter_data
from mne_connectivity import envelope_correlation
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, message="There were no Annotations stored")

# %% 1. SETUP PATHS

fd_free_subject_CSV = base_mount / "fMRI/FD_Stats_SessionLevel_Cleaned.csv"
analysis_output_dir = eeg_fc_root / "Amp"
analysis_output_dir.mkdir(parents=True, exist_ok=True)

# %% 2. PARAMETERS
tasks = ['rest', 'arrow', 'visual']
sessions = ['ses-02', 'ses-03']
sfreq = EEG_SAMPLE_RATE
N_JOBS = 4

freq_bands = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta": (12.0, 30.0),
    "narrow gamma": (35.0, 45.0),
    "gamma": (30.0, 60.0)
}

ch_names_path = resources / "roi_order.txt"
roi_names = ch_names_path.read_text().splitlines()

if fd_free_subject_CSV.exists():
    valid_ids = sorted(pd.read_csv(fd_free_subject_CSV)['Subject'].unique())
    subjects = [f"sub-{int(str(s).replace('sub-', '')):03d}" for s in valid_ids]
else:
    subjects = []

eeg_subject = [p.name for p in source_eeg_dir.iterdir() if p.is_dir() and 'sub' in p.name and len(list(p.glob("[!.]*.npy"))) == 8]
common_subjects = sorted(list(set(subjects) & set(eeg_subject)))
drop_report = []
print(f"Processing {len(common_subjects)} common subjects.")

# %% 3. MAIN LOOP (Fixed-Length Epochs)
print("\n--- Starting Main Tasks Loop ---")
for sess in sessions:
    for task in tasks:
        for sub in common_subjects:
            output_dir = analysis_output_dir / sub
            output_dir.mkdir(parents=True, exist_ok=True)

            source_path = source_eeg_dir / sub
            epoch_files = list(source_path.glob(f'[!.]*{sess}_{task}.npy'))
            if not epoch_files: continue

            print(f"Processing: {sub} | {sess} | {task}")

            epochs_data = np.load(epoch_files[0])
            n_epochs, n_channels, n_samples_per_epoch = epochs_data.shape
            total_samples_orig = n_epochs * n_samples_per_epoch

            info = mne.create_info(ch_names=roi_names, sfreq=sfreq, ch_types='eeg')
            mne_epochs = mne.EpochsArray(epochs_data, info, tmin=0, verbose=False)

            # Rejection
            ptp_vals = np.ptp(mne_epochs.get_data(copy=False), axis=2)
            thresh = np.mean(ptp_vals) + (3 * np.std(ptp_vals))
            mne_epochs.drop_bad(reject=dict(eeg=thresh), verbose=False)

            n_final = len(mne_epochs)
            rem_samples = n_final * n_samples_per_epoch

            drop_report.append({
                'Subject': sub, 'Session': sess, 'Task': task,
                'Total_Epochs': n_epochs, 'Remaining_Epochs': n_final,
                'Total_Samples': total_samples_orig, 'Remaining_Samples': rem_samples,
                'Percent_Samples_Dropped': round((1 - rem_samples/total_samples_orig)*100, 2) if total_samples_orig > 0 else 0,
                'Note': ""
            })

            if n_final == 0: continue

            for name, (fmin, fmax) in freq_bands.items():
                epochs_band = mne_epochs.copy().filter(l_freq=fmin, h_freq=fmax, pad='edge', n_jobs=N_JOBS, verbose=False)
                conn_obj = envelope_correlation(epochs_band, orthogonalize='pairwise', verbose=False)
                corr_matrix = conn_obj.combine().get_data(output="dense")

                mat = np.squeeze(corr_matrix)
                lower_tri = np.tril(mat, -1)
                full_mat = lower_tri + lower_tri.T
                np.save(output_dir / f"{sess}_{task}_{name}_corrected.npy", full_mat)

# %% 4. PRE-TASK LOOP (Cropped)
print("\n--- Starting Amplitude Pre-Task Loop (Cropping) ---")

for sess in sessions:
    for sub in common_subjects:
        output_dir = analysis_output_dir / sub
        output_dir.mkdir(parents=True, exist_ok=True)

        epoch_files = list((source_eeg_dir / sub).glob(f'[!.]*{sess}_pretask.npy'))
        if not epoch_files: continue

        loaded_data = np.load(epoch_files[0], allow_pickle=True)
        all_trials = [t.astype(np.float64) for t in loaded_data]
        total_samples_orig = sum(t.shape[-1] for t in all_trials)

        cropped_data, n_eligible, retained_samples = prepare_pretrial(all_trials)
        if cropped_data is None:
            continue
        n_final = len(cropped_data)
        final_samples_used = n_final * PRETRIAL_SAMPLES
        samples_removed = retained_samples - final_samples_used

        drop_report.append({
            'Subject': sub, 'Session': sess, 'Task': 'pretask',
            'Total_Epochs': len(all_trials), 'Remaining_Epochs': n_final,
            'Total_Samples': total_samples_orig, 'Remaining_Samples': final_samples_used,
            'Percent_Samples_Dropped': round((1 - final_samples_used/total_samples_orig)*100, 2) if total_samples_orig > 0 else 0,
            'Note': f"Short: {len(all_trials)-n_eligible}, Amp: {n_eligible-n_final}, Cropped: {samples_removed} leading samples"
        })

        print(f"Processing {sub} pretask: {n_final} trials (Cropped {samples_removed} leading samples)...")

        for name, (fmin, fmax) in freq_bands.items():
            # Apply filter using N_JOBS for speed parity
            filtered_data = filter_data(cropped_data, sfreq, l_freq=fmin, h_freq=fmax, pad='reflect_limited', n_jobs=N_JOBS, verbose=False)

            conn_obj = envelope_correlation(filtered_data, orthogonalize='pairwise', verbose=False)
            corr_matrix = conn_obj.combine().get_data(output="dense")

            mat = np.squeeze(corr_matrix)
            lower_tri = np.tril(mat, -1)
            full_mat = lower_tri + lower_tri.T
            np.save(output_dir / f"{sess}_pretask_{name}_corrected.npy", full_mat)

# %% 5. SAVE REPORT
if drop_report:
    report_df = pd.DataFrame(drop_report)
    report_df.to_csv(analysis_output_dir / "amp_sample_drop_report.csv", index=False)

    condition_summary = report_df.groupby(['Session', 'Task']).agg({
        'Total_Samples': 'sum',
        'Remaining_Samples': 'sum'
    }).reset_index()

    condition_summary['Percent_Samples_Dropped'] = round((1 - condition_summary['Remaining_Samples'] / condition_summary['Total_Samples']) * 100, 2)
    condition_summary = condition_summary.sort_values(by=['Session', 'Task'])

    excel_path = analysis_output_dir / "amp_sample_drop_report_with_summary.xlsx"
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        report_df.to_excel(writer, sheet_name='Subject_Level_Details', index=False)
        condition_summary.to_excel(writer, sheet_name='Condition_Summary', index=False)

    print("\n--- AMPLITUDE REPORTS SAVED ---")
