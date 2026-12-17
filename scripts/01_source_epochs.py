from settings import input_path, base_mount, private_list
import mne
import os
import numpy as np
import csv
import re
import warnings
import scipy.io as sio
from scipy.io import loadmat
from pathlib import Path
# Silence MNE Info logs
mne.set_log_level('WARNING')

# Ignore RuntimeWarnings specifically about MNE naming conventions
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*does not conform to MNE naming conventions.*")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="mne")

# --- CONFIGURATION ---

PROTOCOL_PATH  = input_path("Brainstorm_scout_exports", "Brainstorm/brainstorm_results")
BEH_FILES_PATH = base_mount / "raw/tfs_fMRI_behav_raw/Sub_behav"
RAW_PATH       = base_mount / "raw/Cleaned_EEG_BIDS"
OUT_PATH       = base_mount / "Concatenated_SourceEEG"

# HRF settings
DURATION_SEC = 17
SFREQ = 250  # Target sampling frequency
EPOCH_SAMPLES = DURATION_SEC * SFREQ

# Subjects to process
session_path = PROTOCOL_PATH / "tfs_rest_ses-02"
Exclude_sub = private_list("exclude_source")
SUBJECTS = [d.name for d in session_path.iterdir() if d.is_dir() and "sub-" in d.name and d.name not in Exclude_sub]
SUBJECTS.sort()
SESSIONS = ['ses-02', 'ses-03']
drop_runs = []

def is_already_processed(sub, sess, state_type):
    """
    Checks if the expected output files for a subject and session already exist.
    """
    sub_out_path = OUT_PATH / sub

    if state_type == "task":
        # Check for the primary task output files
        visual_file = sub_out_path / f"{sub}_{sess}_visual.npy"
        arrow_file = sub_out_path / f"{sub}_{sess}_arrow.npy"
        # We rely on visual and arrow files as indicators of completion
        return visual_file.exists() and arrow_file.exists()

    elif state_type == "rest":
        # Check for the resting state output file
        rest_file = sub_out_path / f"{sub}_{sess}_rest.npy"
        return rest_file.exists()

    return False

def process_task_state():
    for ses_idx, sess in enumerate(SESSIONS, start=2):
        # Find directories containing 'run' and the specific session
        all_dirs = os.listdir(PROTOCOL_PATH)
        source_sess_dirs = sorted([d for d in all_dirs if 'run' in d and sess in d])

        for sub in SUBJECTS:
            # --- SKIP CHECK ---
            if is_already_processed(sub, sess, "task"):
                print(f"--- Skipping {sub} | {sess} (Task State) - Already processed ---")
                continue

            print(f"--- Processing {sub} | {sess} ---")

            # --- 1. Initialize dropped run counter for this subject/session ---
            dropped_run_count = 0

            # Locate cleaned FIF files
            subj_raw_path = RAW_PATH / sub
            fif_files = sorted(list(subj_raw_path.rglob("[!.]*_clean.fif")))
            # Filter for 'Run' in filename
            fif_files = [f for f in fif_files if 'run' in f.name.lower()]
            fif_files.sort()

            # Slice FIF files based on session (Assumes 3 runs per session)
            current_fif_files = [s for s in fif_files if sess in str(s)]

            visual_epoch_ls = []
            arrow_epoch_ls = []
            pre_task_epoch_ls = []

            for run_idx, sub_sess_dir in enumerate(source_sess_dirs):
                file_path = PROTOCOL_PATH / sub_sess_dir / sub
                source_files = list(file_path.glob("[!.]*desikan_scouts.mat"))

                if not source_files:
                    continue

                print(f"Loading Source: {source_files[0].name}")
                mat_data = loadmat(source_files[0])
                source_activity = mat_data['Value']

                # Load Behavioral Data
                sub_beh_path = BEH_FILES_PATH / sub / f"ses-{ses_idx:02d}"
                beh_pattern = f"*Run{run_idx + 1}_Results.mat"
                beh_files = [p for p in sub_beh_path.glob(beh_pattern) if not p.name.startswith('.')]

                if not beh_files:
                    print(f"Warning: No behavior file for {sub} Run {run_idx+1}")
                    continue

                beh_info = sio.loadmat(beh_files[0])['subjectData']

                # --- SUGGESTION 4 FIX: Match run numbers explicitly ---
                run_match = re.search(r'run[-_]?(\d+)', sub_sess_dir.lower())
                if not run_match:
                    print(f"Warning: Could not identify run number from directory {sub_sess_dir}")
                    continue

                expected_run = run_match.group(1)

                # Find the corresponding FIF file for this specific run
                matching_fif = [f for f in current_fif_files if f"run-{expected_run}" in f.name.lower() or f"run{expected_run}" in f.name.lower() or f"run-0{expected_run}" in f.name.lower()]

                if not matching_fif:
                    print(f"Discarding {sub} Run {expected_run}: Missing corresponding FIF file.")
                    drop_runs.append(f"MISSING_FIF: {sub} {sess} Run {expected_run}")
                    dropped_run_count += 1
                    continue

                # Load and Preprocess EEG (for triggers only)
                try:
                    raw = mne.io.read_raw_fif(matching_fif[0], preload=True).resample(SFREQ)
                    events, event_id = mne.events_from_annotations(raw)

                    # --- NEW MARKER CHECK START ---
                    if "Stimulus/S 32" not in event_id:
                        print(f"Discarding {sub} Run {run_idx+1}: No 'Stimulus/S 32' marker found.")
                        drop_runs.append(f"MISSING_MARKER: {sub} {sess} Run {run_idx+1}")
                        dropped_run_count += 1
                        continue

                    # --- NEW MARKER CHECK END ---
                    task_event_code = event_id["Stimulus/S 32"]
                    target_events = mne.pick_events(events, include=task_event_code)

                    # Drop last redundant event if necessary
                    target_events = target_events[:-1, :]
                except Exception as e:
                    print(f"Error loading FIF for {sub}: {e}")
                    # Ensure errors also count toward dropping the subject's session
                    dropped_run_count += 1
                    continue

                # Align behavior and EEG events
                while target_events.shape[0] != beh_info.shape[0]:
                    diff = target_events.shape[0] - beh_info.shape[0]
                    if diff > 0:
                        target_events = target_events[:-diff]
                    else:
                        beh_info = beh_info[:diff]

                # Check for temporal alignment (Lag)
                lags = (target_events[:, 0] / SFREQ) - beh_info[:, 2]

                bad_trials_mask = np.abs(lags) > 1.5
                if np.sum(bad_trials_mask) > 2:
                    print(f"Discarding {sub} Run {run_idx+1}: Too many lags.")
                    drop_runs.append(str(file_path))

                    # --- 2. Increment drop counter ---
                    dropped_run_count += 1
                    continue

                pre_starts_all = target_events[:-1, 0] + EPOCH_SAMPLES
                pre_ends_all = target_events[1:, 0]

                valid_gaps_mask = ~bad_trials_mask[:-1]

                pre_starts = pre_starts_all[valid_gaps_mask]
                pre_ends = pre_ends_all[valid_gaps_mask]

                # Cleaned events (Filter out bad lags)
                target_events = target_events[~bad_trials_mask]
                beh_info = beh_info[~bad_trials_mask]

                # Identify Trial Types
                # Visual: 3,4,5; Arrow: 6,7 (Only where response exists)
                is_visual = np.isin(beh_info[:, 1], [3, 4, 5]) & (beh_info[:, 5] != 0)
                is_arrow = np.isin(beh_info[:, 1], [6, 7]) & (beh_info[:, 5] != 0)

                face_events = target_events[is_visual]
                arrow_events = target_events[is_arrow]

                # Ensure epochs don't exceed source data length
                max_samples = source_activity.shape[1]
                face_events = face_events[face_events[:, 0] + EPOCH_SAMPLES <= max_samples]
                arrow_events = arrow_events[arrow_events[:, 0] + EPOCH_SAMPLES <= max_samples]

                # Extract Task Epochs
                for start in face_events[:, 0]:
                    visual_epoch_ls.append(source_activity[:, start : start + EPOCH_SAMPLES])

                for start in arrow_events[:, 0]:
                    arrow_epoch_ls.append(source_activity[:, start : start + EPOCH_SAMPLES])

                for s, e in zip(pre_starts, pre_ends):
                    if e > s:
                        chunk = source_activity[:, s:e]
                        pre_task_epoch_ls.append(chunk)

            # --- 3. Check drop count and decide whether to save ---
            # If more than 1 run was dropped, we discard the whole subject for this session
            if dropped_run_count > 1:
                print(f"!!! CRITICAL SKIP: {sub} in {sess} has {dropped_run_count} dropped runs (Threshold: >1). Skipping save.")
                drop_runs.append(f"WHOLE_SESSION_SKIPPED: {sub} {sess}")
                continue

            # Save Results for Subject
            sub_out_path = OUT_PATH / sub
            sub_out_path.mkdir(parents=True, exist_ok=True)

            # Save visual and arrow epochs
            np.save(sub_out_path / f"{sub}_{sess}_visual.npy", np.array(visual_epoch_ls))
            np.save(sub_out_path / f"{sub}_{sess}_arrow.npy", np.array(arrow_epoch_ls))

            # Save Pre-Task epochs
            if len(pre_task_epoch_ls) > 0:
                pretask_container = np.empty(len(pre_task_epoch_ls), dtype=object)
                for i, trial_data in enumerate(pre_task_epoch_ls):
                    pretask_container[i] = trial_data
                np.save(sub_out_path / f"{sub}_{sess}_pretask.npy", pretask_container)
            else:
                print(f"Warning: No pre-task epochs extracted for {sub} {sess}")

def process_resting_state():
    source_raw_rs = sorted([d for d in os.listdir(PROTOCOL_PATH) if 'rest' in d])

    for sub in SUBJECTS:
        for sess_dir, sess_name in zip(source_raw_rs, SESSIONS):

            # --- NEW: CHECK IF CORRESPONDING TASK WAS SKIPPED ---
            if f"WHOLE_SESSION_SKIPPED: {sub} {sess_name}" in drop_runs:
                print(f"!!! CRITICAL SKIP: {sub} | {sess_name} (Resting State) - Task state had too many dropped runs. Skipping.")
                continue

            # --- SKIP CHECK ---
            if is_already_processed(sub, sess_name, "rest"):
                print(f"--- Skipping {sub} | {sess_name} (Resting State) - Already processed ---")
                continue

            mat_dir = PROTOCOL_PATH / sess_dir / sub
            mat_files = list(mat_dir.glob("[!.]*desikan_scouts.mat"))

            if not mat_files:
                continue

            print(f"Processing Resting State: {sub} | {sess_name}")
            source_activity = loadmat(mat_files[0])['Value']

            # Segment into fixed lengths
            total_len = source_activity.shape[1]
            num_epochs = total_len // EPOCH_SAMPLES
            rs_trimmed = source_activity[:, :num_epochs * EPOCH_SAMPLES]
            rs_epochs = np.split(rs_trimmed, num_epochs, axis=1)

            out_file = OUT_PATH / sub / f"{sub}_{sess_name}_rest.npy"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(out_file, np.array(rs_epochs))

if __name__ == "__main__":
    process_task_state()
    process_resting_state()

    # Save drop logs to CSV
    csv_path = OUT_PATH / "drop_trail.csv"
    with open(csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Drop_Log_Details"])  # Adding a header row
        for drop_event in drop_runs:
            writer.writerow([drop_event])

    print(f"Processing Complete. Drop log saved to {csv_path}")
