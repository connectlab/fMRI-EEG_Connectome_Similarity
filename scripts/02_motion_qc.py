#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Neuroimaging Motion Analytics: FD Statistics & Volume Integrity
Features: Run-Level & Session-Level Aggregations, TR Scrubbing Counts, ANOVA
*UPDATED: Subject Exclusion based on Session-Averaged Raw FD > 0.3*
"""

from settings import input_path, base_mount, private_list
import os
import glob
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.stats as stats
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# =============================================================================
# 1. CONFIGURATION
# =============================================================================


paths = {
    "fmriprep": os.path.join(base_mount, "raw/fmriprep_test"),
    "output":    os.path.join(base_mount, "fMRI"),
    "behavior":  os.path.join(base_mount, "raw/tfs_fMRI_behav_raw/Sub_behav"),
    "SUBLIST":   str(input_path("Brainstorm_scout_exports", "Brainstorm/brainstorm_results") / "tfs_rest_ses-03")
}

TR, TRIAL_DUR, DUMMY_SCANS = 0.5, 17.0, 3

EXPECTED_VOLS_TASK = 2256 # Total volumes expected before dummy scan removal (Task)
EXPECTED_VOLS_REST = 1205

# --- ANALYTIC PARAMETERS ---
FD_THRESH = 0.2          # Censoring threshold for FD percentages & Scrubbing
PRE_TRIAL_MIN_DUR = 10.0 # Minimum duration (in seconds) to include a pre-trial stage

# NEW EXCLUSION THRESHOLD: Drop subject if ANY session's averaged Raw FD > 0.3
EXCLUSION_MEAN_FD = 0.3

# =============================================================================
# 2. HELPER FUNCTIONS
# =============================================================================

def get_fd_stats(fd_slice, threshold):
    """Calculates Raw Mean FD, Scrubbed Mean FD, % scrubbed, and TR counts."""
    if fd_slice is None or len(fd_slice) == 0:
        return [np.nan, np.nan, np.nan, 0, 0]

    mean_fd_raw = np.mean(fd_slice)

    # --- SCRUBBING LOGIC ---
    valid_fd = fd_slice[fd_slice <= threshold]
    mean_fd_scrubbed = np.mean(valid_fd) if len(valid_fd) > 0 else np.nan

    # Calculate TRs before and after scrubbing
    total_trs = len(fd_slice)
    kept_trs = len(valid_fd)
    p_thresh = ((total_trs - kept_trs) / total_trs) * 100 if total_trs > 0 else np.nan

    return [mean_fd_raw, mean_fd_scrubbed, p_thresh, total_trs, kept_trs]

def get_indices(vol_range, max_vols):
    indices = []
    for start, stop in vol_range:
        if stop <= max_vols:
            indices.extend(range(int(start), int(stop)))
    return list(map(int, indices))

# =============================================================================
# 3. PROCESSING LOOP
# =============================================================================
exclude = private_list("exclude_fd")
subjects = sorted([i[-3:] for i in os.listdir(paths["SUBLIST"]) if 'sub' in i and i not in exclude])
motion_summary = []
missing_vol_log = []
error_log = []

thresh_key = f'Perc>{FD_THRESH}'

print(f"Starting Analytics for {len(subjects)} subjects...")
print(f"FD Scrubbing Threshold set to: {FD_THRESH}mm")
print(f"Exclusion Threshold: Session Raw Mean FD > {EXCLUSION_MEAN_FD}mm")
print("-" * 80)

for sub_id in subjects:
    sub_str = f"{int(sub_id):03d}"
    sessions = ['ses-02', 'ses-03']
    sub_fmriprep = os.path.join(paths["fmriprep"], f"sub-{sub_str}")
    sub_beh = os.path.join(paths["behavior"], f"sub-{sub_str}")

    all_confounds = glob.glob(f"{sub_fmriprep}/**/*desc-confounds_timeseries.tsv", recursive=True)

    for ses_label in sessions:

        # ---------------------------------------------------------------------
        # A. TASK RUNS (Runs 1-3)
        # ---------------------------------------------------------------------
        for run in range(1, 4):
            run_id = f"sub-{sub_str} | {ses_label} | Run-{run}"
            c_files = [f for f in all_confounds if ses_label in f and f"run{run}" in f.lower() and 'task-RS' not in f]

            if not c_files:
                print(f"Skipped:   {run_id} (TSV not found)")
                continue

            try:
                conf_df = pd.read_csv(c_files[0], sep='\t')
                raw_vol_count = len(conf_df)

                if raw_vol_count != EXPECTED_VOLS_TASK:
                    missing_vol_log.append({
                        'Subject': sub_str, 'Session': ses_label, 'Run': f'Run{run}',
                        'Actual_Vols': raw_vol_count, 'Missing': EXPECTED_VOLS_TASK - raw_vol_count
                    })
                    vol_status = f"TRUNCATED ({raw_vol_count}/{EXPECTED_VOLS_TASK})"
                else:
                    vol_status = "COMPLETE"

                full_FD = conf_df['framewise_displacement'].fillna(0).values[DUMMY_SCANS:]
                max_vols = len(full_FD)

                beh_pattern = os.path.join(sub_beh, ses_label, f'*Run{run}_Results.mat')
                beh_files = glob.glob(beh_pattern) or glob.glob(os.path.join(sub_beh, 'B' if '02' in ses_label else 'C', f'*Run{run}_Results.mat'))

                if not beh_files:
                    error_log.append(f"{run_id}: Behavior missing")
                    continue

                beh_info = sio.loadmat(beh_files[0])['subjectData']
                vis_mask = np.isin(beh_info[:, 1], [3, 4, 5]) & (beh_info[:, 5] != 0)
                arr_mask = np.isin(beh_info[:, 1], [6, 7]) & (beh_info[:, 5] != 0)

                vis_win = np.stack([np.ceil(beh_info[vis_mask, 2]/TR), np.ceil(beh_info[vis_mask, 2]/TR)+(TRIAL_DUR/TR)], axis=1)
                arr_win = np.stack([np.ceil(beh_info[arr_mask, 2]/TR), np.ceil(beh_info[arr_mask, 2]/TR)+(TRIAL_DUR/TR)], axis=1)
                start_pre = beh_info[:, 2] + TRIAL_DUR
                stop_pre = np.append(beh_info[1:, 2], (beh_info[-1, 2] + TRIAL_DUR + 5))
                pre_durations = stop_pre - start_pre
                valid_pre_mask = pre_durations > PRE_TRIAL_MIN_DUR
                pre_win = np.stack([np.ceil(start_pre[valid_pre_mask]/TR), np.floor(stop_pre[valid_pre_mask]/TR)], axis=1)

                v_stats = get_fd_stats(full_FD[get_indices(vis_win, max_vols)], FD_THRESH)
                a_stats = get_fd_stats(full_FD[get_indices(arr_win, max_vols)], FD_THRESH)
                p_stats = get_fd_stats(full_FD[get_indices(pre_win, max_vols)], FD_THRESH)
                run_stats = get_fd_stats(full_FD, FD_THRESH)

                motion_summary.append({
                    'Subject': sub_str, 'Session': ses_label, 'Run': f'Run{run}', 'Status': vol_status,
                    'Run_TRs_Total': run_stats[3], 'Run_TRs_Kept': run_stats[4],

                    # Overall Run Data
                    'Run_MeanFD_Raw': run_stats[0], 'Run_MeanFD_Scrubbed': run_stats[1], f'Run_{thresh_key}': run_stats[2],

                    # Specific Conditions (Task Run)
                    'Task_MeanFD_Raw': run_stats[0], 'Task_MeanFD_Scrubbed': run_stats[1], f'Task_{thresh_key}': run_stats[2],
                    'Vis_MeanFD_Raw':  v_stats[0],   'Vis_MeanFD_Scrubbed':  v_stats[1],   f'Vis_{thresh_key}':  v_stats[2],
                    'Arr_MeanFD_Raw':  a_stats[0],   'Arr_MeanFD_Scrubbed':  a_stats[1],   f'Arr_{thresh_key}':  a_stats[2],
                    'Pre_MeanFD_Raw':  p_stats[0],   'Pre_MeanFD_Scrubbed':  p_stats[1],   f'Pre_{thresh_key}':  p_stats[2],

                    # Not a Rest Run
                    'Rest_MeanFD_Raw': np.nan, 'Rest_MeanFD_Scrubbed': np.nan, f'Rest_{thresh_key}': np.nan
                })
                print(f"Success:   {run_id} | {vol_status} | TRs Kept: {run_stats[4]}/{run_stats[3]}")

            except Exception as e:
                error_log.append(f"{run_id}: {str(e)}")

        # ---------------------------------------------------------------------
        # B. RESTING STATE RUN
        # ---------------------------------------------------------------------
        rs_id = f"sub-{sub_str} | {ses_label} | Rest"
        rs_c_files = [f for f in all_confounds if ses_label in f and 'task-RS' in f]

        if not rs_c_files:
            print(f"Skipped:   {rs_id} (TSV not found)")
        else:
            try:
                rs_df = pd.read_csv(rs_c_files[0], sep='\t')
                rs_vols = len(rs_df)

                if rs_vols != EXPECTED_VOLS_REST:
                    missing_vol_log.append({
                        'Subject': sub_str, 'Session': ses_label, 'Run': 'Rest',
                        'Actual_Vols': rs_vols, 'Missing': EXPECTED_VOLS_REST - rs_vols
                    })
                    rs_status = f"TRUNCATED ({rs_vols}/{EXPECTED_VOLS_REST})"
                else:
                    rs_status = "COMPLETE"

                rs_FD = rs_df['framewise_displacement'].fillna(0).values[DUMMY_SCANS:]
                rest_stats = get_fd_stats(rs_FD, FD_THRESH)

                motion_summary.append({
                    'Subject': sub_str, 'Session': ses_label, 'Run': 'Rest', 'Status': rs_status,
                    'Run_TRs_Total': rest_stats[3], 'Run_TRs_Kept': rest_stats[4],

                    # Overall Run Data
                    'Run_MeanFD_Raw': rest_stats[0], 'Run_MeanFD_Scrubbed': rest_stats[1], f'Run_{thresh_key}': rest_stats[2],

                    # Not a Task Run
                    'Task_MeanFD_Raw': np.nan, 'Task_MeanFD_Scrubbed': np.nan, f'Task_{thresh_key}': np.nan,
                    'Vis_MeanFD_Raw':  np.nan, 'Vis_MeanFD_Scrubbed':  np.nan, f'Vis_{thresh_key}':  np.nan,
                    'Arr_MeanFD_Raw':  np.nan, 'Arr_MeanFD_Scrubbed':  np.nan, f'Arr_{thresh_key}':  np.nan,
                    'Pre_MeanFD_Raw':  np.nan, 'Pre_MeanFD_Scrubbed':  np.nan, f'Pre_{thresh_key}':  np.nan,

                    # Specific Condition (Rest Run)
                    'Rest_MeanFD_Raw': rest_stats[0],'Rest_MeanFD_Scrubbed': rest_stats[1],f'Rest_{thresh_key}': rest_stats[2]
                })
                print(f"Success:   {rs_id} | {rs_status} | TRs Kept: {rest_stats[4]}/{rest_stats[3]}")
            except Exception as e:
                error_log.append(f"{rs_id}: {str(e)}")


# =============================================================================
# 4. AGGREGATION & DATA SAVING
# =============================================================================
print("\n" + "="*80)
print("Saving Data and Computing Session Averages...")

os.makedirs(paths["output"], exist_ok=True)

# 1. Convert to DataFrame and Save Run-Level Data
df_runs = pd.DataFrame(motion_summary)
run_summary_file = os.path.join(paths["output"], "FD_Stats_RunLevel.csv")
df_runs.to_csv(run_summary_file, index=False)

# Save Missing Volume Log
df_miss = pd.DataFrame(missing_vol_log)
if not df_miss.empty:
    df_miss.to_csv(os.path.join(paths["output"], "Missing_Volume_Log.csv"), index=False)

# 2. Define Aggregation Logic for Session-Level Data
agg_logic = {
    # Sum up TRs across the whole session
    'Run_TRs_Total': 'sum',
    'Run_TRs_Kept': 'sum',

    # Average the Overall Session metrics
    'Run_MeanFD_Raw': 'mean',
    'Run_MeanFD_Scrubbed': 'mean',
    f'Run_{thresh_key}': 'mean',

    # Average Condition Specific metrics (NaNs are ignored by default)
    'Task_MeanFD_Raw': 'mean', 'Task_MeanFD_Scrubbed': 'mean', f'Task_{thresh_key}': 'mean',
    'Vis_MeanFD_Raw':  'mean', 'Vis_MeanFD_Scrubbed':  'mean', f'Vis_{thresh_key}':  'mean',
    'Arr_MeanFD_Raw':  'mean', 'Arr_MeanFD_Scrubbed':  'mean', f'Arr_{thresh_key}':  'mean',
    'Pre_MeanFD_Raw':  'mean', 'Pre_MeanFD_Scrubbed':  'mean', f'Pre_{thresh_key}':  'mean',
    'Rest_MeanFD_Raw': 'mean', 'Rest_MeanFD_Scrubbed': 'mean', f'Rest_{thresh_key}': 'mean'
}

# 3. Create Session Data
df_session = df_runs.groupby(['Subject', 'Session']).agg(agg_logic).reset_index()

# 4. Rename Columns Cleanly to indicate Session vs Run
df_session.rename(columns={
    'Run_TRs_Total': 'Session_TRs_Total',
    'Run_TRs_Kept': 'Session_TRs_Kept',
    'Run_MeanFD_Raw': 'Session_Overall_MeanFD_Raw',
    'Run_MeanFD_Scrubbed': 'Session_Overall_MeanFD_Scrubbed',
    f'Run_{thresh_key}': f'Session_Overall_{thresh_key}'
}, inplace=True)

# Save All Sessions (Uncleaned)
df_session.to_csv(os.path.join(paths["output"], 'FD_Stats_SessionLevel_All.csv'), index=False)

# -----------------------------------------------------------------------------
# 5. NEW EXCLUSION PIPELINE (Drop if ANY Session_Overall_MeanFD_Raw > 0.3)
# -----------------------------------------------------------------------------
# Find subjects who have at least one session where the overall raw Mean FD exceeds the threshold
bad_sessions_df = df_session[df_session['Session_Overall_MeanFD_Raw'] > EXCLUSION_MEAN_FD]
bad_subjects = bad_sessions_df['Subject'].unique()

print(f"\nExcluded Subjects (Due to Session Raw Mean FD > {EXCLUSION_MEAN_FD}):")
if len(bad_subjects) > 0:
    for sub in sorted(bad_subjects):
        # Find which session triggered the drop to log it nicely
        trigger_sess = bad_sessions_df[bad_sessions_df['Subject'] == sub]
        log_str = [f"{row['Session']} ({row['Session_Overall_MeanFD_Raw']:.3f})" for _, row in trigger_sess.iterrows()]
        print(f"  - sub-{int(sub):03d} -> Exceeded in: {', '.join(log_str)}")
else:
    print("  - None")

# Create clean dataset by removing bad subjects
df_session_clean = df_session[~df_session['Subject'].isin(bad_subjects)].sort_values(by=['Subject', 'Session'])
df_session_clean.to_csv(os.path.join(paths["output"], 'FD_Stats_SessionLevel_Cleaned.csv'), index=False)

valid_ids = sorted([s for s in df_runs['Subject'].unique() if s not in bad_subjects])
subjects_final = [f"sub-{int(s):03d}" for s in valid_ids]

print("\n" + "="*80)
print(f"--- Final Cleaned Subject List (N={len(subjects_final)}) ---")
print(subjects_final)

# =============================================================================
# 6. STATISTICAL TESTING (ANOVA)
# =============================================================================
print("\n" + "="*80)
print("ANOVA: SCRUBBED MEAN FD ACROSS CONDITIONS (CLEANED DATA)")
print("="*80)

# Group by subject to get one value per subject for ANOVA
subject_level_means = df_session_clean.groupby('Subject')[
    ['Session_Overall_MeanFD_Scrubbed', 'Vis_MeanFD_Scrubbed', 'Arr_MeanFD_Scrubbed',
     'Pre_MeanFD_Scrubbed', 'Rest_MeanFD_Scrubbed', 'Session_TRs_Kept', 'Session_TRs_Total']
].mean().dropna()

if len(subject_level_means) > 0:
    f_stat, p_val = stats.f_oneway(
        subject_level_means['Vis_MeanFD_Scrubbed'],
        subject_level_means['Arr_MeanFD_Scrubbed'],
        subject_level_means['Pre_MeanFD_Scrubbed'],
        subject_level_means['Rest_MeanFD_Scrubbed']
    )

    N = len(subject_level_means)
    print(f"Groups: Visual (N={N}), Arrival (N={N}), Pre-Trial (N={N}), Rest (N={N})")
    print(f"---")
    print(f"Grand Session Overall Scrubbed FD: {subject_level_means['Session_Overall_MeanFD_Scrubbed'].mean():.4f} ± {subject_level_means['Session_Overall_MeanFD_Scrubbed'].std():.4f}")

    avg_total_trs = subject_level_means['Session_TRs_Total'].mean()
    avg_kept_trs = subject_level_means['Session_TRs_Kept'].mean()
    print(f"Avg TRs Retained per Session:      {avg_kept_trs:.1f} / {avg_total_trs:.1f} ({avg_kept_trs/avg_total_trs*100:.1f}%)")
    print(f"---")
    print(f"Visual Scrubbed Mean:              {subject_level_means['Vis_MeanFD_Scrubbed'].mean():.4f} ± {subject_level_means['Vis_MeanFD_Scrubbed'].std():.4f}")
    print(f"Arrival Scrubbed Mean:             {subject_level_means['Arr_MeanFD_Scrubbed'].mean():.4f} ± {subject_level_means['Arr_MeanFD_Scrubbed'].std():.4f}")
    print(f"Pre-Trial Scrubbed Mean:           {subject_level_means['Pre_MeanFD_Scrubbed'].mean():.4f} ± {subject_level_means['Pre_MeanFD_Scrubbed'].std():.4f}")
    print(f"Rest Scrubbed Mean:                {subject_level_means['Rest_MeanFD_Scrubbed'].mean():.4f} ± {subject_level_means['Rest_MeanFD_Scrubbed'].std():.4f}")
    print("-" * 40)
    print(f"F-Statistic: {f_stat:.4f} | P-Value: {p_val:.4e}")
else:
    print("Not enough valid data to run ANOVA.")
