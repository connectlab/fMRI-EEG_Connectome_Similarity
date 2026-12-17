from settings import base_mount, eeg_fc_root
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, linregress
from pathlib import Path

# =============================================================================
# =============================================================================

BASE_DIR = base_mount

# Shared Input Paths
COORD_FILE = BASE_DIR / "Brainstorm" / "pill_coordinates_review"
IMPEDANCE_DIR = base_mount / "raw/tfs_EEG_raw"

# Shared Output Paths
OUTPUT_DATA_DIR = BASE_DIR / "covariates"
OUTPUT_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Experiment Parameters
SUBJECTS = sorted([f.name for f in (eeg_fc_root / "Amp").iterdir() if f.is_dir() and 'sub' in f.name])
SESSIONS = ['ses-02', 'ses-03']
FREQ_BANDS = ['delta', 'theta', 'alpha', 'beta', 'narrow gamma']

# =============================================================================
# --- 2. DATA EXTRACTION FUNCTIONS (Controls) ---
# =============================================================================

def calculate_coordinate_deviation():
    """Calculates Euclidean distance of EEG cap placement between sessions for specific subjects."""
    print("\n--- Calculating Cap Coordinate Deviations ---")
    session_coords = []

    target_ids = [sub[-3:] for sub in SUBJECTS]

    for sess in SESSIONS:
        file_path = COORD_FILE / f'pill_RS_{sess}.xlsx'
        df = pd.read_excel(file_path)

        df.index = df['subject_id'].astype(str).str[-3:]
        df_ordered = df.reindex(target_ids)

        coords = df_ordered.iloc[:, -9:].to_numpy()
        session_coords.append(coords)

    coord_diff = session_coords[1] - session_coords[0]
    reshaped_diff = coord_diff.reshape(coord_diff.shape[0], -1, 3)
    mean_euclidean_dist = np.sqrt((reshaped_diff**2).sum(axis=2)).mean(axis=1)

    out_path = OUTPUT_DATA_DIR / "Aux_cap_coor_deviation.npy"
    np.save(out_path, mean_euclidean_dist)

    return mean_euclidean_dist

def extract_impedance_from_textfile(filepath):
    """Helper to parse .vhdr files for impedance."""
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    imp_labels, imp_values = [], []
    recording = False
    for line in lines:
        if 'Impedance [kOhm]' in line:
            recording = True
            continue
        if recording:
            match = re.match(r'^([A-Za-z0-9]+):\s+(\d+)', line.strip())
            if match:
                imp_labels.append(match.group(1))
                imp_values.append(int(match.group(2)))
            elif line.strip() == '':
                break
    return {'label': imp_labels, 'imp': imp_values}

def calculate_impedance_difference():
    """Calculates mean impedance change between sessions dynamically matching channels."""
    print("\n--- Calculating Impedance Differences ---")
    dist_subj = []
    exclude = ['IO', 'HEOG', 'Gnd', 'ECG', 'Ref']

    for sub in SUBJECTS:
        run_files = sorted(list((IMPEDANCE_DIR / sub).glob('[!.]*Run*.vhdr')))
        if len(run_files) < 6:
            dist_subj.append(np.nan)
            continue

        first_sess, second_sess = run_files[0:3], run_files[3:6]
        dict_1st = {}
        dict_2nd = {}

        for first, second in zip(first_sess, second_sess):
            imped_1st = extract_impedance_from_textfile(first)
            imped_2nd = extract_impedance_from_textfile(second)

            for label, val in zip(imped_1st['label'], imped_1st['imp']):
                if label not in exclude:
                    dict_1st.setdefault(label, []).append(val)

            for label, val in zip(imped_2nd['label'], imped_2nd['imp']):
                if label not in exclude:
                    dict_2nd.setdefault(label, []).append(val)

        mean_1st = {k: np.mean(v) for k, v in dict_1st.items()}
        mean_2nd = {k: np.mean(v) for k, v in dict_2nd.items()}

        common_labels = set(mean_1st.keys()).intersection(set(mean_2nd.keys()))

        if len(common_labels) > 0:
            common_labels = sorted(list(common_labels))

            vec_1 = np.array([mean_1st[lbl] for lbl in common_labels])
            vec_2 = np.array([mean_2nd[lbl] for lbl in common_labels])

            dist = np.linalg.norm(vec_1 - vec_2)
            dist_subj.append(dist)
        else:
            dist_subj.append(np.nan)

    dist_subj = np.array(dist_subj)
    out_path = OUTPUT_DATA_DIR / "impedance.npy"
    np.save(out_path, dist_subj)
    return dist_subj

# =============================================================================
# --- 3. UNIFIED PLOTTING ENGINE ---
# =============================================================================

if __name__ == "__main__":
    calculate_coordinate_deviation()
    calculate_impedance_difference()
