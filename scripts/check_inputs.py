"""Validate inputs for the FC workflow and optionally check the private bundle hashes."""

import argparse
import csv
import hashlib
from itertools import product

from settings import base_mount, input_path, source_eeg_dir


def check_hashes():
    manifest = base_mount / "inputs_sha256.tsv"
    count = 0
    for line in manifest.read_text().splitlines():
        expected, relative = line.split("\t", 1)
        path = (base_mount / relative).resolve()
        if base_mount not in path.parents:
            raise ValueError(f"Invalid path in manifest: {relative}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch: {relative}")
        count += 1
    print(f"{count} file hashes verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hashes", action="store_true", help="Verify inputs_sha256.tsv")
    args = parser.parse_args()
    fd_path = base_mount / "fMRI/FD_Stats_SessionLevel_Cleaned.csv"
    with fd_path.open(newline="") as stream:
        participants = sorted({int(row["Subject"]) for row in csv.DictReader(stream)})
    if not participants:
        raise ValueError("No participants in the cleaned FD table")
    fmri = input_path("fMRI_timeseries", "fMRI")

    missing = []
    for participant, session in product(participants, ("ses-02", "ses-03")):
        subject = f"sub-{participant:03d}"
        for context in ("arrow", "pretask", "rest", "visual"):
            epoch = source_eeg_dir / subject / f"{subject}_{session}_{context}.npy"
            if not epoch.is_file():
                missing.append(epoch)
        for context in ("arrow", "pre", "rest", "visual"):
            directory = fmri / subject / session
            if not any(directory.glob(f"[!.]*{context}_scheafer_0.2FDNaN.npy")):
                missing.append(directory / f"*{context}_scheafer_0.2FDNaN.npy")

    for name in ("PANAS.csv", "Aux_cap_coor_deviation.npy", "impedance.npy"):
        path = base_mount / "covariates" / name
        if not path.is_file():
            missing.append(path)
    if missing:
        raise FileNotFoundError("\n".join(map(str, missing)))
    print(f"EEG, fMRI and covariate inputs found for {len(participants)} participants.")
    if args.hashes:
        check_hashes()


if __name__ == "__main__":
    main()
