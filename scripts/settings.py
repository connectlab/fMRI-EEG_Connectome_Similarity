"""Configure the study paths, including the Git-ignored local directory."""
import os
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
resources = repo / "resources"
local_data = repo / "local_data"
base_mount = Path(os.environ.get("TFS_ROOT") or local_data).expanduser().resolve()
if not base_mount.is_dir():
    raise ValueError("Set TFS_ROOT to an existing analysis directory, or populate local_data.")
if (base_mount == repo or repo in base_mount.parents) and base_mount != local_data:
    raise ValueError("Use local_data or a working directory outside the repository.")

def input_path(name, fallback):
    """Resolve a staged input or use the regular pipeline path."""
    staged = base_mount / "inputs" / name
    return staged if staged.is_symlink() or staged.exists() else base_mount / fallback


source_eeg_override = os.environ.get("TFS_SOURCE_EEG")
source_eeg_dir = (
    Path(source_eeg_override).expanduser() if source_eeg_override
    else input_path("Concatenated_SourceEEG", "Concatenated_SourceEEG")
)
eeg_fc_root = base_mount / "FC results/New_Code/EEG/Pretrial_Last8s"


def private_list(key, count=None):
    path = base_mount / "config" / (key + ".txt")
    values = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if count and (len(set(values)) != count or len(values) != count):
        raise ValueError(f"{key} requires {count} distinct entries")
    return values
