"""Select and crop the Pretrial epochs shared by AECc and ciPLV."""

import numpy as np

EEG_SAMPLE_RATE = 250
PRETRIAL_SECONDS = 8
PRETRIAL_SAMPLES = EEG_SAMPLE_RATE * PRETRIAL_SECONDS


def prepare_pretrial(epochs):
    """Return the final 8 seconds of retained epochs and rejection counts."""
    eligible = [epoch for epoch in epochs if epoch.shape[-1] >= PRETRIAL_SAMPLES]
    if not eligible:
        return None, 0, 0

    peak_to_peak = np.stack([np.ptp(epoch, axis=1) for epoch in eligible])
    threshold = peak_to_peak.mean() + 3 * peak_to_peak.std()
    retained = [
        epoch for epoch, keep in zip(eligible, peak_to_peak.max(axis=1) < threshold)
        if keep
    ]
    if not retained:
        return None, len(eligible), 0

    cropped = np.stack([
        epoch[:, -PRETRIAL_SAMPLES:] - epoch.mean(axis=1, keepdims=True)
        for epoch in retained
    ])
    original_samples = sum(epoch.shape[-1] for epoch in retained)
    return cropped, len(eligible), original_samples
