# Functional Connectome Similarity Across Neural Timescales

Analysis code for *Shared and Distinct Influences of Individuality, Task Context, and Day-to-Day State Across Neural Timescales*. The study used concurrent EEG–fMRI from 43 participants across four cognitive contexts and two sessions. The analyses compare fMRI functional connectomes with EEG amplitude-envelope correlation (AECc) and corrected imaginary phase-locking value (ciPLV) across five frequency bands.

## Data access

The study is associated with the [NIMH Data Archive record](https://doi.org/10.15154/DWBJ-8074). Consult the record for data access and file availability. The GitHub repository contains analysis code and atlas resources. The workflow expects study inputs in a separate data directory and writes the figures and tables there.

Place the prepared inputs in `local_data/` at the repository root, or set `TFS_ROOT` to an existing data directory. Use the following layout:

| Path relative to the data directory | Input |
| --- | --- |
| `inputs/Concatenated_SourceEEG/` | Source-reconstructed regional EEG epochs organized by participant |
| `inputs/fMRI_timeseries/` | Schaefer-400 regional fMRI time series organized by participant and session, with censored volumes represented by NaN |
| `fMRI/FD_Stats_SessionLevel_Cleaned.csv` | Participant inclusion and session-level framewise displacement |
| `covariates/` | `Aux_cap_coor_deviation.npy`, `impedance.npy`, and `PANAS.csv` for the supplementary analyses |
| `config/matrix_ids.txt` | Nine distinct numeric participant IDs, one per line, in the order used for the supplementary similarity matrices |

The file and folder naming checks are in [check_inputs.py](scripts/check_inputs.py). Load participant data only from a trusted source.

## Reproduce the analysis

Run the following commands from the repository root using Python 3.12. Dependencies are listed in [requirements.txt](requirements.txt). The validated FC environment used Nilearn 0.11.1, MNE 1.9.0, and mne-connectivity 0.7.0.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Set this only if the inputs are outside the default local_data directory.
# export TFS_ROOT="/path/to/study-data"

python scripts/check_inputs.py
python scripts/run_analysis.py fc similarity figures tables supplement-matrices
```

The [runner](scripts/run_analysis.py) also accepts individual stages. Start with `similarity` if you already have connectivity matrices. Use `figures tables` if you already have the similarity estimates and accompanying input files. The `supplement-matrices` stage uses the connectivity matrices and selected participant list.

The workflow saves connectivity matrices under `FC results/New_Code/`, statistics and tables under `Stat/New_Code/`, and plots under `Plot/New_Code/` within the data directory. Git ignores the default `local_data/` directory.

## Figures and tables

| Paper item | Scripts | Output |
| --- | --- | --- |
| Fig. 4 | 07, 15 | fMRI similarity waterfall and paired comparisons |
| Fig. 5 | 08–09, 16 | EEG similarity waterfall panels and paired comparisons |
| Fig. 6 and Appendix 1 | 17 | Cross-timescale comparison figure and statistics, including comparisons between EEG bands |
| Fig. 7 and Appendix 2 table 1 | 10–12, 18–20, 29 | Cortical-system comparison plots and statistics |
| Fig. 8 | 13–14, 21, 27 | Combined context-specific figure with 95% confidence intervals, paired and one-sample tests, and corrected ANOVA |
| Fig. 4 supplement 1 | 22, 25 | fMRI similarity matrix and category means |
| Fig. 5 supplements 1–3 | 23–25 | AECc and ciPLV similarity matrices and category means |
| Appendix 2 tables 2–4 | 28 | Correlations with electrode displacement, impedance, head motion, and affect |

Figs. 1–3 and the cortical illustration in Fig. 7A are manuscript schematics. Scripts 17 and 21 generate the combined Figs. 6 and 8. The remaining multicomponent figures are assembled from the exported panels.

## Optional upstream steps

Scripts 01–03 cover EEG epoch extraction, motion QC, and fMRI regional time-series extraction using the study's preprocessing and behavioral inputs. The MATLAB scripts in [brainstorm/](brainstorm/) support EEG source reconstruction. Script 26 extracts electrode covariates from the upstream records. [score_panas.R](scripts/score_panas.R) scores the affect questionnaire using R with `readxl`, `dplyr`, and `tidyr`. The main workflow above starts with prepared inputs.

## Citation and attribution

If you use this workflow, cite the study named above and the [NIMH Data Archive record](https://doi.org/10.15154/DWBJ-8074) as applicable. [SOURCES.tsv](SOURCES.tsv) records source-script provenance. The modified Brainstorm helper retains its original copyright and GPL notice. See [brainstorm/COPYING](brainstorm/COPYING) for the license text.
