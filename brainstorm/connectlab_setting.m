%% BRAINSTORM CONFIGURATION & DIRECTORY SETTINGS
% Originally: Suhnyoung Jun | Refined: Zexin Zheng
% Last Updated: Feb 2026
% -------------------------------------------------------------------------
clear; clc;

%% 1. ROOT & TOOLBOX PATHS
path_share_root = getenv('TFS_ROOT');
assert(isfolder(path_share_root) && isfolder(getenv('BRAINSTORM_HOME')), 'Set TFS_ROOT and BRAINSTORM_HOME');
path_user_root = path_share_root;
path_work_dir = fullfile(path_share_root, 'Brainstorm');
path_tfs = fullfile(path_share_root, 'raw');

% Toolbox Path (Matches your path_brainstorm variable)
path_brainstorm = getenv('BRAINSTORM_HOME');
path_config        = fullfile(path_work_dir, 'config');

%% 2. DATA & PROCESSING DIRECTORIES
% Exact names as seen in your Workspace screenshot
path_db            = fullfile(path_work_dir, 'brainstorm_db');
path_results       = fullfile(path_work_dir, 'brainstorm_results');
path_eeg = fullfile(path_tfs,'Cleaned_EEG_BIDS','Bad_marked');
path_mri           = fullfile(path_tfs, 'fmriprep_test');
path_freesurfer    = fullfile(path_mri, 'sourcedata', 'freesurfer');
path_pillcoords    = fullfile(path_work_dir, 'pill_coordinates_review');
path_scout_nifti   = fullfile(path_tfs, 'scout_niftii');

% Create directories if they don't exist
dirs_to_check = {path_db, path_results, path_pillcoords, path_config};
for i = 1:length(dirs_to_check)
    if ~exist(dirs_to_check{i}, 'dir'), mkdir(dirs_to_check{i}); end
end

%% 3. USABLE SUBJECT LIST FILTER
% Define the path to your Excel filter file
path_usable_list   = fullfile(path_work_dir, 'usable_EEG_task_subj.xlsx');

% You can also manually add IDs here if you want to override the Excel file later
manual_usable_list = {}; 

%% 4. SUBJECT INFORMATION & SESSION MAPPING
% Load participants CSV
FID = fullfile(path_tfs, 'TFS_participants.csv');
if exist(FID, 'file')
    raw_csv = readcell(FID);
    subject_info.raw = raw_csv(3:end, 1:3); % subjectid, sex, age
    % Standardize IDs to 'sub-XXX'
    subject_info.raw(:, 1) = replace(subject_info.raw(:, 1), {'tfs_', 'tfs-'}, 'sub-');
else
    error('Participants CSV not found at: %s', FID);
end

% Initialize session containers
subject_info.eeg = {};
subject_info.mri = {};
ct = 0;

for subj = 1:size(subject_info.raw, 1)
    current_sub = subject_info.raw{subj,1};
    sub_path_eeg = fullfile(path_eeg, current_sub);
    sub_path_mri = fullfile(path_mri, current_sub);
    
    % Check if subject exists in EEG directory
    if exist(sub_path_eeg, 'dir')
        eeg_sessions = {dir(fullfile(sub_path_eeg, 'ses*')).name}; 
        mri_sessions = {dir(fullfile(sub_path_mri, 'ses*')).name}; 
        
        for s = 1:length(mri_sessions)
            % Confirm anatomy exists for this session
            if exist(fullfile(sub_path_mri, mri_sessions{s}, 'anat'), 'dir')
                ct = ct + 1;
                subject_info.eeg{ct,1} = current_sub;
                % Map sessions
                subject_info.eeg(ct, 2:1+length(eeg_sessions)) = eeg_sessions;
                subject_info.mri{ct,1} = current_sub;
                subject_info.mri{ct,2} = mri_sessions{s};
                break 
            end
        end
    end
end

%% 5. SAVE CONFIGURATION
save_file = fullfile(path_config, 'connectlab_setting.mat');
save(save_file);
fprintf('>> Settings saved to: %s\n', save_file);

% Clean up temporary variables
clear ct subj s current_sub sub_path_eeg sub_path_mri dirs_to_check raw_csv
