%% CONNECT LAB - PILL COORDINATES PIPELINE (MAIN SCRIPT)
% Logic: Jonathan Wirsich | Original Batches: Thomas Alderson
% Pipeline Integration: Suhnyoung Jun (Aug 2024)
% Windows Adaptation & Refactoring: Zexin (Karwai) Zheng (Feb 2026)
% --------------------------------------------------------------
clearvars -except usable_subjects; clc; % Keep usable_subjects if it exists

%% 1. CONFIGURATION & SETUP
% --------------------------------------------------------------
% Load paths and settings
config_file = fullfile(getenv('TFS_ROOT'),'Brainstorm','config','connectlab_setting.mat');

if exist(config_file, 'file')
    load(config_file);
    % Backward compatibility for older scripts
    if exist('path_db', 'var'), path_brainstorm_db = path_db; end
else
    error('Configuration file not found at: %s', config_file);
end

% Define Tasks and Sessions
task = 'RS';
sessions = {'ses-02', 'ses-03'};

% Define Sub-Scripts (Paths)
script_step1_nifti   = fullfile(fileparts(mfilename('fullpath')), 'connectlab_pill_coordinates_1.m');
script_step2_bst     = fullfile(fileparts(mfilename('fullpath')), 'connectlab_pill_coordinates_2.m');
path_usable_list_xls = fullfile(path_work_dir, 'usable_EEG_task_subj.xlsx');

%% 2. CHECK SUBJECT FILTER
% --------------------------------------------------------------
% Logic: Use existing list if available, otherwise load from Excel.
if exist('usable_subjects', 'var') && ~isempty(usable_subjects)
    fprintf('>> Using existing subject list from workspace (%d subjects).\n', length(usable_subjects));
    
elseif exist(path_usable_list_xls, 'file')
    fprintf('>> Loading subject filter from Excel: %s\n', path_usable_list_xls);
    raw_list = readcell(path_usable_list_xls);
    
    % Handle Header
    if ~startsWith(string(raw_list{1,1}), ["sub", "tfs"], 'IgnoreCase', true)
        raw_list = raw_list(2:end, 1);
    else
        raw_list = raw_list(:, 1);
    end
    
    % Standardize
    usable_subjects = replace(string(raw_list), ["tfs_", "tfs-"], "sub-");
    fprintf('>> Filter loaded: %d subjects selected.\n', length(usable_subjects));
else
    usable_subjects = {};
    warning('>> No filter found. Processing ALL subjects.');
end

%% STEP 1: DICOM TO NIFTI CONVERSION
% --------------------------------------------------------------
fprintf('\n--- STEP 1: DICOM to NIfTI Conversion ---\n');

for subj_idx = 1:size(subject_info.eeg, 1)
    subject = subject_info.eeg{subj_idx,1};
    
    % Apply Filter
    if ~isempty(usable_subjects) && ~ismember(subject, usable_subjects), continue; end

    for sess = 1:length(sessions)
        eeg_session = sessions{sess};
        
        % Check if NIfTI already exists
        nifti_dir = fullfile(path_scout_nifti, subject, eeg_session);
        nifti_files = dir(fullfile(nifti_dir, '*.nii'));
        
        if isempty(nifti_files)
            fprintf('>> Converting: %s - %s\n', subject, eeg_session);
            
            % Ensure 'path_current' exists for legacy scripts
            if ~exist('path_current', 'var'), path_current = path_work_dir; end
            
            % Run conversion logic
            if exist(script_step1_nifti, 'file')
                run(script_step1_nifti);
                cd(path_work_dir); % Return to root
            else
                warning('Script not found: %s', script_step1_nifti);
            end
        end
    end
end

%% STEP 2: BRAINSTORM PROCESSING
% --------------------------------------------------------------
fprintf('\n--- STEP 2: Brainstorm Processing ---\n');

% Initialize Brainstorm
if exist(path_brainstorm, 'dir')
    addpath(path_brainstorm);
    if ~brainstorm('status'), brainstorm; end
end

for sess = 1:length(sessions)
    eeg_session = sessions{sess};
    pill_protocol_name = ['pill_' task '_' eeg_session];
    
    % 1. Set Active Protocol
    protocol_idx = bst_get('Protocol', pill_protocol_name);
    if isempty(protocol_idx) || protocol_idx < 0
        fprintf('>> Protocol "%s" not found. Check GUI.\n', pill_protocol_name);
        continue;
    end
    gui_brainstorm('SetCurrentProtocol', protocol_idx);
    
    % 2. Process Subjects
    for subj_idx = 1:size(subject_info.eeg, 1)
        subject = subject_info.eeg{subj_idx,1};
        
        % Apply Filter
        if ~isempty(usable_subjects) && ~ismember(subject, usable_subjects), continue; end
        
        % Verification Paths
        scout_nifti_path = fullfile(path_scout_nifti, subject, eeg_session);
        scout_files      = dir(fullfile(scout_nifti_path, '*.nii'));
        subj_db_path     = fullfile(path_db, pill_protocol_name, 'anat', subject);
        
        % Process only if NIfTI exists and not yet in DB
        if ~isempty(scout_files) && ~exist(subj_db_path, 'dir')
            fprintf('>> Processing in Brainstorm: %s (%s)\n', subject, eeg_session);
            if exist(script_step2_bst, 'file')
                run(script_step2_bst);
            end
        end
    end
end

%% STEP 3: MANUAL INSTRUCTIONS
% --------------------------------------------------------------
% 1. Open Brainstorm GUI.
% 2. Right-click "subjectimage..._spm_reslice" -> "Edit MRI".
% 3. Set "NAS", "LPA", "RPA" on the vitamin pills. Click "Save".
% --------------------------------------------------------------

%% STEP 4: EXPORT PILL COORDINATES
% --------------------------------------------------------------
fprintf('\n--- STEP 4: Exporting Coordinates ---\n');

for sess = 1:length(sessions)
    eeg_session = sessions{sess};
    pill_protocol_name = ['pill_' task '_' eeg_session];
    
    % Initialize Data Table
    coord_data = {'subject_id', 'NAS_x', 'NAS_y', 'NAS_z', 'LPA_x', 'LPA_y', 'LPA_z', 'RPA_x', 'RPA_y', 'RPA_z'};
    row_count = 1;
    
    for subj_idx = 1:size(subject_info.eeg, 1)
        subject = subject_info.eeg{subj_idx,1};
        
        % Apply Filter
        if ~isempty(usable_subjects) && ~ismember(subject, usable_subjects), continue; end
        
        % Locate Anatomy File
        anat_folder = fullfile(path_db, pill_protocol_name, 'anat', subject);
        scout_imported = dir(fullfile(anat_folder, 'subjectimage*_spm_reslice.mat'));
        
        if ~isempty(scout_imported)
            % Load Coordinates
            scan_file = fullfile(anat_folder, scout_imported(1).name);
            data = load(scan_file, 'SCS');
            SCS = data.SCS;
            
            if isfield(SCS, 'NAS') && ~isempty(SCS.NAS)
                row_count = row_count + 1;
                coord_data{row_count, 1} = subject;
                
                % Force row vectors [1x3] for correct concatenation
                nas = reshape(SCS.NAS, 1, 3);
                lpa = reshape(SCS.LPA, 1, 3);
                rpa = reshape(SCS.RPA, 1, 3);
                
                coord_data(row_count, 2:10) = num2cell([nas, lpa, rpa]); 
            else
                fprintf('>> Warning: Fiducials missing for %s\n', subject);
            end
            clear SCS data
        end
    end
    
    % Save Results
    if row_count > 1
        xlsx_file = fullfile(path_pillcoords, [pill_protocol_name '.xlsx']);
        writecell(coord_data, xlsx_file, "Sheet", pill_protocol_name);
        
        mat_file = fullfile(path_pillcoords, [pill_protocol_name '_sj.mat']);
        save(mat_file, 'coord_data');
        
        fprintf('>> Saved %s coordinates to: %s\n', pill_protocol_name, xlsx_file);
    else
        fprintf('>> No coordinates found to export for %s.\n', pill_protocol_name);
    end
end
fprintf('--- Pipeline Finished ---\n');
