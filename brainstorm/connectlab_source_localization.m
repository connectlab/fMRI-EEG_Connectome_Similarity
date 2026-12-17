%% BRAINSTORM AUTOMATED PIPELINE CONTROLLER
% Originally: J. Wirsich, T. Alderson | Modified & Integrated: Suhnyoung Jun, Zexin Zheng
% Last Updated: Feb 2026
% -------------------------------------------------------------------------
clear; clc;

% 1. Load configuration and paths
% This file defines path_brainstorm, path_db, path_usable_list, subject_info, etc.
config_path = fullfile(getenv('TFS_ROOT'),'Brainstorm','config','connectlab_setting.mat');
if exist(config_path, 'file')
    load(config_path);
else
    error('Configuration file not found at: %s', config_path);
end

% 2. Setup Brainstorm environment
addpath(path_brainstorm);
brainstorm

% 3. Configuration & Subject Filtering
tasks = {"run1", "run2", "run3", "rest"};
sessions = {'ses-02', 'ses-03'};
usable_subjects = {};

% LOAD USABLE SUBJECT LIST (FILTER)
if exist(path_usable_list, 'file')
    fprintf('>> Loading usable subject list: %s\n', path_usable_list);
    raw_list = readcell(path_usable_list);
    
    % Extract IDs from Column 1 and handle header
    if ~startsWith(string(raw_list{1,1}), ["sub", "tfs"], 'IgnoreCase', true)
        raw_list = raw_list(2:end, 1);
    else
        raw_list = raw_list(:, 1);
    end
    
    % Standardize format: convert 'tfs_' or 'tfs-' to 'sub-' to match your data
    usable_subjects = replace(string(raw_list), ["tfs_", "tfs-"], "sub-");
    fprintf('>> Found %d usable subjects.\n', length(usable_subjects));
else
    warning('Usable subject Excel file not found! Processing ALL subjects in subject_info.');
end

%% MAIN PROCESSING LOOP
% -------------------------------------------------------------------------
for task_idx = 1:length(tasks)
    task = char(tasks{task_idx});
    
    for sess = 1:length(sessions)
        eeg_session         = sessions{sess};
        protocol_name       = ['tfs_' task '_' eeg_session];
        pill_protocol_name  = ['pill_RS_' eeg_session];
    
        % Get and Set Active Protocol
        protocol_idx = bst_get('Protocol', protocol_name); 
        if isempty(protocol_idx) || protocol_idx == 0
            fprintf('>> Protocol not found: %s. Skipping...\n', protocol_name);
            continue;
        end
        gui_brainstorm('SetCurrentProtocol', protocol_idx);
        
        for subj_idx = 1:size(subject_info.eeg, 1)
            subject = subject_info.eeg{subj_idx,1};

            % --- [FILTER] Check if subject is in the usable list ---
            if ~isempty(usable_subjects) && ~ismember(subject, usable_subjects)
                continue; 
            end

            % --- [PATH CHECK] Locate Vitamin Pill Coordinates ---
            % Using path_db as shown in your Workspace screenshot
            pill_search_path = fullfile(path_db, pill_protocol_name, 'anat', subject);
            pill_files = dir(fullfile(pill_search_path, 'subjectimage*_spm_reslice.mat'));
    
            if isempty(pill_files) 
                fprintf('>> Skipping %s: No pill coordinates found in %s\n', subject, pill_protocol_name);
            elseif exist(fullfile(path_db, protocol_name, 'anat', subject), 'dir') 
                % Anatomy already exists for this subject/protocol
                fprintf('>> Skipping %s: Anatomy already processed.\n', subject);
            else
                % Load coordinates for the worker script
                data = load(fullfile(pill_files(1).folder, pill_files(1).name), 'SCS'); 
                SCS = data.SCS;
                
                if ~isempty(SCS.NAS)
                    fprintf('>> Processing %s for protocol %s...\n', subject, protocol_name);
                    % Executes the worker script in the current workspace
                    run('connectlab_source_localization_1_mri_eeg_process.m');
                end
                clear SCS data
            end
            clear subject pill_files pill_search_path
        end
    end
end

fprintf('>> Pipeline execution finished.\n');
