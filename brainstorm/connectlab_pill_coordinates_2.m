%% --------------------------------------------------------------
%% CONNECT LAB - IMPORT ANATOMY & SCOUT (Sub-script)
%% Original: Thomas Alderson | Update: Suhnyoung Jun
%% Windows Adaptation: Zexin (Karwai) Zheng (Feb 2026)
%% --------------------------------------------------------------

% Dependency Check: Ensure variables from the main script exist
if ~exist('subject', 'var') || ~exist('eeg_session', 'var')
    error('Variables "subject" and "eeg_session" are missing. Do not run this script directly; run the Main Pipeline script.');
end

%% 1. CREATE NEW SUBJECT IN BRAINSTORM
% Add subject to the current protocol (DefaultAnat=No, DefaultChannel=No)
fprintf('Creating subject in Brainstorm: %s\n', subject);
db_add_subject(subject, [], 0, 0);

% Retrieve the newly created subject index and structure
[sSubject, iSubject] = bst_get('Subject', subject);

%% 2. IMPORT FREESURFER T1
% Construct path to FreeSurfer T1.mgz
% Windows Path: ...\freesurfer\sub-XXX\mri\T1.mgz
fs_anat_file = fullfile(path_freesurfer, subject, 'mri', 'T1.mgz');

if exist(fs_anat_file, 'file')
    fprintf('Importing FreeSurfer T1: %s\n', fs_anat_file);
    
    % Import using custom function 'import_mri_sj'
    % Note: Ensure 'import_mri_sj.m' is in your MATLAB path
    [BstMriFile, sMri, Messages] = import_mri_sj(iSubject, fs_anat_file, 'ALL', 0, 1, [], []);
else
    error('FreeSurfer T1 file not found at: %s', fs_anat_file);
end

%% 3. IMPORT SCOUT IMAGE (NIFTI)
% Construct path to Scout NIfTI file
scout_folder = fullfile(path_scout_nifti, subject, eeg_session);
scout_files_found = dir(fullfile(scout_folder, '*.nii'));

if ~isempty(scout_files_found)
    % Use the first NIfTI file found
    scout_file_path = fullfile(scout_files_found(1).folder, scout_files_found(1).name);
    
    fprintf('Importing Scout Image: %s\n', scout_file_path);
    
    % Import using custom function 'import_mri_sj' (Register and Reslice: YES)
    [BstMriFile_Scout, sMri_Scout, Messages] = import_mri_sj(iSubject, scout_file_path, 'Nifti1', 0, 1, [], []);
else
    error('No Scout NIfTI file found in: %s', scout_folder);
end

%% 4. SET SCOUT AS DEFAULT ANATOMY
% Refresh subject structure from database
[sSubject, iSubject] = bst_get('Subject', subject);

% Logic: If T1 is currently at index 1 (Default), swap it so Scout becomes Default.
% This assumes 'import_mri_sj' adds the new Scout image to the end of the list.
if length(sSubject.Anatomy) >= 2
    % Check if the first image is T1 (ignoring case)
    first_anat_comment = sSubject.Anatomy(1).Comment;
    
    if strcmpi(first_anat_comment, 'T1') || contains(first_anat_comment, 'T1', 'IgnoreCase', true)
        fprintf('Setting Scout image as default anatomy...\n');
        
        % Swap first and second anatomy
        % Index 2 (Scout) moves to 1; Index 1 (T1) moves to 2
        sSubject.Anatomy = sSubject.Anatomy([2, 1]);
        
        % Explicitly set index 1 as default
        sSubject.iAnatomy = 1;
        
        % Save changes to database
        bst_set('Subject', iSubject, sSubject);
        
        % Refresh Brainstorm GUI to reflect changes
        panel_protocols('UpdateNode', 'Subject', iSubject);
    end
end

% Cleanup temporary variables
clear fs_anat_file scout_folder scout_files_found scout_file_path BstMriFile sMri Messages sSubject iSubject
