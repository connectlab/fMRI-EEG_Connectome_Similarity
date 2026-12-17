%--------------------------------------------------------------
%% Iterate over subjects: Import Anatomical, Generate BEM, and EEG Process
% Upgraded to handle Continuous Raw Links & BAD_ segments safely
%--------------------------------------------------------------

% 1. Define File Paths using Workspace variables
AnatFolder = fullfile(path_freesurfer, subject); 
AnatFile   = fullfile(path_db, protocol_name, 'anat', subject, 'subjectimage_MRI_T1.mat');

% 2. Identify correct EEG file based on Task Keyword
keyword = task;
% Map "rest" to "RS" (standardize keyword)
if strcmpi(keyword, "rest")
    keyword = "RS"; 
end

% STRICTLY allowing only BrainVision files
allowedExts = {'.eeg'}; 

% 3. Search for files
FolderPath = fullfile(path_eeg, subject);
allFiles = dir(fullfile(FolderPath, '**', '*.*')); 
matchingFiles = {};
for i = 1:length(allFiles)
    filename = allFiles(i).name;
    [~, ~, ext] = fileparts(filename);
    
    % --- CHECK 1: Extension ---
    if ~ismember(lower(ext), allowedExts)
        continue; % Skip if extension doesn't match
    end
    
    % --- CHECK 2: Keyword Match ---
    isTaskMatch = contains(filename, keyword, 'IgnoreCase', true);
    
    % Handle "run1" vs "run-01" variation (Only if not RS)
    if ~isTaskMatch && strncmpi(keyword, 'run', 3)
        runNum = regexp(keyword, '\d+', 'match');
        if ~isempty(runNum)
            altKeyword = sprintf('run-%02d', str2double(runNum{1}));
            isTaskMatch = contains(filename, altKeyword, 'IgnoreCase', true);
        end
    end
    
    % --- FINAL: Add to list if it matches the task ---
    if isTaskMatch
        matchingFiles{end+1} = fullfile(allFiles(i).folder, filename);
    end
end

% Select file based on explicit session matching
FuncFile = '';
for k = 1:length(matchingFiles)
    if contains(matchingFiles{k}, eeg_session, 'IgnoreCase', true)
        FuncFile = matchingFiles{k};
        break; 
    end
end

% Check if we successfully found a file
if isempty(FuncFile)
    warning('No matching BrainVision file found for %s, task %s, session %s. Stopping script execution.', subject, task, eeg_session);
    return; % <--- Exits the script immediately
end

% NOTE: Ensure ChannelFile is defined dynamically or correctly hardcoded here
ChannelFile = getenv('TFS_CHANNEL_FILE');


% ==============================================================
% 4. Brainstorm Processing Pipeline
% ==============================================================
bst_report('Start', []);

% --- Import Anatomy ---
sFiles = bst_process('CallProcess', 'process_import_anatomy', [], [], ...
    'subjectname', subject, ...
    'mrifile',     {AnatFolder, 'FreeSurfer'}, ...
    'nvertices',   15000, ...
    'nas',         SCS.NAS, 'lpa', SCS.LPA, 'rpa', SCS.RPA);

% --- Generate BEM ---
bst_process('CallProcess', 'process_generate_bem', [], [], ...
    'subjectname', subject, 'nscalp', 1922, 'nouter', 2562, 'ninner', 2562, 'thickness', 4);

% Hardcoded to BrainVision
fileFormat = 'EEG-BRAINAMP'; 

% --- Import EEG Data (CHANGED TO RAW LINK: Preserves BAD_ annotations) ---
sFiles1 = bst_process('CallProcess', 'process_import_data_raw', [], [], ...
    'subjectname',    subject, ...
    'datafile',       {{FuncFile}, fileFormat}, ...
    'channelalign',   1);

% --- Add EEG Positions (Channel File) ---
sFiles2 = bst_process('CallProcess', 'process_channel_addloc', sFiles1, [], ...
    'channelfile', {ChannelFile, 'BIDS-CAPTRAK-MM'}, ...
    'channelalign', 1, 'mrifile', {AnatFile, 'BST'});

% --- Pre-processing ---
sFiles3 = bst_process('CallProcess', 'process_resample', sFiles1, [], 'freq', 250);
sFiles4 = bst_process('CallProcess', 'process_baseline', sFiles3, [], 'sensortypes', 'EEG', 'method', 'bl');
sFiles5 = bst_process('CallProcess', 'process_detrend',  sFiles4, [], 'sensortypes', 'EEG');

% --- Project electrodes on scalp (CRUCIAL: Fixes alignment issues) ---
sFiles6 = bst_process('CallProcess', 'process_channel_project', sFiles5, []);

% --- Compute Covariances (UPDATED: Using sFiles6) ---
bst_process('CallProcess', 'process_noisecov', sFiles6, [], 'target', 1, 'replacefile', 1); % Noise
bst_process('CallProcess', 'process_noisecov', sFiles6, [], 'target', 2, 'replacefile', 1); % Data

% --- Compute Head Model (UPDATED: Using sFiles6 to ensure electrodes are on the scalp) ---
sFiles10 = bst_process('CallProcess', 'process_headmodel', sFiles6, [], ...
    'Comment',     '', ...
    'sourcespace', 1, ...  % Cortex surface
    'meg',         3, ...  % Overlapping spheres
    'eeg',         3, ...  % OpenMEEG BEM
    'ecog',        2, ...  % OpenMEEG BEM
    'seeg',        2, ...  % OpenMEEG BEM
    'openmeeg',    struct(...
    'BemFiles',     {{}}, ...
    'BemNames',     {{'Scalp', 'Skull', 'Brain'}}, ...
    'BemCond',      [1, 0.0125, 1], ...
    'BemSelect',    [1, 1, 1], ...
    'isAdjoint',    0, ...
    'isAdaptative', 1, ...
    'isSplit',      0, ...
    'SplitLength',  4000), ...
    'channelfile', '');
ReportFile = bst_report('Save', sFiles10);

% --- Compute Sources / Inverse Solution (UPDATED: Using sFiles6 & output=2) ---
sFiles11 = bst_process('CallProcess', 'process_inverse_2018', sFiles6, [], ...
    'output',  1, ...  % FULL RESULTS: Prevents indexing errors when extracting Atlas from Raw Links
    'inverse', struct(...
    'Comment',        'MN: EEG', ...
    'InverseMethod',  'minnorm', ...
    'InverseMeasure', 'amplitude', ...
    'SourceOrient',   {{'fixed'}}, ...
    'Loose',          0.2, ...
    'UseDepth',       1, ...
    'WeightExp',      0.5, ...
    'WeightLimit',    10, ...
    'NoiseMethod',    'diag', ...
    'SnrMethod',      'fixed', ...
    'SnrRms',         1e-06, ...
    'SnrFixed',       3, ...
    'ComputeKernel',  1, ...
    'DataTypes',      {{'EEG'}}));

% Process: Scout time series: [68 scouts]
sFiles12 = bst_process('CallProcess', 'process_extract_scout', sFiles11, [], ...
    'timewindow',     [], ...
    'scouts',         {'Desikan-Killiany', {'bankssts L', 'bankssts R', 'caudalanteriorcingulate L', 'caudalanteriorcingulate R', 'caudalmiddlefrontal L', 'caudalmiddlefrontal R', 'cuneus L', 'cuneus R', 'entorhinal L', 'entorhinal R', 'frontalpole L', 'frontalpole R', 'fusiform L', 'fusiform R', 'inferiorparietal L', 'inferiorparietal R', 'inferiortemporal L', 'inferiortemporal R', 'insula L', 'insula R', 'isthmuscingulate L', 'isthmuscingulate R', 'lateraloccipital L', 'lateraloccipital R', 'lateralorbitofrontal L', 'lateralorbitofrontal R', 'lingual L', 'lingual R', 'medialorbitofrontal L', 'medialorbitofrontal R', 'middletemporal L', 'middletemporal R', 'paracentral L', 'paracentral R', 'parahippocampal L', 'parahippocampal R', 'parsopercularis L', 'parsopercularis R', 'parsorbitalis L', 'parsorbitalis R', 'parstriangularis L', 'parstriangularis R', 'pericalcarine L', 'pericalcarine R', 'postcentral L', 'postcentral R', 'posteriorcingulate L', 'posteriorcingulate R', 'precentral L', 'precentral R', 'precuneus L', 'precuneus R', 'rostralanteriorcingulate L', 'rostralanteriorcingulate R', 'rostralmiddlefrontal L', 'rostralmiddlefrontal R', 'superiorfrontal L', 'superiorfrontal R', 'superiorparietal L', 'superiorparietal R', 'superiortemporal L', 'superiortemporal R', 'supramarginal L', 'supramarginal R', 'temporalpole L', 'temporalpole R', 'transversetemporal L', 'transversetemporal R'}}, ...
    'flatten',        1, ...
    'scoutfunc',      'mean', ...  % Mean
    'pcaedit',        struct(...
         'Method',         'pca', ...
         'Baseline',       [-0.1, 0], ...
         'DataTimeWindow', [0, 1], ...
         'RemoveDcOffset', 'file'), ...
    'isflip',         1, ...
    'isnorm',         0, ...
    'concatenate',    1, ...
    'save',           1, ...
    'addrowcomment',  1, ...
    'addfilecomment', []);


% ==============================================================
% 5. Save Results to path_results
% ==============================================================
ResultDir = fullfile(path_results, protocol_name, subject);
if ~exist(ResultDir, 'dir'), mkdir(ResultDir); end

% Save Brainstorm metadata
save(fullfile(ResultDir, 'sFiles_mri_eeg_process.mat'), 'sFiles*');

% Copy the scout-based result matrix
copyfile(fullfile(path_db, protocol_name, 'data', sFiles12.FileName), ...
         fullfile(ResultDir, ['task_' char(task) '_desikan_scouts.mat']));

% Save and Close Report
ReportFile = bst_report('Save', sFiles12);
bst_report('Open', ReportFile);
