function [manifestPath, cacheRoot] = resolveAtlasManifest(atlasName, brainglobeDir)
%RESOLVEATLASMANIFEST Find (or download) a BrainGlobe v3 atlas in the local cache.
%   [MANIFESTPATH, CACHEROOT] = RESOLVEATLASMANIFEST(ATLASNAME, BRAINGLOBEDIR)
%   returns the cached manifest.json of the BrainGlobe atlas ATLASNAME (e.g.
%   "allen_mouse_25um") and the cache root it lives in, mirroring
%   brainglobe_atlasapi v3 so MATLAB and Python share one cache:
%
%   1. The BrainGlobe directory is BRAINGLOBEDIR when non-empty, otherwise
%      brainglobe_dir from bg_config.conf (in BRAINGLOBE_CONFIG_DIR or
%      ~/.config/brainglobe), otherwise ~/.brainglobe.
%   2. The default remote is cached in {brainglobe_dir}/brainglobe-atlasapi.
%   3. The newest cached version, atlases/{name}/{X_Y}/manifest.json, is used
%      (as Python does with check_latest=False); if none is cached, the
%      released version is downloaded (downloadBrainglobeAtlas).
%
%   Only the default BrainGlobe remote is supported. See
%   .claude/matlab-port.md.
    if nargin < 2
        brainglobeDir = "";
    end
    atlasName = string(atlasName);
    brainglobeDir = string(brainglobeDir);
    if strlength(brainglobeDir) == 0
        brainglobeDir = iDefaultBrainglobeDir();
    end
    r = brainglobeRemote();
    cacheRoot = string(fullfile(brainglobeDir, r.CacheKey));
    if ~isfolder(cacheRoot)
        mkdir(cacheRoot);
    end
    iCheckRemoteRecord(cacheRoot, r.Remote);

    manifestPath = iNewestCachedManifest(cacheRoot, atlasName);
    if manifestPath == ""
        manifestPath = downloadBrainglobeAtlas(atlasName, cacheRoot);
    end
    iRecordRemote(cacheRoot, r.Remote);
end

function manifestPath = iNewestCachedManifest(cacheRoot, atlasName)
    % Version folders are "3_1"-style; compare them as numeric tuples.
    manifestPath = "";
    atlasDir = fullfile(cacheRoot, "atlases", atlasName);
    if ~isfolder(atlasDir)
        return
    end
    entries = dir(atlasDir);
    best = [];
    for k = 1:numel(entries)
        name = string(entries(k).name);
        if ~entries(k).isdir || isempty(regexp(name, "^\d+([_-]\d+)?$", "once"))
            continue
        end
        candidate = fullfile(atlasDir, name, "manifest.json");
        if ~isfile(candidate)
            continue
        end
        v = double(split(name, ["_", "-"]))';
        if isempty(best) || iVersionGreater(v, best)
            best = v;
            manifestPath = string(candidate);
        end
    end
end

function tf = iVersionGreater(a, b)
    n = max(numel(a), numel(b));
    a(end + 1:n) = -1;   % (3,) sorts before (3, 0), as Python tuples do
    b(end + 1:n) = -1;
    d = find(a ~= b, 1);
    tf = ~isempty(d) && a(d) > b(d);
end

function iCheckRemoteRecord(cacheRoot, remote)
    % Python's check_remote: refuse a cache folder recorded for another remote.
    record = fullfile(cacheRoot, "remote.txt");
    if isfile(record)
        recorded = strtrim(string(fileread(record)));
        if recorded ~= remote
            error("verso:brainglobe:remoteMismatch", ...
                "%s holds atlases from %s, not %s.", cacheRoot, recorded, remote);
        end
    end
end

function iRecordRemote(cacheRoot, remote)
    % Python's record_remote: written once an atlas is in the cache.
    record = fullfile(cacheRoot, "remote.txt");
    if isfile(record)
        return
    end
    fid = fopen(record, "wt");   % text mode: platform line ending, as Python's write_text
    if fid >= 0
        fprintf(fid, "%s\n", remote);
        fclose(fid);
    end
end

function d = iDefaultBrainglobeDir()
    configDir = string(getenv("BRAINGLOBE_CONFIG_DIR"));
    if configDir == ""
        configDir = fullfile(iUserHomeDir(), ".config", "brainglobe");
    end
    confPath = fullfile(configDir, "bg_config.conf");

    d = "";
    if isfile(confPath)
        d = iReadBrainglobeDirFromConf(confPath);
    end
    if d == ""
        d = string(fullfile(iUserHomeDir(), ".brainglobe"));
    end
end

function d = iReadBrainglobeDirFromConf(confPath)
    % Index-based loop (not "for line = lines'") -- splitlines' output
    % orientation should not be relied on for for-loop iteration semantics.
    d = "";
    lines = splitlines(string(fileread(confPath)));
    inSection = false;
    for k = 1:numel(lines)
        t = strtrim(lines(k));
        if startsWith(t, "[")
            inSection = strcmpi(t, "[default_dirs]");
            continue
        end
        if inSection && contains(t, "=")
            parts = split(t, "=");
            key = strtrim(parts(1));
            if strcmpi(key, "brainglobe_dir")
                d = strtrim(strjoin(parts(2:end), "="));
                return
            end
        end
    end
end

function h = iUserHomeDir()
    h = char(java.lang.System.getProperty("user.home"));
end
