function manifestPath = downloadBrainglobeAtlas(atlasName, cacheRoot)
%DOWNLOADBRAINGLOBEATLAS Download a BrainGlobe v3 atlas's metadata into the cache.
%   MANIFESTPATH = DOWNLOADBRAINGLOBEATLAS(ATLASNAME, CACHEROOT) mirrors
%   brainglobe_atlasapi v3's BrainGlobeAtlas.download(), file for file, so a
%   cache filled by MATLAB is complete for Python too (and vice versa):
%     1. Resolve the released version from atlases/last_versions.conf.
%     2. Fetch atlases/{name}/{X_Y}/manifest.json.
%     3. Fetch the parts it points to, each only if not already cached:
%        the terminology and coordinate-space folders; the JSON metadata of
%        the annotation, region-mask (plus its annotation_values array) and,
%        for asymmetric atlases, hemisphere stores; the template's JSON
%        metadata; and any additional references' template metadata.
%   Volume chunks are not downloaded here: like Python, they are fetched
%   per resolution level on first use (fetchZarrLevel). If any step fails the
%   manifest is deleted, so the next attempt retries instead of finding a
%   half-downloaded atlas. CACHEROOT is {brainglobe_dir}/brainglobe-atlasapi.
%   See .claude/matlab-port.md.
    atlasName = string(atlasName);
    version = iReleasedVersion(atlasName);
    folder = replace(version, ".", "_");
    key = "atlases/" + atlasName + "/" + folder + "/manifest.json";
    manifestPath = string(fullfile(cacheRoot, key));

    fprintf("Downloading %s atlas v%s manifest...\n", atlasName, version);
    s3Download(key, manifestPath);
    try
        meta = jsondecode(fileread(manifestPath));
        if ~isfield(meta, "annotation_set")
            error("verso:brainglobe:unsupportedManifest", ...
                "%s is not a BrainGlobe atlas manifest this port can read.", manifestPath);
        end
        annSet = meta.annotation_set;

        iFetchFolder(cacheRoot, iLoc(annSet.terminology), "terminology metadata");
        iFetchFolder(cacheRoot, iLoc(meta.coordinate_space), "coordinate space metadata");

        annLoc = iLoc(annSet);
        if ~isfolder(fullfile(cacheRoot, annLoc))
            fprintf("Downloading annotation metadata...\n");
            iFetchJson(cacheRoot, annLoc + "/annotations_compressed.ome.zarr/");
            mkdir(fullfile(cacheRoot, annLoc, "annotations.precomputed", "mesh"));
            % Region masks: metadata plus the small mask-index array.
            iFetchJson(cacheRoot, annLoc + "/annotations.ome.zarr/");
            iFetchAll(cacheRoot, annLoc + "/annotations.ome.zarr/annotation_values/");
            if ~(isfield(meta, "symmetric") && meta.symmetric)
                hemiPrefix = annLoc + "/hemispheres.ome.zarr/";
                if ~isempty(s3ListKeys(hemiPrefix))
                    iFetchJson(cacheRoot, hemiPrefix);
                end
            end
        end

        tplLoc = iLoc(annSet.template);
        if ~isfolder(fullfile(cacheRoot, tplLoc))
            fprintf("Downloading template metadata...\n");
            iFetchJson(cacheRoot, tplLoc + "/template.ome.zarr/");
        end

        if isfield(meta, "additional_references") && ~isempty(meta.additional_references)
            refs = meta.additional_references;
            if isstruct(refs)
                refs = num2cell(refs);
            end
            for k = 1:numel(refs)
                refLoc = iLoc(refs{k});
                if ~isfolder(fullfile(cacheRoot, refLoc))
                    iFetchJson(cacheRoot, refLoc + "/template.ome.zarr/");
                end
            end
        end
    catch err
        if isfile(manifestPath)
            delete(manifestPath);
        end
        rethrow(err);
    end
end

function version = iReleasedVersion(atlasName)
    r = brainglobeRemote();
    confUrl = r.HttpBase + "atlases/last_versions.conf";
    try
        confText = string(webread(confUrl, weboptions("ContentType", "text", "Timeout", 30)));
    catch err
        error("verso:brainglobe:noConnection", ...
            "Could not reach %s to resolve the atlas version (%s). Check " + ...
            "your internet connection.", confUrl, err.message);
    end
    lines = splitlines(confText);
    inSection = false;
    version = "";
    % Index-based loop: splitlines' orientation is not relied on.
    for k = 1:numel(lines)
        t = strtrim(lines(k));
        if startsWith(t, "[")
            inSection = strcmpi(t, "[atlases]");
            continue
        end
        if inSection && contains(t, "=")
            parts = split(t, "=");
            if strcmp(strtrim(parts(1)), atlasName)
                version = strtrim(strjoin(parts(2:end), "="));
                break
            end
        end
    end
    if version == ""
        error("verso:brainglobe:unknownAtlas", ...
            "Atlas '%s' has no released version in %s -- check the name " + ...
            "matches project-verso.json's atlas.name exactly.", atlasName, confUrl);
    end
end

function loc = iLoc(entry)
    % Manifest locations are absolute within the remote ("/templates/...").
    loc = string(entry.location);
    loc = extractAfter(loc, 1);
end

function iFetchFolder(cacheRoot, loc, label)
    % Whole folder, recursively -- only if not cached yet.
    if isfolder(fullfile(cacheRoot, loc))
        return
    end
    fprintf("Downloading %s...\n", label);
    iFetchAll(cacheRoot, loc + "/");
end

function iFetchAll(cacheRoot, prefix)
    keys = s3ListKeys(prefix);
    if isempty(keys)
        error("verso:brainglobe:missingRemoteData", ...
            "The BrainGlobe remote has no data under %s.", prefix);
    end
    for k = 1:numel(keys)
        s3Download(keys(k), fullfile(cacheRoot, keys(k)));
    end
end

function iFetchJson(cacheRoot, prefix)
    % Every .json below PREFIX (Python: fs.get(prefix + "**/*.json", ...)).
    keys = s3ListKeys(prefix);
    keys = keys(endsWith(keys, ".json"));
    if isempty(keys)
        error("verso:brainglobe:missingRemoteData", ...
            "The BrainGlobe remote has no metadata under %s.", prefix);
    end
    for k = 1:numel(keys)
        s3Download(keys(k), fullfile(cacheRoot, keys(k)));
    end
end
