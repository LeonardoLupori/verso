function fetchZarrLevel(cacheRoot, storeRel, levelPath, label)
%FETCHZARRLEVEL Make sure one pyramid level of a cached Zarr store has its data.
%   FETCHZARRLEVEL(CACHEROOT, STOREREL, LEVELPATH, LABEL) mirrors how
%   brainglobe_atlasapi v3 fetches volume data lazily: the atlas download only
%   brings the JSON metadata, and the chunks of a resolution level (e.g. "s1")
%   are downloaded the first time that level is read. A level counts as
%   present when its "c" chunk folder exists -- the same test Python uses.
%
%   Unlike Python, the chunks are downloaded into a temporary sibling folder
%   that is renamed to "c" only once complete, so an interrupted download
%   never leaves a "c" folder that Python or MATLAB would take for complete.
%   LABEL (e.g. "template") is only used in progress messages.
    levelDir = fullfile(cacheRoot, storeRel, levelPath);
    if isfolder(fullfile(levelDir, "c"))
        return
    end
    prefix = string(storeRel) + "/" + string(levelPath) + "/";
    keys = s3ListKeys(prefix);
    if isempty(keys)
        error("verso:brainglobe:missingRemoteData", ...
            "The BrainGlobe remote has no data under %s.", prefix);
    end
    rel = extractAfter(keys, strlength(prefix));
    isChunk = startsWith(rel, "c/");
    nChunks = nnz(isChunk);

    tmpDir = fullfile(levelDir, ".c-download-" + string(feature("getpid")));
    if isfolder(tmpDir)
        rmdir(tmpDir, "s");
    end
    mkdir(tmpDir);
    cleanup = onCleanup(@() iRemoveIfPresent(tmpDir));
    fprintf("Downloading %s (%s, %d chunks)...\n", label, levelPath, nChunks);
    done = 0;
    for k = 1:numel(keys)
        if isChunk(k)
            target = fullfile(tmpDir, extractAfter(rel(k), "c/"));
            done = done + 1;
            if mod(done, 25) == 0 || done == nChunks
                fprintf("  %d/%d\n", done, nChunks);
            end
        else
            target = fullfile(levelDir, rel(k));   % zarr.json of the level
        end
        s3Download(keys(k), target);
    end
    movefile(tmpDir, fullfile(levelDir, "c"));
end

function iRemoveIfPresent(d)
    if isfolder(d)
        rmdir(d, "s");
    end
end
