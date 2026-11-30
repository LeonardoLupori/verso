function s3Download(relKey, localPath)
%S3DOWNLOAD Download one file of the BrainGlobe remote to a local path.
%   S3DOWNLOAD(RELKEY, LOCALPATH) fetches the object RELKEY (relative to the
%   remote root) over anonymous HTTPS and writes it to LOCALPATH, creating
%   parent folders. The bytes go to LOCALPATH + ".part" first and are renamed
%   only once complete, so an interrupted download never leaves a truncated
%   file under the real name.
    r = brainglobeRemote();
    url = r.HttpBase + string(relKey);
    localPath = string(localPath);
    parent = fileparts(localPath);
    if ~isfolder(parent)
        mkdir(parent);
    end
    % Raw bytes whatever Content-Type S3 reports (chunks come back as
    % application/x-www-form-urlencoded, which websave would mangle).
    opts = weboptions("ContentType", "binary", "Timeout", 120);
    try
        data = webread(url, opts);
    catch err
        error("verso:brainglobe:downloadFailed", ...
            "Failed to download %s (%s). Check your internet connection.", ...
            url, err.message);
    end
    partPath = localPath + ".part";
    fid = fopen(partPath, "w");
    if fid < 0
        error("verso:brainglobe:io", "Cannot write %s.", partPath);
    end
    fwrite(fid, data, "uint8");
    fclose(fid);
    movefile(partPath, localPath, "f");
end
