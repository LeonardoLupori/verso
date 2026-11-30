function keys = s3ListKeys(relPrefix)
%S3LISTKEYS List every file below a folder of the BrainGlobe remote.
%   KEYS = S3LISTKEYS(RELPREFIX) returns, as a string column, the keys of all
%   objects whose key starts with RELPREFIX (relative to the remote root, e.g.
%   "templates/allen_mouse-template/3_1/template.ome.zarr/s1/"), themselves
%   relative to the remote root. Uses the S3 ListObjectsV2 API over anonymous
%   HTTPS and follows continuation tokens past S3's 1000-key pages.
    r = brainglobeRemote();
    fullPrefix = r.Prefix + "/" + string(relPrefix);
    opts = weboptions("ContentType", "text", "Timeout", 60);
    keys = strings(0, 1);
    token = "";
    while true
        args = {"list-type", "2", "prefix", char(fullPrefix)};
        if token ~= ""
            args = [args, {"continuation-token", char(token)}]; %#ok<AGROW>
        end
        try
            xml = char(webread(r.BucketUrl + "/", args{:}, opts));
        catch err
            error("verso:brainglobe:noConnection", ...
                "Could not list %s on the BrainGlobe remote (%s). Check your " + ...
                "internet connection.", fullPrefix, err.message);
        end
        found = regexp(xml, "<Key>(.*?)</Key>", "tokens");
        page = strings(numel(found), 1);
        for k = 1:numel(found)
            page(k) = iUnescapeXml(found{k}{1});
        end
        keys = [keys; page]; %#ok<AGROW>
        if ~contains(xml, "<IsTruncated>true</IsTruncated>")
            break
        end
        next = regexp(xml, "<NextContinuationToken>(.*?)</NextContinuationToken>", ...
            "tokens", "once");
        token = iUnescapeXml(next{1});
    end
    keys = extractAfter(keys, strlength(r.Prefix) + 1);
end

function s = iUnescapeXml(s)
    s = string(s);
    s = replace(s, ["&lt;", "&gt;", "&quot;", "&apos;"], ["<", ">", """", "'"]);
    s = replace(s, "&amp;", "&");
end
