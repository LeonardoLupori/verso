function r = brainglobeRemote()
%BRAINGLOBEREMOTE The default BrainGlobe atlas remote, as atlasapi v3 uses it.
%   R = BRAINGLOBEREMOTE() returns the constants that brainglobe_atlasapi
%   (v3) uses for its default remote, so the MATLAB port downloads from the
%   same place and into the same local cache as Python:
%       Remote     "s3://brainglobe/atlas"  (descriptors.DEFAULT_REMOTE)
%       CacheKey   cache folder name under the BrainGlobe directory
%                  (descriptors.DEFAULT_REMOTE_KEY)
%       BucketUrl  public HTTPS endpoint of the bucket (for listings)
%       Prefix     key prefix of the remote inside the bucket
%       HttpBase   HTTPS URL of the remote's root, ending in "/"
%                  (descriptors.remote_url_s3_http)
%   The bucket is public: plain anonymous HTTPS, no AWS tools or account.
    r.Remote = "s3://brainglobe/atlas";
    r.CacheKey = "brainglobe-atlasapi";
    r.BucketUrl = "https://brainglobe.s3.us-west-2.amazonaws.com";
    r.Prefix = "atlas";
    r.HttpBase = r.BucketUrl + "/" + r.Prefix + "/";
end
