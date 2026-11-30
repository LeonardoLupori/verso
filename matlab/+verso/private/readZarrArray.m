function arr = readZarrArray(arrayDir)
%READZARRARRAY Read a Zarr v3 array from a local directory store.
%   ARR = READZARRARRAY(ARRAYDIR) reads the array whose zarr.json is in
%   ARRAYDIR and returns it with Zarr's axis order: ARR(i, j, k) is the
%   element [i-1, j-1, k-1] in Python/NumPy terms (a 1-D array is returned
%   as a column vector).
%
%   Supported (what BrainGlobe atlasapi v3 writes): a regular chunk grid,
%   the "default" or "v2" chunk key encoding, the "bytes" codec (either
%   endianness) optionally followed by "zstd" (decoded by zstdDecompress), and
%   bool / int / uint / float data types. Chunks missing from the store hold
%   the fill value, as in the Zarr specification. Anything else -- sharding,
%   transpose, other compressors -- raises verso:zarr:unsupported rather than
%   returning wrong data.
    arrayDir = string(arrayDir);
    metaPath = fullfile(arrayDir, "zarr.json");
    if ~isfile(metaPath)
        error("verso:zarr:notFound", "No Zarr v3 array at %s (zarr.json missing).", arrayDir);
    end
    meta = jsondecode(fileread(metaPath));
    if ~isfield(meta, "zarr_format") || meta.zarr_format ~= 3 ...
            || ~isfield(meta, "node_type") || ~strcmp(meta.node_type, "array")
        error("verso:zarr:unsupported", "%s is not a Zarr v3 array.", metaPath);
    end
    if ~strcmp(meta.chunk_grid.name, "regular")
        error("verso:zarr:unsupported", "Unsupported Zarr chunk grid '%s'.", meta.chunk_grid.name);
    end

    shape = double(meta.shape(:)');
    cshape = double(meta.chunk_grid.configuration.chunk_shape(:)');
    nd = numel(shape);
    if nd == 0 || numel(cshape) ~= nd
        error("verso:zarr:unsupported", "Unsupported Zarr array shape in %s.", metaPath);
    end
    [cls, nbytes] = iDataType(meta.data_type);
    [bigEndian, compressors] = iCodecs(meta.codecs);
    [prefix, sep] = iKeyEncoding(meta);
    fill = iFillValue(meta.fill_value, cls);

    % Assemble in reversed axis order: a C-order chunk is then a plain
    % column-major reshape, and one permute at the end restores Zarr order.
    rshape = fliplr(shape);
    rcshape = fliplr(cshape);
    if nd == 1
        rshape = [rshape 1];
        rcshape = [rcshape 1];
    end
    vol = repmat(fill, rshape);
    chunkElems = prod(cshape);
    nChunks = ceil(shape ./ cshape);
    ci = zeros(1, nd);
    for lin = 0:prod(nChunks) - 1
        % Chunk coordinates, last axis fastest (C order).
        r = lin;
        for d = nd:-1:1
            ci(d) = mod(r, nChunks(d));
            r = floor(r / nChunks(d));
        end
        chunkPath = fullfile(arrayDir, prefix + strjoin(string(ci), sep));
        if ~isfile(chunkPath)
            continue   % never written: all fill value
        end
        raw = iReadBytes(chunkPath);
        for k = numel(compressors):-1:1
            raw = zstdDecompress(raw);   % only zstd is accepted by iCodecs
        end
        if numel(raw) ~= chunkElems * nbytes
            error("verso:zarr:corrupt", ...
                "Zarr chunk %s decodes to %d bytes, expected %d.", ...
                chunkPath, numel(raw), chunkElems * nbytes);
        end
        if cls == "logical"
            data = raw ~= 0;
        else
            data = typecast(raw, cls);
            if bigEndian && nbytes > 1
                data = swapbytes(data);
            end
        end
        data = reshape(data, rcshape);

        lo = ci .* cshape;
        hi = min(lo + cshape, shape);   % edge chunks are stored padded
        dst = cell(1, numel(rshape));
        src = cell(1, numel(rshape));
        for d = 1:nd
            rd = nd + 1 - d;   % reversed position of Zarr axis d
            dst{rd} = lo(d) + 1:hi(d);
            src{rd} = 1:hi(d) - lo(d);
        end
        if nd == 1
            dst{2} = 1;
            src{2} = 1;
        end
        vol(dst{:}) = data(src{:});
    end

    if nd == 1
        arr = vol;
    else
        arr = permute(vol, nd:-1:1);
    end
end

function [cls, nbytes] = iDataType(dtype)
    if ~(ischar(dtype) || isstring(dtype))
        error("verso:zarr:unsupported", "Unsupported Zarr data type.");
    end
    switch string(dtype)
        case "bool",    cls = "logical"; nbytes = 1;
        case "int8",    cls = "int8";    nbytes = 1;
        case "uint8",   cls = "uint8";   nbytes = 1;
        case "int16",   cls = "int16";   nbytes = 2;
        case "uint16",  cls = "uint16";  nbytes = 2;
        case "int32",   cls = "int32";   nbytes = 4;
        case "uint32",  cls = "uint32";  nbytes = 4;
        case "int64",   cls = "int64";   nbytes = 8;
        case "uint64",  cls = "uint64";  nbytes = 8;
        case "float32", cls = "single";  nbytes = 4;
        case "float64", cls = "double";  nbytes = 8;
        otherwise
            error("verso:zarr:unsupported", "Unsupported Zarr data type '%s'.", dtype);
    end
end

function [bigEndian, compressors] = iCodecs(codecs)
    % Accepts exactly: "bytes", then zero or more "zstd".
    if isstruct(codecs)
        codecs = num2cell(codecs);
    end
    bigEndian = false;
    compressors = {};
    if isempty(codecs) || ~strcmp(codecs{1}.name, "bytes")
        name = "(none)";
        if ~isempty(codecs)
            name = codecs{1}.name;
        end
        error("verso:zarr:unsupported", ...
            "Unsupported Zarr codec '%s' (expected 'bytes' first).", name);
    end
    if isfield(codecs{1}, "configuration") && isfield(codecs{1}.configuration, "endian")
        bigEndian = strcmp(codecs{1}.configuration.endian, "big");
    end
    for k = 2:numel(codecs)
        if ~strcmp(codecs{k}.name, "zstd")
            error("verso:zarr:unsupported", "Unsupported Zarr codec '%s'.", codecs{k}.name);
        end
        compressors{end + 1} = codecs{k}; %#ok<AGROW>
    end
end

function [prefix, sep] = iKeyEncoding(meta)
    enc = meta.chunk_key_encoding;
    sepConfigured = isfield(enc, "configuration") && isfield(enc.configuration, "separator");
    switch enc.name
        case "default"
            sep = "/";
            if sepConfigured
                sep = string(enc.configuration.separator);
            end
            prefix = "c" + sep;
        case "v2"
            sep = ".";
            if sepConfigured
                sep = string(enc.configuration.separator);
            end
            prefix = "";
        otherwise
            error("verso:zarr:unsupported", "Unsupported Zarr chunk key encoding '%s'.", enc.name);
    end
end

function fill = iFillValue(v, cls)
    if cls == "logical"
        fill = logical(v);
        return
    end
    if ischar(v) || isstring(v)
        switch string(v)
            case "NaN",       v = NaN;
            case "Infinity",  v = Inf;
            case "-Infinity", v = -Inf;
            otherwise
                if startsWith(v, "0x") && any(cls == ["single" "double"])
                    % Raw IEEE bits, e.g. "0x7fc00000".
                    bitsCls = "uint32";
                    if cls == "double"
                        bitsCls = "uint64";
                    end
                    v = typecast(cast(hex2dec(extractAfter(v, 2)), bitsCls), cls);
                else
                    error("verso:zarr:unsupported", "Unsupported Zarr fill value '%s'.", v);
                end
        end
    end
    fill = cast(v, cls);
end

function data = iReadBytes(path)
    fid = fopen(path, "r");
    if fid < 0
        error("verso:zarr:io", "Cannot open Zarr chunk %s.", path);
    end
    cleaner = onCleanup(@() fclose(fid));
    data = fread(fid, inf, "*uint8");
end
