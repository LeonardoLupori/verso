function vol = loadAtlasVolume(manifestPath, cacheRoot)
%LOADATLASVOLUME Read a cached BrainGlobe v3 atlas into an in-memory struct.
%   VOL = LOADATLASVOLUME(MANIFESTPATH, CACHEROOT) reads the atlas described
%   by MANIFESTPATH (see resolveAtlasManifest) from the BrainGlobe v3 cache at
%   CACHEROOT and returns:
%       Annotation   (AP, DV, LR) int32 -- region-ID volume
%       Reference    (AP, DV, LR) double -- grayscale template volume
%       RefScale     (1,1) double -- 255/max(Reference), for display scaling
%       ColorTable   containers.Map: region id (double) -> 1x3 uint8 RGB
%       ResolutionUm (1,1) double
%       Shape        (1,3) double, [AP, DV, LR]
%
%   Mirrors engine/atlas.py::AtlasVolume.__init__ on top of brainglobe_atlasapi
%   v3: the template and annotation are OME-Zarr stores holding several
%   resolutions; the level whose scale matches the atlas resolution is used
%   (Python's _determine_pyramid_level), downloaded on first use
%   (fetchZarrLevel) and read with readZarrArray. Region ids and colours come
%   from the terminology CSV: id = annotation_value, colour =
%   color_hex_triplet (Python's load_structures_from_csv). Zarr's axis order
%   is (AP, DV, LR) for BrainGlobe's "asr" orientation, so no permute is
%   needed. Both volumes are loaded eagerly, as in Python, so build a
%   verso.VersoRegistration once and reuse it.
    meta = jsondecode(fileread(manifestPath));
    if isfield(meta, "templates") || ~isfield(meta, "annotation_set")
        error("verso:brainglobe:unsupportedManifest", ...
            "%s is not a BrainGlobe atlas manifest this port can read.", manifestPath);
    end
    if ~strcmp(meta.orientation, "asr")
        warning("verso:brainglobe:orientation", ...
            "Atlas %s is stored in '%s' orientation, not BrainGlobe's standard " + ...
            "'asr'; it is used as stored.", meta.name, meta.orientation);
    end
    resolution = double(meta.resolution(:)');
    shape = double(meta.shape(:)');
    annSet = meta.annotation_set;

    templateStore = iLoc(annSet.template) + "/template.ome.zarr";
    annotationStore = iLoc(annSet) + "/annotations_compressed.ome.zarr";
    reference = double(iReadLevel(cacheRoot, templateStore, resolution, shape, "template"));
    annotation = int32(iReadLevel(cacheRoot, annotationStore, resolution, shape, "annotation"));

    refMax = max(reference(:));
    if refMax > 0
        refScale = 255.0 / refMax;
    else
        refScale = 1.0;
    end

    terminologyCsv = fullfile(cacheRoot, iLoc(meta.terminology), "terminology.csv");
    colorTable = iColorTable(terminologyCsv);

    vol = struct( ...
        "Annotation", annotation, ...
        "Reference", reference, ...
        "RefScale", refScale, ...
        "ColorTable", colorTable, ...
        "ResolutionUm", resolution(1), ...
        "Shape", shape);
end

function arr = iReadLevel(cacheRoot, storeRel, resolution, shape, label)
    rootMeta = jsondecode(fileread(fullfile(cacheRoot, storeRel, "zarr.json")));
    ms = rootMeta.attributes.ome.multiscales(1);
    datasets = ms.datasets;
    if isstruct(datasets)
        datasets = num2cell(datasets);
    end
    levelPath = "";
    for k = 1:numel(datasets)
        scale = iSpatialScale(datasets{k});
        % Python: np.isclose(res / 1000, scale) on each spatial axis.
        target = resolution / 1000;
        if numel(scale) == numel(target) ...
                && all(abs(target - scale) <= 1e-8 + 1e-5 * abs(scale))
            levelPath = string(datasets{k}.path);
            break
        end
    end
    if levelPath == ""
        error("verso:brainglobe:noMatchingLevel", ...
            "No level of %s has the atlas resolution %s um.", storeRel, mat2str(resolution));
    end
    fetchZarrLevel(cacheRoot, storeRel, levelPath, label);
    arr = readZarrArray(fullfile(cacheRoot, storeRel, levelPath));
    if ~isequal(size(arr), shape)
        error("verso:brainglobe:shapeMismatch", ...
            "%s level %s has shape %s, the manifest says %s.", ...
            storeRel, levelPath, mat2str(size(arr)), mat2str(shape));
    end
end

function scale = iSpatialScale(dataset)
    % The "scale" coordinate transformation, spatial (last three) axes.
    transforms = dataset.coordinateTransformations;
    if isstruct(transforms)
        transforms = num2cell(transforms);
    end
    scale = [];
    for k = 1:numel(transforms)
        if strcmp(transforms{k}.type, "scale")
            s = double(transforms{k}.scale(:)');
            scale = s(max(1, end - 2):end);
            return
        end
    end
end

function colorTable = iColorTable(csvPath)
    opts = detectImportOptions(csvPath, "Delimiter", ",", "TextType", "string", ...
        "VariableNamingRule", "preserve");
    opts = setvartype(opts, ["annotation_value", "color_hex_triplet"], ["double", "string"]);
    opts = setvaropts(opts, "color_hex_triplet", "WhitespaceRule", "trim");
    t = readtable(csvPath, opts);

    colorTable = containers.Map("KeyType", "double", "ValueType", "any");
    colorTable(0) = uint8([0 0 0]);
    % Python zero-fills short hex codes (some upstream CSVs drop a leading 0).
    hex = pad(erase(t.color_hex_triplet, "#"), 6, "left", "0");
    rgb = uint8([hex2dec(extractBetween(hex, 1, 2)), ...
                 hex2dec(extractBetween(hex, 3, 4)), ...
                 hex2dec(extractBetween(hex, 5, 6))]);
    for k = 1:height(t)
        colorTable(t.annotation_value(k)) = rgb(k, :);
    end
end

function loc = iLoc(entry)
    % Manifest locations are absolute within the remote ("/templates/...").
    loc = extractAfter(string(entry.location), 1);
end
