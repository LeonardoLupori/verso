function [lrIdx, apIdx, dvIdx] = sampleVoxelIndices(lrC, apC, dvC)
%SAMPLEVOXELINDICES VisuAlign/QUINT-matching voxel selection (0-based).
%   [LRIDX, APIDX, DVIDX] = SAMPLEVOXELINDICES(LRC, APC, DVC) takes
%   continuous atlas coordinates (in BrainGlobe's raw, un-reordered
%   (AP, DV, LR) array convention) and returns the 0-based voxel indices
%   VisuAlign/PyNutil would sample: floor(LR), ceil(AP), ceil(DV).
%
%   AP and DV use ceil (not floor) because BrainGlobe's raw array has AP/DV
%   reversed relative to the anchoring axis order; this asymmetric floor/ceil
%   split reproduces VisuAlign/PyNutil's sampling exactly (~0.5-voxel
%   boundary offset otherwise). See .claude/matlab-port.md and
%   engine/atlas.py::_sample_voxel_indices for the full derivation.
%
%   A coordinate that is mathematically on a voxel boundary (an integer)
%   often arrives a few ulps off it after the warp's arithmetic, on either
%   side, and MATLAB's and Python's arithmetic land on different sides. So
%   coordinates within 1e-9 voxel of an integer are snapped to it before the
%   floor/ceil, exactly as engine/atlas.py::_sample_voxel_indices does.
%
%   Outputs are still 0-based, continuous-valued doubles (not yet clipped
%   or cast to integer array subscripts) — callers bounds-check, clip, and
%   add 1 before indexing into a MATLAB array.
    lrIdx = floor(iSnapToInteger(lrC));
    apIdx = ceil(iSnapToInteger(apC));
    dvIdx = ceil(iSnapToInteger(dvC));
end

function c = iSnapToInteger(c)
    snapTol = 1e-9;   % engine/atlas.py::_VOXEL_SNAP_TOL
    r = round(c);
    near = abs(c - r) <= snapTol;
    c(near) = r(near);
end
