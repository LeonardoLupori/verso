function [lrIdx, apIdx, dvIdx] = sampleVoxelIndices(lrC, apC, dvC)
%SAMPLEVOXELINDICES The voxel each continuous coordinate lies in (0-based).
%   [LRIDX, APIDX, DVIDX] = SAMPLEVOXELINDICES(LRC, APC, DVC) takes
%   continuous BrainGlobe atlas coordinates, where voxel j covers [j, j+1)
%   on every axis, and returns floor() of each.
%
%   A coordinate that is mathematically on a voxel face (an integer) often
%   arrives a few ulps below it after the warp's arithmetic, and MATLAB's and
%   Python's arithmetic differ. So a coordinate within 1e-9 voxel below an
%   integer counts as on it, exactly as engine/atlas.py::_sample_voxel_indices
%   does.
%
%   Outputs are still 0-based, continuous-valued doubles (not yet clipped
%   or cast to integer array subscripts) — callers bounds-check, clip, and
%   add 1 before indexing into a MATLAB array.
    snapTol = 1e-9;   % engine/atlas.py::_VOXEL_SNAP_TOL
    lrIdx = floor(lrC + snapTol);
    apIdx = floor(apC + snapTol);
    dvIdx = floor(dvC + snapTol);
end
