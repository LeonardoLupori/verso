function out = warpPointsAtlasToSection(pointsNorm, srcPx, dstPx, workW, workH)
%WARPPOINTSATLASTOSECTION Map atlas-space points into section-space via the Delaunay warp.
%   OUT = WARPPOINTSATLASTOSECTION(POINTSNORM, SRCPX, DSTPX, WORKW, WORKH)
%   is the inverse of WARPPOINTSSECTIONTOATLAS (see INVERSEBARYCENTRICMAP): a
%   section point mapped to the atlas and back returns to where it was.
%   Where the control points fold the warp, several section positions share
%   one atlas position and the one nearest to it is returned. Results are
%   not clipped to [0, 1]; points outside the warped triangles pass through
%   unchanged.
%
%   Mirrors engine/warping.py::warp_points_atlas_to_section exactly -- see
%   .claude/matlab-port.md.
%
%   POINTSNORM: (M, 2) normalised atlas-space points ([0, 1] inside the frame).
%   SRCPX, DSTPX: (N, 2) atlas-space / section-space control points, in
%       working-resolution pixels (may be empty, i.e. 0x2, for no warp).
%   WORKW, WORKH: working image dimensions in pixels.
%
%   OUT: (M, 2) normalised section-space points.
    [pts, srcNorm, dstNorm, scale] = prepareWarp(pointsNorm, srcPx, dstPx, workW, workH);
    if isempty(srcNorm) || npAllClose(srcNorm, dstNorm)
        out = pts;
        return
    end
    % The section -> atlas triangles, followed backwards.
    out = inverseBarycentricMap(withCorners(dstNorm), withCorners(srcNorm), pts, scale);
end
