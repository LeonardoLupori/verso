function out = barycentricMap(triPts, valuePts, query, scale)
%BARYCENTRICMAP Piecewise-affine map of QUERY by barycentric interpolation.
%   OUT = BARYCENTRICMAP(TRIPTS, VALUEPTS, QUERY, SCALE) triangulates TRIPTS
%   (scaled to VisuAlign's aspect via SCALE), locates each QUERY point's
%   enclosing triangle, and interpolates the corresponding VALUEPTS with that
%   point's barycentric weights. The two warp directions differ only in which
%   set is triangulated and which is interpolated, so both call this with the
%   roles swapped.
%
%   Mirrors engine/warping.py::_piecewise_affine exactly -- see
%   .claude/matlab-port.md. Uses MATLAB's pointLocation, which returns the
%   barycentric coordinates directly as its second output (NaN row outside the
%   hull), replacing scipy's Delaunay + tri.transform in one call.
%
%   TRIPTS, VALUEPTS: (N, 2) normalised points (corner anchors included),
%       aligned so VALUEPTS(k,:) is the value at TRIPTS(k,:).
%   QUERY: (M, 2) normalised points to map.
%   SCALE: (1, 2) anisotropy factor applied to the triangulation and queries.
%
%   OUT: (M, 2) interpolated values, not clipped to [0, 1]: near the frame
%       edge the warp extrapolates like the affine anchoring (issue #88).
%       Query points outside the convex hull pass through unchanged.
    out = query;

    % delaunayTriangulation drops a repeated point and numbers the remaining
    % ones again, so its triangles would index the wrong rows of VALUEPTS.
    % Triangulate the distinct points and translate back to the input rows
    % (the first of the repeated ones). scipy leaves a repeated point out of
    % every triangle and keeps the input numbering.
    [distinctPts, inputRow] = unique(triPts .* scale, "rows", "stable");
    DT = delaunayTriangulation(distinctPts);
    triangles = inputRow(DT.ConnectivityList);  % (T, 3) rows of TRIPTS, T >= 2
    [triId, bary] = pointLocation(DT, query .* scale);

    valid = ~isnan(triId);
    if ~any(valid)
        return
    end

    vertIdx = triangles(triId(valid), :);            % (Nvalid, 3)
    baryValid = bary(valid, :);                       % (Nvalid, 3)

    valX = valuePts(:, 1);
    valY = valuePts(:, 2);
    % reshape: indexing a column vector with a 1x3 row (Nvalid == 1) returns
    % a 3x1 column, not 1x3, which would broadcast against baryValid.
    xVerts = reshape(valX(vertIdx), size(vertIdx));  % (Nvalid, 3)
    yVerts = reshape(valY(vertIdx), size(vertIdx));  % (Nvalid, 3)
    outX = sum(baryValid .* xVerts, 2);
    outY = sum(baryValid .* yVerts, 2);

    out(valid, 1) = outX;
    out(valid, 2) = outY;
end
