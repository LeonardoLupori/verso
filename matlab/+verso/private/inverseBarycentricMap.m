function out = inverseBarycentricMap(triPts, valuePts, query, scale)
%INVERSEBARYCENTRICMAP Inverse of BARYCENTRICMAP for the same TRIPTS and VALUEPTS.
%   OUT = INVERSEBARYCENTRICMAP(TRIPTS, VALUEPTS, QUERY, SCALE) uses the
%   triangles BARYCENTRICMAP builds (Delaunay of TRIPTS), each placed at its
%   VALUEPTS corners: a QUERY point inside one gets the TRIPTS position with
%   the same barycentric weights. Placed there the triangles are not a
%   Delaunay triangulation, so pointLocation cannot find the points and each
%   triangle is tested.
%
%   Where the warp folds, triangles overlap and a point lies in several: the
%   position nearest the query point is returned, distances in working pixels
%   (if two are equally near, either one). A point in no triangle passes
%   through unchanged.
%
%   Mirrors engine/warping.py::_inverse_piecewise_affine -- see
%   .claude/matlab-port.md.
%
%   TRIPTS, VALUEPTS: (N, 2) normalised points (corner anchors included),
%       aligned so VALUEPTS(k,:) is the value at TRIPTS(k,:).
%   QUERY: (M, 2) normalised points in the space of VALUEPTS.
%   SCALE: (1, 2) anisotropy factor applied to the triangulation.
%
%   OUT: (M, 2) points in the space of TRIPTS, not clipped to [0, 1].
    out = query;
    nearest = inf(size(query, 1), 1);
    tol = 1e-9;  % so a point on an edge shared by two triangles is not missed by both

    % Repeated points as in BARYCENTRICMAP (#154).
    [distinctPts, inputRow] = unique(triPts .* scale, "rows", "stable");
    DT = delaunayTriangulation(distinctPts);
    tri = inputRow(DT.ConnectivityList);  % (T, 3) rows of TRIPTS
    for k = 1:size(tri, 1)
        corners = valuePts(tri(k, :), :);  % the triangle where the queries are
        back = triPts(tri(k, :), :);       % and where it came from
        edges = corners(1:2, :) - corners(3, :);
        area2 = edges(1, 1) * edges(2, 2) - edges(1, 2) * edges(2, 1);
        if abs(area2) <= 1e-15
            continue  % squashed to a line by the warp: holds no points
        end
        weights = (query - corners(3, :)) / edges;  % (M, 2)
        inside = find(weights(:, 1) >= -tol & weights(:, 2) >= -tol ...
            & weights(:, 1) + weights(:, 2) <= 1 + tol);
        if isempty(inside)
            continue
        end
        mapped = weights(inside, :) * (back(1:2, :) - back(3, :)) + back(3, :);
        dist = sum(((mapped - query(inside, :)) .* scale) .^ 2, 2);
        closer = dist < nearest(inside);
        out(inside(closer), :) = mapped(closer, :);
        nearest(inside(closer)) = dist(closer);
    end
end
