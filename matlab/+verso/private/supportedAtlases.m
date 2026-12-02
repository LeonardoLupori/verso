function names = supportedAtlases()
%SUPPORTEDATLASES Names of the atlases VERSO supports, default first.
%   NAMES = SUPPORTEDATLASES() returns a string row. Mirrors the names in
%   SUPPORTED_ATLASES (src/verso/engine/constants.py); tParity checks the two
%   lists match through the parity fixture.
    names = ["allen_mouse_25um", "allen_mouse_10um", "allen_mouse_50um"];
end
