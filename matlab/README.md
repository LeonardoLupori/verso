# VERSO for MATLAB

A native MATLAB port of `engine/registration.py`'s public API
(`VersoRegistration`) — no Python installation or `py.*` bridge required.
Given a `project-verso.json` written by VERSO, it lets you:

- map image pixels on a section to Allen CCFv3 atlas coordinates and back
  (`coord_image_to_atlas`, `coord_atlas_to_image`)
- resample a whole atlas volume (region labels / grayscale template /
  region-boundary mask) onto a section's own pixel grid
  (`image_to_atlas`), pixel-matched 1:1 to the original image — the same
  kind of output QuickNII → VisuAlign → PyNutil would produce, without
  leaving MATLAB.

## Requirements

- Base MATLAB — no toolboxes, add-ons or Python.
- A project on an atlas VERSO supports (Allen mouse CCFv3 at 10, 25 or 50 µm);
  `VersoRegistration` refuses any other, as VERSO itself does.
- Internet access **the first time** `image_to_atlas` is used for a given
  atlas, unless it is already cached locally (for example because VERSO's
  Python side has used it). `coord_image_to_atlas` / `coord_atlas_to_image`
  never need the atlas volume and work fully offline.

## Setup

```matlab
addpath("path/to/verso/matlab");
```

## Usage

```matlab
r = verso.VersoRegistration("my_experiment/project-verso.json");

% Pixel -> atlas voxel, and back
xyz = r.coord_image_to_atlas("s001", [1200 3400; 1500 3600]);
res = r.coord_atlas_to_image(xyz);   % res.section_id, res.xy, res.distance, res.valid

% Whole-image atlas resampling, pixel-matched to the section
labels   = r.image_to_atlas("s001");                              % annotation (default)
template = r.image_to_atlas("s001", "Kind", "template");
boundary = r.image_to_atlas("s001", "Kind", "boundary");
```

A section is addressed by its id, or by the original image's file stem or
basename (same resolution rules as the Python side).

### Atlas volume location

`image_to_atlas` needs the actual BrainGlobe atlas volumes (annotation +
template). It uses the same atlas cache as VERSO's Python side
(brainglobe-atlasapi v3), so an atlas downloaded by either is reused by the
other. The first `image_to_atlas` call in a session:

1. Looks for the atlas in the BrainGlobe cache,
   `~/.brainglobe/brainglobe-atlasapi/` (or the `brainglobe_dir` set in
   BrainGlobe's `bg_config.conf`).
2. If it is not there, downloads it from BrainGlobe's servers.
3. Loads the volumes — 15–30 s for the 25 µm atlas. Keep the
   `VersoRegistration` object and reuse it to load only once.

To use a different BrainGlobe folder (e.g. a shared drive), pass the folder
that contains `brainglobe-atlasapi/`:

```matlab
r = verso.VersoRegistration("project-verso.json", "BrainglobeDir", "D:/brainglobe");
```

The former `AtlasDir` option (a BrainGlobe v2 atlas folder with
`annotation.tiff`, ...) is no longer supported, because brainglobe-atlasapi v3
no longer uses that format; see `.claude/matlab-port.md` in the repo root.

## Tests

```matlab
runtests("matlab/tests")
```

Tests run fully offline against small synthetic projects/atlases — no
network access or real BrainGlobe atlas required. Their fixtures are written by
the Python test suite; see `.claude/matlab-port.md` to regenerate them.

## Maintenance

This port must track `engine/registration.py` — see the "MATLAB parity for
`registration.py`" note in the repo's `CLAUDE.md` and the full reference in
`.claude/matlab-port.md`.
