from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, fields
from typing import Any

_log = logging.getLogger(__name__)

#: Allowed values of :attr:`ElastixParams.similarity`.
SIMILARITY_MODES = ("atlas+labels", "atlas", "labels")
#: Allowed values of :attr:`ElastixParams.contrast`.
CONTRAST_MODES = ("clahe", "none")

# Keys of the previous schema, whose lengths were in working-resolution pixels.
_PIXEL_SCHEMA_KEYS = frozenset(
    {"grid_spacing", "registration_scale", "mask_dilation_register", "mask_dilation_cp"}
)


@dataclass
class ElastixParams:
    """Tunable parameters for automatic elastix-based control-point generation.

    Stored per-project (in ``project-verso.json``) so a tuned configuration
    travels with the experiment. ``None`` on a project means "use these
    built-in defaults" until the user edits them. All lengths are in µm in the
    section plane, so a configuration means the same anatomy at any working
    resolution.

    The defaults were selected on 211 manually aligned sections (5 brains) and
    evaluated once on 111 held-out sections (3 brains); see
    ``.claude/auto-registration.md``.

    similarity
        What the section is matched to. ``"atlas+labels"`` (default) uses two
        mutual-information terms at once: the atlas average template, and the
        *region map* (the atlas annotation filled with the section's own median
        intensity in each region, whose edges are the region borders).
        ``"atlas"`` = template only; ``"labels"`` = region map only (fewest
        failures, slightly less accurate).
    labels_weight
        Weight of the region-map term relative to the template term. With
        manual points in the registration it is a ratio of the terms' gradients
        (see ``manual_points_weight``), otherwise of their costs.
    contrast
        ``"clahe"`` (default) equalises the contrast of section and template
        (contrast-limited adaptive histogram equalisation), which makes the
        registration robust to uneven staining, debris and sparse markers;
        ``"none"`` keeps the plain normalised intensities.
    registration_channel
        Channel of a multi-channel section to register: ``"auto"`` (default)
        prefers a channel named like a nuclear stain (DAPI, Hoechst, ...) and
        otherwise the channel whose structure best matches the atlas; an
        integer index or a channel name forces one; ``"mean"`` averages all
        channels.
    registration_um
        Pixel size the images are resampled to before registration. Fixed in
        physical units so speed and accuracy do not depend on the working
        resolution. Coarser than about 15 µm loses accuracy.
    grid_spacing_um
        B-spline control-point spacing at the finest level. The primary
        flexibility knob: smaller = more local deformation.
    n_resolutions
        Coarse-to-fine pyramid levels.
    max_iterations
        Optimizer iterations per level.
    max_step
        Maximum optimizer step length (elastix ``MaximumStepLength``), in
        working-resolution pixels: the one setting that is not in µm.
    n_samples
        Random spatial samples per iteration for the mutual-information metric.
    mask_dilation_register_um
        Radius the tissue mask is expanded by before gating the registration
        metric, so tissue near the edges still contributes.
    mask_dilation_cp_um
        Larger radius the tissue mask is expanded by to decide where new control
        points may be created.
    manual_points_weight
        How strongly the registration is pulled toward the manual control
        points, relative to the image terms. ``0`` keeps them out of elastix:
        they then only keep automatic points away (``exclusion_radius_um``,
        ``fold_guard``), and the rest of the section does not change between
        runs.
    exclusion_radius_um
        No automatic point is created this close to a manual one.
    fold_guard
        Remove automatic points that would fold the warp.
    """

    similarity: str = "atlas+labels"
    labels_weight: float = 1.0
    contrast: str = "clahe"
    registration_channel: str | int = "auto"
    registration_um: float = 13.5
    grid_spacing_um: float = 1300.0
    n_resolutions: int = 2
    max_iterations: int = 75
    max_step: float = 2.0
    n_samples: int = 2048
    mask_dilation_register_um: float = 675.0
    mask_dilation_cp_um: float = 1080.0
    manual_points_weight: float = 0.5
    exclusion_radius_um: float = 500.0
    fold_guard: bool = True

    def __post_init__(self) -> None:
        if self.similarity not in SIMILARITY_MODES:
            raise ValueError(
                f"similarity must be one of {SIMILARITY_MODES}, got {self.similarity!r}"
            )
        if self.contrast not in CONTRAST_MODES:
            raise ValueError(f"contrast must be one of {CONTRAST_MODES}, got {self.contrast!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ElastixParams:
        """Build from a stored dict; missing keys take their defaults.

        A dict of the previous schema (lengths in working-resolution pixels)
        cannot be converted without each section's pixel size, so it is
        replaced by the defaults. Unknown keys are ignored.
        """
        if _PIXEL_SCHEMA_KEYS & d.keys():
            _log.info("Stored elastix parameters are in pixels; using the current defaults")
            return cls()
        defaults = cls()
        values: dict[str, Any] = {}
        for f in fields(cls):
            if f.name not in d:
                continue
            value = d[f.name]
            if f.name == "registration_channel":
                # A number is a channel index, anything else a name or mode.
                is_index = isinstance(value, (int, float)) and not isinstance(value, bool)
                values[f.name] = int(value) if is_index else str(value)
            else:
                values[f.name] = type(getattr(defaults, f.name))(value)
        return cls(**values)
