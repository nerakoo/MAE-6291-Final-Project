"""Canonical projection, clearance and reach thresholds."""

from ..tasks import ASSET_IDS as ASSET_IDS
from ..tasks import NAMES, TEMPLATES

COPIES = 2
MIN_GAP_M = 0.045
MARGINS = {
    "side_px": 8.0,
    "dist_frac": 0.15,
    "dist_px": 6.0,
    "between_lo": 0.3,
    "between_hi": 0.7,
    "between_perp": 0.25,
    "between_min_xy_px": 25.0,
}
REACH_M = (0.42, 0.78)  # horizontal distance of every object from the robot base
MIN_VISIBLE_PX = 8  # each object's visible pixels (224 image) in the external camera at reset


def instruction(
    subtype: str, variant: int, target: str, x: str | None = None, y: str | None = None
) -> str:
    template = TEMPLATES[subtype][variant % len(TEMPLATES[subtype])]
    return template.format(t=NAMES.get(target, target), x=NAMES.get(x, x), y=NAMES.get(y, y))
