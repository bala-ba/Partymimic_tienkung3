"""Fixed Stage 8 square stair pits. Coordinates are in metres, with z=0 at the rim."""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import torch

TILE = 6.0
PLATFORM = 1.0
RUN = 0.30
RISE = 0.10
GAP = 0.30
COUNT = 3
TREADS = 8

PITCH = TILE + GAP
EXTENT = COUNT * TILE + (COUNT - 1) * GAP
OPENING = PLATFORM / 2 + TREADS * RUN  # half-width at the uppermost riser
BOTTOM = -(TREADS + 1) * RISE
CENTERS = tuple((i - (COUNT - 1) / 2) * PITCH for i in range(COUNT))


def height(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Top collision surface at world (x,y), including the lower plane outside the array."""
    dx = (x - (x / PITCH).round().clamp(-(COUNT // 2), COUNT // 2) * PITCH).abs()
    dy = (y - (y / PITCH).round().clamp(-(COUNT // 2), COUNT // 2) * PITCH).abs()
    radius = torch.maximum(dx, dy)
    # At a vertical edge the upper tread supports contact. Snap roundoff at cm-aligned edges.
    level = torch.floor((radius - PLATFORM / 2) / RUN + 1e-5).clamp(-1, TREADS)
    inside = torch.maximum(x.abs(), y.abs()) <= EXTENT / 2
    return torch.where(inside, (level - TREADS) * RISE, BOTTOM)


def sole_surface(foot_pos, foot_rot, samples, flat_reference=False):
    """Signed minimum sole clearance and tread elevation at its limiting sample, per foot."""
    points = foot_pos.unsqueeze(-2) + samples @ foot_rot.transpose(-1, -2)
    z = points[..., 2]
    ground = torch.full_like(z, BOTTOM) if flat_reference else height(points[..., 0], points[..., 1])
    gaps = z - ground
    gap, index = gaps.min(dim=-1)
    return gap, ground.gather(-1, index.unsqueeze(-1)).squeeze(-1)


def support_height(root, gaps, ground):
    """Blend stance-foot tread heights. Use the ground below the pelvis during flight."""
    weights = ((.08 - gaps.abs()) / .06).clamp(0, 1)  # full weight within 2 cm
    airborne = 1 - weights.amax(-1)
    return ((weights * ground).sum(-1) + airborne * height(root[..., 0], root[..., 1])) / (weights.sum(-1) + airborne)


def swing_weight(reference_gap):
    """Interpolate between stance at 1.5 cm and full swing at 5.5 cm of sole clearance."""
    return ((reference_gap - .015) / .04).clamp(0, 1)


def contact_proximity(gap):
    """Smooth contact indicator with a 2 cm proximity scale on either side of a tread."""
    return torch.exp(-(gap / .02).square())


def add_to_spec(spec: mujoco.MjSpec) -> None:
    """Add non-overlapping, world-fixed boxes. The infinite plane supplies all nine pit floors."""
    spec.worldbody.add_geom(name="stage8_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            pos=(0, 0, BOTTOM), size=(0, 0, .05),
                            rgba=(.18, .40, .46, 1))

    def box(name, x0, x1, y0, y1, z):
        shade = z / BOTTOM
        spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=((x0 + x1) / 2, (y0 + y1) / 2, (BOTTOM + z) / 2),
                                size=((x1 - x0) / 2, (y1 - y0) / 2, (z - BOTTOM) / 2),
                                rgba=(.83 - .62 * shade, .84 - .40 * shade, .76 - .26 * shade, 1))

    # A single flat top spans the two lips and the nominal gap between adjacent tiles.
    half = EXTENT / 2
    openings = [(c - OPENING, c + OPENING) for c in CENTERS]
    flats = zip([-half] + [hi for _, hi in openings], [lo for lo, _ in openings] + [half])
    for i, (lo, hi) in enumerate(flats):
        box(f"stage8_rim_y{i}", -half, half, lo, hi, 0)
        for row, (y0, y1) in enumerate(openings):
            box(f"stage8_rim_x{i}_{row}", lo, hi, y0, y1, 0)

    for row, cy in enumerate(CENTERS):
        for col, cx in enumerate(CENTERS):
            for step in range(1, TREADS + 1):
                outer = OPENING - (step - 1) * RUN
                inner = outer - RUN
                z = -step * RISE
                name = f"stage8_{row}_{col}_step{step}"
                box(name + "_south", cx - outer, cx + outer, cy - outer, cy - inner, z)
                box(name + "_north", cx - outer, cx + outer, cy + inner, cy + outer, z)
                box(name + "_west", cx - outer, cx - inner, cy - inner, cy + inner, z)
                box(name + "_east", cx + inner, cx + outer, cy - inner, cy + inner, z)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export the Stage 8 training terrain as standalone MJCF.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec = mujoco.MjSpec()
    add_to_spec(spec)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(spec.to_xml(), encoding="utf-8")
