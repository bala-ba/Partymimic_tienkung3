"""Robot description shared by the motion library, FK, MDP and simulator.

Each robot lives in its own package ``partymimic/<name>/`` whose ``<name>_constants.py`` defines
``SPEC``: the MJCF, joint/body names, actuators (an mjlab ``EntityCfg``) and the motion format.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from dataclasses import field, replace
from functools import cached_property
from typing import Callable

import mujoco
import numpy as np
from mjlab.entity import EntityCfg

from .dr import DomainRandCfg
from .sensing import SensingCfg

# (root position (T,3), root quaternion wxyz (T,4), joint positions (T,J) in joint_names order, fps)
MotionArrays = tuple[np.ndarray, np.ndarray, np.ndarray, float]


@dataclass(frozen=True)
class RobotSpec:
    name: str
    mjcf_path: str
    """Robot MJCF; the simulated entity and the torch FK are both built from it."""
    joint_names: tuple[str, ...]
    """Actuated joints in motion-file / action order (must equal the MJCF joint order)."""
    tracked_bodies: tuple[str, ...]
    """Bodies in the tracking reward; the first one is the root (anchor) body."""
    feet: tuple[str, str]
    wrists: tuple[str, str]
    upper_body: str
    """Left and right feet, wrists, and the tracked body carrying the head."""
    default_joint_pos: dict[str, float]
    """Regex -> nominal joint position; actions are offsets from it."""
    action_scale: dict[str, float]
    """Joint name -> action scale (rad per unit action)."""
    com_body: str
    """Body whose center of mass is randomized (part of the sim context xi)."""
    com_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    robot_cfg: Callable[[], EntityCfg]
    motion_dir: str
    motion_glob: str
    load_motion: Callable[[str], MotionArrays]
    dr: DomainRandCfg = field(default_factory=DomainRandCfg)
    """Simulator randomization (default: the paper's G1 setup)."""
    sensing: SensingCfg = field(default_factory=SensingCfg)
    """How the policy observation is sensed (default: true state plus Table A.1 noise)."""
    njmax: int = 500
    nconmax: int = 128
    """MuJoCo-Warp constraint / contact capacity per world."""
    flat_ankle_height: float = 0.033
    contact_height: float = 0.045
    """Flat-foot ankle origin and contact threshold above the ground, in metres."""
    side_tokens: tuple[str, str] = ("left", "right")
    mirror_sign: tuple[float, ...] | None = None
    """Sign of each joint under the left-right mirror (joint_names order); None: flip roll and yaw joints (G1 axes)."""

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @cached_property
    def mass_body_names(self) -> tuple[str, ...]:
        """Order of the body mass scales in xi, including massive fixed links."""
        model = mujoco.MjModel.from_xml_path(self.mjcf_path)
        return tuple(model.body(i).name for i in range(1, model.nbody) if model.body_mass[i] > 0)

    def mirror_partner(self, name: str) -> str:
        left, right = self.side_tokens
        swap = {"left": "right", "right": "left", left: right, right: left}
        return "_".join(swap.get(token, token) for token in name.split("_"))

    def default_joint_pos_list(self) -> list[float]:
        out = []
        for name in self.joint_names:
            val = 0.0
            for pat, v in self.default_joint_pos.items():
                if re.fullmatch(pat, name):
                    val = v
            out.append(val)
        return out

    def action_scale_list(self) -> list[float]:
        return [self.action_scale[n] for n in self.joint_names]

    @property
    def has_action_delay(self) -> bool:
        """Whether any actuator delays its command (then s_{t+1} also depends on a_{t-1})."""
        art = self.robot_cfg().articulation
        return art is not None and any(act.delay_max_lag > 0 for act in art.actuators)


def get_robot(name: str) -> RobotSpec:
    """Load ``partymimic.<name>.<name>_constants.SPEC``."""
    return importlib.import_module(f"partymimic.{name}.{name}_constants").SPEC


def training_robot(name: str, options: dict) -> RobotSpec:
    """Resolve the physical setup shared by training and its randomized evaluations."""
    robot = get_robot(name)
    cfg = robot.dr
    if "resolved_dr" in options:
        cfg = DomainRandCfg(**options["resolved_dr"])
    elif options.get("dr_profile", "base") == "extended":
        cfg = getattr(importlib.import_module(f"partymimic.{name}.{name}_constants"), "EXTENDED_DR", None)
        if cfg is None:
            raise ValueError(f"{name} has no extended DR profile")
    if options.get("startup_body_mass_range") is not None:
        bounds = tuple(options["startup_body_mass_range"])
        if "resolved_dr" in options and tuple(cfg.startup_body_mass_range or ()) != bounds:
            raise ValueError("Requested startup body mass range differs from the saved DR configuration")
        cfg = replace(cfg, startup_body_mass_range=bounds)
    cfg = replace(cfg, wrist_payload=options.get("wrist_payload", cfg.wrist_payload),
                  payload_p0=options.get("payload_p0", cfg.payload_p0))
    return replace(robot, dr=cfg, com_body=cfg.com_body or robot.com_body)
