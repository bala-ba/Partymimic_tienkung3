"""TienKung3 with SDK sole cylinders, xGMR self-collisions and Retarget_X tracking gains."""

from pathlib import Path

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from partymimic.dr import DomainRandCfg
from partymimic.robot import MotionArrays, RobotSpec

REPO = Path(__file__).resolve().parents[3]
MJCF_PATH = REPO / "assets/tienkung3/urdf/tiangong3_train.xml"
FEET = ("ankle_roll_l_link", "ankle_roll_r_link")
WRISTS = ("wrist_roll_l_link", "wrist_roll_r_link")
TORSO = "waist_pitch_link"
TRACKED_BODIES = (
    "pelvis", "hip_roll_l_link", "knee_pitch_l_link", FEET[0],
    "hip_roll_r_link", "knee_pitch_r_link", FEET[1], TORSO,
    "shoulder_roll_l_link", "elbow_pitch_l_link", WRISTS[0],
    "shoulder_roll_r_link", "elbow_pitch_r_link", WRISTS[1],
)

# Kp and Kd from Retarget_X/configs/robots/tiangong3.yaml in joint coordinates.
PD = {
    "hip_pitch": (300, 15), "hip_roll": (300, 15), "hip_yaw": (150, 7.5),
    "knee_pitch": (350, 15), "ankle_pitch": (55, 3.75), "ankle_roll": (38, 2.1),
    "waist_yaw": (400, 7.5), "waist_roll": (400, 15), "waist_pitch": (400, 15),
    "shoulder_pitch": (150, 7.4), "shoulder_roll": (150, 7.4), "shoulder_yaw": (130, 5.9),
    "elbow_pitch": (130, 5.9), "elbow_yaw": (50, 5), "wrist_pitch": (20, 2), "wrist_roll": (20, 2),
}


def _read_joints():
    spec = mujoco.MjSpec.from_file(str(MJCF_PATH))
    joints = {}
    for joint in spec.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_HINGE:
            family = joint.name.removesuffix("_joint").removesuffix("_l").removesuffix("_r")
            kp, kd = PD[family]
            joints[joint.name] = (kp, kd, float(joint.actfrcrange[1]), float(joint.armature))
    return joints, tuple(spec.key("home").qpos)


JOINTS, HOME = _read_joints()
JOINT_NAMES = tuple(JOINTS)
DEFAULT_JOINT_POS = dict(zip(JOINT_NAMES, HOME[7:], strict=True))


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(MJCF_PATH))
    # Solver options belong to the enclosing PartyMimic scene during training.
    spec.option = mujoco.MjSpec().option
    # EntityCfg builds the scene's initial keyframe from the same home pose.
    spec.delete(spec.key("home"))
    return spec


def get_robot_cfg() -> EntityCfg:
    actuators = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(name,), stiffness=kp, damping=kd, effort_limit=effort, armature=armature
        )
        for name, (kp, kd, effort, armature) in JOINTS.items()
    )
    return EntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=HOME[:3], rot=HOME[3:7], joint_pos=DEFAULT_JOINT_POS, joint_vel={".*": 0.0}
        ),
        articulation=EntityArticulationInfoCfg(actuators=actuators, soft_joint_pos_limit_factor=0.9),
    )


def load_tienkung3_motion(path: str) -> MotionArrays:
    """Retarget_X Stage 1 named joints or Stage 2 qpos in the fixed-head MJCF order."""
    with np.load(path, allow_pickle=False) as clip:
        fps = float(clip["fps"].item())
        if "qpos" in clip.files:
            qpos = clip["qpos"]
        else:
            # Flat humanoid_s0 archives previously handled by MotionLib.from_dir.
            qpos = np.column_stack((clip["body_pos_w"][:, 0], clip["body_quat_w"][:, 0], clip["joint_pos"]))
        if "robot" in clip.files and clip["robot"].item() not in ("tiangong3", "tienkung3"):
            raise ValueError(f"{path}: unexpected robot")
        if "joint_names" in clip.files:
            names = tuple(clip["joint_names"].astype(str).tolist())
            if len(names) != len(JOINT_NAMES) or set(names) != set(JOINT_NAMES):
                raise ValueError(f"{path}: expected each of the 29 TienKung3 joints exactly once")
        elif "stage" in clip.files and clip["stage"].item() == 1:
            raise ValueError(f"{path}: Stage 1 joint_names missing")
        else:
            names = JOINT_NAMES  # Retarget_X Stage 2 exports model-ordered qpos without names.
    if qpos.ndim != 2 or qpos.shape[1] != 7 + len(JOINT_NAMES) or len(qpos) < 2:
        raise ValueError(f"{path}: expected at least two frames of 36 qpos values, got {qpos.shape}")
    if not np.isfinite(qpos).all() or not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"{path}: invalid qpos or fps")
    quat = qpos[:, 3:7]
    norm = np.linalg.norm(quat, axis=1, keepdims=True)
    if np.any(np.abs(norm - 1) > 1e-3):
        raise ValueError(f"{path}: expected unit wxyz root quaternions")
    quat = quat / norm
    flips = np.sum(quat[:-1] * quat[1:], axis=1) < 0
    quat[1:] *= np.where(np.cumsum(flips) % 2, -1, 1)[:, None]
    joints = qpos[:, 7:]
    if names != JOINT_NAMES:
        joints = joints[:, [names.index(n) for n in JOINT_NAMES]]
    return qpos[:, :3], quat, joints, fps


load_stage2 = load_tienkung3_motion


SPEC = RobotSpec(
    name="tienkung3",
    mjcf_path=str(MJCF_PATH),
    joint_names=JOINT_NAMES,
    tracked_bodies=TRACKED_BODIES,
    feet=FEET, wrists=WRISTS, upper_body=TORSO, side_tokens=("l", "r"),
    # SDK sole cylinder centres are 46 mm below the ankle, with 12 mm radius.
    flat_ankle_height=0.058, contact_height=0.068,
    default_joint_pos=DEFAULT_JOINT_POS,
    action_scale={name: 0.25 * effort / kp for name, (kp, _, effort, _) in JOINTS.items()},
    com_body=TORSO,
    com_range=((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05)),
    robot_cfg=get_robot_cfg,
    motion_dir=str(REPO / "data/tienkung3"),
    motion_glob="**/*.npz",
    load_motion=load_tienkung3_motion,
)

# Stage 6. Terrain contact uses the SDK sole cylinders; explicit self pairs keep their MJCF settings.
EXTENDED_DR = DomainRandCfg(
    com_body="pelvis",
    startup_body_mass_range=None,  # Set to (0.8, 1.2) to sample body density at startup.
    solref_geoms=r"foot_(left|right)_(front|mid|strip)_(outer|inner|center)",
    solref_timeconst=(0.010, 0.020),
    solref_dampratio=(0.8, 1.2),
    armature_range=(0.8, 1.2),
    damping_range=(0.8, 1.2),
)
