"""Validate the Stage 1 robot against xGMR, Retarget_X and the actual tracking simulator."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import yaml

from partymimic.dr import XiLayout
from partymimic.env import TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import MotionLib
from partymimic.robot import get_robot
from partymimic.rotations import quat_to_mat


SOLE_PARTS = ("front_outer", "front_inner", "mid_outer", "mid_inner", "strip_outer", "strip_center", "strip_inner")
SOLE_NAMES = {side: tuple(f"foot_{side}_{part}" for part in SOLE_PARTS) for side in ("left", "right")}
SELF_FEET = {f"foot_{side}_{k}_collision" for side in ("l", "r") for k in range(1, 5)}


def compare_bodies(source, model, prefix):
    for i in range(1, source.nbody):
        original = source.body(i)
        body = model.body(prefix + original.name)
        for field in ("mass", "inertia", "ipos", "iquat", "pos", "quat"):
            np.testing.assert_allclose(getattr(body, field), getattr(original, field), atol=1e-12)
        if original.mass.item() > 0:
            inertia = body.inertia
            assert (inertia > 0).all() and 2 * max(inertia) <= sum(inertia) + 1e-10, original.name
        else:
            assert original.name in ("toe_l_link", "toe_r_link") and body.jntnum.item() == 0


def check_actuation(robot, env, source, gains, home):
    model, entity = env.sim.mj_model, env.robot
    names = tuple(gains["joint_names"])
    assert (model.nq, model.nv, model.njnt, model.nu) == (36, 35, 30, 29)
    assert names == robot.joint_names == entity.joint_names == entity.actuator_names
    assert names == tuple(source.joint(i).name for i in range(1, 30))
    for adr, start in (("joint_ids", 1), ("joint_q_adr", 7), ("joint_v_adr", 6), ("ctrl_ids", 0)):
        np.testing.assert_array_equal(getattr(entity.indexing, adr).cpu(), np.arange(start, start + 29))
    np.testing.assert_array_equal(model.actuator_trnid[:, 0], np.arange(1, 30))
    for field in ("jnt_axis", "jnt_range", "jnt_limited", "jnt_actfrcrange",
                  "dof_armature", "dof_damping", "dof_frictionloss"):
        np.testing.assert_array_equal(getattr(model, field), getattr(source, field))
    kp, kd = np.array(gains["pd"]["kp"]), np.array(gains["pd"]["kd"])
    np.testing.assert_array_equal(model.actuator_gainprm[:, 0], kp)
    np.testing.assert_array_equal(model.actuator_biasprm[:, 1], -kp)
    np.testing.assert_array_equal(model.actuator_biasprm[:, 2], -kd)
    np.testing.assert_array_equal(model.actuator_forcerange, source.actuator_ctrlrange)
    assert model.actuator_forcelimited.all()
    np.testing.assert_array_equal(model.actuator_gear, source.actuator_gear)
    np.testing.assert_array_equal(model.actuator_gear[:, 0], np.ones(29))
    np.testing.assert_allclose(robot.action_scale_list(), 0.25 * source.actuator_ctrlrange[:, 1] / kp)
    np.testing.assert_array_equal(model.key_qpos[0], home)
    np.testing.assert_array_equal(model.key_ctrl[0], home[7:])
    np.testing.assert_array_equal(model.key_qvel[0], np.zeros(35))
    np.testing.assert_allclose(entity.data.default_root_state[0].cpu(), [*home[:7], *np.zeros(6)], atol=1e-7)
    np.testing.assert_allclose(env.default_q.cpu(), home[7:], atol=1e-7)
    assert not entity.data.default_joint_vel.any()
    # Distinct values on every channel detect a permutation in the actual policy -> ctrl path.
    action = torch.linspace(-0.08, 0.08, 29, device=env.device).reshape(1, 29)
    env.step(action)
    expected = env.default_q + env.alpha * action
    torch.testing.assert_close(env.sim.data.ctrl[:, entity.indexing.ctrl_ids], expected)
    assert torch.isfinite(env.sim.data.qpos).all() and torch.isfinite(env.sim.data.qvel).all()


def geom_name(model, i):
    return model.geom(int(i)).name.removeprefix("robot/")


def explicit_pairs(model):
    return {tuple(sorted((geom_name(model, a), geom_name(model, b)))): i
            for i, (a, b) in enumerate(zip(model.pair_geom1, model.pair_geom2, strict=True))}


def excluded_bodies(model):
    names = lambda i: model.body(i).name.removeprefix("robot/")
    return {frozenset((names(int(s) >> 16), names(int(s) & 65535))) for s in model.exclude_signature}


def check_soles(model, sdk_urdf):
    sdk = ET.parse(sdk_urdf) if sdk_urdf else None
    for side, names in SOLE_NAMES.items():
        link = f"ankle_roll_{side[0]}_link"
        body = model.body("robot/" + link)
        if sdk is not None:
            entries = {c.attrib["name"]: c for c in sdk.findall(f"./link[@name='{link}']/collision")}
            assert set(names) == entries.keys()
        for name in names:
            g = model.geom("robot/" + name)
            assert g.type[0] == mj.mjtGeom.mjGEOM_CYLINDER and g.bodyid[0] == body.id
            if sdk is not None:
                cylinder = entries[name].find("geometry/cylinder").attrib
                origin = entries[name].find("origin").attrib
                np.testing.assert_allclose(g.size[:2], [float(cylinder["radius"]), float(cylinder["length"]) / 2])
                np.testing.assert_allclose(g.pos, np.fromstring(origin["xyz"], sep=" "))
                quat = np.zeros(4)
                mj.mju_euler2Quat(quat, np.fromstring(origin["rpy"], sep=" "), "XYZ")
                np.testing.assert_allclose(abs(quat @ g.quat), 1, atol=1e-12, rtol=0)


def check_collision_model(source, model):
    original, active = explicit_pairs(source), explicit_pairs(model)
    floor_names = {g for pair in original if "floor" in pair for g in pair if g != "floor"}
    assert len(original) == 102 and len(floor_names) == 39 and len(active) == model.npair == 63
    assert active.keys() == {pair for pair in original if "floor" not in pair}
    excludes = excluded_bodies(model)
    assert excludes == excluded_bodies(source) and len(excludes) == 20
    welded_excludes = {
        frozenset(model.body_weldid[[int(s) >> 16, int(s) & 65535]]) for s in model.exclude_signature
    }
    planes = np.flatnonzero(model.geom_type == mj.mjtGeom.mjGEOM_PLANE)
    assert len(planes) == 1
    floor = int(planes[0])
    collision = set()
    for i in range(model.ngeom):
        if i == floor:
            continue
        name = geom_name(model, i)
        if model.geom_type[i] == mj.mjtGeom.mjGEOM_MESH or name in SELF_FEET:
            assert model.geom_contype[i] == model.geom_conaffinity[i] == 0
        else:
            collision.add(name)
            assert (model.geom_contype[i], model.geom_conaffinity[i]) == (2, 1)
            assert model.geom_contype[floor] & model.geom_conaffinity[i]
            assert model.geom_priority[i] > model.geom_priority[floor]
            assert model.geom_condim[i] == 3
    assert collision == (floor_names - SELF_FEET).union(*SOLE_NAMES.values())
    for pair, i in active.items():
        for field in ("pair_dim", "pair_solref", "pair_solimp", "pair_friction", "pair_margin", "pair_gap"):
            np.testing.assert_array_equal(getattr(model, field)[i], getattr(source, field)[original[pair]])
        bodies = model.geom_bodyid[[model.pair_geom1[i], model.pair_geom2[i]]]
        welded = model.body_weldid[bodies]
        assert welded[0] != welded[1]
        assert welded[0] != model.body_weldid[model.body_parentid[welded[1]]]
        assert welded[1] != model.body_weldid[model.body_parentid[welded[0]]]
        assert frozenset(welded) not in welded_excludes
    return floor


def warp_contacts(env, qpos):
    sim = env.sim
    sim.data.qpos[0].copy_(torch.as_tensor(qpos, device=env.device))
    sim.data.qvel.zero_()
    sim.forward()
    count = sim.wp_data.nacon.numpy().item()
    assert count <= sim.wp_data.naconmax
    return [set(map(int, pair)) for pair in sim.wp_data.contact.geom.numpy()[:count]]


def check_sole_rails(mjcf_path, bare):
    # A 90 x 20 mm support under each sole exercises the gap in the old foot outline.
    spec = mj.MjSpec.from_file(mjcf_path)
    pose = mj.MjData(bare)
    mj.mj_resetDataKeyframe(bare, pose, 0)
    mj.mj_forward(bare, pose)
    for side in SOLE_NAMES:
        xy = pose.geom(f"foot_{side}_strip_center").xpos[:2]
        spec.worldbody.add_geom(name="rail_" + side, type=mj.mjtGeom.mjGEOM_BOX,
                                pos=[*xy, -0.02], size=[0.045, 0.01, 0.02])
    model = spec.compile()
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    data.qpos[2] -= 0.002
    mj.mj_forward(model, data)
    force = np.zeros(6)
    loaded = set()
    for i, c in enumerate(data.contact):
        names = {geom_name(model, g) for g in c.geom}
        mj.mj_contactForce(model, data, i, force)
        for side in SOLE_NAMES:
            if names == {"rail_" + side, f"foot_{side}_strip_center"} and force[0] > 0:
                loaded.add(side)
    assert loaded == SOLE_NAMES.keys(), loaded


def check_contacts(source, env, home, floor, source_path):
    model = env.sim.mj_model
    d = mj.MjData(model)
    d.qpos[:] = home
    mj.mj_forward(model, d)
    assert not d.ncon
    feet = []
    for names in SOLE_NAMES.values():
        ids = [model.geom("robot/" + name).id for name in names]
        z = [mj.mj_geomDistance(model, d, floor, g, 1., None) for g in ids]
        assert abs(min(z)) < 1e-4
        feet.append(min(z))
    d.qpos[2] -= 0.002
    mj.mj_forward(model, d)
    foot_names = set()
    ref = source.pair("foot_l_1_collision__floor")
    for c in d.contact:
        assert floor in c.geom
        name = geom_name(model, next(g for g in c.geom if g != floor))
        foot_names.add(name)
        assert c.dim == ref.dim[0]
        np.testing.assert_allclose(c.solref, ref.solref)
        np.testing.assert_allclose(c.solimp, ref.solimp)
        np.testing.assert_allclose(c.friction[:2], ref.friction[:2])
    soles = set().union(*SOLE_NAMES.values())
    assert foot_names <= soles
    hits = warp_contacts(env, d.qpos)
    for names in SOLE_NAMES.values():
        assert foot_names.intersection(names)
        assert any({floor, model.geom("robot/" + name).id} in hits for name in names)
    assert all(floor in pair and geom_name(model, (pair - {floor}).pop()) in soles for pair in hits)
    # A supine body and deliberately crossed shins independently exercise both contact paths.
    d.qpos[:7] = (0, 0, 0.05, np.sqrt(0.5), 0, np.sqrt(0.5), 0)
    mj.mj_forward(model, d)
    assert any(floor in c.geom and any("pelvis" in geom_name(model, g) for g in c.geom) for c in d.contact)
    assert any(floor in pair and any("pelvis" in geom_name(model, g) for g in pair)
               for pair in warp_contacts(env, d.qpos))
    d.qpos[:] = home
    d.qpos[2] += 1
    for side, angle in (("l", -0.15), ("r", 0.15)):
        d.qpos[model.joint(f"robot/hip_roll_{side}_joint").qposadr] = angle
    mj.mj_forward(model, d)
    observed = {tuple(sorted(geom_name(model, g) for g in c.geom)) for c in d.contact}
    assert ("shin_lower_l_collision", "shin_lower_r_collision") in observed
    assert observed <= explicit_pairs(model).keys()
    hits = warp_contacts(env, d.qpos)
    assert {model.geom(f"robot/shin_lower_{s}_collision").id for s in ("l", "r")} in hits
    assert all(tuple(sorted(geom_name(model, g) for g in pair)) in explicit_pairs(model) for pair in hits)
    # Compare terrain masks with explicit floor pairs on the same sole geometry.
    ref_spec = mj.MjSpec.from_file(str(source_path))
    for pair in list(ref_spec.pairs):
        if "floor" in (pair.geomname1, pair.geomname2) and SELF_FEET.intersection((pair.geomname1, pair.geomname2)):
            ref_spec.delete(pair)
    for side, names in SOLE_NAMES.items():
        body = ref_spec.body(f"ankle_roll_{side[0]}_link")
        for name in names:
            g = model.geom("robot/" + name)
            body.add_geom(name=name, type=mj.mjtGeom.mjGEOM_CYLINDER, pos=g.pos, quat=g.quat,
                          size=g.size, contype=0, conaffinity=0)
            ref_spec.add_pair(geomname1=name, geomname2="floor", condim=int(ref.dim[0]),
                              solref=ref.solref, solimp=ref.solimp, friction=ref.friction)
    for i, actuator in enumerate(ref_spec.actuators):
        actuator.set_to_position(model.actuator_gainprm[i, 0], -model.actuator_biasprm[i, 2])
        actuator.ctrllimited = False
        actuator.forcelimited = True
        actuator.forcerange[:] = model.actuator_forcerange[i]
    ref_model = ref_spec.compile()
    for field in ("timestep", "integrator", "cone", "solver", "iterations", "ls_iterations",
                  "tolerance", "ccd_iterations", "disableflags", "impratio"):
        setattr(ref_model.opt, field, getattr(model.opt, field))
    ref_data = mj.MjData(ref_model)
    ref_data.qpos[:], ref_data.ctrl[:] = home, home[7:]
    mj.mj_resetDataKeyframe(model, d, 0)
    for _ in range(200):  # One second at PartyMimic's physics dt, PD targets held at home.
        mj.mj_step(model, d)
        mj.mj_step(ref_model, ref_data)
        np.testing.assert_allclose(d.qpos, ref_data.qpos, atol=1e-4)
        assert all(np.isfinite(a).all() for a in (d.qpos, d.qvel, d.qacc, d.actuator_force))
        assert all(floor in c.geom for c in d.contact)
    assert not d.warning.number.any()
    print("Home sole clearance (mm):", np.array(feet) * 1000, "pelvis z after 1 s:", d.qpos[2])


def check_fk(robot, kin, path, source, model, floor):
    names = robot.tracked_bodies
    assert names[0] == "pelvis" and len(set(names)) == len(names) == 14
    ids = [model.body("robot/" + n).id for n in names]
    assert np.all(model.body_jntnum[ids] == 1)
    assert [kin.body_names[i] for i in kin.tracked_idx] == list(names)
    with np.load(path) as clip:
        saved = [clip["link_names"].tolist().index(n) for n in names]
        qpos, pos, rot = clip["qpos"], clip["pos"][:, saved], clip["rot"][:, saved]
    p, quat, q, fps = robot.load_motion(str(path))
    assert fps == 50
    np.testing.assert_allclose(np.linalg.norm(quat, axis=1), 1, atol=2e-6)
    p, quat, q = map(torch.from_numpy, (p, quat, q))
    fk_pos, fk_rot, _, _ = kin.forward(p, quat_to_mat(quat), p * 0, p * 0, q, q * 0)
    np.testing.assert_allclose(fk_pos.numpy(), pos, atol=2e-6)
    np.testing.assert_allclose(fk_rot.numpy(), quat_to_mat(torch.from_numpy(rot)).numpy(), atol=3e-6)
    ds, dt = mj.MjData(source), mj.MjData(model)
    source_ids = [source.body(n).id for n in names]
    max_self_depth = 0.
    for frame in qpos:
        ds.qpos[:] = dt.qpos[:] = frame
        mj.mj_fwdPosition(source, ds)
        mj.mj_fwdPosition(model, dt)
        np.testing.assert_allclose(ds.xpos[source_ids], dt.xpos[ids], atol=1e-10)
        np.testing.assert_allclose(ds.xmat[source_ids], dt.xmat[ids], atol=1e-10)
        contacts = [c for c in dt.contact if floor not in c.geom]
        original = [c for c in ds.contact if source.geom("floor").id not in c.geom]
        signature = lambda m, c: (*sorted(geom_name(m, g) for g in c.geom), round(c.dist, 8))
        assert sorted(signature(source, c) for c in original) == sorted(signature(model, c) for c in contacts)
        max_self_depth = max(max_self_depth, max((-c.dist for c in contacts), default=0))
    print(f"{len(qpos)} frames, FK max |position error| {np.abs(fk_pos.numpy()-pos).max():.3g} m,"
          f" reference-matched max self penetration {max_self_depth*1000:.3g} mm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xgmr-assets", default=Path("assets/tienkung3"), type=Path, help="xGMR/assets/tienkung3")
    parser.add_argument("--retarget-x", default=Path("assets/tienkung3/reference/retarget_x"), type=Path, help="Retarget_X repository")
    parser.add_argument("--sdk-urdf", type=Path, help="Compare each sole cylinder against the Xmimic SDK URDF")
    parser.add_argument("--motion", default=sorted(Path("assets/tienkung3/reference/stage2").rglob("*.npz")), nargs="+", type=Path, help="Stage 2 conditioned_ref NPZ clips")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    robot = get_robot("tienkung3")
    source_path = args.xgmr_assets / "urdf/tiangong3_xgmr.xml"
    source = mj.MjModel.from_xml_path(str(source_path))
    gains = yaml.safe_load((args.retarget_x / "configs/robots/tiangong3.yaml").read_text())
    reference = mj.MjSpec.from_file(str(args.retarget_x / gains["model"]["headless_scene"]))
    reference_home = np.array(reference.key("home").qpos)
    bare = mj.MjModel.from_xml_path(robot.mjcf_path)
    assert (bare.nq, bare.nv, bare.nu, bare.nmesh) == (36, 35, 0, 39)
    assert not np.any(bare.geom_type == mj.mjtGeom.mjGEOM_PLANE)
    home = bare.key("home").qpos.copy()
    expected_home = reference_home.copy()
    expected_home[2] += 0.00123
    np.testing.assert_allclose(home, expected_home, atol=1e-12, rtol=0)
    compare_bodies(source, bare, "")
    check_sole_rails(robot.mjcf_path, bare)
    kin = Kinematics(robot, "cpu")
    sim_kin = kin if args.device == "cpu" else Kinematics(robot, args.device)
    motion = MotionLib([str(args.motion[0])], sim_kin, args.device, robot.load_motion)
    layout = XiLayout(robot, args.device)
    mdp = MDP(sim_kin, motion, torch.tensor(robot.default_joint_pos_list(), device=args.device), layout.dim)
    env = TrackingSim(make_sim(robot), 1, robot, motion, mdp, args.device, eval_mode=True, reset_noise=False)
    model = env.sim.mj_model
    for field in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "geom_friction",
                  "geom_solref", "geom_solimp", "actuator_gainprm", "actuator_biasprm", "qpos0"):
        assert np.isfinite(getattr(model, field)).all(), field
    compare_bodies(source, model, "robot/")
    check_soles(model, args.sdk_urdf)
    check_actuation(robot, env, source, gains, home)
    floor = check_collision_model(source, model)
    check_contacts(source, env, home, floor, source_path)
    for path in args.motion:
        print(path.name)
        check_fk(robot, kin, path, source, model, floor)
    print(f"Passed on {args.device}: {model.nmesh} meshes, {model.nu} position servos,"
          f" {model.body_mass.sum():.6f} kg, {model.npair} self pairs, {model.nexclude} excludes.")


if __name__ == "__main__":
    main()
