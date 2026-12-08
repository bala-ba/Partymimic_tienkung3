"""Read Stage 6 randomization, actuator latency and foot contacts in the training simulator."""

import argparse
import copy
import dataclasses
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp

from partymimic.dr import XiLayout
from partymimic.env import DECIMATION, TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import MotionLib
from partymimic.robot import training_robot
from partymimic.tienkung3.tienkung3_constants import HOME


def limits(x):
    return [float(x.min()), float(x.max())]


def make_env(robot, n, randomize):
    device = "cuda:0"
    home = np.repeat(np.asarray(HOME)[None], 64, axis=0)
    kin = Kinematics(robot, device)
    motion = MotionLib(["home"], kin, device, lambda _: (home[:, :3], home[:, 3:7], home[:, 7:], 50))
    layout = XiLayout(robot, device)
    default = torch.tensor(robot.default_joint_pos_list(), device=device)
    mdp = MDP(kin, motion, default, layout.dim, robot.sensing)
    return TrackingSim(make_sim(robot), n, robot, motion, mdp, device,
                       eval_mode=False, randomize=randomize, reset_noise=False)


def readback(env):
    dr, sim = env.randomizer, env.sim
    xi = {name: env.layout.get(env.xi, name) for name in env.layout.slices}
    near = torch.testing.assert_close

    near(sim.model.geom_friction[:, dr.friction_geoms, 0], xi["friction"].expand(-1, len(dr.friction_geoms)))
    com = sim.get_default_field("body_ipos")
    root = sim.mj_model.body("robot/pelvis").id
    assert dr.com_body_id.item() == root
    near(sim.model.body_ipos[:, dr.com_body_id] - com[dr.com_body_id], xi["com"])
    other = torch.arange(sim.mj_model.nbody, device=env.device) != dr.com_body_id
    near(sim.model.body_ipos[:, other], com[other].expand(env.N, -1, -1))

    model = sim.mj_model
    bodies = [i for i in range(model.nbody) if model.body(i).name.startswith("robot/") and model.body_mass[i] > 0]
    assert [model.body(i).name.removeprefix("robot/") for i in bodies] == list(env.spec.mass_body_names)
    scale = torch.ones_like(sim.model.body_mass[:])
    if "body_mass_scale" in xi:
        scale[:, bodies] = xi["body_mass_scale"]
    expected_mass = sim.get_default_field("body_mass") * scale
    expected_mass[:, dr.wrist_body_ids] += xi["payload"]
    near(sim.model.body_mass[:], expected_mass)
    inertia = sim.model.body_inertia[:].expand(env.N, -1, -1)
    near(inertia, sim.get_default_field("body_inertia") * scale[..., None], rtol=1e-5, atol=1e-12)
    expected_subtrees = expected_mass.clone()
    for body in reversed(range(1, model.nbody)):
        expected_subtrees[:, model.body_parentid[body]] += expected_subtrees[:, body]
    near(sim.model.body_subtreemass[:, 1:], expected_subtrees[:, 1:], atol=2e-5, rtol=1e-5)
    near(sim.model.geom_solref[:, dr.solref_geoms], xi["solref"][:, None, :].expand(-1, 14, -1))

    for name in ("armature", "damping"):
        field = "dof_" + name
        default = sim.get_default_field(field)[dr.dof_ids]
        near(getattr(sim.model, field)[:, dr.dof_ids] / default, xi[name])
        lo, hi = getattr(env.spec.dr, name + "_range")
        assert (xi[name] >= lo).all() and (xi[name] <= hi).all()
    for field in ("actuator_gainprm", "actuator_biasprm"):
        actual = getattr(sim.model, field)[:]
        near(actual, sim.get_default_field(field).expand_as(actual))
    assert torch.isfinite(env.layout.normalize(env.xi)).all()

    fields = {}
    for name, value in xi.items():
        fields[name] = [limits(axis) for axis in value.T] if name in ("com", "solref", "payload") else limits(value)
    return fields


def check_body_constants(env):
    """Independently recompute the inverse reference inertias on native MuJoCo."""
    sim = env.sim
    model = copy.copy(sim.mj_model)
    data = mujoco.MjData(model)
    max_relative_error = 0.
    for world in (0, env.N // 2, env.N - 1):
        for field in ("body_ipos", "body_mass", "body_inertia", "dof_armature"):
            values = getattr(sim.model, field)[:]
            getattr(model, field)[:] = values[0 if values.shape[0] == 1 else world].cpu().numpy()
        mujoco.mj_setConst(model, data)
        native = model.dof_invweight0
        warp = sim.model.dof_invweight0[world].cpu().numpy()
        np.testing.assert_allclose(warp, native, rtol=2e-4, atol=1e-6)
        max_relative_error = max(max_relative_error, float(np.max(np.abs(warp - native) / native)))
    return max_relative_error


def check_reset_and_delay(env):
    ids = torch.arange(env.N, device=env.device)
    frames = torch.zeros_like(ids)
    bounds = env.spec.dr.startup_body_mass_range
    assert ("body_mass_scale" in env.layout.slices) == (bounds is not None)
    if bounds is not None:
        startup = env.layout.get(env.xi, "body_mass_scale").clone()
        lo, hi = bounds
        assert (startup >= lo).all() and (startup <= hi).all()
        if lo < hi:
            assert (startup.std(0) > 0).all() and (startup.std(1) > 0).all()
    readback(env)
    recompute_error = check_body_constants(env)
    env.reset(ids, frames)
    if bounds is not None:
        assert torch.equal(startup, env.layout.get(env.xi, "body_mass_scale"))
    empty = (env.layout.get(env.xi, "payload") == 0).all(1)
    result = {
        "startup_and_reset": readback(env), "xi_dim": env.layout.dim,
        "payload_empty_share": float(empty.float().mean()), "actuator_gains_match_compiled": True,
        "com_body": env.spec.com_body, "startup_body_mass_range": bounds, "mass_body_names": env.spec.mass_body_names,
        "robot_total_mass_with_payload_kg": limits(env.sim.model.body_subtreemass[:, env.randomizer.com_body_id]),
        "native_dof_invweight0_max_relative_error": recompute_error,
    }
    mask = ids % 2 == 0
    for mode in ("indexed", "masked"):
        prev = env.xi.clone()
        if mode == "indexed":
            env.reset(ids[mask], frames[mask])
        else:
            env.reset_masked(mask, frames)
        assert torch.equal(prev[~mask], env.xi[~mask])
        for name, section in env.layout.slices.items():
            if name in ("friction", "com", "payload", "body_mass_scale"):
                assert torch.equal(prev[:, section], env.xi[:, section])
            else:
                assert not torch.equal(prev[mask, section], env.xi[mask, section])
        readback(env)

    state = env.state()
    bias = env.layout.get(env.xi, "joint_offset")
    near = torch.testing.assert_close
    near(env.mdp.obs(state, env.a_prev, env.xi, env.f)[:, :env.J], state[4] - env.default_q - bias)
    model = env.sim.mj_model
    joints = [model.joint("robot/" + name).id for name in env.spec.joint_names]
    actuators = [np.flatnonzero(model.actuator_trnid[:, 0] == joint).item() for joint in joints]
    original_step = env.sim.step
    commands = []

    def record_step():
        commands.append(env.sim.data.ctrl[:, actuators].clone())
        original_step()

    env.sim.step = record_step
    result["substep_sequences"] = {}
    old_action = torch.full_like(env.a_prev, -.3)
    new_action = torch.full_like(env.a_prev, .5)
    old = env.default_q + bias + env.alpha * old_action
    new = env.default_q + bias + env.alpha * new_action
    env.set_act_lag(4, 4)
    try:
        transition = env.step_core(old_action)
        for cmd in commands:
            near(cmd, old)
        near(transition["a_prev"], torch.zeros_like(old_action))
        previous_target = old
        for lag in range(DECIMATION + 1):
            action, target = (new_action, new) if lag % 2 == 0 else (old_action, old)
            env.set_act_lag(lag, lag)
            previous_action = env.a_prev.clone()
            commands.clear()
            transition = env.step_core(action)
            near(transition["a_prev"], previous_action)
            assert len(commands) == DECIMATION
            for k, cmd in enumerate(commands):
                near(cmd, previous_target if k < lag else target)
            result["substep_sequences"][lag] = ["previous"] * lag + ["current"] * (DECIMATION - lag)
            previous_target = target

        env.set_act_lag(1, 4)
        commands.clear()
        env.step_core(old_action)
        lag_counts = torch.stack([(cmd - new).abs().amax(1) < 1e-6 for cmd in commands]).sum(0)
        counts = torch.bincount(lag_counts, minlength=5).tolist()
        assert counts[0] == 0 and all(counts[1:])
        result["random_lag_histogram"] = counts[1:]
        env.reset_masked(mask, frames)
        near(env.prev_target[mask], env.default_q.expand(int(mask.sum()), -1))
        near(env.a_prev[mask], torch.zeros_like(env.a_prev[mask]))
        near(env.prev_target[~mask], old[~mask])
        env.set_act_lag(4, 4)
        commands.clear()
        env.step_core(new_action)
        target = env.default_q + env.layout.get(env.xi, "joint_offset") + env.alpha * new_action
        for cmd in commands:
            near(cmd[mask], target[mask])
            near(cmd[~mask], old[~mask])
    finally:
        env.sim.step = original_step

    fixed = dataclasses.replace(env.spec.dr, friction_range=(.7, .7), armature_range=(1., 1.),
                                damping_range=(1., 1.), solref_timeconst=(.01, .01), solref_dampratio=(1., 1.))
    layout = XiLayout(dataclasses.replace(env.spec, dr=fixed), env.device)
    assert torch.isfinite(layout.normalize(layout.center)).all() and (layout.scale > 0).all()
    result["fixed_ranges_min_normalizer_scale"] = float(layout.scale.min())
    return result


def sliding_contact(robot):
    env = make_env(robot, 4, False)
    ids = torch.arange(4, device=env.device)
    env.reset(ids, torch.zeros_like(ids))
    sim, dr = env.sim, env.randomizer
    near = torch.testing.assert_close
    if "body_mass_scale" in env.layout.slices:
        scale = env.layout.get(env.xi, "body_mass_scale")
        near(scale, torch.ones_like(scale))
    for field in ("body_mass", "body_inertia"):
        actual = getattr(sim.model, field)[:]
        near(actual, sim.get_default_field(field).expand_as(actual))
    mu = torch.tensor([.3, 1.2, .3, 1.2], device=env.device)
    solref = torch.tensor([[.01, .8], [.01, .8], [.02, 1.2], [.02, 1.2]], device=env.device)
    sim.model.geom_friction[:, dr.ground_geoms, 0] = .3
    sim.model.geom_friction[:, dr.friction_geoms, 0] = mu[:, None]
    sim.model.geom_solref[:, dr.solref_geoms] = solref[:, None, :]
    vel = torch.zeros(4, 6, device=env.device)
    vel[:, 0] = 1.
    env.robot.write_root_link_velocity_to_sim(vel, env_ids=ids)

    def foot_x():
        return env.mdp.kin.forward(*env.state())[0][:, env.mdp.feet, 0].mean(1)

    start_root = sim.data.qpos[:, 0].clone()
    start_foot = foot_x()
    impulse = torch.zeros(4, device=env.device)
    original_step = sim.step

    def measure_impulse():
        original_step()
        impulse.add_(sim.data.qfrc_constraint[:, 0] * sim.mj_model.opt.timestep)

    floor = np.flatnonzero(sim.mj_model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE).item()
    seen = torch.zeros(4, dtype=torch.bool, device=env.device)
    sim.step = measure_impulse
    try:
        for _ in range(8):
            env.step_core(torch.zeros_like(env.a_prev))
            data = sim.wp_data
            n = data.nacon.numpy().item()
            geom = wp.to_torch(data.contact.geom)[:n]
            valid = (geom == floor).any(1) & torch.isin(geom, dr.solref_geoms).any(1)
            worlds = wp.to_torch(data.contact.worldid)[:n][valid].long()
            seen[worlds] = True
            torch.testing.assert_close(wp.to_torch(data.contact.friction)[:n][valid, 0], mu[worlds])
            torch.testing.assert_close(wp.to_torch(data.contact.solref)[:n][valid], solref[worlds])
    finally:
        sim.step = original_step

    assert seen.all()
    foot = (foot_x() - start_foot).tolist()
    assert foot[0] > foot[1] + .005 and foot[2] > foot[3] + .005
    assert (impulse < 0).all()  # contact opposes the initial horizontal velocity
    assert abs(foot[3] - foot[1]) > .001  # same friction, different solref
    return {
        "initial_vx_m_s": 1., "duration_s": .16, "friction": mu.tolist(), "solref": solref.tolist(),
        "root_travel_x_m": (sim.data.qpos[:, 0] - start_root).tolist(), "foot_travel_x_m": foot,
        "ground_impulse_x_Ns": impulse.tolist(), "end_vx_m_s": sim.data.qvel[:, 0].tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(610)
    robot = training_robot("tienkung3", {"dr_profile": "extended", "wrist_payload": 2, "payload_p0": .25})
    result = check_reset_and_delay(make_env(robot, 256, True))
    result["sliding_contact"] = sliding_contact(robot)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
