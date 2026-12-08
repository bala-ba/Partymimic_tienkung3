"""Verify the 29 signed policy channels against independent Retarget_X references."""

import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import torch
import yaml

from check_tienkung3_stand import standing_env
from partymimic.env import DECIMATION, PHYSICS_DT
from partymimic.motion import CONTROL_DT


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_mapping(out):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    with np.load(out / "air.npz") as src:
        actions = src["action"]
        offset = src["ctrl"][:, 0] - src["home"].astype(np.float32)
        target = actions * src["scale"]
        joint_names = src["joint_names"].tolist()
        left, right = (joint_names.index(f"knee_pitch_{s}_joint") for s in ("l", "r"))
        trial = np.flatnonzero(actions[:, left] > 0).item()
        t, q = src["time"][trial], src["qpos"][trial, :, 7:]
    fig = Figure(figsize=(13, 4.1), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    for ax, sign in zip(axes[:2], (1, -1)):
        keep = (sign * actions).max(axis=1) > 0
        observed = offset[keep] / target[keep].sum(axis=1, keepdims=True)
        ax.imshow(observed, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
        ticks = [0, 3, 6, 9, 12, 15, 18, 22, 25, 28]
        ax.set(xticks=ticks, yticks=ticks, xlabel="Measured ctrl index", ylabel="Policy action index",
               title=f"{'Positive' if sign > 0 else 'Negative'} command   |   blue = full target step")
    ax = axes[2]
    ax.plot(t, q[:, left], label="Left knee angle")
    ax.plot(t, q[:, right], label="Right knee angle")
    ax.axhline(offset[trial, left] + q[0,left], ls="--", color="C0", label="Left knee target")
    ax.axhline(q[0,right], ls=":", color="C1", label="Right knee target")
    ax.set(xlabel="Time (s)", ylabel="Joint angle (rad)", title=f"Left knee command   |   action {left}")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(out / "mapping.png", dpi=150)


def check_model(env, source, names, kp, kd):
    m = env.sim.mj_model
    assert len(set(names)) == m.nu == 29 and m.njnt == 30
    assert names == env.spec.joint_names == env.robot.joint_names == env.robot.actuator_names
    assert names == tuple(source.joint(i).name for i in range(1, source.njnt))
    home = source.key("home").qpos[7:].copy()
    limits = source.actuator_ctrlrange.copy()
    scale = .25 * limits[:, 1] / kp
    joint_ids = np.array([m.joint("robot/" + n).id for n in names])
    ctrl_ids = np.array([m.actuator("robot/" + n).id for n in names])
    for i, n in enumerate(names):
        assert source.actuator(i).name == n and source.actuator_trnid[i, 0] == source.joint(n).id
    for actual, expected in (
        (joint_ids, np.arange(1, 30)), (ctrl_ids, np.arange(29)),
        (m.actuator_trnid[:, 0], joint_ids), (m.jnt_qposadr[joint_ids], np.arange(7, 36)),
        (m.jnt_dofadr[joint_ids], np.arange(6, 35)),
        (env.robot.indexing.joint_ids.cpu(), joint_ids), (env.robot.indexing.ctrl_ids.cpu(), ctrl_ids),
        (env.robot.indexing.joint_q_adr.cpu(), m.jnt_qposadr[joint_ids]),
        (env.robot.indexing.joint_v_adr.cpu(), m.jnt_dofadr[joint_ids]),
        (m.jnt_range[joint_ids], source.jnt_range[1:]), (m.jnt_axis[joint_ids], source.jnt_axis[1:]),
        (m.actuator_gear, source.actuator_gear), (m.actuator_gear[:, 0], np.ones(29)),
        (m.actuator_gainprm[:, 0], kp), (m.actuator_biasprm[:, 1:3], -np.column_stack((kp, kd))),
        (m.actuator_forcerange, limits), (m.jnt_actfrcrange[joint_ids], limits),
        (env.alpha.cpu(), scale), (env.default_q.cpu(), home), (m.key_qpos[0, 7:], home),
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8)
    assert (m.jnt_type[joint_ids] == mj.mjtJoint.mjJNT_HINGE).all()
    assert (m.actuator_trntype == mj.mjtTrn.mjTRN_JOINT).all()
    assert m.jnt_limited[joint_ids].all() and m.jnt_actfrclimited[joint_ids].all() and m.actuator_forcelimited.all()
    assert m.jnt_type[0] == mj.mjtJoint.mjJNT_FREE and not m.neq
    assert m.opt.timestep == PHYSICS_DT and not env.randomize and not env.reset_noise and not env.push_enabled
    return home, scale


def reset_home(env):
    zero = torch.zeros(1, dtype=torch.long, device=env.device)
    env.reset(zero, frames=zero)
    env.done_eval.zero_()
    env.failed_eval.zero_()
    env.scene.write_data_to_sim()
    env.refresh()
    data = env.sim.data
    expected_pose = torch.cat((env.motion.root_p[0], env.default_q.new_tensor([1., 0., 0., 0.]), env.default_q))
    torch.testing.assert_close(data.qpos[0], expected_pose, rtol=0, atol=0)
    torch.testing.assert_close(data.ctrl[0], env.default_q, rtol=0, atol=0)
    assert not data.qvel.any() and not data.time[0].item() and not env.ep_step.item()


def trajectory(env, action, controls):
    d = env.sim.data
    advance = env.sim.step
    rows = {key: [] for key in ("time", "qpos", "qvel", "entity_target", "ctrl", "motor_torque", "joint_torque", "ncontact")}

    def record_step():
        # Solver forces correspond to the pre-integration q and qdot of the same substep.
        for key, value in (("time", d.time[0]), ("qpos", d.qpos[0]), ("qvel", d.qvel[0]),
                           ("entity_target", env.robot.data.joint_pos_target[0]), ("ctrl", d.ctrl[0])):
            rows[key].append(value.clone())
        advance()
        rows["motor_torque"].append(d.actuator_force[0].clone())
        rows["joint_torque"].append(d.qfrc_actuator[0, 6:].clone())
        rows["ncontact"].append(d.nacon[0].clone())

    with patch.object(env.sim, "step", record_step):
        for _ in range(controls):
            env.step(action)
    rows["time"].append(d.time[0].clone())
    rows["qpos"].append(d.qpos[0].clone())
    rows["qvel"].append(d.qvel[0].clone())
    assert env.ep_step.item() == controls
    trace = {k: torch.stack(v).cpu().numpy() for k, v in rows.items()}
    np.testing.assert_allclose(trace["time"], PHYSICS_DT * np.arange(controls * DECIMATION + 1), atol=3e-5)
    return trace


def saturation_probe(env, j, sign, kd, limits):
    # With target=q=home, -Kd*qdot alone requests 115% of the signed limit.
    # Evaluate the production solver at this state without integrating the test velocity.
    reset_home(env)
    speed = torch.zeros_like(env.default_q)[None]
    bound = limits[j, int(sign > 0)]
    speed[0, j] = -1.15 * bound / kd[j]
    env.robot.write_joint_velocity_to_sim(speed)
    env.refresh()
    d = env.sim.data
    command = d.ctrl[0].cpu().numpy().copy()
    q = d.qpos[0, 7:].cpu().numpy().copy()
    dq = d.qvel[0, 6:].cpu().numpy().copy()
    motor = d.actuator_force[0].cpu().numpy().copy()
    joint = d.qfrc_actuator[0, 6:].cpu().numpy().copy()
    np.testing.assert_array_equal(command, q)
    np.testing.assert_array_equal(dq, speed[0].cpu())
    raw = -kd * dq
    np.testing.assert_allclose(raw[j], 1.15 * bound, rtol=1e-6)
    np.testing.assert_allclose(motor, np.clip(raw, limits[:, 0], limits[:, 1]), atol=2e-5)
    np.testing.assert_allclose(joint, motor, atol=2e-5)
    assert not d.time[0].item()
    return dict(q=q, dq=dq, ctrl=command, raw=raw, motor_torque=motor, joint_torque=joint)


def evaluate(x, j, a, home, scale, kp, kd, bounds, limits, airborne):
    target = home + scale * a
    q, v = x["qpos"][:, 7:], x["qvel"][:, 6:]
    ctrl = x["ctrl"]
    torque = x["motor_torque"]
    drive = target[j] - home[j]
    # Expected commands and gains come from the independent source, while dispatch is observed by name and address.
    raw = kp * (target - q[:-1]) - kd * v[:-1]
    clipped = np.clip(raw, limits[:, 0], limits[:, 1])
    pd_error = np.max(abs(torque - clipped))
    other = np.arange(len(home)) != j
    off_error = np.max(abs(ctrl[:, other] - home[other].astype(np.float32)))
    tail = slice(-round(.5 / PHYSICS_DT), None)
    tail_speed = np.max(abs(v[tail]))
    tail_ptp = np.ptp(q[tail], axis=0).max()
    final_error = abs(target[j] - q[-1, j])
    unsat = (raw[:, j] > limits[j, 0]) & (raw[:, j] < limits[j, 1])
    vel = v[:-1, j][unsat].astype(float)
    damping_torque = kp[j] * (target[j] - q[:-1, j][unsat]) - torque[unsat, j]
    measured_kd = float(vel @ damping_torque / (vel @ vel)) if np.any(vel) else np.nan
    metrics = dict(action=float(a[j]), target_rad=target[j], measured_ctrl_rad=ctrl[0,j],
                   off_target_max_rad=off_error, kp_measured=torque[0,j] / drive, kd_measured=measured_kd,
                   initial_torque_expected_Nm=kp[j]*drive, initial_torque_actual_Nm=torque[0,j],
                   max_pd_error_Nm=pd_error, max_gear_error_Nm=np.max(abs(x["joint_torque"] - torque)),
                   final_q_rad=q[-1,j], final_error_rad=final_error, other_q_peak_rad=np.max(abs(q[:,other]-home[other])),
                   other_torque_peak_Nm=np.max(abs(torque[:,other])), last_window_max_speed_rad_s=tail_speed,
                   last_window_q_span_rad=tail_ptp, peak_contacts=x["ncontact"].max())
    checks = {
        "finite": all(np.isfinite(arr).all() for arr in x.values()),
        "target": np.max(abs(x["entity_target"] - target)) < 1e-6 and np.max(abs(ctrl - target)) < 1e-6
                  and off_error == 0 and np.array_equal(x["entity_target"], ctrl),
        "limits": np.all((ctrl >= bounds[:, 0]) & (ctrl <= bounds[:, 1]))
                  and np.all((q >= bounds[:, 0] - 1e-6) & (q <= bounds[:, 1] + 1e-6)),
        "initial_pd": abs(torque[0,j] - kp[j]*drive) < 2e-5 and np.max(abs(torque[0,other])) < 2e-5,
        "moving_pd": pd_error < 2e-4 and np.isclose(measured_kd, kd[j], rtol=2e-4, atol=3e-4),
        "gear": metrics["max_gear_error_Nm"] < 2e-5,
        "force_limits": np.all((torque >= limits[:,0]-1e-5) & (torque <= limits[:,1]+1e-5)),
    }
    if airborne:
        checks.update(no_contact=x["ncontact"].max() == 0, direction=(q[1,j] - q[0,j]) * drive > 0,
                      response=final_error <= max(.006, .12 * abs(drive)), settled=tail_speed < .05 and tail_ptp < .002)
    metrics["failed_checks"] = ",".join(k for k, ok in checks.items() if not ok)
    return metrics


def run(args):
    cfg = yaml.safe_load((args.retarget_x / "configs/robots/tiangong3.yaml").read_text())
    source = mj.MjModel.from_xml_path(str(args.retarget_x / cfg["model"]["headless_scene"]))
    names = tuple(cfg["joint_names"])
    kp, kd = np.array(cfg["pd"]["kp"]), np.array(cfg["pd"]["kd"])
    bounds, limits = source.jnt_range[1:], source.actuator_ctrlrange
    signed = [(i, sign) for i in range(29) for sign in (1, -1)]
    all_trials, probes = [], []
    args.out.mkdir(parents=True, exist_ok=True)
    for mode, controls in (("air", 100), ("ground", 5)):
        env = standing_env(args.device, airborne=mode == "air", seconds=controls * CONTROL_DT, standing_pd=False)
        home, scale = check_model(env, source, names, kp, kd)
        gravity = [0., 0., 0.] if mode == "air" else [0., 0., -9.81]
        np.testing.assert_allclose(env.sim.mj_model.opt.gravity, gravity)
        traces = []
        actions = []
        for j, sign in signed:
            reset_home(env)
            room = abs(bounds[j, int(sign > 0)] - home[j])
            action = np.zeros(29, dtype=np.float32)
            action[j] = sign * min(.5, .08 / scale[j], .5 * room / scale[j])
            target = home + scale * action
            assert np.all((bounds[:,0] < target) & (target < bounds[:,1]))
            trace = trajectory(env, torch.from_numpy(action).to(env.device)[None], controls)
            row = evaluate(trace, j, action, home, scale, kp, kd, bounds, limits, mode == "air")
            all_trials.append(dict(mode=mode, action_index=j, joint_name=names[j], direction=sign, **row))
            if row["failed_checks"]:
                print(f"{mode} {names[j]} {sign:+}: {row['failed_checks']}", flush=True)
            traces.append(trace)
            actions.append(action)
            if mode == "air":
                probes.append(saturation_probe(env, j, sign, kd, limits))
        np.savez_compressed(args.out / f"{mode}.npz", **{k: np.stack([t[k] for t in traces]) for k in traces[0]},
                            action=actions, joint_names=names, home=home, scale=scale, kp=kp, kd=kd, joint_range=bounds,
                            torque_range=limits, gravity=gravity, device=args.device)
        print(f"{mode}: recorded 58 independent trials", flush=True)
    # Finish in the ordinary gravity/PD environment, at home with zero target offsets.
    reset_home(env)
    np.testing.assert_allclose(env.sim.mj_model.opt.gravity, [0., 0., -9.81])
    mapping = []
    for j, name in enumerate(names):
        joint = env.sim.mj_model.joint("robot/" + name)
        actuator = env.sim.mj_model.actuator("robot/" + name)
        mapping.append(dict(action_index=j, joint_name=name, joint_id=joint.id, qpos_adr=joint.qposadr.item(),
                            qvel_adr=joint.dofadr.item(), ctrl_id=actuator.id, transmitted_joint=actuator.trnid[0],
                            home_rad=home[j], scale_rad=scale[j], kp=kp[j], kd=kd[j], gear=actuator.gear[0],
                            lower_rad=bounds[j,0], upper_rad=bounds[j,1],
                            action_min_from_home=(bounds[j,0] - home[j]) / scale[j],
                            action_max_from_home=(bounds[j,1] - home[j]) / scale[j],
                            ctrl_limited=bool(actuator.ctrllimited.item()), limit_Nm=limits[j,1],
                            sat_plus_Nm=probes[2*j]["joint_torque"][j], sat_minus_Nm=probes[2*j+1]["joint_torque"][j]))
    np.savez_compressed(args.out / "saturation.npz", **{k: np.stack([p[k] for p in probes]) for k in probes[0]},
                        joint_names=names, action_index=[j for j, _ in signed], direction=[s for _, s in signed])
    write_csv(args.out / "mapping.csv", mapping)
    write_csv(args.out / "trials.csv", all_trials)
    plot_mapping(args.out)
    failures = [row for row in all_trials if row["failed_checks"]]
    print(f"{len(all_trials)-len(failures)}/{len(all_trials)} signed action trials passed; 58/58 signed saturation probes passed.")
    return bool(failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--retarget-x", type=Path, default=Path("assets/tienkung3/reference/retarget_x"))
    parser.add_argument("--out", type=Path, default=Path("results/tienkung3_stage3"))
    with torch.inference_mode():
        raise SystemExit(int(run(parser.parse_args())))
