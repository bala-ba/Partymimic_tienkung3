"""Record free-root, zero-action TienKung3 trials through PartyMimic's training action path."""

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from partymimic.dr import XiLayout
from partymimic.env import DECIMATION, PHYSICS_DT, TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import CONTROL_DT, MotionLib
from partymimic.robot import get_robot
from partymimic.tienkung3.tienkung3_constants import FEET, HOME, JOINTS

TRIALS = (("air", 1, True), ("short", 1, False), ("long", 10, False))


def stand_gain_scale(name, standing_pd):
    if standing_pd and name.startswith("ankle_pitch_"):
        return 12.
    if standing_pd and name.startswith("knee_pitch_"):
        return 3.
    return 1.


def standing_env(device, airborne, seconds, standing_pd):
    robot = get_robot("tienkung3")
    if standing_pd:
        original_cfg = robot.robot_cfg

        def stand_cfg():
            cfg = original_cfg()
            for actuator in cfg.articulation.actuators:
                scale = stand_gain_scale(actuator.target_names_expr[0], True)
                actuator.stiffness *= scale
                actuator.damping *= np.sqrt(scale)
            return cfg

        robot = replace(robot, robot_cfg=stand_cfg)
    home = np.array(HOME, dtype=np.float32)
    home[2] += 0.30 if airborne else 0.0
    # TrackingSim also evaluates tracking rewards/termination. Give it a static home
    # reference with enough frames for the trial and the MDP's lookahead.
    frames = np.tile(home, (round(seconds / CONTROL_DT) + 100, 1))
    kin = Kinematics(robot, device)
    motion = MotionLib(["home"], kin, device, lambda _: (frames[:, :3], frames[:, 3:7], frames[:, 7:], 50))
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=device), XiLayout(robot, device).dim)
    cfg = make_sim(robot)
    if airborne:
        cfg.mujoco.gravity = (0., 0., 0.)
    env = TrackingSim(cfg, 1, robot, motion, mdp, device, eval_mode=True, randomize=False, reset_noise=False)
    zero = torch.zeros(1, dtype=torch.long, device=device)
    env.reset(zero, frames=zero)  # Initialization only. Frame and trial time start together.
    env.scene.write_data_to_sim()
    env.refresh()
    np.testing.assert_array_equal(env.sim.data.qpos[0].cpu(), home)
    assert not env.sim.data.qvel.any() and not env.push_enabled and not env.randomize
    return env


class Recorder:
    def __init__(self, env):
        self.sim = env.sim
        self.m, self.d = self.sim.mj_model, self.sim.wp_data
        self.step_physics = self.sim.step
        self.rows = defaultdict(list)
        self.contacts = defaultdict(list)
        self.floor, = np.flatnonzero(self.m.geom_type == mj.mjtGeom.mjGEOM_PLANE)
        self.root = self.m.body("robot/pelvis").id
        self.feet = [self.m.body("robot/" + name).id for name in FEET]
        self.group = np.full(self.m.ngeom, 2)  # [left sole, right sole, remaining body]
        for side, body in enumerate(self.feet):
            sole = (self.m.geom_bodyid == body) & (self.m.geom_type == mj.mjtGeom.mjGEOM_CYLINDER)
            assert sole.sum() == 7
            self.group[sole] = side
        self.contact_ids = wp.array(np.arange(self.d.naconmax, dtype=np.int32), device=self.sim.wp_device)
        self.forces = wp.zeros(self.d.naconmax, dtype=wp.spatial_vector, device=self.sim.wp_device)

    def state(self):
        return self.d.qpos.numpy()[0].copy(), self.d.qvel.numpy()[0].copy(), self.d.time.numpy()[0].item()

    def step(self):
        # mj_step integrates qpos/qvel last. Contact, force and COM buffers belong
        # to the input pose of this very substep. Do not call forward in the loop.
        start = self.state()
        self.step_physics()
        self.record(*start)

    def record(self, qpos, qvel, sim_time):
        d, m = self.d, self.m
        tick = len(self.rows["time"])
        count = d.nacon.numpy().item()
        assert count <= d.naconmax and d.nefc.numpy().item() <= d.njmax
        assert not d.qfrc_applied.numpy().any() and not d.xfrc_applied.numpy().any()
        com = d.subtree_com.numpy()[0, self.root].copy()
        force = np.zeros((3, 3))
        slip = np.zeros(2)
        depth = np.zeros(2)
        support = []
        if count:
            with wp.ScopedDevice(self.sim.wp_device):
                mjw.contact_force(self.sim.wp_model, d, self.contact_ids, True, self.forces)
            f = self.forces.numpy()[:count, :3].copy()  # world force applied to geom[1]
            pair = d.contact.geom.numpy()[:count].copy()
            pos = d.contact.pos.numpy()[:count].copy()
            dist = d.contact.dist.numpy()[:count].copy()
            cvel = d.cvel.numpy()[0]
            for i, (a, b) in enumerate(pair):
                if self.floor not in (a, b):
                    continue
                g = b if a == self.floor else a
                group = self.group[g]
                reaction = f[i] if a == self.floor else -f[i]
                force[group] += reaction
                if group < 2:
                    depth[group] = max(depth[group], -dist[i])
                    if reaction[2] > 1.:  # loaded contact points for hull and slip speed
                        support.append(pos[i, :2])
                        twist = cvel[m.geom_bodyid[g]]
                        v = twist[3:] + np.cross(twist[:3], pos[i] - com)
                        slip[group] = max(slip[group], np.linalg.norm(v[:2]))
            for key, val in dict(tick=np.full(count, tick), geom=pair, pos=pos, force_on_geom2=f, dist=dist).items():
                self.contacts[key].append(val)
        margin = support_margin(support, com[:2])
        fields = dict(time=tick * PHYSICS_DT, sim_time=sim_time, qpos=qpos, qvel=qvel,
                      ctrl=d.ctrl.numpy()[0], torque=d.actuator_force.numpy()[0],
                      joint_force=d.qfrc_actuator.numpy()[0, 6:], com=com, ground_force=force,
                      foot_pos=d.xpos.numpy()[0, self.feet], sole_penetration=depth, slip_speed=slip,
                      support_margin=margin, ncontact=count)
        for name, value in fields.items():
            self.rows[name].append(np.copy(value))

    def save(self, path, env, done, seconds, standing_pd):
        # The last sample is a forward evaluation at exactly the terminal pose,
        # after the rollout. The preceding 200 Hz rows are actual solver steps.
        env.refresh()
        self.record(*self.state())
        m = self.m
        x = {name: np.asarray(items) for name, items in self.rows.items()}
        for name, width in (("tick", None), ("geom", 2), ("pos", 3), ("force_on_geom2", 3), ("dist", None)):
            items = self.contacts[name]
            empty = np.empty(0 if width is None else (0, width), dtype=int if name in ("tick", "geom") else float)
            x["contact_" + name] = np.concatenate(items) if items else empty
        assert len(x["time"]) == round(seconds / PHYSICS_DT) + 1
        np.testing.assert_allclose(x["time"], x["sim_time"], rtol=0, atol=0.0003)
        assert int(env.ep_step.item()) == len(done) == round(seconds / CONTROL_DT)
        assert m.nq == 36 and m.nv == 35 and m.nu == 29 and not m.neq
        assert m.jnt_type[0] == mj.mjtJoint.mjJNT_FREE and not m.body_gravcomp.any()
        names = env.spec.joint_names
        assert tuple(env.robot.actuator_names) == names
        np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(1, 30))
        np.testing.assert_array_equal(m.actuator_gear[:, 0], np.ones(29))
        gains = np.array([JOINTS[n] for n in names])
        scales = np.array([stand_gain_scale(n, standing_pd) for n in names])
        kp, kd, limits = gains[:, 0] * scales, gains[:, 1] * np.sqrt(scales), gains[:, 2]
        np.testing.assert_allclose(m.actuator_gainprm[:, 0], kp)
        np.testing.assert_allclose(m.actuator_biasprm[:, 1:3], np.column_stack((-kp, -kd)))
        assert m.actuator_forcelimited.all() and m.jnt_actfrclimited[1:].all()
        np.testing.assert_allclose(m.actuator_forcerange, np.column_stack((-limits, limits)))
        np.testing.assert_array_equal(m.jnt_actfrcrange[1:], m.actuator_forcerange)
        np.testing.assert_array_equal(x["ctrl"], np.broadcast_to(env.default_q.cpu().numpy(), x["ctrl"].shape))
        expected = np.clip(kp * (x["ctrl"] - x["qpos"][:, 7:]) - kd * x["qvel"][:, 6:], -limits, limits)
        np.testing.assert_allclose(x["torque"], expected, atol=2e-4, rtol=2e-5)
        np.testing.assert_allclose(x["joint_force"], x["torque"], atol=2e-4)
        for name, values in x.items():
            if name != "support_margin":
                assert np.isfinite(values).all(), name
        np.savez_compressed(path, **x, joint_names=names, torque_limits=limits, kp=kp, kd=kd,
                            geom_names=[m.geom(i).name for i in range(m.ngeom)], floor=self.floor,
                            geom_group=self.group, gravity=m.opt.gravity, mass=m.body_mass.sum(), device=env.device,
                            termination=done, control_dt=CONTROL_DT, physics_dt=PHYSICS_DT, standing_pd=standing_pd)
        print(f"{path}: {seconds} s, final pelvis z {x['qpos'][-1, 2]:.5f} m", flush=True)
        if not m.opt.gravity.any():
            return (not x["ncontact"].any() and np.abs(x["qpos"] - x["qpos"][0]).max() < 1e-6
                    and np.abs(x["qvel"]).max() < 1e-6 and np.abs(x["torque"]).max() < 1e-4)
        weight = -m.body_mass.sum() * m.opt.gravity[2]
        settled = (x["time"] >= .05) & (x["time"] <= .25)
        feet = x["ground_force"][settled, :2, 2].mean(axis=0)
        normal_load = (feet > 0).all() and abs(feet.sum() / weight - 1) <= .05
        if seconds == 1:
            return normal_load and x["sole_penetration"].max() < .001 and x["slip_speed"].max() < .01
        q = x["qpos"]
        up_z = 1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2)
        return (normal_load and np.min(up_z) >= np.cos(np.deg2rad(5)) and np.abs(q[:, 2] - q[0, 2]).max() <= .05
                and x["ground_force"][:, 2, 2].max() <= 1 and not any(done))


def support_margin(points, com):
    """Signed Euclidean distance to the loaded support boundary, including point/line support."""
    from scipy.spatial import ConvexHull

    pts = np.unique(np.asarray(points, dtype=float).reshape(-1, 2), axis=0)
    if not len(pts):
        return np.nan
    if len(pts) == 1:
        return -np.linalg.norm(com - pts[0])
    area = np.linalg.matrix_rank(pts - pts[0], tol=1e-7) == 2
    if area:
        hull = ConvexHull(pts)
        pts = pts[hull.vertices]
    else:
        axis = np.argmax(np.ptp(pts, axis=0))
        pts = pts[[pts[:, axis].argmin(), pts[:, axis].argmax()]]
    segment = np.roll(pts, -1, axis=0) - pts
    frac = np.clip(np.sum((com - pts) * segment, axis=1) / np.sum(segment ** 2, axis=1), 0, 1)
    distance = np.linalg.norm(com - (pts + frac[:, None] * segment), axis=1).min()
    inside = area and np.all(hull.equations[:, :2] @ com + hull.equations[:, 2] <= 0)
    return distance if inside else -distance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=Path("results/tienkung3_stage2"))
    parser.add_argument("--standing-pd", action="store_true", help="Test the alternate simulated knee/ankle gains")
    args = parser.parse_args()
    if args.standing_pd:
        args.out = args.out / "standing_pd"
    args.out.mkdir(parents=True, exist_ok=True)
    assert DECIMATION == 4 and PHYSICS_DT == 0.005 and CONTROL_DT == 0.02
    passed = []
    with torch.inference_mode():
        for name, seconds, airborne in TRIALS:
            env = standing_env(args.device, airborne, seconds, args.standing_pd)
            rec = Recorder(env)
            action = torch.zeros((1, 29), device=args.device)
            done = []
            with patch.object(env.sim, "step", rec.step):
                for _ in range(round(seconds / CONTROL_DT)):
                    done.append(bool(env.step(action)["term"].item()))
            ok = rec.save(args.out / f"{name}.npz", env, done, seconds, args.standing_pd)
            print(f"{name}: {'PASS' if ok else 'FAIL'}", flush=True)
            passed.append(ok)
    return 0 if all(passed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
