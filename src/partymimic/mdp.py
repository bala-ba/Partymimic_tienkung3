"""Analytic MDP heads shared by the simulator and the world model (SuperMimic paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: root position, rotation matrix, world linear/angular
velocity of the root link frame, joint positions and velocities. ``J`` is the number of joints.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import stage8_terrain, terrain
from .kinematics import Kinematics
from .motion import CONTROL_DT, SPARSE5_ERR, MotionLib
from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, mat_to_quat, rot_angle_sq, so3_log, yaw_mat
from .sensing import SensingCfg, obs_noise


def state_dim(J: int) -> int:
    return 3 + 4 + 3 + 3 + J + J


def obs_err_dim(interface: str = "joint", obs_err: str = "none") -> int:
    """Size of the decoder-only block at the end of the observation (--interface sparse5 / --obs_err kp: MDP.kp_err)."""
    return SPARSE5_ERR if interface == "sparse5" or obs_err == "kp" else 0


def obs_dim(J: int, interface: str = "joint", obs_err: str = "none") -> int:
    return J + J + 3 + 3 + J + 6 + obs_err_dim(interface, obs_err)


def obs_scale(J: int, interface: str = "joint", obs_err: str = "none") -> torch.Tensor:
    # normalization of the obs before the policy (qd and angular velocity are large)
    return torch.cat(
        (torch.ones(J), torch.full((J,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(J), torch.ones(6),
         torch.ones(obs_err_dim(interface, obs_err)))  # fmt: skip
    )


MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8
    stair_fall_clearance: float = 0.55  # m, upper bound for the crouch-aware fall threshold
    stair_root_tolerance: float = 0.05  # m, allow weight transfer across a 10 cm riser
    stair_track_radius: float = 1.0
    stair_track_steps: int = 25
    w_wrist: float = 0.0
    wrist_std: float = 0.05
    """--wrist_kernel: extra position kernel w_wrist exp(-e / wrist_std^2) on the wrists (e: mean squared error)."""


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    J = (x.shape[-1] - 13) // 2
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13 : 13 + J], x[..., 13 + J :]


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(mm3(H.transpose(-1, -2), R)),
            mv3(Rt, v),
            mv3(Rt, w),
            q,
            qd,
        ),
        -1,
    )


def inv_dim(J: int) -> int:
    return 1 + 6 + 3 + 3 + J + J



class MDP:
    def __init__(self, kin: Kinematics, motion: MotionLib, default_q: torch.Tensor, xi_dim: int,
                 sensing: SensingCfg = SensingCfg(), cfg: RewardCfg = RewardCfg()):  # fmt: skip
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        J = default_q.shape[0]
        self.num_j = J
        self.interface = motion.interface  # MotionLib.set_interface before the MDP is built
        self.obs_err = motion.obs_err
        self.obs_dim, self.xi_dim = obs_dim(J, self.interface, self.obs_err), xi_dim
        self.critic_extra = J + len(kin.tracked_idx) * 3 + 3 + 6 + self.xi_dim
        self.critic_extra += terrain.scan_dim_delta()
        self.obs_noise = obs_noise(sensing, J, self.interface, self.obs_err).to(dev)
        self.obs_scale = obs_scale(J, self.interface, self.obs_err).to(dev)
        robot = kin.robot
        self.wrists = [robot.tracked_bodies.index(n) for n in robot.wrists]
        self.feet = [robot.tracked_bodies.index(n) for n in robot.feet]
        self.contact_height = robot.contact_height

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1 : 1 + q.shape[-1]]
        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        rel = mat_to_6d(mm3(Rt, self.motion.root_R[f]))
        o = (q - self.default_q - dq0, qd, mv3(Rt, w), g_b, a_prev, rel)
        if self.interface == "sparse5" or self.obs_err == "kp":
            o += (self.kp_err(R, q - dq0, f),)
        return torch.cat(o, -1)

    def kp_err(self, R, q, f) -> torch.Tensor:
        """--interface sparse5 observation block: wrist / ankle position errors (4 x 3), their so3_log orientation errors
        (4 x 3) and the head orientation error (3) of the robot (forward kinematics of the joint positions q for the
        root attitude R) against reference frame f, each side relative to its own pelvis heading frame."""
        m, kp = self.motion, self.motion.kp[1:]  # head, wrists, ankles
        bp, bR = self.kin.pose(mm3(yaw_mat(R).transpose(-1, -2), R), q, kp)
        Ht = yaw_mat(m.root_R[f]).transpose(-1, -2).unsqueeze(-3)
        rp = mv3(Ht, m.kp_p[f][..., 1:, :] - m.root_p[f].unsqueeze(-2))
        rR = mm3(Ht, m.kp_R[f][..., 1:, :, :])
        e_R = so3_log(mm3(rR.transpose(-1, -2), bR))
        return torch.cat(((bp - rp)[..., 1:, :].flatten(-2), e_R[..., 1:, :].flatten(-2), e_R[..., 0, :]), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def _position_errors(self, p, R, bp, bR, f, mbp, mbv):
        """Common reward and critic errors. Stage 8 z channels describe posture and clearance."""
        m = self.motion
        rp = m.root_p[f]
        dR = yaw_mat(mm3(R, m.root_R[f].transpose(-1, -2)))
        relative = mv3(dR.unsqueeze(-3), mbp - rp.unsqueeze(-2))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        body_error = anchor.unsqueeze(-2) + relative - bp
        root_error = rp - p
        if m.stair_root_clearance is None:
            return body_error, root_error, dR, None

        foot = bp[..., self.feet, :]
        gap, ground = stage8_terrain.sole_surface(foot, bR[..., self.feet, :, :], self.kin.sole_samples)
        support = stage8_terrain.support_height(p, gap, ground)
        root_z = m.stair_root_clearance[f] - (p[..., 2] - support)
        tol = self.cfg.stair_root_tolerance
        root_z = torch.relu(root_z - tol) - torch.relu(-root_z - tol)
        root_error = torch.cat((root_error[..., :2], root_z.unsqueeze(-1)), -1)

        # A flat-ground swing may lift higher to clear a riser. Look at most one tread ahead
        # along that foot's reference velocity, rotated into the robot's current heading.
        ref_gap = m.stair_sole_clearance[f].clamp_min(0)
        swing = stage8_terrain.swing_weight(ref_gap)
        lower = ref_gap
        if terrain.controlnet:
            travel = .10 * mv3(dR.unsqueeze(-3), mbv[..., self.feet, :])[..., :2]
            travel = travel * (stage8_terrain.RUN / travel.norm(dim=-1, keepdim=True).clamp_min(stage8_terrain.RUN))
            ahead = foot[..., :2] + travel
            rise = (stage8_terrain.height(ahead[..., 0], ahead[..., 1]) - ground).clamp(0, stage8_terrain.RISE)
            lower = lower + swing * rise
        upper = lower + swing * stage8_terrain.RISE
        body_z = relative[..., 2] - (bp[..., 2] - p[..., 2:3])
        body_z[..., self.feet] = torch.relu(lower - gap) - torch.relu(gap - upper)
        body_error = torch.cat((body_error[..., :2], body_z.unsqueeze(-1)), -1)
        return body_error, root_error, dR, (support, gap, swing)

    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f.

        A positive ``w_contact`` rewards foot contact timing and low slip in stance. Stage 8 measures
        clearance at sole collision samples. Other terrains use the ankle threshold. Evaluation uses 0."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        mbp, mbR, mbv, mbw = m.bodies(f)
        body_error, root_error, dR, stairs = self._position_errors(p, R, bp, bR, f, mbp, mbv)
        ref_bR = mm3(dR.unsqueeze(-3), mbR)
        if stairs is None:
            e_pos = body_error.square().sum(-1).mean(-1)
        else:
            # Score each body's XY on the reference route, including errors caused by heading drift.
            world_xy_sq = (mbp[..., :2] - bp[..., :2]).square().sum(-1)
            e_pos = (world_xy_sq + body_error[..., 2].square()).mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        velocity_error = mbv - bv
        if stairs is not None:
            support, gap, swing = stairs
            # Common vertical ascent/descent is free. A stance foot should settle on a static tread.
            vz = velocity_error[..., 2] - (m.root_v[f][..., 2:3] - v[..., 2:3])
            vz[..., self.feet] = -(1 - swing) * bv[..., self.feet, 2]
            velocity_error = torch.cat((velocity_error[..., :2], vz.unsqueeze(-1)), -1)
        e_lv = velocity_error.square().sum(-1).mean(-1)
        e_av = ((mbw - bw) ** 2).sum(-1).mean(-1)
        e_rp = root_error.square().sum(-1)
        e_ro = rot_angle_sq(m.root_R[f], R)
        def track(c):
            return (
                torch.exp(-e_pos / c.body_pos_std**2)
                + torch.exp(-e_ori / c.body_ori_std**2)
                + torch.exp(-e_lv / c.body_linvel_std**2)
                + torch.exp(-e_av / c.body_angvel_std**2)
                + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
                + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
            )

        r_track = track(c)
        if c.w_wrist > 0:
            e_wr = body_error[..., self.wrists, :].square().sum(-1).mean(-1)
            r_track = r_track + c.w_wrist * torch.exp(-e_wr / c.wrist_std**2)
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if w_contact > 0:
            if stairs is not None:
                # Probability of proximity to the tread decays on either side, including penetration.
                c_sim = stage8_terrain.contact_proximity(gap)
            else:
                fz = m.height_above_ground(bp[..., self.feet, :], f)
                c_sim = torch.sigmoid((self.contact_height - fz) / 0.005)
            rc = getattr(m, "ref_contact", None)  # MotionLib.set_ref_contact, else the robot threshold
            if rc is None:
                c_ref = (1 - swing) if stairs is not None else (mbp[..., self.feet, 2] < self.contact_height).float()
            else:
                c_ref = rc[f]
            slip = (bv[..., self.feet, :2] ** 2).sum(-1)
            r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)
            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
        if terms:
            diagnostics = {
                "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
            }
            if stairs is not None:
                # Position RMSE in evaluation measures geometric errors against the displayed route.
                # Keep tolerances and foot clearance bands confined to the reward and critic features.
                rp = m.tracking_root(f)
                ref_z = rp[..., 2:3] + mbp[..., 2] - m.root_p[f][..., 2:3]
                geometric_body = world_xy_sq + (ref_z - bp[..., 2]).square()
                diagnostics.update(
                    e_body_pos=geometric_body.mean(-1), e_root_pos=(rp - p).square().sum(-1),
                    support_z=support, root_clearance=p[..., 2] - support, sole_clearance=gap,
                )
            return r, diagnostics
        return r

    def termination_margins(self, S, f, support_z=None):
        """Signed height and tilt violations. A positive margin terminates the simulated rollout."""
        p, R = S[:2]
        m, c = self.motion, self.cfg
        if m.stair_root_clearance is None:
            height_margin = (m.root_p[f][..., 2] - p[..., 2]).abs() - c.term_height
        else:
            if support_z is None:
                rel, rot = self.kin.pose(R, S[4], self.feet)
                gap, ground = stage8_terrain.sole_surface(p.unsqueeze(-2) + rel, rot, self.kin.sole_samples)
                support_z = stage8_terrain.support_height(p, gap, ground)
            floor = (m.stair_root_clearance[f] - c.term_height).clamp(0, c.stair_fall_clearance)
            height_margin = floor - (p[..., 2] - support_z)
        tilt_margin = (m.root_R[f][..., 2, 2] - R[..., 2, 2]).abs() - c.term_tilt
        return height_margin, tilt_margin

    def track_margin(self, p, f):
        """Signed horizontal distance from the reference corridor at this post-action frame."""
        return (p[..., :2] - self.motion.root_p[f, :2]).norm(dim=-1) - self.cfg.stair_track_radius

    def advance_track_steps(self, previous, margin):
        return torch.where(margin > 0, (previous + 1).clamp_max(self.cfg.stair_track_steps), 0)

    def track_history(self, initial, positions, frames):
        """Exact streaks at S_0..S_H for a time-major imagined rollout seeded from replay."""
        history = [initial]
        for margin in self.track_margin(positions, frames).unbind(0):
            history.append(self.advance_track_steps(history[-1], margin))
        return torch.stack(history)

    def termination(self, S, f, support_z=None, lost_track=None) -> torch.Tensor:
        height, tilt = self.termination_margins(S, f, support_z)
        fallen = (height > 0) | (tilt > 0)
        return fallen if lost_track is None else fallen | lost_track

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04, support_z=None,
                         previous_track_steps=None) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        height, tilt = self.termination_margins(S, f, support_z)
        alive = (1 - torch.sigmoid(height / tz)) * (1 - torch.sigmoid(tilt / tt))
        if previous_track_steps is not None:
            margin = self.track_margin(S[0], f)
            # Exact cutoff in the forward pass; give the actor a smooth gradient near the 1 m boundary.
            soft = torch.sigmoid(margin / .05)
            outside = (margin > 0).to(soft.dtype) + (soft - soft.detach())
            eligible = previous_track_steps >= self.cfg.stair_track_steps - 1
            alive = alive * (1 - eligible * outside)
        return 1 - alive

    def critic_features(self, S, f, xi) -> torch.Tensor:
        """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
        m = self.motion
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        bp, bR, _, _ = self.kin.forward(p, R, v, w, q, qd)
        if m.lazy_fk:
            mbp, _, mbv, _ = m.bodies(f)
        else:
            mbp = m.body_p[f]
            mbv = m.body_v[f] if terrain.controlnet else None
        body_error, root_error, _, _ = self._position_errors(p, R, bp, bR, f, mbp, mbv)
        e_body = mv3(Ht.unsqueeze(-3), body_error).flatten(-2)
        e_root = mv3(Ht, root_error)
        rel = mat_to_6d(mm3(R.transpose(-1, -2), m.root_R[f]))
        return torch.cat((invariant_features(S), m.q[f] - q, e_body, e_root, rel, terrain.with_scan(S, xi)), -1)
