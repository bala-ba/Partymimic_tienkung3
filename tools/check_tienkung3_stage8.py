"""Check the compiled Stage 8 collision surfaces, optionally step the batched training simulator."""

import argparse

import mujoco
import numpy as np
import torch
from mjlab.scene import Scene

from partymimic import stage8_terrain, terrain
from partymimic.dr import XiLayout
from partymimic.env import TrackingSim, make_scene_cfg, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP, inv_dim
from partymimic.motion import MotionLib
from partymimic.networks import WorldModel
from partymimic.robot import get_robot
from partymimic.tienkung3.tienkung3_constants import HOME


def check_geometry(robot):
    model = Scene(make_scene_cfg(robot, 1), device="cpu").compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    down = np.array([0., 0., -1.])
    hit = np.zeros(1, dtype=np.int32)

    # Independent cross-sections on both sides of every riser, including the diagonals.
    samples = []
    for cx in (-6.3, 0., 6.3):
        for cy in (-6.3, 0., 6.3):
            samples.append((cx, cy, -.9))
            for level in range(9):
                radius = .50 + .30 * level
                for offset, height in ((-.001, -.9 + .1*level), (.001, -.8 + .1*level)):
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)):
                        samples.append((cx + dx*(radius+offset), cy + dy*(radius+offset), height))
    for seam in (-3.15, 3.15):
        for along in np.linspace(-9.29, 9.29, 35):
            for offset in (-.249, -.15, 0., .15, .249):
                samples.extend(((seam+offset, along, 0.), (along, seam+offset, 0.)))
    for sign in (-1, 1):
        samples.extend(((sign*9.299, 0., 0.), (0., sign*9.299, 0.),
                        (sign*9.301, 0., -.9), (0., sign*9.301, -.9)))
    sampled = np.array(samples)
    for x, y, z in sampled:
        distance = mujoco.mj_ray(model, data, np.array([x, y, 2.]), down, group, True, -1, hit)
        assert distance >= 0 and model.geom(hit[0]).name.startswith("stage8_"), (x, y, hit)
        np.testing.assert_allclose(2. - distance, z, atol=1e-8, err_msg=f"collision surface at {(x, y)}")
    x, y = torch.tensor(sampled[:, :2], dtype=torch.float32).T
    np.testing.assert_allclose(stage8_terrain.height(x, y), sampled[:, 2], atol=1e-6)

    # Horizontal rays through the central tile hit the actual vertical faces, halfway up.
    for level in range(9):
        start = np.array([0., 0., -.85 + .1 * level])
        distance = mujoco.mj_ray(model, data, start, np.array([1., 0., 0.]), group, True, -1, hit)
        np.testing.assert_allclose(distance, .5 + .3 * level, atol=1e-8)
    print(f"{len(samples)} surface probes and 9 vertical risers passed", flush=True)


def check_sim(robot, device):
    # World-frame standing references on three surfaces: floor, tread, and crossing.
    positions = [(0., 0., -.9), (6.3 + 1.52, 0., -.5), (-3.15, -3.15, 0.)]
    def standing(index):
        qpos = np.tile(np.array(HOME), (100, 1))
        qpos[:, :3] += positions[int(index)]
        return qpos[:, :3], qpos[:, 3:7], qpos[:, 7:], 50

    kin = Kinematics(robot, device)
    clips = MotionLib(["0", "1", "2"], kin, device, standing)
    default = torch.tensor(robot.default_joint_pos_list(), device=device)
    layout = XiLayout(robot, device)
    mdp = MDP(kin, clips, default, layout.dim, robot.sensing)
    env = TrackingSim(make_sim(robot), 3, robot, clips, mdp, device, eval_mode=True, randomize=False)
    worlds = torch.arange(3, device=device)
    env.reset(worlds, frames=clips.clip_start)
    action = torch.zeros_like(env.a_prev)
    model = WorldModel(robot.num_joints, layout.dim, hidden=(32,)).to(device)
    state = env.state()
    xi = layout.normalize(env.xi)
    assert model.inputs(state, action, action, xi).shape[-1] == model.in_dim
    assert mdp.critic_features(state, env.f, env.xi).shape[-1] == inv_dim(robot.num_joints) + mdp.critic_extra
    z0 = state[0][:, 2].clone()
    for _ in range(20):
        env.step(action)
    assert torch.isfinite(env.sim.data.qpos).all()
    dz = env.state()[0][:, 2] - z0
    assert dz.abs().max() < .10 and not env.failed_eval.any(), dz
    contacts = env.sim.wp_data
    count = int(contacts.nacon.numpy().item())
    pair = contacts.contact.geom.numpy()[:count]
    active = contacts.contact.dist.numpy()[:count] <= 0.001
    ids = contacts.contact.worldid.numpy()[:count]
    for world, surface in enumerate(("stage8_floor", "stage8_1_2_step5", "stage8_rim")):
        pairs = [tuple(env.sim.mj_model.geom(int(g)).name for g in row) for row in pair[active & (ids == world)]]
        assert any(any(g.startswith("robot/foot_") for g in row) and
                   any(g.startswith(surface) for g in row) for row in pairs), (world, pairs)
    print(f"3 worlds, 20 control steps (0.40 s), sole contact on all three surfaces. Root dz {dz.tolist()} m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", help="also step TrackingSim, e.g. cuda:0")
    args = parser.parse_args()
    terrain.configure({"stage8_stairs": True})
    robot = get_robot("tienkung3")
    check_geometry(robot)
    if args.device:
        check_sim(robot, args.device)
