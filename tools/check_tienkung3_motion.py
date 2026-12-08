"""Check the real motion library, MuJoCo FK, independent velocities and episode boundaries."""

import argparse
import csv
import json
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from partymimic.dr import XiLayout
from partymimic.env import DECIMATION, PHYSICS_DT, TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import CONTROL_DT, MotionLib
from partymimic.robot import get_robot
from replay_tienkung3_motions import CLIPS


def full_library(robot, root, out):
    with (out / "library.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    lib = MotionLib.from_dir(str(root), robot, Kinematics(robot, "cpu"), "cpu")
    assert lib.names == [Path(r["file"]).stem for r in rows]
    assert all(float(r["fps"]) == 1/CONTROL_DT for r in rows)
    lengths = np.array([int(r["frames"]) for r in rows])
    np.testing.assert_array_equal(lib.clip_len.numpy(), lengths)
    np.testing.assert_array_equal(lib.clip_start.numpy(), np.cumsum(lengths) - lengths)
    np.testing.assert_array_equal(lib.clip_end.numpy(), np.cumsum(lengths) - 1)
    for chunk in lib.clip_start.split(4096):
        ends = lib.clip_end[lib.clip_id[chunk]]
        for pos, vel in ((lib.root_p, lib.root_v), (lib.q, lib.qd)):
            for i, j, k in ((chunk, chunk+1, chunk), (ends-1, ends, ends)):
                torch.testing.assert_close(vel[k], (pos[j]-pos[i])/CONTROL_DT)
        assert (lib.future_frames(ends, 4) == ends[:, None]).all()
    for field in (lib.root_p, lib.root_R, lib.root_v, lib.root_w, lib.q, lib.qd, lib.root_v_local, lib.root_w_local):
        for chunk in field.split(65536):
            assert torch.isfinite(chunk).all()
    result = dict(files=len(rows), frames=lib.num_frames, lazy_fk=lib.lazy_fk, bins=lib.num_bins,
                  old_floor_shortened_clips=int(np.count_nonzero(np.floor(((lengths-1)/50)/CONTROL_DT)+1 != lengths)))
    (out / "full_library.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


def regression_fixtures(robot, kin, device):
    """Known translations/rotations, permuted columns, antipodal signs and non-50 Hz inputs."""
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for i, (fps, n) in enumerate(((30., 31), (50., 59), (60., 60))):
            t = np.arange(n) / fps
            p = np.column_stack((100*i + .2*t, -.3*t, 1+.1*t))
            base = Rotation.from_euler("x", 90, degrees=True)
            rot = Rotation.from_rotvec(np.outer(t, [0, 0, .8])) * base
            quat = rot.as_quat()[:, [3, 0, 1, 2]]
            quat[1::2] *= -1
            j = t[:, None] * np.arange(1, 30)[None, :] * .01
            path = root / f"{i}.npz"
            np.savez(path, qpos=np.column_stack((p, quat, j[:, ::-1])), joint_names=robot.joint_names[::-1], fps=fps)
            _, aligned, q, _ = robot.load_motion(str(path))
            np.testing.assert_allclose(q, j)
            assert (np.sum(aligned[1:]*aligned[:-1], axis=1) > 0).all()
        lib = MotionLib.from_dir(str(root), robot, kin, device)
        np.testing.assert_array_equal(lib.clip_len.cpu(), [51, 59, 50])
        for i, (a, b) in enumerate(zip(lib.clip_start.tolist(), lib.clip_end.tolist())):
            t = np.arange(b-a+1) * CONTROL_DT
            sl = slice(a, b+1)
            np.testing.assert_allclose(lib.root_p[sl, 0].cpu(), 100*i + .2*t, atol=2e-5)
            np.testing.assert_allclose(lib.q[sl].cpu(), np.outer(t, np.arange(1,30)*.01), atol=1e-6)
            np.testing.assert_allclose(lib.root_w[sl].cpu(), np.tile([0,0,.8], (len(t),1)), atol=2e-5)
            np.testing.assert_allclose(lib.root_v[sl].cpu(), np.tile([.2,-.3,.1], (len(t),1)), atol=8e-4)
            np.testing.assert_allclose(lib.qd[sl].cpu(), np.tile(np.arange(1,30)*.01, (len(t),1)), atol=4e-6)
        flat = root / "flat_humanoid.npz"
        np.savez(flat, body_pos_w=p[:,None], body_quat_w=quat[:,None], joint_pos=j, fps=fps)
        flat_p, _, flat_j, flat_fps = robot.load_motion(str(flat))
        np.testing.assert_array_equal(flat_p, p)
        np.testing.assert_array_equal(flat_j, j)
        assert flat_fps == fps
        for label, qpos, fps, names in (
            ("bad names", np.column_stack((p, quat, j)), 60., robot.joint_names[:1]*29),
            ("zero quaternion", np.zeros((2,36)), 50., robot.joint_names),
            ("one frame", np.zeros((1,36)), 50., robot.joint_names),
            ("invalid fps", np.column_stack((p,quat,j)), 0., robot.joint_names),
            ("nonfinite", np.full((2,36), np.nan), 50., robot.joint_names),
        ):
            path = root / "invalid.npz"
            np.savez(path, qpos=qpos, fps=fps, joint_names=names)
            try:
                robot.load_motion(str(path))
            except ValueError:
                continue
            raise AssertionError(label)


def compare_kinematics(robot, kin, device, files, source, stage):
    lib = MotionLib(list(map(str, files)), kin, device, robot.load_motion)
    data = mj.MjData(source)
    tracked = robot.tracked_bodies
    assert len(set(tracked)) == len(tracked) == 14 and tracked[0] == "pelvis"
    assert [kin.body_names[i] for i in kin.tracked_idx] == list(tracked)
    ids = [source.body(n).id for n in tracked]
    stats = {}
    def compare(key, actual, expected, tol):
        error = np.abs(actual - expected).max()
        assert np.isfinite(error) and error <= tol, (file, key, error)
        stats[key] = max(stats.get(key, 0.), float(error))

    for file, start, end in zip(files, lib.clip_start.tolist(), lib.clip_end.tolist(), strict=True):
        sl = slice(start, end+1)
        with np.load(file, allow_pickle=False) as z:
            raw = z["qpos"].astype(float)
            v_ref = z["qvel"].astype(float)
            assert len(raw) == end-start+1 and z["fps"].item() == 50
            if stage == 1:
                assert tuple(z["joint_names"].astype(str)) == robot.joint_names
                np.testing.assert_array_equal(z["root_pos"], raw[:, :3])
                np.testing.assert_array_equal(z["root_quat_wxyz"], raw[:,3:7])
                np.testing.assert_array_equal(z["joint_pos"], raw[:,7:])
            else:
                np.testing.assert_allclose(z["timestamps"]-z["timestamps"][0], np.arange(len(raw))*CONTROL_DT, atol=1e-7)
                links = z["link_names"].tolist()
                export_ids = [links.index(n) for n in tracked]
                export_p, export_q = z["pos"][:, export_ids], z["rot"][:, export_ids]
        p, R, v, w, q, qd = (t[sl].cpu().numpy() for t in (lib.root_p, lib.root_R, lib.root_v, lib.root_w, lib.q, lib.qd))
        compare("root_position_m", p, raw[:, :3], 1e-7)
        compare("joint_angle_rad", q, raw[:,7:], 1e-7)
        rot = Rotation.from_quat(raw[:, [4,5,6,3]])
        compare("root_matrix", R, rot.as_matrix(), 1e-6)
        lo = np.maximum(np.arange(len(q))-1, 0)
        hi = np.minimum(np.arange(len(q))+1, len(q)-1)
        dt = (hi-lo)[:, None] * CONTROL_DT
        compare("linear_velocity_m_s", v, (p[hi].astype(float)-p[lo])/dt, 5e-5)
        compare("joint_velocity_rad_s", qd, (q[hi].astype(float)-q[lo])/dt, 5e-5)
        compare("world_angular_velocity_rad_s", w, (rot[hi]*rot[lo].inv()).as_rotvec()/dt, 1e-4)
        # mj_differentiatePos expresses the rotation increment in the start frame
        # of its two-pose stencil. The spatial derivative in MotionLib is in world.
        if stage == 1:
            compare("source_linear_velocity_m_s", v, v_ref[:, :3], 5e-5)
            compare("source_joint_velocity_rad_s", qd, v_ref[:, 6:], 5e-5)
            compare("source_world_angular_velocity_rad_s", w, rot[lo].apply(v_ref[:, 3:6]), 1e-4)
        else:
            # DTMR stores backward differences in world axes and repeats the first interval.
            backward = np.column_stack((np.diff(raw[:,:3], axis=0), (rot[1:]*rot[:-1].inv()).as_rotvec(),
                                        np.diff(raw[:,7:], axis=0))) / CONTROL_DT
            backward = np.vstack((backward[0], backward))
            for label, cols in (("linear_m_s", slice(0,3)), ("angular_rad_s", slice(3,6)), ("joint_rad_s", slice(6,None))):
                compare("export_backward_" + label, backward[:,cols], v_ref[:,cols], 1e-4)
        bp, br, bv, bw = (a.cpu().numpy() for a in lib.bodies(torch.arange(start,end+1,device=device)))
        if stage == 2:
            compare("export_fk_position_m", bp, export_p, 2e-5)
            er = Rotation.from_quat(export_q[..., [1,2,3,0]].reshape(-1,4)).as_matrix().reshape(br.shape)
            compare("export_fk_rotation_matrix", br, er, 1e-5)
        jacp, jacr = np.zeros((3,source.nv)), np.zeros((3,source.nv))
        for i, pose in enumerate(raw):
            data.qpos[:] = pose
            mj.mj_kinematics(source, data)
            mj.mj_comPos(source, data)
            compare("fk_position_m", bp[i], data.xpos[ids], 2e-5)
            compare("fk_rotation_matrix", br[i], data.xmat[ids].reshape(-1,3,3), 1e-5)
            # Generalized free-joint angular velocity is in the current pelvis frame.
            gv = np.r_[v[i], R[i].T @ w[i], qd[i]]
            for k, bid in enumerate(ids):
                mj.mj_jacBody(source, data, jacp, jacr, bid)
                compare("fk_linear_velocity_m_s", bv[i,k], jacp @ gv, 3e-4)
                compare("fk_angular_velocity_rad_s", bw[i,k], jacr @ gv, 3e-4)
    return dict(files=len(files), frames=lib.num_frames, max_errors=stats)


def check_boundaries(robot, kin, device, files):
    lib = MotionLib(list(map(str,files)), kin, device, robot.load_motion)
    mdp = MDP(kin, lib, torch.tensor(robot.default_joint_pos_list(), device=device), XiLayout(robot, device).dim)
    zero = torch.zeros((1, robot.num_joints), device=device)
    ids = torch.zeros(1, dtype=torch.long, device=device)
    env = TrackingSim(make_sim(robot), 1, robot, lib, mdp, device, eval_mode=True, randomize=False, reset_noise=False)
    assert env.sim.mj_model.opt.timestep == PHYSICS_DT and np.isclose(DECIMATION*PHYSICS_DT, CONTROL_DT)
    for start, end in zip(lib.clip_start.tolist(), lib.clip_end.tolist(), strict=True):
        for index in (start, (start+end)//2, end-1):
            f = torch.tensor([index], device=device)
            env.reset(ids, frames=f)
            for actual, expected in zip(env.state(), lib.ref_state(f), strict=True):
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=3e-5)
            clock = env.sim.data.time[0].item()
            step = env.step(zero)
            assert env.f.item() == index+1 and step["f"].item() == index
            assert abs(env.sim.data.time[0].item()-clock-CONTROL_DT) < 1e-6
        assert step["done"].item() and (lib.future_frames(env.f, 5) == end).all()
        assert env.step(zero)["done"].item() and env.f.item() == end
    training = TrackingSim(make_sim(robot), 1, robot, lib, mdp, device, randomize=False, reset_noise=False)
    for last in lib.clip_end:
        training.reset(ids, frames=last.reshape(1)-1)
        assert training.step(zero)["done"].item()
        assert training.ep_step.item() == 0
        selected = lib.clip_id[training.f]
        assert (lib.clip_start[selected] <= training.f).item() and (training.f < lib.clip_end[selected]).item()
    return dict(clips=len(files), resets_checked=3*len(files), terminal_holds=len(files),
                training_auto_resets=len(files), policy_dt=CONTROL_DT, physics_dt=PHYSICS_DT, decimation=DECIMATION)


def raw_contact_parity(root, out, robot, source):
    # Compare the reduced batch collision scan against full visual MJCF and
    # unmodified raw qpos at the largest two observed penetrations.
    summary = json.loads((out / "library.json").read_text())
    spec = mj.MjSpec.from_file(robot.mjcf_path)
    spec.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=(0,0,.1))
    m = spec.compile()
    d = mj.MjData(m)
    floor = m.geom("floor").id
    src_data = mj.MjData(source)
    result = {}
    for label in ("ground", "self"):
        key = label+"_peak_m"
        row = summary["worst"][key]
        with np.load(root / row["file"]) as z:
            pose = z["qpos"][row[label+"_frame"]]
        for which, model, data in (("training", m, d), ("retarget_x", source, src_data)):
            data.qpos[:] = pose
            mj.mj_fwdPosition(model, data)
            floor_id = model.geom("floor").id
            selected = [c for c in data.contact if (floor_id in c.geom) == (label=="ground")]
            worst = min(selected, key=lambda c: c.dist)
            pair = " / ".join(model.geom(j).name for j in worst.geom)
            result[which+"_"+label] = dict(depth_m=float(-worst.dist), pair=pair)
            if which == "training":
                np.testing.assert_allclose(-worst.dist, row[key], rtol=0, atol=2e-6)
                assert pair == row[label+"_pair"]
    # Repeat the reduced scanner's counts with full MJCF and raw source poses.
    with (out / "library.csv").open() as f:
        rows = {row["file"]: row for row in csv.DictReader(f) if row["file"] in CLIPS}
    assert set(rows) == set(CLIPS)
    for file, row in rows.items():
        with np.load(root / file) as z:
            raw = z["qpos"]
        depths = np.zeros((len(raw), 2))
        for i, pose in enumerate(raw):
            d.qpos[:] = pose
            mj.mj_fwdPosition(m, d)
            contacts = d.contact
            ground = (contacts.geom == floor).any(axis=1)
            for k, mask in enumerate((ground, ~ground)):
                depths[i, k] = -contacts.dist[mask].min(initial=0)
        for k, label in enumerate(("ground", "self")):
            np.testing.assert_allclose(depths[:, k].max(), float(row[label+"_peak_m"]), atol=2e-6)
            for mm in (1, 10):
                assert np.count_nonzero(depths[:, k] > mm/1000) == int(row[f"{label}_{mm}mm_frames"])
    return result


def main(args):
    robot = get_robot("tienkung3")
    root, out = args.motions or Path(robot.motion_dir), args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.full_library:
        full_library(robot, root, out)
        return
    kin = Kinematics(robot, args.device)
    config = yaml.safe_load((args.retarget_x / "configs/robots/tiangong3.yaml").read_text())
    source = mj.MjModel.from_xml_path(str(args.retarget_x / config["model"]["headless_scene"]))
    assert tuple(config["joint_names"]) == robot.joint_names == tuple(source.joint(i).name for i in range(1, source.njnt))
    regression_fixtures(robot, kin, args.device)
    examples = [root / name for name in CLIPS]
    sessions = {}
    for file in sorted(root.glob(robot.motion_glob)):
        sessions.setdefault(file.parent, []).append(file)
    source_files = sorted({*(s[len(s)//2] for s in sessions.values()), *examples})
    conditioned = args.conditioned
    files2 = [conditioned / p.parent.name / (p.stem+"_50Hz.npz") for p in examples]
    results = dict(device=args.device, sessions=len(sessions), tracked_bodies=robot.tracked_bodies)
    for stage, files in ((1,source_files),(2,files2)):
        results[f"stage{stage}"] = compare_kinematics(robot, kin, args.device, files, source, stage)
        print(f"Stage {stage}: {len(files)} clips verified", flush=True)
    results["boundaries"] = check_boundaries(robot, kin, args.device, examples)
    results["raw_contact_parity"] = raw_contact_parity(root, out, robot, source)
    results["deep_clips"] = [str(f.relative_to(root)) for f in source_files]
    (out / "kinematics.json").write_text(json.dumps(results, indent=2)+"\n")
    print("Verified loader formats, timing, FK, derivatives, collisions and real TrackingSim resets", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motions", type=Path)
    parser.add_argument("--conditioned", type=Path, default=Path("assets/tienkung3/reference/stage2"))
    parser.add_argument("--retarget-x", type=Path, default=Path("assets/tienkung3/reference/retarget_x"))
    parser.add_argument("--out", type=Path, default=Path("results/tienkung3_stage4"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--full-library", action="store_true", help="Construct the full production MotionLib on CPU")
    with torch.inference_mode():
        main(parser.parse_args())
