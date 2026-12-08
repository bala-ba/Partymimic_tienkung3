"""Scan every reference pose for joint limits, velocities and MuJoCo contact depth."""

import argparse
import csv
import ctypes
import json
import multiprocessing as mp
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

from partymimic.robot import get_robot


def scan_file(path):
    p, quat, q, fps = ROBOT.load_motion(str(path))
    with np.load(path, allow_pickle=False) as z:
        vel = z["qvel"]
        if vel.shape != (len(q), 35) or not np.isfinite(vel).all():
            raise ValueError(f"{path}: invalid qvel")
        names = tuple(z["joint_names"].astype(str)) if "joint_names" in z.files else ROBOT.joint_names
        order = [names.index(n) for n in ROBOT.joint_names]
        raw_quat = z["qpos"][:, 3:7]
        conditioned = "timestamps" in z.files and "link_names" in z.files
    poses = np.ascontiguousarray(np.column_stack((p, quat, q)), dtype=np.float64)
    n = len(poses)
    linear = np.gradient(poses[:, :3], 1/fps, axis=0)
    qd = np.gradient(poses[:, 7:], 1/fps, axis=0)
    expected_linear, expected_joints = linear, qd
    if conditioned:
        delta = np.diff(poses, axis=0) * fps
        backward = np.vstack((delta[0], delta))
        expected_linear, expected_joints = backward[:, :3], backward[:, 7:]
    if not (np.allclose(expected_linear, vel[:, :3], atol=1e-4, rtol=0) and
            np.allclose(expected_joints, vel[:, 6:][:, order], atol=1e-4, rtol=0)):
        raise ValueError(f"{path}: stored and differentiated velocity disagree")
    over = (q < BOUNDS[:, 0] - 1e-5) | (q > BOUNDS[:, 1] + 1e-5)
    speed = np.abs(qd) / SPEED
    interval = np.abs(np.diff(poses[:, 7:], axis=0)) * fps / SPEED
    i, j = np.unravel_index(speed.argmax(), speed.shape)
    rec = dict(file=str(path.relative_to(ROOT)), frames=n, fps=fps,
               source_sign_flips=int(np.sum(np.sum(raw_quat[:-1]*raw_quat[1:], axis=1) < 0)),
               angle_over_frames=int(over.any(axis=1).sum()), speed_over_frames=int((speed.max(1) > 1.0001).sum()),
               interval_over_frames=int((interval.max(1) > 1.0001).sum()),
               peak_speed_ratio=float(speed[i,j]), speed_frame=int(i), speed_joint=ROBOT.joint_names[j])
    if np.any(np.sum(quat[:-1]*quat[1:], axis=1) < 0):
        raise ValueError(f"{path}: discontinuous loader quaternions")
    depth = np.zeros((n, 2))
    pairs = np.full((n, 2, 2), -1, dtype=np.int32)
    CONTACT(MODEL._address, DATA._address, poses, n, FLOOR, depth, pairs)
    for k, label in enumerate(("ground", "self")):
        frame = int(depth[:, k].argmax())
        rec[label + "_1mm_frames"] = int((depth[:, k] > .001).sum())
        rec[label + "_10mm_frames"] = int((depth[:, k] > .01).sum())
        rec[label + "_peak_m"] = float(depth[frame, k])
        rec[label + "_frame"] = frame
        rec[label + "_pair"] = " / ".join(GEOMS[i] for i in pairs[frame, k] if i >= 0)
    return rec


def main(args):
    global ROBOT, MODEL, DATA, FLOOR, BOUNDS, SPEED, GEOMS, ROOT, CONTACT
    ROBOT = get_robot("tienkung3")
    ROOT = (args.motions or Path(ROBOT.motion_dir)).resolve()
    files = sorted(ROOT.glob(ROBOT.motion_glob))
    if not files:
        raise FileNotFoundError(ROOT)
    spec = mj.MjSpec.from_file(ROBOT.mjcf_path)
    # The 39 visual meshes contribute millions of BVH nodes. They have zero
    # collision masks and no explicit pairs; omit only these from the scan.
    paired = {name for pair in spec.pairs for name in (pair.geomname1, pair.geomname2)}
    for geom in list(spec.geoms):
        if geom.type == mj.mjtGeom.mjGEOM_MESH:
            assert geom.contype == geom.conaffinity == 0 and geom.name not in paired
            spec.delete(geom)
    for mesh in list(spec.meshes):
        spec.delete(mesh)
    spec.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=(0, 0, .1), contype=1, conaffinity=1)
    MODEL = spec.compile()
    DATA = mj.MjData(MODEL)
    FLOOR = MODEL.geom("floor").id
    GEOMS = [MODEL.geom(i).name for i in range(MODEL.ngeom)]
    BOUNDS = MODEL.jnt_range[1:]
    urdf = ET.parse(args.urdf)
    SPEED = np.array([float(urdf.find(f"./joint[@name='{j}']/limit").attrib["velocity"]) for j in ROBOT.joint_names])
    counts, affected, fps_counts = Counter(), Counter(), Counter()
    worst = {}
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        libdir = Path(mj.__file__).parent
        so = Path(tmp) / "contacts.so"
        subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-I", str(libdir / "include"),
                        str(Path(__file__).with_name("tienkung3_motion_contacts.c")), str(next(libdir.glob("libmujoco.so*"))),
                        "-o", str(so)], check=True)
        CONTACT = ctypes.CDLL(str(so.resolve())).motion_contacts
        doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        CONTACT.argtypes = [ctypes.c_void_p, ctypes.c_void_p, doubles, ctypes.c_int, ctypes.c_int, doubles,
                            np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")]
        CONTACT.restype = None
        csv_path = Path(tmp) / "library.csv"
        with csv_path.open("w", newline="") as out, mp.get_context("fork").Pool(args.workers) as pool:
            for num, r in enumerate(pool.imap(scan_file, files, chunksize=12), 1):
                if num == 1:
                    writer = csv.DictWriter(out, fieldnames=r.keys())
                    writer.writeheader()
                writer.writerow(r)
                fps_counts[r["fps"]] += 1
                for key in ("frames", "angle_over_frames", "speed_over_frames", "interval_over_frames",
                            "source_sign_flips", "ground_1mm_frames", "ground_10mm_frames", "self_1mm_frames", "self_10mm_frames"):
                    counts[key] += r[key]
                    affected[key] += int(r[key] > 0)
                for k in ("peak_speed_ratio", "ground_peak_m", "self_peak_m"):
                    if k not in worst or r[k] > worst[k][k]:
                        worst[k] = r
                if num % 10000 == 0:
                    print(f"{num}/{len(files)} clips", flush=True)
        csv_path.replace(args.out / "library.csv")
    summary = dict(files=len(files), fps=fps_counts, totals=counts, files_affected=affected, worst=worst)
    (args.out / "library.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Completed {len(files)} clips / {counts['frames']} frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motions", type=Path)
    parser.add_argument("--urdf", type=Path, default=Path("assets/tienkung3/reference/target_ik.urdf"))
    parser.add_argument("--out", type=Path, default=Path("results/tienkung3_stage4"))
    parser.add_argument("--workers", type=int, default=16)
    main(parser.parse_args())
