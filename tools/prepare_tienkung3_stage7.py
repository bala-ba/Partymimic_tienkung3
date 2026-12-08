"""Freeze supplied training files and pre-register family-disjoint validation and test clips from the same retarget."""

import argparse
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np


def family(stem):
    name = re.sub(r"__a\d+(?:_m)?$", "", stem.lower())
    name = re.sub(r"_\d{3}$", "", name)
    return "_".join("side" if token in ("l", "r", "left", "right") else token for token in name.split("_"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/tienkung3"))
    parser.add_argument("--out", type=Path, default=Path("results/tienkung3_stage7"))
    parser.add_argument("--verify-train", action="store_true", help="verify the source against the frozen training manifest")
    parser.add_argument("--source", type=Path, help="original Stage 1 motion directory used to select holdouts")
    parser.add_argument("--quality", type=Path, help="Stage 2 per_motion.csv")
    parser.add_argument("--classification", type=Path, help="flat selection classification.csv")
    args = parser.parse_args()
    if args.verify_train:
        records = json.loads((args.out / "dataset.json").read_text())["train"]
        paths = sorted(args.data.rglob("*.npz"))
        if [p.relative_to(args.data).as_posix() for p in paths] != [r["path"] for r in records]:
            raise ValueError("training files differ from dataset.json")
        for path, row in zip(paths, records):
            if digest(path) != row["sha256"]:
                raise ValueError(f"training archive changed: {path}")
        print(f"Verified {len(paths)} training files against dataset.json", flush=True)
        return
    if not (args.source and args.quality and args.classification):
        parser.error("rebuilding splits requires --source, --quality and --classification")
    source = args.source
    with args.quality.open() as stream:
        quality = {r["stage1_file"]: r for r in csv.DictReader(stream)}
    with args.classification.open() as stream:
        classified = {r["stage1_relative_npz"]: r for r in csv.DictReader(stream)}
    old = json.loads(Path("plan/stage5_motions.json").read_text())
    excluded = {family(Path(p).stem) for paths in old.values() for p in paths}
    train = sorted(args.data.rglob("*.npz"))
    val, test = [], []
    excluded.update(family(p.stem) for p in train)
    for rel, r in sorted(classified.items()):
        q = quality.get(rel)
        fam = family(Path(rel).stem)
        if not q or r["selection"] != "keep" or fam in excluded:
            continue
        if any(int(q[key]) for key in ("stage1_self_qualifying_frames", "stage1_speed_intervals", "self_qualifying_frames",
                                       "speed_intervals", "floor_over_1mm_frames")):
            continue
        # Split by the normalized action family, independent of network scores.
        partition = int.from_bytes(hashlib.sha256(("stage7:0:" + fam).encode()).digest()[:4], "big") % 3
        (val if partition == 0 else test).append(source / rel)
    assert val and test
    manifest = {}
    prior_q = np.load(args.out / "motion_prior.npz")
    n_ang = list(prior_q["cols"]).index("angvel")
    prior = dict(zip(prior_q["names"], prior_q["x"][:, n_ang]))
    fast_turn = np.quantile([prior[p.stem] for p in train], .9)
    payload_hashes = set()
    partitions = (("train", train, args.data), ("validation", val, source), ("test", test, source))
    for split, paths, base in partitions:
        rows = []
        split_hashes = set()
        for path in paths:
            rel = path.relative_to(base)
            dest = args.out / "dataset" / split / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copy2(path, dest)
            checksum = digest(path)
            if digest(dest) != checksum:
                raise ValueError(f"frozen file differs from source: {dest}")
            with np.load(dest, allow_pickle=False) as motion:
                q = motion["qpos"]
                fps = float(motion["fps"])
                assert int(motion["stage"]) == 1 and fps == 50 and q.shape[1] == 36 and np.isfinite(q).all()
                h = hashlib.sha256(q.tobytes()).hexdigest()
                quat = q[:, 3:7].astype(np.float64)
                quat /= np.linalg.norm(quat, axis=1, keepdims=True)
                ang = 2 * np.arccos(np.abs((quat[1:] * quat[:-1]).sum(1)).clip(0, 1)) * fps
                clip_ang = float(np.quantile(ang, .95))
                tags = []
                if clip_ang >= fast_turn:
                    tags.append("fast_turn")
                if np.quantile(q[:, 2], .05) < .62:
                    tags.append("low_pose")
                if np.quantile(np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1)*fps, .95) >= 1.5:
                    tags.append("fast_travel")
                rows.append(dict(path=rel.as_posix(), family=family(path.stem), frames=len(q), sha256=checksum,
                                 qpos_sha256=h, hard_categories=tags))
            split_hashes.add(h)
        assert not split_hashes.intersection(payload_hashes), f"identical trajectories across {split} split"
        payload_hashes.update(split_hashes)
        manifest[split] = rows
        print(split, len(rows), sum(r["frames"] for r in rows), flush=True)
    assert not ({r['family'] for r in manifest['test']} & {r['family'] for r in manifest['validation']})
    manifest["difficulty"] = dict(fast_turn_p95_rad_s=float(fast_turn), low_pose_p05_m=.62, fast_travel_p95_m_s=1.5)
    (args.out / "dataset.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
