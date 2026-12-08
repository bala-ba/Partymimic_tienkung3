"""Measure the resident Stage 7 library and verify return/failure sampling in the production simulator."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

from partymimic.env import TrackingSim, _cap_clip_probs, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import MotionLib
from partymimic.dr import XiLayout
from partymimic.robot import training_robot
from partymimic.spot import Cover


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--motion-prior", type=Path, default=Path("assets/tienkung3/stage7/motion_prior.npz"))
    args = parser.parse_args()
    torch.manual_seed(7)
    dev = "cuda:0"
    robot = training_robot("tienkung3", {"dr_profile": "extended", "wrist_payload": 2., "payload_p0": .25})
    kin = Kinematics(robot, dev)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    lib = MotionLib.from_dir(str(args.motion_dir), robot, kin, dev)
    mdp = MDP(kin, lib, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim, robot.sensing)
    lib.set_ref_contact(mdp.feet)
    torch.cuda.synchronize()
    result = dict(clips=len(lib.names), frames=lib.num_frames, bins=lib.num_bins, lazy_fk=lib.lazy_fk,
                  motion_and_mdp_allocated_gib=(torch.cuda.memory_allocated() - before) / 2**30,
                  load_peak_gib=(torch.cuda.max_memory_allocated() - before) / 2**30,
                  max_clip_frames=int(lib.clip_len.max()), min_clip_frames=int(lib.clip_len.min()))
    storages = {}
    for value in vars(lib).values():
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    result["motion_tensor_storage_gib"] = sum(storages.values()) / 2**30
    labels = lib.bin_clusters(24)
    with patch.object(lib, "bin_clusters", return_value=labels):
        env = TrackingSim(make_sim(robot), 4, robot, lib, mdp, dev, fail_reset=.3, div_k=24, div_tau=0., reset_clip_cap=.01)
    counts = torch.bincount(labels, minlength=24)
    assert (counts > 0).all()
    distribution = torch.zeros(24, device=dev).index_add_(0, labels, env.div_p)
    torch.testing.assert_close(distribution, torch.full_like(distribution, 1 / 24), atol=.002, rtol=.01)
    result["bins_per_cluster"] = counts.tolist()
    result["cluster_probability_range"] = [float(distribution.min()), float(distribution.max())]
    concentrated = torch.zeros_like(env.div_p)
    concentrated[0] = .8
    concentrated += .2 * env.div_p
    capped = _cap_clip_probs(concentrated, lib.bin_clip, env.clip_bin_counts, env.reset_clip_cap)
    per_clip = torch.zeros_like(env.clip_bin_counts).index_add_(0, lib.bin_clip, capped)
    assert bool((per_clip > 0).all()) and float(per_clip.max()) <= .010001
    torch.testing.assert_close(capped.sum(), capped.new_tensor(1.), atol=2e-5, rtol=0)
    result["max_clip_share_concentrated_test"] = float(per_clip.max())
    # Each sampled return belongs to the bin of the actual starting frame, even for a last-frame-only bin.
    f, b = env.sample_frames(250_000)
    assert torch.equal(lib.frame_bin[f], b) and (f < lib.clip_end[lib.clip_id[f]]).all()
    result["resets_checked"] = len(f)
    # Cross a bin boundary on a termination; another env times out normally.
    eligible = torch.where((lib.bin_start + 50 < lib.clip_end[lib.bin_clip]))[0]
    starts = lib.bin_start[eligible[:4]]
    ids = torch.arange(4, device=dev)
    env.reset(ids, starts)
    init_bin = env.start_bin.clone()
    env.f.copy_(starts + 50)
    env.ep_step.fill_(50)
    env.ep_ret.fill_(1.)
    env.ep_disc_ret.copy_(torch.tensor([.25, .5, .75, 1.], device=dev))
    done = torch.tensor([True, True, False, False], device=dev)
    term = torch.tensor([True, False, False, False], device=dev)
    failures = lib.frame_bin[env.f].clone()
    env.step_tail_masked({"done": done, "term": term, "f": starts + 49})
    torch.testing.assert_close(env.bin_G[init_bin[0]], torch.tensor(.05, device=dev))
    assert env.bin_G[init_bin[1]] > 0 and int((env.bin_G != 0).sum()) == 2
    torch.testing.assert_close(env.bin_fail[failures[0]], torch.tensor(.1, device=dev))
    assert int((env.bin_fail != 0).sum()) == 1
    assert lib.bin_clip[env.bin_prev[failures[0]]] == lib.bin_clip[failures[0]]
    result.update(return_bins_verified=True, failure_boundary_verified=True)

    # Compare an independent calculation with the complete production mix and with sampled frame bins.
    alloc = Cover(lib, dev, lib.names, prior=str(args.motion_prior), m=8, cap=.20, n_clusters=24,
                  floor_bins=env.div_p)
    env.alloc, env.alloc_lambda, env.alloc_last = alloc, .15, True
    alloc.tick(0)
    env.bin_G.zero_()
    env.bin_G[lib.bin_start < 100] = -env.G_max
    env.bin_fail.fill_(0)
    env.bin_fail[eligible[::23]] = .9
    env.bin_w_avg.copy_(env.div_p)
    score = (-25. * env.bin_G / env.G_max).cpu().double().numpy()
    soft = np.exp(score - score.max())
    soft /= soft.sum()
    floor = env.div_p.cpu().double().numpy()
    avg = .999 * floor + .001 * soft
    fail = np.bincount(env.bin_prev.cpu().numpy(), weights=env.bin_fail.cpu().numpy(), minlength=lib.num_bins)
    probs = .85 * (.7 * (.5 * floor + .4 * soft + .1 * avg / avg.sum()) + .3 * fail / fail.sum())
    probs += .15 * alloc.bin_probs().cpu().double().numpy()
    clips = lib.bin_clip.cpu().numpy()
    raw = np.bincount(clips, weights=probs)
    kept = np.minimum(raw, .01)
    room = .01 - kept
    expected = probs * ((kept + room * (raw - kept).sum() / room.sum()) / raw)[clips]
    f, b = env.sample_frames(250_000)
    np.testing.assert_allclose(alloc.mixed.cpu(), np.bincount(alloc.bin_group.cpu(), weights=expected), atol=5e-7)
    np.testing.assert_array_equal(b.cpu(), lib.frame_bin[f].cpu())
    actual_bins = lib.frame_bin[torch.minimum(lib.bin_start, lib.clip_end[lib.bin_clip] - 1)].cpu().numpy()
    buckets = np.bincount(actual_bins % 64, weights=expected, minlength=64)
    observed = np.bincount(b.cpu().numpy() % 64, minlength=64) / len(b)
    z = abs(observed - buckets) / np.sqrt(buckets * (1 - buckets) / len(b))
    assert z.max() < 5
    result.update(full_mix_draws=len(b), full_mix_buckets=len(buckets), max_abs_zscore=float(z.max()))
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
