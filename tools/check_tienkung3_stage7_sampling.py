"""Stage 7 training hook: realized visitation, mixed reset probabilities and GPU usage."""

import json
from pathlib import Path

import torch


@torch.no_grad()
def record_sampler(it, args, env, allocator, motion, buffer):
    count = len(motion.names)
    manifest = Path(args.motion_prior).parent / "dataset.json"
    if manifest.exists():
        rows = json.loads(manifest.read_text())["train"]
        assert [Path(row["path"]).stem for row in rows] == motion.names
        assert [row["frames"] for row in rows] == motion.clip_len.tolist()
    clip_ids = allocator.group_clip
    share = torch.zeros(count, device=env.device).index_add_(0, clip_ids, allocator.mixed)
    visits = torch.zeros_like(share).index_add_(0, clip_ids, allocator.N)
    assert (share >= 0).all() and abs(float(share.sum()) - 1.) < 1e-4
    top = share.topk(5)
    visit_shares = (visits / visits.sum().clamp(min=1)).topk(5)
    if getattr(args, "reset_clip_cap", 0.):
        assert float(top.values[0]) <= args.reset_clip_cap + 1e-5
    uniform = 1. / count
    result = dict(iteration=it, resumed=args.resume is not None, clips=count, manifest_checked=manifest.exists(),
                  bins=motion.num_bins, reset_clusters=allocator.U, visited_clips=int((visits > 0).sum()),
                  visit_count=int(visits.sum()), replay_capacity_transitions=buffer.T * buffer.N,
                  top_clip_shares={motion.names[i]: v for i, v in zip(top.indices.tolist(), top.values.tolist())},
                  top_visit_shares={motion.names[i]: v for i, v in zip(visit_shares.indices.tolist(), visit_shares.values.tolist())},
                  missing_examples=[motion.names[i] for i in (visits == 0).nonzero().flatten()[:8].tolist()],
                  max_uniform_multiple=float(top.values[0])/uniform,
                  active_clusters=int((allocator.share > 0).sum()), cooled_clusters=int(allocator.cool.sum()),
                  max_adaptive_cluster_share=float(allocator.share.max()),
                  cuda_allocated_gib=torch.cuda.memory_allocated()/2**30,
                  cuda_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                  cuda_peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    with (Path(args.log_dir) / "sampling.jsonl").open("a") as stream:
        print(json.dumps(result), file=stream)


record_sampler(it, args, env, ALLOC, motion, buffer)
