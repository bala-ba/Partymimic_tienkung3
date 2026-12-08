"""Stage 5 probe run by the trainer's PM_HOOK at iteration 0 and before its last update."""

import json
from pathlib import Path

import torch

from partymimic import rotations
from partymimic.mdp import unflatten_state


@torch.no_grad()
def audit_training(it, args, pi, wm, critic, mdp, motion, robot, buffer, layout, goal_dim, dev, initial_params):
    path = Path(args.log_dir)
    # Save the actual actor after simulator warmup initialized its observation statistics.
    if initial_params is None:
        torch.save({"pi": pi.state_dict(), "iteration": it, "args": vars(args)}, path / "initial.pt")
    params = {key: torch.cat([p.detach().flatten().cpu() for p in module.parameters()])
              for key, module in (("policy", pi), ("wm", wm), ("critic", critic))}
    result = {"iteration": it, "obs_dim": mdp.obs_dim, "goal_dim": goal_dim, "xi_dim": layout.dim}
    if initial_params is None:
        initial_params = params
    else:
        delta = {key: (p - initial_params[key]).norm().item() for key, p in params.items()}
        assert all(0 < d < float("inf") for d in delta.values()), delta
        result["parameter_delta_l2"] = delta

    rows = buffer._row(torch.arange(buffer.size, device=dev))
    data = buffer.data
    r0, r1 = rows[:-1], rows[1:]
    valid = ~data["cut"][r0]
    assert valid.any() and data["done"][r0].any()
    for key, successor in (("s1", "s"), ("a", "a_prev")):
        gap = (data[key][r0][valid] - data[successor][r1][valid]).abs().max().item()
        result[key + "_continuity_max"] = gap
        assert gap < 1e-5, (key, gap)
    assert torch.equal(data["f"][r0][valid] + 1, data["f"][r1][valid])
    reset = data["done"][r0]
    assert (data["ep_step"][r1][reset] == 0).all() and (data["a_prev"][r1][reset] == 0).all()
    reset_states = unflatten_state(data["s"][r1][reset])
    ref_states = motion.ref_state(data["f"][r1][reset])
    noise = robot.dr
    errors = [reset_states[0] - ref_states[0], rotations.so3_log(reset_states[1] @ ref_states[1].mT),
              reset_states[2] - ref_states[2], reset_states[3] - ref_states[3],
              reset_states[4] - ref_states[4], reset_states[5] - ref_states[5]]
    bounds = [noise.reset_pos, noise.reset_rot, noise.reset_lin_vel, noise.reset_ang_vel,
              noise.reset_joint_pos, noise.reset_joint_vel]
    excess = max((e.abs() - torch.as_tensor(b, device=dev)).max().item() for e, b in zip(errors, bounds))
    assert excess < 1e-4, excess
    result["rsi_noise_bound_max_excess"] = excess
    result["sampled_clips"] = motion.clip_id[data["f"][rows]].unique().numel()
    result["reset_clips"] = motion.clip_id[data["f"][r1][reset]].unique().numel()
    result["buffer_transitions"] = buffer.size * buffer.N
    result["resets"] = reset.sum().item()
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(509)
        windows = buffer.sample_windows(512, args.wm_window)
        expected = (~windows["cut"][:, :-1]).int().cumprod(1).bool()
        assert windows["mask"][:, 0].all() and torch.equal(windows["mask"][:, 1:].bool(), expected)
    (path / f"audit_{it:06}.json").write_text(json.dumps(result, indent=2))
    return initial_params


# PM_HOOK supplies the trainer objects, and keeps this variable between the two calls.
if __name__ == "__main__":
    scope = globals()
    stage5_initial_params = audit_training(
        *(scope[k] for k in ("it", "args", "pi", "wm", "critic", "mdp", "motion",
                            "robot", "buffer", "layout", "GOAL_DIM", "dev")),
        scope.get("stage5_initial_params"),
    )
