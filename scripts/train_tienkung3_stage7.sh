#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XDG_CACHE_HOME="$PWD/.cache" WARP_CACHE_PATH="$PWD/.cache/warp" MJLAB_WARP_QUIET=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=6 PM_LAZY_FK=0
export PM_HOOK="$PWD/tools/check_tienkung3_stage7_sampling.py"
profile=${STAGE7_PROFILE:-standard}
if [[ "$profile" == smoke ]]; then
    export TORCH_COMPILE_DISABLE=1
    default_iters=2
else
    default_iters=120000
fi
iterations=${STAGE7_ITERATIONS:-$default_iters}
[[ "$iterations" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer for STAGE7_ITERATIONS" >&2; exit 2; }
export PM_HOOK_AT="0,249,500,1000,2000,3000,4000,5000,6000,7000,8000,9000,10000,11000,11999,$((iterations - 1))"
root=results/tienkung3_stage7
case "$profile" in
    smoke)    num_envs=32; default_run="$root/smoke" ;;
    standard) num_envs=2048; default_run="$root/train" ;;
    medium)   num_envs=4096; default_run="$root/train_4096" ;;
    large)    num_envs=8192; default_run="$root/train_8192" ;;
    *) echo "Unknown STAGE7_PROFILE '$profile' (choose smoke, standard, medium or large)" >&2; exit 2 ;;
esac
# Scale samples processed by each learner update in proportion to the number of environments.
batch=$((num_envs / 2))
mass_dr=${TIENKUNG_BODY_MASS_DR:-0}
mass_args=()
init_flag=--init
case "$mass_dr" in
    1)
        default_run="${default_run}_body_mass"
        mass_args=(--startup_body_mass_range 0.8 1.2)
        init_flag=--init_policy
        ;;
    0) ;;
    *) echo "TIENKUNG_BODY_MASS_DR must be 0 or 1" >&2; exit 2 ;;
esac
run=${1:-$default_run}
printf -v final_checkpoint '%s/ckpt_%06d.pt' "$run" "$iterations"
data="${STAGE7_MOTION_DIR:-$PWD/data/tienkung3}"
bundle="$PWD/assets/tienkung3/stage7"
prior="$run/motion_prior.npz"
mkdir -p "$run"
exec 9>"$run/.training.lock"
if ! flock -n 9; then
    echo "Training already active in $run"
    exit 0
fi
if [[ -s "$run/args.json" ]]; then
    .venv/bin/python - "$run/args.json" "$num_envs" "$batch" "$mass_dr" <<'PY'
import json
import sys

path, envs, batch, mass_dr = sys.argv[1:]
with open(path) as stream:
    saved = json.load(stream)
expected = dict(num_envs=int(envs), wm_batch=int(batch), pi_batch=int(batch), v_gcons_n=int(envs))
if any(saved.get(k) != value for k, value in expected.items()):
    sys.exit(f"Scale differs from {path}. Use the matching STAGE7_PROFILE or a new output directory.")
bounds = saved.get("resolved_dr", {}).get("startup_body_mass_range", saved.get("startup_body_mass_range"))
if bounds != ([0.8, 1.2] if mass_dr == "1" else None):
    sys.exit(f"Body mass randomization differs from {path}. Choose the matching run directory.")
PY
fi
if [[ -s "$final_checkpoint" && -s "$run/last.pt" ]]; then
    echo "Found completed iteration $iterations in $run"
    exit 0
fi
if [[ "$data" -ef "$PWD/data/tienkung3" ]]; then
    .venv/bin/python tools/prepare_tienkung3_stage7.py --data "$data" --out "$bundle" --verify-train
    prior="$bundle/motion_prior.npz"
elif [[ ! -s "$prior" || ! -s "$run/last.pt" ]]; then
    .venv/bin/python -u tools/motion_prior.py "$data" "$run/motion_prior.partial.npz" --robot tienkung3 --glob '**/*.npz'
    mv "$run/motion_prior.partial.npz" "$prior"
fi
train=(.venv/bin/python -u -m partymimic.train
    --robot tienkung3 --motion_dir "$data" --motion_prior "$prior" --log_dir "$run"
    --dr_profile extended "${mass_args[@]}" --iterations "$iterations" --seed 0 --num_envs "$num_envs" --buffer_steps 512
    --wm_batch "$batch" --pi_batch "$batch" --v_gcons_n "$num_envs" --warmup_steps 64 --wm_only_iters 125
    --wm_mirror 0.5 --wrist_payload 2 --payload_p0 0.25 --act_lag 1,4
    --div_k 24 --div_tau 0 --fail_reset 0.30 --reset_clip_cap 0.01 --reset_alloc lp --start_alloc lp
    --alloc_lambda 0.15 --alloc_last 1 --cover_clusters 24 --cover_m 8 --cover_cap 0.20 --cover_win 3000
    --ckpt_every 2000 --log_every 50)
if [[ "$profile" == smoke ]]; then
    train+=(--wm_only_iters 0 --log_every 1 --wm_batches 1 --buffer_steps 96)
fi
if [[ ! -s "$run/last.pt" ]]; then
    init=("$init_flag" "${STAGE7_INIT:-checkpoints/tienkung3_stage6_init.pt}")
    if [[ "$profile" == standard ]]; then
        # Reproduce the deliberate early save/resume check from the original Stage 7 run.
        init+=(--max_hours 0.20)
    fi
    "${train[@]}" "${init[@]}" 2>&1 | tee -a "$run/stdout.log"
fi
if [[ ! -s "$final_checkpoint" ]]; then
    "${train[@]}" --resume "$run/last.pt" 2>&1 | tee -a "$run/stdout.log"
fi
