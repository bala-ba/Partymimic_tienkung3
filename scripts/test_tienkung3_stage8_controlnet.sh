#!/usr/bin/env bash
# Short end-to-end Stage 8 training test using four existing forward-walk clips.
set -euo pipefail
cd "$(dirname "$0")/.."
root=results/tienkung3_stage8
mkdir -p "$root"
run=${1:-$(mktemp -d "$root/controlnet_smoke.XXXXXX")}
base=${STAGE8_BASE:-checkpoints/tienkung3_10k_240000.pt}
[[ ! -e "$run/args.json" ]] || { echo "Choose a fresh smoke-test directory" >&2; exit 2; }
mkdir -p "$run"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XDG_CACHE_HOME="$PWD/.cache" MPLCONFIGDIR="$PWD/.cache/matplotlib" WARP_CACHE_PATH="$PWD/.cache/warp"
export MJLAB_WARP_QUIET=1 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
.venv/bin/python -u -m partymimic.train --robot tienkung3 --terrain_controlnet --init_policy "$base" \
    --motion_dir assets/motions/tienkung3_stage8 --log_dir "$run" --iterations 20 --wm_only_iters 8 --num_envs 32 \
    --warmup_steps 64 --buffer_steps 128 --horizon 8 --wm_window 4 --wm_batch 32 --pi_batch 32 \
    --wm_hidden 256,256 --wm_batches 2 --div_k 0 --v_gcons_n 32 --log_every 1 --seed 0 \
    2>&1 | tee "$run/stdout.log"
