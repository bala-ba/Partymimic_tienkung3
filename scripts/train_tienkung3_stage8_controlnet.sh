#!/usr/bin/env bash
# Reproduce the Stage 8 world-XY/lost-track run from its flat-ground base policy.
set -euo pipefail
cd "$(dirname "$0")/.."
run=${1:-results/tienkung3_stage8/controlnet}
iterations=${STAGE8_ITERATIONS:-100000}
envs=${STAGE8_NUM_ENVS:-16384}
batch=${STAGE8_BATCH:-8192}
for value in "$iterations" "$envs" "$batch"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "Iterations, environment count and batch size must be positive integers." >&2; exit 2; }
done
mkdir -p "$run"
exec 9>"$run/.training.lock"
flock -n 9 || { echo "Training is already running in $run." >&2; exit 1; }

weights=(--init_policy "${STAGE8_BASE:-checkpoints/tienkung3_10k_240000.pt}")
if [[ -s "$run/last.pt" ]]; then
    .venv/bin/python - "$run/args.json" "$envs" "$batch" <<'PY'
import json
import sys

path, envs, batch = sys.argv[1:]
with open(path) as stream:
    saved = json.load(stream)
expected = dict(terrain_controlnet=True, num_envs=int(envs), pi_batch=int(batch), wm_batch=int(batch),
                wm_hidden="1024,1024,1024", wm_only_iters=1000, buffer_steps=512)
if any(saved.get(k) != v for k, v in expected.items()):
    sys.exit(f"Run configuration differs from {path}. Use the original settings or a new run directory.")
PY
    printf -v checkpoint '%s/ckpt_%06d.pt' "$run" "$iterations"
    [[ ! -s "$checkpoint" ]] || { echo "Iteration $iterations already saved in $run."; exit 0; }
    weights=(--resume "$run/last.pt")
elif [[ -e "$run/args.json" ]]; then
    echo "Run $run has no resumable last.pt. Choose a fresh output directory." >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XDG_CACHE_HOME="$PWD/.cache" MPLCONFIGDIR="$PWD/.cache/matplotlib" WARP_CACHE_PATH="$PWD/.cache/warp"
export MJLAB_WARP_QUIET=1 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
.venv/bin/python -u -m partymimic.train --robot tienkung3 --terrain_controlnet "${weights[@]}" \
    --motion_dir assets/motions/tienkung3_stage8 --log_dir "$run" --iterations "$iterations" --seed 0 \
    --num_envs "$envs" --wm_batch "$batch" --pi_batch "$batch" --wm_only_iters 1000 --warmup_steps 256 \
    --buffer_steps 512 --horizon 8 --div_k 0 --v_gcons_n 512 --ckpt_every 1000 --log_every 50 \
    2>&1 | tee -a "$run/stdout.log"
