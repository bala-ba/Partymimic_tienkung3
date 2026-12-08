#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XDG_CACHE_HOME="$PWD/.cache" WARP_CACHE_PATH="$PWD/.cache/warp" MJLAB_WARP_QUIET=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=6 PM_LAZY_FK=0
export PM_HOOK="$PWD/tools/check_tienkung3_stage7_sampling.py"

data=${TIENKUNG_10K_MOTION_DIR:-$PWD/data/tienkung3}
root=results/tienkung3_stage1_10k
num_envs=${STAGE7_NUM_ENVS:-8192}
[[ "$num_envs" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer for STAGE7_NUM_ENVS" >&2; exit 2; }
wm_batch=${STAGE7_WM_BATCH:-4096}
pi_batch=${STAGE7_PI_BATCH:-4096}
for size in "$wm_batch" "$pi_batch"; do
    [[ "$size" =~ ^[1-9][0-9]*$ ]] || { echo "Batch sizes must be positive integers" >&2; exit 2; }
done
run="$root/train_${num_envs}"
weights=(--init "${STAGE7_INIT:-checkpoints/tienkung3_stage6_init.pt}")
mass_args=()
case "${TIENKUNG_BODY_MASS_DR:-0}" in
    1)
        run="${run}_body_mass"
        mass_args=(--startup_body_mass_range 0.8 1.2)
        # The extra mass channels change the world model and critic input dimensions.
        weights=(--init_policy "${STAGE7_INIT:-checkpoints/tienkung3_stage6_init.pt}")
        ;;
    0) ;;
    *) echo "TIENKUNG_BODY_MASS_DR must be 0 or 1" >&2; exit 2 ;;
esac
if [[ "$wm_batch" != 4096 || "$pi_batch" != 4096 ]]; then
    run="${run}_wm${wm_batch}_pi${pi_batch}"
fi
prior="$root/motion_prior.npz"
iterations=${STAGE7_ITERATIONS:-120000}
[[ "$iterations" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer for STAGE7_ITERATIONS" >&2; exit 2; }
export PM_HOOK_AT="0,249,500,1000,2000,4000,6000,8000,10000,12000,$((iterations - 1))"
printf -v final_checkpoint '%s/ckpt_%06d.pt' "$run" "$iterations"

mkdir -p "$run"
exec 9>"$run/.training.lock"
if ! flock -n 9; then
    echo "Training already active in $run"
    exit 0
fi
if [[ -s "$final_checkpoint" && -s "$run/last.pt" ]]; then
    echo "Found completed iteration $iterations in $run"
    exit 0
fi
# Bash must parse the launch before the long prior build, even if the script is edited while running.
{
    if [[ ! -s "$prior" ]]; then
        (
            flock 8
            if [[ ! -s "$prior" ]]; then
                .venv/bin/python -u tools/motion_prior.py "$data" "$root/motion_prior.partial.npz" --robot tienkung3 --glob '**/*.npz'
                mv "$root/motion_prior.partial.npz" "$prior"
            fi
        ) 8>"$root/.motion_prior.lock"
    fi
    if [[ -s "$run/last.pt" ]]; then
        weights=(--resume "$run/last.pt")
    elif [[ -n "${STAGE7_RESUME_FROM:-}" ]]; then
        weights=(--resume "$STAGE7_RESUME_FROM")
    fi

    .venv/bin/python -u -m partymimic.train \
        --robot tienkung3 --motion_dir "$data" --motion_prior "$prior" --log_dir "$run" \
        --dr_profile extended --iterations "$iterations" --seed 0 --num_envs "$num_envs" --buffer_steps 512 \
        --wm_batch "$wm_batch" --pi_batch "$pi_batch" --v_gcons_n 8192 --warmup_steps 64 --wm_only_iters 125 \
        --wm_mirror 0.5 --wrist_payload 2 --payload_p0 0.25 --act_lag 1,4 \
        --div_k 24 --div_tau 0 --fail_reset 0.30 --reset_clip_cap 0.01 --reset_alloc lp --start_alloc lp \
        --alloc_lambda 0.15 --alloc_last 1 --cover_clusters 24 --cover_m 8 --cover_cap 0.20 --cover_win 3000 \
        --ckpt_every 2000 --log_every 50 "${mass_args[@]}" "${weights[@]}" 2>&1 | tee -a "$run/stdout.log"
    exit
}
