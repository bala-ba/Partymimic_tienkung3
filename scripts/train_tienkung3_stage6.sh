#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
stage5=${STAGE5_RUN:-results/tienkung3_stage5}
if [[ $# == 0 ]]; then
    mkdir -p results/tienkung3_stage6
    run=results/tienkung3_stage6/train
else
    run=$1
fi
mkdir -p "$run"
export XDG_CACHE_HOME="$PWD/.cache" WARP_CACHE_PATH="$PWD/.cache/warp" MJLAB_WARP_QUIET=1 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=6
train() {
    local dest=$1 total=$2
    shift 2
    mkdir -p "$dest"
    local final
    printf -v final 'ckpt_%06d.pt' "$total"
    if [[ -s "$dest/$final" && -s "$dest/last.pt" ]]; then
        echo "Found completed iteration $total in $dest"
        return
    fi
    .venv/bin/python -u -m partymimic.train --robot tienkung3 --dr_profile extended \
        --motion_dir "$stage5/motions/small" --log_dir "$dest" "$@" \
        --iterations "$total" --wm_only_iters 125 --num_envs 512 --buffer_steps 256 --pi_batch 512 --wm_batch 512 \
        --v_gcons_n 1024 --log_every 25 --ckpt_every 500 --wm_mirror 0.5 --wrist_payload 2 --payload_p0 0.25 \
        --act_lag 1,4 2>&1 | tee "$dest/stdout.log"
}
if [[ "${2:-}" != --continue ]]; then
    train "$run" 2000 --init_policy "$stage5/small/ckpt_001000.pt"
fi
train "${run}_continued" 4000 --resume "$run/last.pt"
