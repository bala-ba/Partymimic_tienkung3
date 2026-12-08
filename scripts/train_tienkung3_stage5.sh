#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
export XDG_CACHE_HOME=$PWD/.cache WARP_CACHE_PATH=$PWD/.cache/warp MJLAB_WARP_QUIET=1 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=6
export PM_HOOK=$PWD/tools/check_tienkung3_training.py
mkdir -p results
root=${1:-results/tienkung3_stage5}
if [[ -e "$root" ]]; then
    echo "Stage 5 output already exists: $root. Pass a new run directory." >&2
    exit 2
fi
mkdir -p "$root"
echo "Stage 5 run directory: $root"
# Resolve the audited source clips without changing the original motion directory.
.venv/bin/python - "$root" <<'PYTHON'
import json
import sys
from pathlib import Path
from partymimic.robot import get_robot

out = Path(sys.argv[1])
source = Path(get_robot("tienkung3").motion_dir)
for group, names in json.loads(Path("plan/stage5_motions.json").read_text()).items():
    dest = out / "motions" / group
    dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        target = source / name
        if not target.is_file():
            target = Path("data/tienkung3_stage5") / name
        target = target.resolve(strict=True)
        link = dest / target.name
        link.symlink_to(target)
PYTHON
train() {
    local phase=$1 dataset=$2 iters=$3
    shift 3
    mkdir -p "$root/$phase"
    PM_HOOK_AT=${PM_FIRST_IT:-0},$((iters-1)) .venv/bin/python -u -m partymimic.train \
        --robot tienkung3 --motion_dir "$root/motions/$dataset" --log_dir "$root/$phase" \
        --iterations "$iters" --num_envs 512 --buffer_steps 256 --pi_batch 512 --wm_batch 512 \
        --v_gcons_n 1024 --log_every 10 --ckpt_every 250 "$@" 2>&1 | tee "$root/$phase/stdout.log"
}
train smoke single 20
train single single 750 --init "$root/smoke/last.pt"
train few few 500 --init "$root/single/last.pt"
train small small 1000 --init "$root/few/last.pt"

# Resume the single-clip branch with its optimizer state to measure global pelvis drift.
PM_FIRST_IT=750 train single_refined single 2000 --resume "$root/single/last.pt"
