# Third-party notices

PartyMimic is derived from [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) (Fuyi Chen, MIT License, notice in
`LICENSE`). Portions of `src/partymimic/` and `tools/` come from
[supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) (Chong Zhang) and
[InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) (Huy-Quang-Dao), used under their MIT Licenses,
reproduced below.

## TienKung3

The meshes in `assets/tienkung3/meshes/` come from the TienKung3 description
via xGMR. The TienKung hardware license is included in
[`assets/tienkung3/LICENSE-TienKung`](assets/tienkung3/LICENSE-TienKung).
The reference MJCFs are included with [xGMR's license](assets/tienkung3/LICENSE-xGMR). The training MJCF adapts xGMR's `tiangong3_mjx_torque_headless.xml` and
`tiangong3_xgmr.xml`. Its self-collision pairs and body capsules use the Retarget_X
`tiangong3_capsule_v1` profile. The fourteen sole cylinders come from
`Xmimic_sdk3/xmujoco/urdf/tiangong2dex_evt_mujoco.urdf`. The joint PD gains
and home posture come from Retarget_X's fixed-head TienKung3 configuration.
The home pelvis height is adjusted for the SDK soles. The independent comparison
configuration and collision model under `assets/tienkung3/reference/retarget_x`
come from [Retarget_X](https://github.com/BenHuHuan/Retarget_X) at
`67f7f4edfd9f44fb10301e5acd6e8c36355218fa`, with its Apache-2.0 license included.

The TienKung3 NPZs contain target robot trajectories fitted by inverse kinematics
and resampled at 50 Hz. Stage 8 uses four of these clips in
`assets/motions/tienkung3_stage8/`. The Stage 6 initialization weights and the
Stage 8 base policy (`checkpoints/tienkung3_10k_240000.pt`, iteration 240,000
of the TienKung3 10k body-mass run) were learned from TienKung3 trajectories.
Training data includes Motion Data by
[Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the
[BONES Motion Capture Dataset License Agreement](https://bones.studio/info/seed-license).

## InstantTrack

```
MIT License

Copyright (c) 2026 Huy-Quang-Dao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## supermimic_vibed

```
MIT License

Copyright (c) 2026 ETH Zurich, Chong Zhang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Dependencies and data

The Python dependencies (mjlab, MuJoCo, MuJoCo Warp, NVIDIA Warp, PyTorch, matplotlib, Pillow) are installed from
their own distributions under their own licenses (Apache-2.0, BSD-3-Clause and others) and are not redistributed here.
The Unitree G1 description (BSD-3-Clause) is downloaded by `tools/download_data.sh`.

The upstream PartyMimic project contributes 56 kneeling and crawling clips in `assets/motions/kneel_crawl` (G1
and their RP1 retargets). They are ours and released under this repository's MIT License. The upstream G1/RP1 data collections listed below are
downloaded from their sources by `tools/download_data.sh` and `tools/data/build_library.sh` and are not redistributed:

- LAFAN1 (Ubisoft La Forge), as the G1 retarget of
  [lvhaidong/LAFAN1_Retargeting_Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset):
  CC BY-NC-ND 4.0.
- BONES-SEED ([bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed), gated):
  [BONES-SEED license](https://bones.studio/info/seed-license).
- KungfuAthlete ([LuluCao/KungfuAthleteBot](https://huggingface.co/datasets/LuluCao/KungfuAthleteBot),
  [NPCLEI/KungFuAthleteBot](https://github.com/NPCLEI/KungFuAthleteBot)): Apache-2.0.
- XtremeMotion, the curated motion subset linked from the README of
  [Perkins729/OmniXtreme](https://github.com/Perkins729/OmniXtreme): Apache-2.0, the license of that repository (the
  file carries no separate terms).
- MotionDecode ([CMRobot/MotionDecode](https://huggingface.co/datasets/CMRobot/MotionDecode), test sets only):
  non-commercial access terms.

Files derived from these datasets (the videos in `docs/static/videos`, checkpoints, built motion libraries) are not
covered by this repository's MIT License and follow the licenses of the data they come from.
