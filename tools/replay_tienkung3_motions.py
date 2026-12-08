"""Render full reference clips through the TienKung3 motion library and MuJoCo FK."""

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np
from mjlab.scene import Scene
from PIL import Image, ImageDraw, ImageFont

from partymimic.env import make_scene_cfg
from partymimic.kinematics import Kinematics
from partymimic.motion import CONTROL_DT, MotionLib
from partymimic.robot import get_robot
from partymimic.rotations import mat_to_quat


CLIPS = (
    "220720/walk_backward_loop_001__A029.npz",
    "220714/turn_start_jog_0090_002__A028_M.npz",
    "210531/jump_and_land_heavy_001__A001_M.npz",
    "230301/crawl_ff_loop_180_R_002__A233_M.npz",
)


def render(root, out, clips):
    robot = get_robot("tienkung3")
    lib = MotionLib([str(root / c) for c in clips], Kinematics(robot, "cpu"), "cpu", robot.load_motion)
    model = Scene(make_scene_cfg(robot, 1), device="cpu").compile()
    model.vis.global_.offwidth, model.vis.global_.offheight = 800, 480
    model.vis.quality.offsamples = 2
    model.vis.headlight.ambient[:] = .5
    data = mj.MjData(model)
    floor, = np.flatnonzero(model.geom_type == mj.mjtGeom.mjGEOM_PLANE)
    camera, opt = mj.MjvCamera(), mj.MjvOption()
    camera.distance, camera.azimuth, camera.elevation = 3.5, 122, -12
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    poses = np.column_stack((lib.root_p.numpy(), mat_to_quat(lib.root_R).numpy(), lib.q.numpy()))
    out.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=17)
    with TemporaryDirectory(dir=out.parent) as temp, mj.Renderer(model, 480, 800) as renderer:
        path = Path(temp) / "replay.mp4"
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", "800x480", "-framerate", str(round(1/CONTROL_DT)), "-i", "-", "-an",
               "-c:v", "libx264", "-threads", "3", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
            for name, start, length in zip(clips, lib.clip_start.tolist(), lib.clip_len.tolist(), strict=True):
                clip = poses[start:start+length]
                for i, pose in enumerate(clip):
                    data.qpos[:] = pose
                    mj.mj_fwdPosition(model, data)
                    follow = clip[max(0, i-12):i+13, :3].mean(axis=0)
                    camera.lookat[:] = [*follow[:2], max(.40, .85*follow[2])]
                    renderer.update_scene(data, camera=camera, scene_option=opt)
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
                    frame = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(frame)
                    draw.rectangle((0, 0, 800, 58), fill=(231, 237, 238))
                    draw.text((12, 6), str(name), font=font, fill=(24, 46, 50))
                    contact = data.contact
                    ground = (contact.geom == floor).any(axis=1)
                    pen = -1000 * np.array([contact.dist[ground].min(initial=0), contact.dist[~ground].min(initial=0)])
                    draw.text((12, 32), f"Frame {i+1}/{length}    t = {i*CONTROL_DT:.2f} s    "
                              f"Ground depth {abs(pen[0]):.1f} mm    Self depth {abs(pen[1]):.1f} mm",
                              font=font, fill=(24, 46, 50))
                    writer.stdin.write(frame.tobytes())
                print(f"Rendered {name} ({length} frames)", flush=True)
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError("ffmpeg did not finish the replay")
        path.replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motions", type=Path, default=Path("assets/tienkung3/reference/stage1"))
    parser.add_argument("--out", type=Path, default=Path("results/tienkung3_stage4/replay.mp4"))
    parser.add_argument("clips", nargs="*", default=CLIPS)
    args = parser.parse_args()
    render(args.motions, args.out, args.clips)
