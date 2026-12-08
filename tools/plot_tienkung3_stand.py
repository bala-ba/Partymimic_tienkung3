"""Plot and render the 200 Hz records written by check_tienkung3_stand.py."""

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "osmesa")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from mjlab.scene import Scene
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from partymimic.env import make_scene_cfg
from partymimic.robot import get_robot


LABELS = {"air": "2.1   Zero gravity", "short": "2.2   Ground / 1 s", "long": "2.3   Ground / 10 s"}
COLORS = ["#167986", "#c16427", "#505b8a", "#4c545a"]


def profile(d):
    return "Standing PD" if bool(d["standing_pd"]) else "Default PD"


def lines(ax, t, values, names):
    for i, (y, name) in enumerate(zip(np.asarray(values).T, names, strict=True)):
        ax.plot(t, y, lw=1, color=COLORS[i], label=name)
    ax.grid(alpha=.18)
    ax.margins(x=0)
    ax.legend(loc="best", fontsize=7, ncol=2)


def diagnostics(records, out):
    fig, axes = plt.subplots(4, 3, figsize=(14, 9), sharex="col", layout="constrained")
    fig2, bx = plt.subplots(5, 3, figsize=(14, 11), sharex="col", layout="constrained")
    for col, (phase, d) in enumerate(records.items()):
        t, q, v = d["time"], d["qpos"], d["qvel"]
        rotation = Rotation.from_quat(q[:, [4, 5, 6, 3]])
        angles = np.rad2deg(np.unwrap(rotation.as_euler("xyz"), axis=0))
        values = [q[:, :3], angles, v[:, :3], rotation.apply(v[:, 3:6])]
        for ax, y, unit, names in zip(axes[:, col], values, ["Position (m)", "Orientation (deg)", "Velocity (m/s)",
                "Angular velocity (rad/s)"], [["x", "y", "z"], ["roll", "pitch", "yaw"], ["x", "y", "z"], ["x", "y", "z"]]):
            lines(ax, t, y, names)
            if col == 0:
                ax.set_ylabel(unit)
        axes[0, col].set_title(LABELS[phase])
        axes[-1, col].set_xlabel("Time (s)")
        F = d["ground_force"]
        force = np.column_stack((F[:, 0, 2], F[:, 1, 2], F[:, 2, 2], F[:, :, 2].sum(axis=1)))
        lines(bx[0, col], t, force, ["Left sole", "Right sole", "Other body", "Total"])
        bx[0, col].axhline(-d["mass"] * d["gravity"][2], lw=.8, ls="--", color="black")
        lines(bx[1, col], t, F[:, :2, :2].reshape(-1, 4), ["Lx", "Ly", "Rx", "Ry"])
        lines(bx[2, col], t, d["sole_penetration"] * 1000, ["Left", "Right"])
        lines(bx[3, col], t, d["slip_speed"], ["Left", "Right"])
        margin = d["support_margin"] * 1000
        if np.isfinite(margin).any():
            lines(bx[4, col], t, margin[:, None], ["COM margin"])
            bx[4, col].axhline(0, ls="--", lw=.8, color="black")
        else:
            bx[4, col].text(.5, .5, "No loaded foot contact", ha="center", transform=bx[4, col].transAxes)
        bx[0, col].set_title(LABELS[phase])
        bx[-1, col].set_xlabel("Time (s)")
    for ax, label in zip(bx[:, 0], ["Vertical force (N)", "Tangential force (N)", "Penetration (mm)", "Slip speed (m/s)", "Support margin (mm)"]):
        ax.set_ylabel(label)
    title = profile(records["long"])
    fig.suptitle(f"{title}   |   Pelvis state in the world frame")
    fig2.suptitle(f"{title}   |   Ground reaction, sole contact and projected COM   |   dashed line = body weight")
    for f, name in [(fig, "pelvis.png"), (fig2, "contacts.png")]:
        f.savefig(out / name, dpi=145)
        plt.close(f)

    with PdfPages(out / "joints.pdf") as pdf:
        for phase in ("long", "short", "air"):
            d = records[phase]
            t = d["time"]
            for group, js in [("Left leg", range(6)), ("Right leg", range(6, 12)), ("Waist", range(12,15)),
                              ("Left arm", range(15,22)), ("Right arm", range(22,29))]:
                fig, axes = plt.subplots(len(js), 3, sharex=True, figsize=(11, 1.4 * len(js) + 1.2), layout="constrained")
                for row, j in enumerate(js):
                    series = (d["qpos"][:, 7+j], d["qvel"][:, 6+j], d["torque"][:, j])
                    for col, (ax, y) in enumerate(zip(axes[row], series)):
                        ax.plot(t, y, lw=1, color=COLORS[col])
                        ax.margins(x=0)
                        ax.grid(alpha=.2)
                    axes[row,0].axhline(d["ctrl"][0,j], color="#ac5c29", ls="--", lw=.8)
                    axes[row,0].set_ylabel(str(d["joint_names"][j]).removesuffix("_joint"), fontsize=8)
                    axes[row,2].text(.98,.92, f'limit ±{d["torque_limits"][j]:g}', transform=axes[row,2].transAxes,
                                     ha="right", va="top", fontsize=7)
                for ax, heading in zip(axes[0], ["Position & target (rad)", "Velocity (rad/s)", "Actual torque (N·m)"]):
                    ax.set_title(heading, fontsize=10)
                for ax in axes[-1]:
                    ax.set_xlabel("Time (s)")
                fig.suptitle(f"{title}   |   {LABELS[phase]}   |   {group}")
                pdf.savefig(fig)
                plt.close(fig)


def support_fig(d, out):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8), sharey=True, layout="constrained")
    for ax, time in zip(axes, (.1, .75, 1., 1.5)):
        i = round(time / float(d["physics_dt"]))
        contact = d["contact_tick"] == i
        pair = d["contact_geom"][contact]
        floor = int(d["floor"])
        ground = (pair == floor).any(axis=1)
        sole = d["geom_group"][np.where(pair[:,0] == floor, pair[:,1], pair[:,0])] < 2
        fz = d["contact_force_on_geom2"][contact, 2] * np.where(pair[:,0] == floor, 1, -1)
        pts = np.unique(d["contact_pos"][contact, :2][ground & sole & (fz > 1)], axis=0)
        if len(pts) >= 3 and np.linalg.matrix_rank(pts-pts[0], tol=1e-7) == 2:
            poly = pts[ConvexHull(pts).vertices]
            ax.fill(*poly.T, color="#cae2df")
        if len(pts):
            ax.scatter(*pts.T, s=11, color=COLORS[0], label="Loaded contact")
        ax.scatter(*d["com"][i,:2], s=40, color="#bb3f49", marker="x", label="COM")
        ax.set(xlabel="World x (m)", title=f"{time:.2f} s", aspect="equal", ylim=(-.22,.22))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("World y (m)")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"{profile(d)}   |   Projected COM and loaded foot support in the 10 s trial")
    fig.savefig(out / "support.png", dpi=150)
    plt.close(fig)


def render(records, out):
    model = Scene(make_scene_cfg(get_robot("tienkung3"), 1), device="cpu").compile()
    model.vis.global_.offwidth, model.vis.global_.offheight = 720, 480
    model.vis.quality.offsamples = 2
    model.vis.headlight.ambient[:] = .5
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    camera.lookat[:] = [.35, 0, .98]
    camera.distance, camera.azimuth, camera.elevation = 3.65, 105, -10
    opt = mj.MjvOption()
    opt.geomgroup[:] = [1,1,1,0,0,0]
    encoder = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", "720x480", "-framerate", "25", "-i", "-", "-c:v", "libx264", "-threads", "2",
               "-crf", "20", "-pix_fmt", "yuv420p", str(out / "stand.mp4")]
    font = ImageFont.load_default(size=17)
    with mj.Renderer(model, 480, 720) as renderer, subprocess.Popen(encoder, stdin=subprocess.PIPE) as writer:
        for phase, d in records.items():
            for i in range(0, len(d["time"])-1, 8):
                data.qpos[:] = d["qpos"][i]
                mj.mj_kinematics(model, data)
                renderer.update_scene(data, camera=camera, scene_option=opt)
                renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
                renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
                frame = Image.fromarray(renderer.render())
                overlay = ImageDraw.Draw(frame)
                label = f'{profile(d)}    {LABELS[phase]}     t = {d["time"][i]:.2f} s     pelvis z = {data.qpos[2]:.3f} m'
                overlay.rectangle((0,0,720,35), fill=(235,240,240))
                overlay.text((12,6), label, font=font, fill=(24,46,50))
                writer.stdin.write(frame.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("ffmpeg failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    records = {}
    for phase in LABELS:
        with np.load(args.directory / f"{phase}.npz") as d:
            records[phase] = dict(d)
    diagnostics(records, args.directory)
    support_fig(records["long"], args.directory)
    with TemporaryDirectory(dir=args.directory) as temp:
        video_dir = Path(temp)
        render(records, video_dir)
        (video_dir / "stand.mp4").replace(args.directory / "stand.mp4")


if __name__ == "__main__":
    main()
