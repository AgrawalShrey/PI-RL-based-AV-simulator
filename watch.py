"""Watch the car think and drive.

    python watch.py                          open a window
    python watch.py --scenario 4             0 is familiar traffic, 1 to 6 are not
    python watch.py --road 2011              another road
    python watch.py --save drive.mp4         save a video (needs ffmpeg)
    python watch.py --save drive.gif         save an animation

Grey: paths considered.  Red dashes: rejected as unsafe.  Green: chosen path.
"""
import argparse
import math

import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from agent import Agent, full_model
from paths import DURATIONS, STEP
from physics import CAR_LENGTH, CAR_WIDTH
from road import HALF_WIDTH, LANE_WIDTH
from simulation import FAMILIAR, UNFAMILIAR, make_road
from train import lap

OURS, OTHERS, CHOSEN = "#257de0", "#f47230", "#008a17"
GREY, RED, INK, QUIET = "#666666", "#dc3c3d", "#191919", "#666666"
ROWS = [(1, T) for T in DURATIONS] + [(0, 0)] + [(-1, T) for T in DURATIONS]
ROW_NAMES = ([f"Left in {T:.0f} s" for T in DURATIONS] + ["Keep to plan"]
             + [f"Right in {T:.0f} s" for T in DURATIONS])
REASONS = {"MOBIL: unsafe": "unsafe (MOBIL)", "would hit a car": "would hit a car",
           "too sharp": "too sharp", "leaves the road": "leaves road"}


def car_shape(x, y, angle):
    c, s = math.cos(angle), math.sin(angle)
    l, w = CAR_LENGTH / 2, CAR_WIDTH / 2
    return [(x + a * c - b * s, y + a * s + b * c)
            for a, b in ((l, w), (l, -w), (-l, -w), (-l, w))]


def record(road, scenario, seed, choose, limit):
    """Drive one lap and keep a snapshot of every tenth of a second."""
    frames, thought = [], {}

    def smooth(path):
        """The path as closely spaced x-y points."""
        out = []
        for k in range(5 * (len(path.points) - 1) + 1):
            i, f = divmod(k, 5)
            s = path.points[i][0]
            if f:
                s += f / 5 * (path.points[i + 1][0] - s)
            out.append(road.to_xy(s, path.curve.at(k * STEP / 5)[0]))
        return out

    def think(view):
        chosen, paths = choose(view)
        drawn = [(smooth(p), p.ok, p is chosen) for p in paths]
        bars = {(0, 0) if p.keep else (p.lane - view.lane, p.curve.T):
                (p.utility, p.ok, p.why_not, p is chosen) for p in paths}
        action = ("changing lane" if view.changing else "staying in lane") \
            if chosen.keep else ("turning back" if view.changing else "start lane change")
        thought.update(drawn=drawn, bars=bars, action=action)
        return chosen, paths

    def snapshot(sim):
        traffic = []
        for c in sim.cars:
            x, y = road.to_xy(c.s, c.d)
            tilt = math.atan2(c.d_speed, max(c.v, 1)) if c.shift else 0.0
            traffic.append((x, y, road.heading_at(c.s) + tilt))
        frames.append(dict(thought, x=sim.x, y=sim.y, angle=sim.angle, v=sim.v,
                           t=sim.time, traffic=traffic))

    sim = lap(choose=think, road=road, scenario=scenario, seed=seed,
              limit=limit, watch=snapshot)
    return frames, sim


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--road", type=int, default=2000)
    p.add_argument("--scenario", type=int, default=0, choices=range(7))
    p.add_argument("--seconds", type=float, default=120)
    p.add_argument("--save", metavar="FILE")
    args = p.parse_args()

    scenario = ([FAMILIAR] + UNFAMILIAR)[args.scenario]
    road = make_road(args.road, scenario)
    frames, sim = record(road, scenario, 68_000 + args.road,
                         full_model(Agent.load("brain.npz")), args.seconds)
    gif = bool(args.save) and args.save.endswith(".gif")
    if gif:
        frames = frames[::2]            # keeps the file small; plays at double speed

    fig = plt.figure(figsize=(11, 6), facecolor="white")
    near = fig.add_axes([0.01, 0.07, 0.60, 0.84])
    far = fig.add_axes([0.80, 0.60, 0.19, 0.33])
    side = fig.add_axes([0.73, 0.10, 0.25, 0.42])

    def line(offset):
        pts = [road.to_xy(s, offset) for s in range(road.n)]
        pts.append(pts[0])
        return zip(*pts)

    for ax in (near, far):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.fill(*line(-HALF_WIDTH), color="#dedede", lw=0)
        ax.fill(*line(HALF_WIDTH), color="white", lw=0)
    for edge in (-HALF_WIDTH, HALF_WIDTH):
        near.plot(*line(edge), color="#888888", lw=1.5)
    for mark in (-LANE_WIDTH / 2, LANE_WIDTH / 2):
        near.plot(*line(mark), color="white", lw=2, dashes=(5, 5))
    near.add_patch(plt.Rectangle((0, 0), 1, 1, transform=near.transAxes,
                                 fill=False, ec="#c2c2c2"))

    fan = near.add_collection(LineCollection([], zorder=4))
    best = near.add_collection(LineCollection([], colors=CHOSEN, linewidths=4, zorder=5))
    ours = near.add_patch(Polygon(car_shape(0, 0, 0), color=OURS, zorder=7))
    others = [near.add_patch(Polygon(car_shape(0, 0, 0), color=OTHERS, zorder=6))
              for _ in sim.cars]
    dots, = far.plot([], [], "o", color=OTHERS, ms=4)
    dot, = far.plot([], [], "o", color=OURS, ms=8)
    title = fig.text(0.012, 0.945, "", fontsize=13, color=INK)
    fig.legend(handles=[
        Line2D([], [], color=CHOSEN, lw=4, label="chosen path"),
        Line2D([], [], color=GREY, lw=1.5, label="considered"),
        Line2D([], [], color=RED, lw=1.5, ls="--", label="rejected"),
        Line2D([], [], color=OURS, lw=7, label="our car"),
        Line2D([], [], color=OTHERS, lw=7, label="other cars")],
        loc="lower left", bbox_to_anchor=(0.005, 0.0), ncol=5, frameon=False, fontsize=10)

    side.set_title("Utility of each path (higher is better)", loc="left",
                   fontsize=10, color=INK, x=-0.30)
    side.set_xlim(-6, 4)
    side.set_ylim(len(ROWS) - 0.4, -0.6)
    side.set_yticks(range(len(ROWS)), ROW_NAMES, fontsize=9, color=QUIET)
    side.tick_params(length=0, colors=QUIET, labelsize=9)
    side.spines[["top", "right", "left", "bottom"]].set_visible(False)
    side.axvline(0, color="#c2c2c2", lw=1)
    bars = side.barh(range(len(ROWS)), [0] * len(ROWS), height=0.6)
    notes = [side.text(0, k, "", va="center", fontsize=8, color=QUIET)
             for k in range(len(ROWS))]

    def draw(k):
        f = frames[k]
        x, y = f["x"], f["y"]
        near.set_xlim(x - 48, x + 48)
        near.set_ylim(y - 36.6, y + 36.6)
        ours.set_xy(car_shape(x, y, f["angle"]))
        for patch, t in zip(others, f["traffic"]):
            patch.set_xy(car_shape(*t))
        rest = [d for d in f["drawn"] if not d[2]]
        fan.set_segments([d[0] for d in rest])
        fan.set_color([GREY if d[1] else RED for d in rest])
        fan.set_linestyle(["-" if d[1] else "--" for d in rest])
        fan.set_linewidth(1.3)
        best.set_segments([d[0] for d in f["drawn"] if d[2]])
        dots.set_data([t[0] for t in f["traffic"]], [t[1] for t in f["traffic"]])
        dot.set_data([x], [y])
        for row, bar, note in zip(ROWS, bars, notes):
            u, ok, why, chosen = f["bars"].get(row, (0, True, "", False))
            bar.set_width(max(-6, min(4, u)) if ok else 0)
            bar.set_color(CHOSEN if chosen else "#9a9a9a")
            if row not in f["bars"]:
                note.set_text("")
            elif not ok:
                note.set_text(REASONS[why])
                note.set_x(0.15)
                note.set_color(RED)
            else:
                note.set_text(f"{u:+.1f}" + ("  chosen" if chosen else ""))
                note.set_x(max(0, min(4, u)) + 0.15)
                note.set_color(INK if chosen else QUIET)
        title.set_text(f"{scenario.name}    {f['v']:4.1f} m/s    {f['action']}")

    movie = FuncAnimation(fig, draw, frames=len(frames), interval=100, repeat=False)
    ending = "crashed" if sim.crashed else "lap finished" if sim.finished else "stopped"
    if args.save:
        writer = PillowWriter(fps=10) if gif else FFMpegWriter(fps=10, bitrate=2500)
        movie.save(args.save, writer=writer, dpi=70 if gif else 110)
        print(f"Saved {args.save}: {sim.time:.0f} s of driving, {ending}, "
              f"{sim.lane_changes} lane changes")
    else:
        plt.show()


if __name__ == "__main__":
    main()
