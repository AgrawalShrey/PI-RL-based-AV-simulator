"""Candidate paths in the Frenet frame, and the utility that ranks them.

Every half second the planner draws a fan of smooth paths: to each lane it could
use, each with several durations. Unsafe ones are thrown away. The path with the
highest utility is driven.
"""
import math
from dataclasses import dataclass, field

from physics import CAR_LENGTH, CAR_WIDTH, OUR_IDM, idm, mobil, room_behind
from road import HALF_WIDTH, LANE_CENTRE

DURATIONS = (2.0, 3.0, 4.0, 5.0)    # seconds a lane change may take
STEP = 0.5                          # spacing of the points we check, s
GRIP = 8.0                          # tyres' limit, m/s^2
SIDEWAYS_LIMIT = 6.0                # sideways acceleration a path may use, m/s^2

# ---- Utility weights ----
W_COMFORT = 0.10        # cost of sideways acceleration (mean square)
W_TIME = 0.10           # cost per second spent between lanes
W_CLOSE = 1.0           # cost of passing close to other cars
W_CHANGE_MIND = 0.5     # cost of dropping a lane change half way


class Quintic:
    """The smoothest curve d(t) from the present sideways position, speed and
    acceleration to rest in the centre of a lane, T seconds later."""

    def __init__(self, d0, v0, a0, d1, T):
        self.T, self.end = T, d1
        gap = d1 - d0
        self.c = (d0, v0, a0 / 2,
                  (20 * gap - 12 * v0 * T - 3 * a0 * T * T) / (2 * T ** 3),
                  (-30 * gap + 16 * v0 * T + 3 * a0 * T * T) / (2 * T ** 4),
                  (12 * gap - 6 * v0 * T - a0 * T * T) / (2 * T ** 5))

    def at(self, t):
        """Position, speed and acceleration sideways after t seconds."""
        if t >= self.T:
            return self.end, 0.0, 0.0
        c0, c1, c2, c3, c4, c5 = self.c
        return (c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * c5)))),
                c1 + t * (2 * c2 + t * (3 * c3 + t * (4 * c4 + t * 5 * c5))),
                2 * c2 + t * (6 * c3 + t * (12 * c4 + t * 20 * c5)))


@dataclass
class Path:
    lane: int                       # the lane it ends in
    curve: Quintic
    keep: bool                      # True if it carries on with the present plan
    points: list = field(default_factory=list)      # (s, d) every STEP seconds
    ok: bool = True
    why_not: str = ""
    parts: dict = field(default_factory=dict)       # the pieces of the utility
    utility: float = -math.inf


def predict(road, s, v, curve, leader, v0, horizon):
    """Roll IDM forward to see where the car would be along this path."""
    points, t, s0 = [(s, curve.at(0)[0], v)], 0.0, s
    while t < horizon - 1e-9:
        gap = math.inf
        if leader:
            gap = room_behind(leader[0], leader[1]) + leader[1] * t - (s - s0)
        a = idm(v, gap, leader[1] if leader else 0.0, OUR_IDM, v0=v0)
        v = max(0.0, v + a * STEP)
        s += v * STEP
        t += STEP
        points.append((s, curve.at(t)[0], v))
    return points


def check(road, path, s_now, cars):
    """Reject a path that leaves the road, slides or meets another car.
    Returns how close it comes to other cars: 0 is clear, 1 is very close."""
    closest = 0.0
    for k, (s, d, v) in enumerate(path.points):
        t = k * STEP
        c = road.curvature_at(s)
        sideways = v * v * c / (1 - c * d) + path.curve.at(t)[2]
        if abs(d) + CAR_WIDTH / 2 > HALF_WIDTH + 0.1:
            path.ok, path.why_not = False, "leaves the road"
        elif abs(sideways) > SIDEWAYS_LIMIT:
            path.ok, path.why_not = False, "too sharp"
        for car in cars:
            # Assume others hold their speed, and drift on for a moment.
            along = car.rel + car.v * t - (s - s_now)
            across = abs(car.d + car.d_speed * min(t, 1.5) - d)
            if across < CAR_WIDTH + 0.3:
                if abs(along) < CAR_LENGTH + 1.0:
                    path.ok, path.why_not = False, "would hit a car"
                    return 1.0
                closest = max(closest, 1 - (abs(along) - CAR_LENGTH - 1) / 10)
    return closest


def plan(view, learned=None, use_mobil=True):
    """Build, check and score every candidate path.

    view     what the car sees (see simulation.View)
    learned  {lane: value} from Q-learning, added to the utility
    Returns (chosen path, all paths).
    """
    v0 = view.v0
    d, d_speed, d_acc = view.sideways
    paths = []

    # 1. Carry on with the present plan (stay in lane, or finish the change).
    remaining = max(view.remaining, STEP)
    paths.append(Path(view.lane, Quintic(d, d_speed, d_acc,
                                         LANE_CENTRE[view.lane], remaining), True))
    # 2. Paths to every other lane allowed now, with several durations.
    for lane in view.options():
        for T in DURATIONS:
            paths.append(Path(lane, Quintic(d, d_speed, d_acc,
                                            LANE_CENTRE[lane], T), False))

    front, back = view.neighbours(view.lane)
    judged = {}
    for path in paths:
        new_front, new_back = view.neighbours(path.lane)
        horizon = max(path.curve.T, 2.0) + 1.0
        path.points = predict(view.road, view.s, view.v, path.curve,
                              new_front, v0, horizon)
        closeness = check(view.road, path, view.s, view.cars)
        if path.keep:
            gain = 0.0
        else:
            if path.lane not in judged:
                judged[path.lane] = mobil(view.v, front, back, new_front,
                                          new_back, v0)
            verdict = judged[path.lane]
            gain = verdict.gain if use_mobil else 0.0
            if use_mobil and not verdict.safe and path.ok:
                path.ok, path.why_not = False, "MOBIL: unsafe"

        n = 8
        bumps = sum(path.curve.at(path.curve.T * i / n)[2] ** 2
                    for i in range(n + 1)) / (n + 1)
        moving = not path.keep or view.changing
        path.parts = {
            "mobil": gain,
            "comfort": -W_COMFORT * bumps,
            "time": -W_TIME * path.curve.T if moving else 0.0,
            "close": -W_CLOSE * closeness if moving else 0.0,
            "change mind": -W_CHANGE_MIND if view.changing and not path.keep else 0.0,
            "learned": (learned or {}).get(path.lane, 0.0),
        }
        path.utility = sum(path.parts.values())

    # Staying in lane is always possible: IDM brakes if it has to.
    good = [p for p in paths if p.ok] or [paths[0]]
    if not view.changing and not paths[0].ok:
        good.append(paths[0])
        # Being about to run into the car ahead is a reason to move over.
        paths[0].utility -= 1.0
    return max(good, key=lambda p: p.utility), paths
