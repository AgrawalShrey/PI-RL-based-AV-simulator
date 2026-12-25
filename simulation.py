"""The world: our car, the traffic, and time moving forward.

Our car is steered in ordinary x-y space, with tyres that can slip and steering
that has limits. It is not simply placed on its planned path.
"""
import copy
import math
import random
from dataclasses import dataclass

from paths import GRIP, Quintic
from physics import (CAR_LENGTH, CAR_WIDTH, OTHERS_IDM, bend_speed, idm, mobil,
                     room_behind)
from road import HALF_WIDTH, LANE_CENTRE, LANE_WIDTH, N_LANES, Road, wrap

DT = 0.1                    # physics time step, s
CYCLE = 5                   # the planner thinks every 5 steps (0.5 s)
SIGHT = 100.0               # how far our car can see, m
TOP_SPEED = 20.0            # the speed our car would like, m/s
WHEELBASE = 2.7
MAX_STEER = math.radians(30)


@dataclass(frozen=True)
class Scenario:
    """The kind of traffic and road to drive in. The default is the only kind
    used in training."""
    name: str = "Familiar traffic"
    n_cars: int = 14
    slowest: float = 7.0            # range of speeds other drivers want, m/s
    fastest: float = 14.0
    lane_changers: bool = False     # do other cars change lane?
    broken_down: int = 0            # cars standing still on the road
    sudden_braking: float = 0.0     # chance per car per second of an emergency stop
    tightest: float = 40.0          # sharpest bend radius, m
    needs_bend: float | None = None


FAMILIAR = Scenario()
UNFAMILIAR = [
    Scenario("Heavy traffic", n_cars=26),
    Scenario("Very mixed speeds", slowest=3.0, fastest=19.0),
    Scenario("Others change lane", lane_changers=True),
    Scenario("Broken-down cars", broken_down=3),
    Scenario("Sudden emergency stops", sudden_braking=0.01),
    Scenario("Sharper bends", tightest=24.0, needs_bend=32.0),
]


class Car:
    """One of the other cars. It follows IDM and stays on the road."""

    def __init__(self, s, lane, wish):
        self.s, self.lane, self.wish = s, lane, wish
        self.d = LANE_CENTRE[lane]
        self.v = wish
        self.d_speed = 0.0
        self.acc = 0.0
        self.shift = None           # (curve, seconds so far) while changing lane
        self.stopping = 0.0         # seconds left of an emergency stop
        self.rel = 0.0              # metres ahead of our car (minus is behind)


class View:
    """What the planner is allowed to know at one moment."""

    def __init__(self, sim):
        self.road, self.s, self.v = sim.road, sim.s, sim.v
        self.lane, self.came_from = sim.lane, sim.came_from
        self.changing = sim.curve_time < sim.curve.T
        self.remaining = sim.curve.T - sim.curve_time
        self.sideways = sim.curve.at(sim.curve_time)
        self.cars = [c for c in sim.cars if -60 < c.rel < SIGHT]
        self.v0 = min(TOP_SPEED, bend_speed(sim.road, sim.s, sim.d, sim.v))

    def options(self):
        """Other lanes we may head for now."""
        if self.changing:           # half way across, the only other choice is back
            return [self.came_from] if self.came_from != self.lane else []
        return [n for n in (self.lane - 1, self.lane + 1) if 0 <= n < N_LANES]

    def neighbours(self, lane):
        """(gap, speed) of the nearest car ahead and behind in a lane."""
        front = back = None
        for c in self.cars:
            if in_lane(c, lane):
                gap = abs(c.rel) - CAR_LENGTH
                if c.rel >= 0 and (front is None or gap < front[0]):
                    front = (gap, c.v)
                elif c.rel < 0 and (back is None or gap < back[0]):
                    back = (gap, c.v)
        return front, back


def in_lane(car, lane):
    """Is any real part of the car inside this lane?"""
    return abs(car.d - LANE_CENTRE[lane]) < (LANE_WIDTH + CAR_WIDTH) / 2 - 0.4


class Simulation:
    def __init__(self, road, scenario=FAMILIAR, seed=0):
        self.road, self.scenario = road, scenario
        rng = self.rng = random.Random(seed)
        # Our car.
        self.lane = self.came_from = rng.randrange(N_LANES)
        self.s, self.d, self.v = 0.0, LANE_CENTRE[self.lane], 10.0
        self.x, self.y = road.to_xy(self.s, self.d)
        self.angle = road.heading_at(self.s)
        self.curve = Quintic(self.d, 0, 0, self.d, 0.5)
        self.curve_time = 0.5
        self.acc = 0.0
        self.sideways = 0.0
        # Other cars, spread round the loop, not on top of us.
        self.cars = []
        for k in range(scenario.n_cars + scenario.broken_down):
            still = k >= scenario.n_cars
            for _ in range(200):
                s, lane = rng.uniform(25, road.length - 25), rng.randrange(N_LANES)
                if still:
                    s = rng.uniform(150, road.length - 60)
                clear = all(c.lane != lane or min(road.ahead(c.s, s), road.ahead(s, c.s))
                            > 16 for c in self.cars)
                # Never block all three lanes with broken-down cars.
                if still and any(c.wish == 0 and min(road.ahead(c.s, s),
                                 road.ahead(s, c.s)) < 100 for c in self.cars):
                    clear = False
                if clear:
                    wish = 0.0 if still else rng.uniform(scenario.slowest,
                                                         scenario.fastest)
                    self.cars.append(Car(s, lane, wish))
                    break
        self.time = self.distance = 0.0
        self.crashed = self.hit = False
        self.lane_changes = 0
        self.caused_braking = 0.0       # hardest braking by a car just behind us
        self.log = []                   # sideways accelerations, for the tests
        self.paths, self.chosen = [], None
        self._place_cars()

    @property
    def finished(self):
        return self.distance >= self.road.length

    def _place_cars(self):
        L = self.road.length
        for c in self.cars:
            c.rel = (c.s - self.s + L / 2) % L - L / 2

    def view(self):
        return View(self)

    def copy(self):
        """A separate copy of this moment, to try something out in."""
        twin = copy.copy(self)
        twin.cars = [copy.copy(c) for c in self.cars]
        twin.rng = random.Random(1)
        twin.log = []
        return twin

    # ---- One planning cycle (0.5 s) ----
    def cycle(self, chosen, paths=None, watch=None):
        """Follow the chosen path until the planner thinks again."""
        self.paths, self.chosen = paths or [], chosen
        if not chosen.keep:
            self.came_from = self.lane
            self.lane = chosen.lane
            self.curve, self.curve_time = chosen.curve, 0.0
            self.lane_changes += 1
        for _ in range(CYCLE):
            self._move()
            if watch:
                watch(self)
            if self.crashed or self.finished:
                break

    def _move(self):
        road = self.road
        # -- Speed: IDM behind whoever is in our way in either lane --
        v0 = min(TOP_SPEED, bend_speed(road, self.s, self.d, self.v))
        changing = self.curve_time < self.curve.T
        drift = self.curve.at(self.curve_time)[1] * min(1.0, self.v / 3.5)
        leader = None
        for c in self.cars:
            if c.rel <= 0 or c.rel > SIGHT:
                continue
            # In our way now, or about to be if both of us keep drifting.
            across = c.d - self.d
            soon = across + c.d_speed - drift
            overlap = min(abs(across), abs(soon)) < CAR_WIDTH + 0.3
            if overlap or in_lane(c, self.lane):
                gap = c.rel - CAR_LENGTH
                if not changing:        # once steering round it, use the room
                    gap = room_behind(gap, c.v)
                if leader is None or gap < leader[0]:
                    leader = (gap, c.v)
        self.acc = idm(self.v, *leader, v0=v0) if leader else idm(self.v, v0=v0)

        # -- Steering: follow the chosen curve d(t) --
        want_d, want_speed, want_acc = self.curve.at(self.curve_time)
        want_speed *= min(1.0, self.v / 3.5)
        if changing:                    # a slow car moves along its path slowly
            self.curve_time += DT * min(1.0, self.v / 3.5)
        c = road.curvature_at(self.s)
        v = max(self.v, 1.0)
        s_speed = self.v * math.cos(wrap(self.angle - road.heading_at(self.s))) \
            / (1 - c * self.d)
        aim = math.atan2(want_speed - 1.0 * (self.d - want_d), v)
        tilt = wrap(self.angle - road.heading_at(self.s))
        turn = c * s_speed + want_acc / v + 3.0 * (aim - tilt)
        most = min(GRIP / v, self.v * math.tan(MAX_STEER) / WHEELBASE)
        turn = max(-most, min(most, turn))
        self.sideways = turn * self.v
        self.log.append(turn * self.v - c * s_speed * self.v)

        # -- Move our car --
        self.v = max(0.0, self.v + self.acc * DT)
        self.angle = wrap(self.angle + turn * DT)
        self.x += self.v * math.cos(self.angle) * DT
        self.y += self.v * math.sin(self.angle) * DT
        old = self.s
        self.s, self.d = road.to_frenet(self.x, self.y, self.s)
        step = road.ahead(old, self.s)
        self.distance += step if step < road.length / 2 else step - road.length
        self._move_traffic()
        self.time += DT
        self._place_cars()
        self._check_crash()

    def _move_traffic(self):
        road, L = self.road, self.road.length
        order = sorted(self.cars, key=lambda c: c.s)
        n = len(order)
        for i, c in enumerate(order):
            if c.wish == 0:
                continue
            # Nearest car in front, counting our car too.
            gap, front_v = math.inf, 0.0
            for k in range(1, n):
                o = order[(i + k) % n]
                if in_lane(o, c.lane) or abs(o.d - c.d) < CAR_WIDTH + 0.3:
                    gap, front_v = road.ahead(c.s, o.s) - CAR_LENGTH, o.v
                    break
            us_ahead = -c.rel - CAR_LENGTH
            ours = c.rel < 0 and us_ahead < gap and (
                in_lane(self, c.lane) or abs(self.d - c.d) < CAR_WIDTH + 0.3)
            if ours:
                gap, front_v = us_ahead, self.v
            wish = min(c.wish, bend_speed(road, c.s, c.d, c.v, sideways=5.0))
            c.acc = (idm(c.v, gap, front_v, OTHERS_IDM, v0=wish) if gap < 150
                     else idm(c.v, p=OTHERS_IDM, v0=wish))
            if ours and us_ahead < 40:
                self.caused_braking = max(self.caused_braking, -c.acc)
            if c.stopping > 0:
                c.stopping -= DT
                c.acc = min(c.acc, -6.0)
            elif self.rng.random() < self.scenario.sudden_braking * DT:
                c.stopping = 3.0
            if self.scenario.lane_changers and c.shift is None \
                    and self.rng.random() < DT:
                self._maybe_change_lane(c)
        for c in order:
            if c.wish == 0:
                continue
            c.v = max(0.0, c.v + c.acc * DT)
            c.s = (c.s + c.v * DT / (1 - road.curvature_at(c.s) * c.d)) % L
            if c.shift:
                curve, t = c.shift
                t += DT
                c.d, c.d_speed, _ = curve.at(t)
                c.shift = None if t >= curve.T else (curve, t)

    def _maybe_change_lane(self, c):
        """Other drivers use MOBIL too, and take 3 seconds to cross."""
        L = self.road.length

        def around(lane):
            front = back = None
            everyone = [(o.s, o.d, o.v) for o in self.cars if o is not c]
            everyone.append((self.s, self.d, self.v))
            for s, d, v in everyone:
                if abs(d - LANE_CENTRE[lane]) < (LANE_WIDTH + CAR_WIDTH) / 2 - 0.4:
                    rel = (s - c.s + L / 2) % L - L / 2
                    gap = abs(rel) - CAR_LENGTH
                    if rel >= 0 and (front is None or gap < front[0]):
                        front = (gap, v)
                    elif rel < 0 and (back is None or gap < back[0]):
                        back = (gap, v)
            return front, back

        front, back = around(c.lane)
        for lane in (c.lane - 1, c.lane + 1):
            if 0 <= lane < N_LANES:
                new_front, new_back = around(lane)
                m = mobil(c.v, front, back, new_front, new_back, c.wish)
                if m.safe and m.gain > 0:
                    c.shift = (Quintic(c.d, 0, 0, LANE_CENTRE[lane], 3.0), 0.0)
                    c.lane = lane
                    return

    def _check_crash(self):
        if abs(self.d) > HALF_WIDTH - CAR_WIDTH / 2 + 0.3:
            self.crashed = True                     # a wheel has left the road
        for c in self.cars:
            if abs(c.rel) < CAR_LENGTH and abs(c.d - self.d) < CAR_WIDTH:
                self.crashed = self.hit = True


def make_road(seed, scenario=FAMILIAR):
    return Road(seed, scenario.tightest, scenario.needs_bend)
