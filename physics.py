"""The two traffic models that give the car its built-in common sense.

IDM   (Intelligent Driver Model)  how hard to accelerate or brake
MOBIL (Minimizing Overall Braking Induced by Lane changes)
                                  whether a lane change is safe and worthwhile
"""
import math
from dataclasses import dataclass

CAR_LENGTH, CAR_WIDTH = 4.5, 1.9
HARDEST_BRAKING = 8.0       # the most any car can brake, in m/s^2
ESCAPE_ROOM = 14.0          # extra gap left behind a car that has stopped, m


@dataclass(frozen=True)
class IDM:
    v0: float = 20.0        # speed the driver would like, m/s
    T: float = 1.2          # time gap kept to the car in front, s
    a: float = 2.0          # strongest normal acceleration, m/s^2
    b: float = 2.5          # comfortable braking, m/s^2
    s0: float = 2.5         # bumper-to-bumper gap when stopped, m


OUR_IDM = IDM()
OTHERS_IDM = IDM(v0=12.0, T=1.4, a=1.5, b=2.0, s0=2.0)


def idm(v, gap=math.inf, v_front=0.0, p=OUR_IDM, v0=None):
    """Acceleration for a car at speed v with a car `gap` metres in front.

        a [ 1 - (v / v0)^4 - (s* / gap)^2 ]
        s* = s0 + v T + v (v - v_front) / (2 sqrt(a b))
    """
    v0 = p.v0 if v0 is None else v0
    free_road = 1 - (v / max(v0, 0.1)) ** 4
    if gap == math.inf:
        interaction = 0.0
    else:
        wanted = p.s0 + max(0.0, v * p.T + v * (v - v_front) / (2 * math.sqrt(p.a * p.b)))
        interaction = (wanted / max(gap, 0.1)) ** 2
    return max(-HARDEST_BRAKING, p.a * (free_road - interaction))


def room_behind(gap, speed):
    """The gap our car plans with. It stays well back from a stopped car, so that
    it still has room to steer round it."""
    return gap - ESCAPE_ROOM if speed < 1.0 else gap


# ---- MOBIL ----
POLITENESS = 0.3        # how much other drivers' delay counts against our gain
THRESHOLD = 0.2         # gain needed before a lane change is worth it, m/s^2
SAFE_BRAKING = 3.0      # never make anyone brake harder than this, m/s^2


@dataclass(frozen=True)
class Mobil:
    safe: bool          # does the change pass the safety rule?
    gain: float         # incentive, in m/s^2 (positive means worth it)


def mobil(v, front, back, new_front, new_back, our_v0):
    """Judge one lane change. Each neighbour is (gap, speed), or None.

    safety:     new follower's acceleration > -SAFE_BRAKING
    incentive:  our gain + POLITENESS * (others' gain) - THRESHOLD
    """
    def us(car):
        return idm(v, room_behind(*car), car[1], v0=our_v0) if car else idm(v, v0=our_v0)

    def follower(follower_v, gap, speed):
        # We cannot know another driver's wishes, so assume they want at
        # least their present speed.
        return idm(follower_v, gap, speed, OTHERS_IDM, v0=max(follower_v, 10.0))

    ours_now, ours_new = us(front), us(new_front)
    safe, others = ours_new > -SAFE_BRAKING, 0.0

    if new_back:                              # the car we would move in front of
        gap, speed = new_back
        after = follower(speed, gap, v)
        before = (follower(speed, gap + CAR_LENGTH + new_front[0], new_front[1])
                  if new_front else follower(speed, math.inf, 0))
        safe = safe and gap > 0 and after > -SAFE_BRAKING
        others += after - before
    if new_front:
        safe = safe and new_front[0] > 0
    if back:                                  # the car we would leave behind
        gap, speed = back
        before = follower(speed, gap, v)
        after = (follower(speed, gap + CAR_LENGTH + front[0], front[1])
                 if front else follower(speed, math.inf, 0))
        others += after - before
    return Mobil(safe, ours_new - ours_now + POLITENESS * others - THRESHOLD)


def bend_speed(road, s, d, v, sideways=3.5, braking=2.0):
    """The highest speed that lets us take every bend ahead comfortably."""
    best, x = 99.0, 0.0
    while x <= v * v / (2 * braking) + 10:
        c = road.curvature_at(s + x)
        c = abs(c / (1 - c * d))
        if c > 0.004:
            best = min(best, math.sqrt(sideways / c + 2 * braking * x))
        x += 5.0
    return best
