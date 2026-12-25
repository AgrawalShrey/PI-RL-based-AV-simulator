"""Quick checks of the formulas.   Run:  python test_physics.py"""
import math

from paths import Quintic
from physics import OUR_IDM, SAFE_BRAKING, idm, mobil
from road import Road


def test_idm():
    p = OUR_IDM
    assert math.isclose(idm(0.0), p.a)                      # empty road, standing
    assert abs(idm(p.v0)) < 1e-9                            # at the wanted speed
    v = 10.0                                                # the steady-state gap
    gap = (p.s0 + v * p.T) / math.sqrt(1 - (v / p.v0) ** 4)
    assert abs(idm(v, gap, v)) < 1e-9
    assert idm(20.0, 15.0, 0.0) == -8.0                     # emergency: brake fully


def test_mobil():
    # Slow car ahead, empty lane beside us: worth it and safe.
    m = mobil(15.0, (15.0, 8.0), None, None, None, 20.0)
    assert m.safe and m.gain > 0
    # The same, but a fast car is close behind in the new lane: not safe.
    assert not mobil(10.0, (15.0, 8.0), None, None, (3.0, 18.0), 20.0).safe
    # Empty road everywhere: no reason to change.
    assert mobil(15.0, None, None, None, None, 20.0).gain < 0
    assert SAFE_BRAKING > 0


def test_paths():
    q = Quintic(0.4, 0.3, -0.2, 3.5, 3.0)
    d, v, a = q.at(0.0)
    assert (round(d, 9), round(v, 9), round(a, 9)) == (0.4, 0.3, -0.2)
    d, v, a = q.at(3.0 - 1e-9)                              # arrives smoothly
    assert abs(d - 3.5) < 1e-6 and abs(v) < 1e-6 and abs(a) < 1e-6


def test_frenet():
    road = Road(1)
    for s in range(0, road.n, 7):
        for d in (-3.5, 0.0, 3.5):
            s2, d2 = road.to_frenet(*road.to_xy(s + 0.3, d), near=s)
            miss = min(road.ahead(s + 0.3, s2), road.ahead(s2, s + 0.3))
            assert miss < 0.1 and abs(d - d2) < 0.05, (s, d, miss, d2)


if __name__ == "__main__":
    for name, check in list(globals().items()):
        if name.startswith("test_"):
            check()
            print("ok  ", name)
