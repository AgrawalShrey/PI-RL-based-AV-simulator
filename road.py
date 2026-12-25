"""A three-lane road that loops round, and the Frenet frame that follows it.

The Frenet frame describes a position by two numbers instead of x and y:
    s   how far along the road, in metres
    d   how far to the left of the road's middle line, in metres
"Change lane" then simply means "change d", however the road bends.
"""
import math
import random

N_LANES = 3
LANE_WIDTH = 3.5
HALF_WIDTH = N_LANES * LANE_WIDTH / 2
LANE_CENTRE = [(i - (N_LANES - 1) / 2) * LANE_WIDTH for i in range(N_LANES)]
# Lane 0 is on the right (d = -3.5), lane 1 in the middle, lane 2 on the left.


def wrap(angle):
    """Keep an angle between -pi and pi."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


class Road:
    """The same seed always gives the same road."""

    def __init__(self, seed, tightest=40.0, needs_bend=None):
        """tightest: no bend has a smaller radius than this, in metres.
        needs_bend: if given, at least one bend must be this tight."""
        rng = random.Random(seed)
        while True:
            self._build(rng)
            sharpest = max(abs(c) for c in self.curvature)
            if sharpest < 1 / tightest and (
                    needs_bend is None or sharpest > 1 / needs_bend):
                break

    def _build(self, rng):
        # A circle whose radius is made wobbly by adding a few waves to it.
        base = rng.uniform(110, 150)
        waves = [(k, rng.uniform(0, 0.5 / k), rng.uniform(0, 2 * math.pi))
                 for k in (2, 3, 4, 5)]
        fine = []
        for i in range(4000):
            t = 2 * math.pi * i / 4000
            r = base * (1 + sum(a * math.cos(k * t + p) for k, a, p in waves))
            fine.append((r * math.cos(t), r * math.sin(t)))
        # Keep points about one metre apart.
        total = sum(math.dist(a, b) for a, b in zip(fine, fine[1:] + fine[:1]))
        n = self.n = round(total)
        spacing, self.points, travelled = total / n, [], 0.0
        for a, b in zip(fine, fine[1:] + fine[:1]):
            if travelled >= len(self.points) * spacing and len(self.points) < n:
                self.points.append(a)
            travelled += math.dist(a, b)
        n = self.n = len(self.points)
        self.length = float(n)
        pts = self.points
        self.heading = [math.atan2(pts[(i + 2) % n][1] - pts[i - 2][1],
                                   pts[(i + 2) % n][0] - pts[i - 2][0])
                        for i in range(n)]
        self.curvature = [wrap(self.heading[(i + 4) % n] - self.heading[i - 4]) / 8
                          for i in range(n)]

    def heading_at(self, s):
        i = int(s) % self.n
        a, b = self.heading[i], self.heading[(i + 1) % self.n]
        return a + (s - math.floor(s)) * wrap(b - a)

    def curvature_at(self, s):
        return self.curvature[int(s) % self.n]

    def to_xy(self, s, d):
        """Frenet (s, d) to ordinary (x, y)."""
        i, f = int(s) % self.n, s - math.floor(s)
        (ax, ay), (bx, by) = self.points[i], self.points[(i + 1) % self.n]
        h = self.heading_at(s)
        return (ax + f * (bx - ax) - d * math.sin(h),
                ay + f * (by - ay) + d * math.cos(h))

    def to_frenet(self, x, y, near):
        """Ordinary (x, y) to Frenet (s, d), searching close to s = near."""
        n, pts, base = self.n, self.points, int(near)
        best = min(range(base - 4, base + 6),
                   key=lambda i: (pts[i % n][0] - x) ** 2 + (pts[i % n][1] - y) ** 2)
        px, py = pts[best % n]
        h = self.heading[best % n]
        along = (x - px) * math.cos(h) + (y - py) * math.sin(h)
        s = best + along
        h = self.heading_at(s)
        return s % self.length, -(x - px) * math.sin(h) + (y - py) * math.cos(h)

    def ahead(self, a, b):
        """Metres from s = a forward to s = b, going round the loop."""
        return (b - a) % self.length
