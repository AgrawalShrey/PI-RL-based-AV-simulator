"""The reinforcement learning part.

MOBIL only looks at this moment and at the nearest cars. Learning adds what it
cannot see: how a lane change tends to turn out over the next 20 seconds.

The learned quantity is an advantage:
    A(s, lane) = Q(s, change to lane) - Q(s, stay)
It is added to the utility of every path that leads to that lane. When the
situation does not resemble anything practised, it is set to zero and the car
drives on IDM and MOBIL alone.
"""
import numpy as np

from paths import plan
from physics import mobil
from road import N_LANES
from simulation import TOP_SPEED

LEARNED_WEIGHT = 2.0        # turns the advantage into utility
LEARNED_LIMIT = 3.0         # the most the learned part may add or take away
SMOOTHING = 3.0             # keeps the fit from chasing noise (ridge regression)


def features(view, lane, physics=True):
    """Twelve numbers that describe a possible change to `lane`."""
    def speed_in(n, seconds):
        """How fast could we go in lane n over the next few seconds?"""
        front, _ = view.neighbours(n)
        return min(TOP_SPEED, front[1] + front[0] / seconds) / TOP_SPEED if front else 1.0

    front, back = view.neighbours(view.lane)
    new_front, new_back = view.neighbours(lane)
    third = next(n for n in range(N_LANES) if n not in (lane, view.lane))
    beyond = float(lane == 1)           # the third lane lies past the new one
    other_side = float(view.lane == 1)  # the third lane is on our other side
    if physics:
        gain = mobil(view.v, front, back, new_front, new_back, view.v0).gain
        first = max(-3.0, min(3.0, gain)) / 3
    else:                               # without MOBIL: just the gap in front
        first = 1 / (1 + max(0.0, new_front[0]) / 10) if new_front else 0.0
    return [first, view.v / TOP_SPEED, view.v0 / TOP_SPEED,
            speed_in(view.lane, 5), speed_in(view.lane, 15),
            speed_in(lane, 5), speed_in(lane, 15),
            beyond * speed_in(third, 15), other_side * speed_in(third, 15),
            beyond, other_side,
            1 / (1 + max(0.0, new_back[0]) / 10) if new_back else 0.0]


def expand(rows):
    """Add a constant and every product of two features, so that a straight-line
    fit can also learn curves and combinations."""
    F = np.asarray(rows, float).reshape(-1, 12)
    return np.hstack([np.ones((len(F), 1)), F] + [F[:, [i]] * F[:, i:] for i in range(12)])


class Agent:
    def __init__(self, weights, spread, familiar, physics=True):
        self.weights = weights      # the learned numbers
        self.spread = spread        # which mixes of features were practised
        self.familiar = familiar    # how unusual a situation may be
        self.physics = bool(physics)

    @classmethod
    def fit(cls, rows, advantages, physics=True):
        X, y = expand(rows), np.asarray(advantages, float)
        spread = np.linalg.inv(X.T @ X + SMOOTHING * np.eye(X.shape[1]))
        unusual = np.einsum("ij,jk,ik->i", X, spread, X)
        return cls(spread @ X.T @ y, spread, np.quantile(unusual, 0.99), physics)

    def advantage(self, view, lane):
        """Learned advantage, and whether the situation is a familiar one."""
        x = expand(features(view, lane, self.physics))[0]
        return float(x @ self.weights), bool(x @ self.spread @ x <= self.familiar)

    def learned(self, view):
        """{lane: amount to add to its utility}"""
        out = {}
        if not view.changing:
            for lane in view.options():
                value, familiar = self.advantage(view, lane)
                if familiar:
                    out[lane] = max(-LEARNED_LIMIT,
                                    min(LEARNED_LIMIT, LEARNED_WEIGHT * value))
        return out

    def save(self, path):
        np.savez_compressed(path, weights=self.weights, spread=self.spread,
                            familiar=self.familiar, physics=self.physics)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["weights"], d["spread"], float(d["familiar"]), d["physics"])


# ---- The four planners compared in the tests. Each turns a view into a path. ----

def idm_only(view):
    """Never changes lane: only keeps its distance."""
    view.options = lambda: []
    return plan(view)


def idm_mobil(view):
    """Physics alone: IDM, MOBIL and Frenet paths, with nothing learned."""
    return plan(view)


def full_model(agent):
    """Physics plus the learned advantage."""
    return lambda view: plan(view, agent.learned(view))


def learning_only(agent):
    """The learned advantage picks the lane. No MOBIL, no path safety check."""
    def choose(view):
        _, paths = plan(view, use_mobil=False)
        if view.changing or not view.options():
            return paths[0], paths
        value, lane = max((agent.advantage(view, n)[0], n) for n in view.options())
        return (best_to(paths, lane) if value > 0 else paths[0]), paths
    return choose


def best_to(paths, lane):
    """The best path to one lane. Prefers paths that passed the checks."""
    return max((p for p in paths if p.lane == lane), key=lambda p: (p.ok, p.utility))
