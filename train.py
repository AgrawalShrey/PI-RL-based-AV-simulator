"""Train the learned part.   Run:  python train.py

The car drives in familiar traffic. Now and then it stops time and replays the
same moment twice: once changing lane, once staying. The difference between the
two scores is one lesson. Thousands of lessons are then fitted into one formula.

The unfamiliar situations in simulation.py are never used here.
"""
import argparse
import csv
import random
from multiprocessing import Pool

import numpy as np

from agent import Agent, best_to, features, full_model, idm_mobil
from paths import plan
from simulation import FAMILIAR, TOP_SPEED, Simulation, make_road

PRACTICE_ROADS = 40                     # roads 0 to 39
PROGRESS_ROADS = range(500, 580)        # for the learning curve and for tuning

GAMMA = 0.97                            # how much the future counts, per 0.5 s
LOOK_AHEAD = 40                         # cycles replayed for each lesson (20 s)
CHANGE_COST, HINDER_COST, CRASH_COST = 0.3, 0.2, 50.0


def reward(sim, before, changed):
    """The score for one half-second cycle."""
    hindrance = max((-c.acc for c in sim.cars if -30 < c.rel < 0
                     and abs(c.d - sim.d) < 2.0), default=0.0)
    return ((sim.distance - before) / (TOP_SPEED * 0.5) - 1     # 0 at top speed
            - CHANGE_COST * changed                             # needless weaving
            - HINDER_COST * max(0.0, hindrance)     # braking forced on others
            - CRASH_COST * sim.crashed)


def replay(sim, path, physics):
    """Total discounted reward if the car takes `path` now, then drives on."""
    sim, total, discount, paths = sim.copy(), 0.0, 1.0, []
    for _ in range(LOOK_AHEAD):
        before = sim.distance
        sim.cycle(path, paths)
        total += discount * reward(sim, before, not path.keep)
        discount *= GAMMA
        if sim.crashed:
            break
        path, paths = plan(sim.view())
        if not physics:                 # the version without physics just stays
            path = paths[0]
    return total


def practice_drive(job):
    """One minute of driving. Returns the lessons learned on the way."""
    seed, physics = job
    rng = random.Random(seed)
    sim = Simulation(make_road(seed % PRACTICE_ROADS), seed=50_000 + seed)
    rows, advantages = [], []
    while sim.time < 60 and not sim.crashed:
        view = sim.view()
        path, paths = plan(view, use_mobil=physics)
        if not view.changing:
            allowed = [p for p in paths if p.ok or not physics]
            lanes = sorted({p.lane for p in allowed if p.lane != view.lane})
            if lanes and rng.random() < 0.35:
                stay = replay(sim, paths[0], physics)
                for lane in lanes:
                    change = replay(sim, best_to(allowed, lane), physics)
                    rows.append(features(view, lane, physics))
                    advantages.append(change - stay)
            if not physics:
                path = paths[0]
            if lanes and rng.random() < 0.05:       # explore: change anyway
                path = best_to(allowed, rng.choice(lanes))
        sim.cycle(path, paths)
    return rows, advantages


def lap(choose, road, scenario=FAMILIAR, seed=0, limit=240, watch=None):
    """One lap with learning switched off. Adds sim.score, per minute."""
    sim, total = Simulation(road, scenario, seed), 0.0
    while not (sim.crashed or sim.finished) and sim.time < limit:
        path, paths = choose(sim.view())
        before = sim.distance
        sim.cycle(path, paths, watch)
        total += reward(sim, before, not path.keep)
    sim.score = total / sim.time * 60
    return sim


def progress_lap(job):
    agent, i = job
    sim = lap(full_model(agent) if agent else idm_mobil, make_road(i), seed=9000 + i)
    return sim.score, sim.distance / sim.time


def train(drives=800, seed=0, physics=True, log=print, pool=None):
    first = seed * 1_000_000
    rows, advantages, history, done = [], [], [], 0
    stages = [s for s in (25, 50, 100, 200, 400, 800, 1600, 3200) if s < drives]
    if physics and log:
        base = np.mean(pool.map(progress_lap, [(None, i) for i in PROGRESS_ROADS]), 0)
        history.append((0, 0, *base.round(3)))
        log(f"physics alone            score {base[0]:6.2f}   speed {base[1]:5.2f} m/s")
    for stage in stages + [drives]:
        jobs = [(first + k, physics) for k in range(done, stage)]
        for r, a in pool.imap(practice_drive, jobs, chunksize=2):
            rows += r
            advantages += a
        done = stage
        # Without physics a crash is part of the lesson, so keep big losses.
        limit = 8 if physics else 60
        agent = Agent.fit(rows, np.clip(advantages, -limit, limit), physics)
        if physics and log:
            now = np.mean(pool.map(progress_lap, [(agent, i) for i in PROGRESS_ROADS]), 0)
            history.append((done, len(rows), *now.round(3)))
            log(f"{done:4d} drives {len(rows):6d} lessons   "
                f"score {now[0]:6.2f}   speed {now[1]:5.2f} m/s")
    return agent, history


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--drives", type=int, default=800)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    with Pool() as pool:
        print("Training the full model (physics + learning)")
        agent, history = train(args.drives, args.seed, pool=pool)
        agent.save("brain.npz")
        with open("history.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["practice_drives", "lessons", "score_per_minute", "speed_mps"])
            w.writerows(history)
        print("Training the comparison model (learning without physics)")
        other, _ = train(args.drives // 4, args.seed, physics=False, pool=pool)
        other.save("brain_no_physics.npz")
    print("Saved. Next:  python test_car.py   or   python watch.py")
