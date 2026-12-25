"""Test every planner on roads it has never seen.   Run:  python test_car.py

The first scenario is the kind of traffic used in training. The other six are
situations that training never included.
"""
import argparse
import csv
from multiprocessing import Pool

import numpy as np

from agent import Agent, full_model, idm_mobil, idm_only, learning_only
from simulation import FAMILIAR, UNFAMILIAR, make_road
from train import lap

FIRST_ROAD = 2000           # these roads were not used in training or tuning
PLANNERS = ("IDM only", "Learning only", "IDM + MOBIL", "Full model")


def run(job):
    planner, scenario, i, folder = job
    choose = {"IDM only": lambda: idm_only,
              "IDM + MOBIL": lambda: idm_mobil,
              "Learning only": lambda: learning_only(
                  Agent.load(f"{folder}/brain_no_physics.npz")),
              "Full model": lambda: full_model(Agent.load(f"{folder}/brain.npz")),
              }[planner]()
    sim = lap(choose, make_road(FIRST_ROAD + i, scenario), scenario, seed=70_000 + i)
    return (sim.finished and not sim.crashed, sim.crashed, sim.distance, sim.time,
            sim.lane_changes, sim.caused_braking, max(map(abs, sim.log)), sim.score)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--laps", type=int, default=200)
    p.add_argument("--folder", default=".", help="where the brain files are")
    args = p.parse_args()
    table, added = [], []
    with Pool() as pool:
        for scenario in [FAMILIAR] + UNFAMILIAR:
            print(f"\n{scenario.name}")
            print("  planner         finished  crashed   speed  changes  "
                  "braking caused  sideways   score")
            scores = {}
            for planner in PLANNERS:
                jobs = [(planner, scenario, i, args.folder) for i in range(args.laps)]
                r = np.array(pool.map(run, jobs, chunksize=4), float)
                speed = r[:, 2].sum() / r[:, 3].sum()
                row = [100 * r[:, 0].mean(), 100 * r[:, 1].mean(), speed,
                       r[:, 4].mean(), r[:, 5].mean(), r[:, 6].mean(), r[:, 7].mean()]
                scores[planner] = r[:, 7]
                table.append([scenario.name, planner] + [round(x, 3) for x in row])
                print("  {:14s} {:7.1f}% {:7.1f}% {:7.2f} {:8.2f} {:15.2f} {:9.2f} {:7.2f}"
                      .format(planner, *row), flush=True)
            gap = scores["Full model"] - scores["IDM + MOBIL"]
            margin = 1.96 * gap.std() / len(gap) ** 0.5     # 95% confidence
            added.append([scenario.name, round(gap.mean(), 3), round(margin, 3)])
            print(f"  learning added {gap.mean():+.2f} to the score "
                  f"(give or take {margin:.2f})")
    with open("results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "planner", "finished_pct", "crashed_pct", "speed_mps",
                    "lane_changes", "braking_caused_mps2", "peak_sideways_mps2",
                    "score_per_minute"])
        w.writerows(table)
    with open("learning_gain.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "score_gain", "margin_95pct"])
        w.writerows(added)


if __name__ == "__main__":
    main()
