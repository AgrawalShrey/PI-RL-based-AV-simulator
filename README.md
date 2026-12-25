# PI-RL-based-AV-simulator

A simulated car that drives on a winding three-lane road. Every half second it
draws a fan of smooth possible paths, throws away the unsafe ones, gives each of
the others a utility score, and follows the best.

![The car choosing paths](media/drive.gif)


Grey paths were considered, red dashed paths were rejected, and the green path was
chosen. The animation plays at double speed. There are also two videos:
[normal traffic](media/drive.mp4) and
[broken-down cars](media/broken_down_cars.mp4), which the car never met in training.

## How it works

- **IDM** (Intelligent Driver Model) sets the speed and the gap to the car in front.
- **MOBIL** (Minimizing Overall Braking Induced by Lane changes) judges whether a
  lane change is safe and worthwhile for everyone.
- **Frenet paths** describe the car by its distance along the road and to the side of
  it, which makes each lane change a smooth curve lasting 2 to 5 seconds.
- **Reinforcement learning**, which means learning from scored trial and error, adds
  what experience says about how a lane change turns out later. In unfamiliar
  situations it steps aside and the physics decides.

[THEORY.md](THEORY.md) explains the theory, architecture, objective function and
methodology.

## Install

You need [Python](https://www.python.org/downloads/) 3.10 or newer. In a terminal:

    git clone https://github.com/AgrawalShrey/Physics-Informed-Reinforcement-Learning-based-Autonomous-Vehicle.git
    cd Physics-Informed-Reinforcement-Learning-based-Autonomous-Vehicle
    python -m venv .venv

Without git, choose **Code > Download ZIP** on GitHub, unzip it and open a terminal in
that folder. Then switch the new environment on and install the libraries:

    source .venv/bin/activate         # Mac or Linux
    .venv\Scripts\activate            # Windows

    pip install -r requirements.txt

On Mac or Linux, type `python3` in the `venv` line if `python` is not found.

## Use

### Watch the car drive

A trained car is included, so you can start here:

    python watch.py

A window opens after a few seconds. It shows the paths, a map of the whole road, and
the utility of each path. Options can be combined:

| Option | What it does |
|---|---|
| `--scenario 4` | Picks the traffic situation, from the list below |
| `--road 2011` | Picks another road; every number gives a different one |
| `--seconds 30` | Stops after 30 seconds of driving (normally 120) |
| `--save drive.gif` | Saves an animation instead of opening a window |
| `--save drive.mp4` | Saves a video; needs [ffmpeg](https://ffmpeg.org/) installed |

| Scenario | Situation | Used in training? |
|---|---|---|
| 0 | Familiar traffic | Yes |
| 1 | Heavy traffic | No |
| 2 | Very mixed speeds | No |
| 3 | Others change lane | No |
| 4 | Broken-down cars | No |
| 5 | Sudden emergency stops | No |
| 6 | Sharper bends | No |

### Test it

    python test_physics.py            # check the formulas, a few seconds
    python test_car.py --laps 20      # a quick test
    python test_car.py                # the full test, 200 laps per situation
    python plot_results.py            # redraw learning_gain.png from the last test

`test_car.py` compares four planners and replaces `results.csv` and
`learning_gain.csv`. The full test takes about 2 to 4 minutes on four processor cores.

### Train it again

    python train.py

This starts from nothing and takes about 5 to 8 minutes on four cores. It replaces
`brain.npz`, `brain_no_physics.npz` and `history.csv`, so copy them first if you want
to keep them. `--drives 100` trains for less time, and `--seed 1` uses different
practice drives.

### Change it

| To change | Edit |
|---|---|
| Traffic and road situations | `FAMILIAR` and `UNFAMILIAR` in `simulation.py` |
| Following distance, acceleration and braking | `IDM` in `physics.py` |
| Politeness and safety limit for lane changes | the `MOBIL` settings in `physics.py` |
| Lane-change durations and utility weights | the top of `paths.py` |
| What the car is rewarded for | `reward` in `train.py` |

After a change, run `train.py` and then `test_car.py`.

### If something goes wrong

- **No window opens on Linux:** install Tk with `sudo apt install python3-tk`, or use
  `--save drive.gif`.
- **`brain.npz` is not found:** run the commands from inside the project folder.

## The code

| File | What it holds |
|---|---|
| `road.py` | The three-lane road and the Frenet frame |
| `physics.py` | IDM, MOBIL and the safe speed for a bend |
| `paths.py` | Candidate paths, safety checks and the utility |
| `simulation.py` | Our car, the other cars, and the seven traffic situations |
| `agent.py` | The learned part, and the four planners that are compared |
| `train.py` | The reward and the training |
| `test_car.py`, `test_physics.py` | The tests |
| `watch.py`, `plot_results.py` | The simulation display and the results chart |
| `brain.npz`, `brain_no_physics.npz` | The trained car, and the comparison without physics |

Read them in that order.

## Results

Each planner drove 200 laps on new roads in each of the seven situations. Speed and
lane changes are averages across the situations.

| Planner | Crashes in 1,400 laps | Speed (m/s) | Lane changes per lap |
|---|---|---|---|
| IDM + MOBIL + learning (full model) | 0 | 15.4 | 2.5 |
| IDM + MOBIL | 0 | 15.3 | 2.8 |
| Learning without MOBIL or path safety checks | 9 | 15.4 | 4.2 |
| IDM only (never changes lane) | 0 | 10.0 | 0 |

The safety comes from the physics. Learning adds a small improvement in the overall
score, mainly through fewer lane changes. The gain is clear in six of the seven
situations and too small to be sure of in heavy traffic.

![Score added by learning in each situation](learning_gain.png)

`results.csv` has every number.

## Limits

This is a simulation for study, not software for a real vehicle. The car knows the
exact position and speed of everything within 100 m. All lanes run in the same
direction, and there are no junctions, signals or pedestrians.

## Sources

- Treiber, Hennecke and Helbing (2000), IDM: https://arxiv.org/abs/cond-mat/0002177
- Treiber and Kesting (2010), IDM and MOBIL: https://arxiv.org/abs/1012.4913
- Werling, Ziegler, Kammel and Thrun (2010), "Optimal Trajectory Generation for
  Dynamic Street Scenarios in a Frenet Frame", ICRA
