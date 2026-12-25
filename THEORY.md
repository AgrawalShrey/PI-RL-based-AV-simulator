# Theory and design

How the car in this repository decides what to do. To run it, see the
[README](README.md).

## Theory

### Reinforcement learning

Reinforcement learning teaches by trial and error. The learner tries an action,
receives a score, and comes to prefer actions that lead to higher scores.

| Term | Plain meaning | In this car |
|---|---|---|
| State, s | What the learner notices now | Speeds and gaps in the three lanes, and MOBIL's judgement |
| Action, a | A choice it can make | Stay, or move one lane left or right |
| Reward, r | The score for one step | Progress, minus costs for lane changes, hindering others and crashing |
| Policy, π | The rule for choosing actions | Take the safe path with the highest utility |
| Q-value, Q(s, a) | Total future reward expected after an action | Score over the next 20 seconds |
| Advantage, A(s, a) | How much better an action is than staying | Q(change) − Q(stay) |

### IDM: how fast to go

The Intelligent Driver Model sets the acceleration from the car's speed v, the gap g to
the car in front, and the speed difference Δv:

```math
\dot v = a\left[1-\left(\frac{v}{v_0}\right)^{4}-\left(\frac{s^{*}}{g}\right)^{2}\right], \qquad s^{*} = s_0 + vT + \frac{v\,\Delta v}{2\sqrt{ab}}
```

The first part pulls the car towards its wanted speed v₀. The last part brakes when the
gap is smaller than the wanted gap s*. Before a bend, v₀ is lowered so that the sideways
force stays comfortable.

### MOBIL: whether to change lane

MOBIL uses IDM to work out how everyone's acceleration would change. The safety rule
says that the new follower n must never have to brake too hard:

```math
\tilde a_n > -b_{\text{safe}}
```

The incentive rule says that our gain, plus a share p of the others' gain, must exceed a
threshold:

```math
G = (\tilde a_c - a_c) + p\left[(\tilde a_n - a_n) + (\tilde a_o - a_o)\right] - \Delta a_{\text{th}} > 0
```

Here c is our car, n is the new follower and o is the old follower. A tilde marks the
value after the change. The politeness p makes the car avoid hindering others. This car
also applies the safety rule to its own braking. The gain G is not a strict yes or no
here: it becomes part of each path's utility, below.

### Frenet frame: how to change lane smoothly

The Frenet frame describes a position by the distance s along the road and the distance d
to the side of its middle line. A lane change is then just a curve d(t), however the road
bends. The model uses a fifth-degree polynomial:

```math
d(t) = c_0 + c_1 t + c_2 t^2 + c_3 t^3 + c_4 t^4 + c_5 t^5
```

The six coefficients are fixed by where the path starts and ends. It starts with the
car's present sideways position, speed and acceleration. It ends in the centre of a lane
with no sideways motion. This is what stops a lane change from being sudden.

## Architecture

The car repeats this cycle every half second, so it can also abandon a lane change half
way.

```mermaid
flowchart TD
    A["See the road and the cars within 100 m"] --> B["Draw up to nine Frenet paths"]
    B --> C["Predict the speed along each path with IDM"]
    C --> D["Reject unsafe paths: collision, too sharp, off the road, MOBIL safety rule"]
    D --> E["Score the remaining paths by utility"]
    L["Learned advantage, only in familiar situations"] --> E
    E --> F["Follow the best path for 0.5 s: IDM sets the speed, steering follows the curve"]
    F --> A
```

The learned part cannot override the safety checks. When a situation does not resemble
anything practised, its contribution is zero and the car drives on IDM and MOBIL alone.

The nine paths are: keep to the present plan, or move to each neighbouring lane in 2, 3, 4
or 5 seconds.

![One moment of path choice](media/path_choice.png)

In this moment the paths to the right are unsafe because of the orange cars. Moving left
in 4 seconds has the highest utility, so the car starts that change.

## Objective function

There are two linked objectives: a utility that ranks paths now, and a long-term reward
that the learned part is trained on.

### Utility of a path

The car follows the safe path j with the highest utility:

```math
U_j = G_j - 0.1\,\overline{\ddot d^{\,2}} - 0.1\,T_j - C_j - 0.5\,M_j + L_j
```

- G is the MOBIL gain. It is zero for keeping to the present plan.
- The second term is the average squared sideways acceleration, which measures
  discomfort.
- T is the time the lane change takes, in seconds.
- C runs from 0 to 1 and grows as the path passes closer to other cars.
- M is 1 if the path abandons a lane change already under way.
- L is the learned part: twice the advantage A, limited to between −3 and 3.

T and C count only while changing lane. If the car's own lane is blocked within the
planned path, keeping to it costs 1 extra point.

### Long-term reward

The learned part looks for the policy with the largest expected total reward, where later
rewards count for less:

```math
J(\pi) = \mathbb{E}_{\pi}\left[\sum_{t} \gamma^{t} r_t\right], \qquad r_t = \left(\frac{\Delta s}{v_{\max}\,\Delta t} - 1\right) - 0.3\,\ell - 0.2\,h - 50\,k
```

- The bracket is 0 at top speed (20 m/s) and −1 when standing still.
- ℓ is 1 when a lane change starts.
- h is how hard the car just behind has to brake, in m/s². This is the cost of hindering
  others.
- k is 1 for a crash.
- γ is 0.97 per half second.

### What is learned

```math
A(s, a) = Q(s, a) - Q(s, \text{stay}) \approx w^{\top}\varphi(s, a), \qquad \min_{w}\; \sum_i \left(A_i - w^{\top}\varphi_i\right)^2 + 3\,\lVert w\rVert^2
```

The function φ turns twelve measurements into 91 numbers by adding their products.
Training finds the 91 weights w that best fit the lessons.

## Methodology

1. **Build the simulator.** Roads are random closed loops with three 3.5 m lanes in one
   direction. Our car is steered in ordinary space with limited grip and steering, not
   placed on its planned path. Other cars follow IDM.
2. **Add the physics.** `test_physics.py` checks IDM, MOBIL, the path curves and the
   Frenet conversion.
3. **Collect lessons.** At random moments the simulator replays the same situation for 20
   seconds, once changing lane and once staying. The difference in reward is one lesson.
4. **Fit the advantage.** 800 one-minute practice drives gave 20,666 lessons, fitted in
   one step.
5. **Tune.** Settings were chosen on separate roads. Those checks also included the
   unfamiliar situations, so their designs were known during development.
6. **Test.** Each planner drove the same 200 new roads in each of seven situations, with
   nothing being learned.

This training method is Monte Carlo policy improvement: it estimates Q-values by playing
situations out. A Q-table, which stores one score per situation and choice, was tried
first. It scored slightly below the physics alone, because single drives were too noisy to
teach it small differences.

| Setting | Value |
|---|---|
| Top speed v₀ | 20 m/s |
| IDM: time gap T, standing gap s₀ | 1.2 s, 2.5 m |
| IDM: acceleration a, comfortable braking b | 2.0 m/s², 2.5 m/s² |
| MOBIL: politeness p, threshold | 0.3, 0.2 m/s² |
| MOBIL: safe braking limit | 3.0 m/s² |
| Other cars in familiar traffic | 14, wanting 7 to 14 m/s |
| How far the car can see | 100 m |

## What the results mean

The [README](README.md#results) has the results table.

- **The physics handles unfamiliar situations.** With IDM and MOBIL, no lap ended in a
  crash. Without MOBIL and the safety checks, the learned planner crashed in four of the
  six unfamiliar situations: heavy traffic, broken-down cars, emergency stops and sharper
  bends.
- **Learning adds a little.** It improved the average score in every situation, but in
  heavy traffic the gain is too small to be sure of.
- **More practice did not keep helping.** On the tuning roads, the score after 25 drives
  was as good as after 800 (see `history.csv`).
- **No crashes in 1,400 laps does not mean crashes are impossible.** Statistically, the
  true rate could still be up to about 0.2% of laps.
