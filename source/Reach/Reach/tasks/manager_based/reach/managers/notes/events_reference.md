# Events in Isaac Lab — A Reference Guide (Reach Task)

A beginner-friendly reference for `EventsCfg`: what events are, the different "modes"
(when they fire), what `reset_joints_by_scale` actually does, the scale-vs-additive gotcha,
and how this fits the training loop.

---

## 1. What is an "event"?

An **event** is something Isaac Lab *does to the simulation* at a chosen moment —
as opposed to something the agent senses (observations) or controls (actions). Events
are how the environment is set up, reset, or perturbed.

The most important event is the **reset**: when an episode ends (the arm ran out of
time, or failed), the world has to be put back to a fresh starting state so the next
attempt can begin. If you didn't reset, every episode would start wherever the last one
ended — chaos. Events handle that.

Think of it like a board game: between rounds, someone resets the pieces. The "event"
is that reset action. Some games also shake things up mid-round (a random card) — events
can do that too (see `interval` mode below).

---

## 2. Why randomize the reset? (the key idea)

Notice your reset doesn't put the joints back to the *exact same* spot every time — it
uses a **range** `(0.75, 1.25)`. That randomness is deliberate and important.

If every episode started from the identical pose, the policy would only ever learn to
reach the target *from that one starting position*. By scattering the start a bit, the
arm learns to reach the goal **from many different starting configurations** — making it
far more general and robust. This is a form of **domain randomization** (same family of
idea as the sensor noise in your observations file).

---

## 3. The tree structure

```
EventsCfg
│
└── reset_robot_joints  (event term)
    ├── func   = reset_joints_by_scale   ← WHAT happens (the operation)
    ├── mode   = "reset"                 ← WHEN it happens (the trigger)
    └── params = { ... }                 ← the knobs for the operation
        ├── position_range = (0.75, 1.25)
        └── velocity_range = (0.0)        ← see §6: this is a likely bug
```

Same `func` / `mode` / `params` shape you've seen on other manager terms — but note the
extra piece here that other managers don't have: **`mode`**, which decides the trigger.

---

## 4. `mode` — WHEN an event fires (the most important parameter)

`mode` is unique to events. It controls the *trigger* — at what point in the simulation
this term runs. The common modes:

| mode          | When it fires                                              | Typical use                                             |
|---------------|------------------------------------------------------------|---------------------------------------------------------|
| `"reset"`     | Every time an episode resets (end of an episode)           | Re-randomize joint positions, object placement          |
| `"startup"`   | Once, when the simulation first starts                     | One-time setup (e.g. randomize masses/friction once)    |
| `"interval"`  | Repeatedly during an episode, on a timer                   | Mid-episode pushes/disturbances to test robustness      |
| `"prestartup"`| Right after scene design, before the sim plays (newer)     | Very early setup before physics is live                 |

Your term uses `"reset"`, which is exactly right for "put the arm in a fresh random pose
at the start of each new episode."

### Sample: an `interval` event (mid-episode disturbance)
```python
push_robot = EventTerm(
    func=env_mdp.push_by_setting_velocity,
    mode="interval",
    interval_range_s=(2.0, 4.0),   # every 2-4 seconds, shove it
    params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
)
```
Use this when you want the policy to learn to *recover* from being knocked around —
common in locomotion. For a basic reach task you usually don't need it.

### Sample: a `startup` event (one-time physics randomization)
```python
randomize_friction = EventTerm(
    func=env_mdp.randomize_rigid_body_material,
    mode="startup",
    params={"static_friction_range": (0.7, 1.3),
            "dynamic_friction_range": (0.6, 1.2),
            "asset_cfg": SceneEntityCfg("robot")},
)
```
Use this for sim-to-real robustness — each environment gets slightly different physics,
so the policy doesn't overfit to one perfect simulation.

---

## 5. What `reset_joints_by_scale` does

This is the operation in your `func`. On reset, it sets each joint to a starting value
by **scaling its default (rest) position** by a random factor from `position_range`.

- `position_range = (0.75, 1.25)` means: take each joint's default angle and multiply it
  by a random number between **0.75 and 1.25** (i.e. ±25% of its rest value).

Worked example: if a joint's default angle is `0.40 rad`, then on reset it becomes
somewhere in `0.40 × 0.75 = 0.30` up to `0.40 × 1.25 = 0.50`. A different random factor
is drawn per joint, per environment, every reset — so all your parallel arms start in
slightly different, randomized poses.

> Important consequence of "by scale": joints whose default is **0** stay **0** no matter
> the factor (anything × 0 = 0). If you need those joints randomized too, you'd want an
> *additive* reset function instead (e.g. `reset_joints_by_offset`, which ADDS a random
> amount rather than multiplying). Worth knowing which behavior you actually want.

---

## 6. ⚠️ Likely bug in your `velocity_range`

```python
"velocity_range" : (0.0),     # <-- this is NOT a tuple
```

`(0.0)` is **just the number 0.0 in parentheses** — Python does not treat it as a tuple.
A one-element tuple needs a trailing comma: `(0.0,)`. But more to the point, these range
params almost always expect a **(min, max)** pair, like the position range above. So you
almost certainly want:

```python
"velocity_range" : (0.0, 0.0),
```

That means "reset all joint velocities to exactly 0" — i.e. the arm starts at rest, not
mid-motion, which is the normal, sensible choice for a reach task. As written, `(0.0)`
will likely cause an error or be misinterpreted. **Fix this to `(0.0, 0.0)`.**

---

## 7. Corrected version of your code

```python
# events for reach task

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass
from isaaclab.envs import mdp as env_mdp


@configclass
class EventsCfg:
    """Event configuration for the MDP."""

    # reset robot to a randomized pose at the beginning of each episode
    reset_robot_joints = EventTerm(
        func=env_mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.75, 1.25),   # ±25% of each joint's default angle
            "velocity_range": (0.0, 0.0),     # start at rest (was (0.0) — a bug)
        },
    )
```

---

## 8. How events fit the training loop

```
        ┌─────────────────────────────────────────────────────┐
        │  EPISODE                                              │
        │   1. (reset event fires) → randomize joint start pose │
        │   2. agent observes → acts → gets reward   (repeat)   │
        │   3. episode ends (timeout or failure)                │
        └───────────────┬─────────────────────────────────────┘
                        │  loops back
                        ▼
              (reset event fires again → new random start)
```

So `mode="reset"` events are the bridge between episodes — they're what make each fresh
attempt start clean (and, thanks to the randomized range, slightly different).

---

## 9. Cheat sheet

- **Event** = something done TO the sim (setup/reset/disturbance), not sensed or controlled.
- **`mode`** = the trigger: `"reset"` (per episode), `"startup"` (once), `"interval"`
  (timed, mid-episode), `"prestartup"` (very early).
- **`reset_joints_by_scale`** = on reset, set joints to default × random factor from
  `position_range`.
- **Randomized starts** = the policy learns to reach from many poses → more robust
  (domain randomization).
- **`by_scale` caveat** = joints with default 0 stay 0; use an offset/additive reset if
  you need those randomized.
- **`(0.0)` is not a tuple** — use `(0.0, 0.0)` for a (min, max) range.

---

## 10. Verify against YOUR Isaac Lab version
(same discipline as your earlier import/param gotchas)

1. Confirm `reset_joints_by_scale` param names with
   `inspect.signature(env_mdp.reset_joints_by_scale)`.
2. Confirm whether your version expects velocity_range as a plain `(min, max)` tuple or
   a per-axis dict.
3. Decide scale vs. offset reset based on whether any joint defaults are 0.
4. For `interval`/`startup` samples above, verify the exact function names exist in your
   version's `mdp` package before using them.
```