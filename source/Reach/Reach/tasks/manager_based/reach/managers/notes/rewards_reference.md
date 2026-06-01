# Rewards in Isaac Lab — A Reference Guide (Reach Task)

A beginner-friendly reference for `RewardsCfg`: what rewards are, how the sign and
magnitude of `weight` encode priorities, the difference between a "task" reward and a
"shaping"/"penalty" reward, the clever **tanh fine-grained** trick, and how this is the
piece that actually makes the arm *pursue* the goal you wired into commands+observations.

---

## 1. What is a "reward"?

A reward is the **score** the agent gets each step. Reinforcement learning has exactly
one driving instruction: *maximize total reward over time*. So the reward function is
where you encode **what you actually want** — it's the most important design choice in
the whole task, because the policy will optimize precisely what you reward, not what you
*meant*.

Each term returns a number per environment per step; they're multiplied by their
`weight` and summed into the total reward for that step.

> Golden rule: the agent does what you reward, not what you intend. If behavior is weird,
> the reward design is the first suspect.

---

## 2. The single most important idea: sign + magnitude of `weight`

This is the part that isn't visible in the function names — you have to read it from the
weights. Two independent things are encoded:

### Sign = direction (encourage vs. discourage)
- **Positive weight** → "do MORE of this" (a reward).
- **Negative weight** → "do LESS of this" (a penalty / cost).

### Magnitude = priority (how much you care)
A weight of `-0.2` matters **2000×** more than `-0.0001`. So the magnitudes rank your
priorities. Reading your file through this lens:

| Term                                  | Weight   | Sign → meaning                          | Priority         |
|---------------------------------------|----------|-----------------------------------------|------------------|
| `end_effector_position_tracking`      | -0.2     | penalize distance from target (main job)| **High**         |
| `end_effector_position_tracking_fine` | +0.1     | reward being *very* close (bonus)       | Medium           |
| `action_rate`                         | -0.0001  | penalize jerky action changes           | Tiny (shaping)   |
| `joint_vel`                           | -0.0001  | penalize fast joint motion              | Tiny (shaping)   |

So this reward says, in plain English: *"Mainly: get the end-effector to the target
(big). Bonus: get it really precisely on target (medium). And gently: move smoothly and
slowly (tiny)."* That hierarchy is the whole behavior spec, written in numbers.

---

## 3. "Task" rewards vs. "shaping" rewards

A useful mental split (your comments already hint at it):

- **Task rewards** = the actual objective. Here, the two `..._tracking` terms — "be at
  the target." If you only had these, the arm would still learn the goal, just messily.
- **Shaping rewards** = gentle nudges toward *nice* behavior on the way (smoothness, low
  speed, low energy). The `action_rate` and `joint_vel` penalties. They don't define the
  goal; they shape *how* it's achieved. Hence their tiny weights — strong enough to
  discourage thrashing, too weak to distract from the real job.

> Why keep shaping weights tiny? If a shaping penalty is too large, the agent may decide
> the safest way to avoid the penalty is to *not move at all* — technically low velocity,
> but it never reaches the target. Tiny weights avoid this trap.

---

## 4. The two tracking terms (and the tanh trick)

You have **two** position-tracking terms, and the reason is subtle and clever.

### Term 1 — `position_command_error` (weight -0.2)
Plain distance error: how far is the end-effector from the target? Returns the distance,
weighted negative, so larger distance = bigger penalty. This pulls the arm toward the
target from anywhere — it's the coarse, long-range "get over there" signal.

The problem with raw distance alone: as the arm gets very close, the distance is already
tiny, so the gradient (the "pull") gets weak. The arm reaches *roughly* the target but
has little incentive to nail the last millimeter.

### Term 2 — `position_command_error_tanh` (weight +0.1, std=0.1)
This fixes the "last millimeter" problem. It passes the distance through a **tanh**-shaped
function that produces a smooth bonus that's **near 1 when very close** to the target and
**fades toward 0** as you move away. So:

- Far away → ~0 bonus (Term 1 is doing the pulling here anyway).
- Very close → strong positive bonus, sharply rewarding precision.

The `std = 0.1` controls *how close* "close" means — it's the width of that bonus zone
(smaller std = the arm must be tighter on target to earn the bonus).

**Why use both together?** Term 1 (negative, coarse) drags the arm across the room; Term 2
(positive, fine) rewards the precise final approach. Coarse pull + fine polish = reaches
accurately, not just approximately. This pairing is a very common reach-task pattern —
remember it for your own tasks.

> Note the signs are intentionally opposite: error terms are negative (penalize being
> wrong), the tanh "closeness" bonus is positive (reward being right). Don't "fix" the +
> on the tanh term — it's correct.

---

## 5. The two action penalties

### `action_rate` (`action_rate_l2`, weight -0.0001)
Penalizes how *fast the action changes* from one step to the next (the L2 norm of the
action difference). Discourages jerky, twitchy commands → smoother motion. "L2" just
means "sum of squares," a standard way to measure magnitude.

### `joint_vel` (`joint_vel_l2`, weight -0.0001)
Penalizes high joint velocities → discourages the arm from whipping around fast.
Encourages calm, controlled movement.

Both are shaping terms with tiny weights — they refine *how* the arm moves without
competing with the primary "reach the target" job.

> `action_rate` penalizes change in commands; `joint_vel` penalizes actual movement speed.
> Related but different: one is about the controller's smoothness, the other about
> physical motion.

---

## 6. The tree structure

```
RewardsCfg
│
├── end_effector_position_tracking          (TASK, coarse)   weight -0.2
│     └─ position_command_error  → distance to target
│
├── end_effector_position_tracking_fine_grained (TASK, fine) weight +0.1
│     └─ position_command_error_tanh  → precision bonus (std=0.1)
│
├── action_rate                             (SHAPING)        weight -0.0001
│     └─ action_rate_l2  → penalize jerky action changes
│
└── joint_vel                               (SHAPING)        weight -0.0001
      └─ joint_vel_l2  → penalize fast joint motion
```

Each term: `func` (the math), `weight` (sign+priority), `params` (which body/command it
applies to).

---

## 7. The `command_name` link (how rewards find the goal)

Notice the tracking terms take `"command_name": "ee_pose"`. **This is the wire that
connects your three files together:**

```
CommandsCfg defines  ee_pose  (the goal pose)
        │
ObservationsCfg feeds ee_pose into the policy's senses (so it KNOWS the goal)
        │
RewardsCfg references ee_pose to SCORE how close the ee got (so it PURSUES the goal)
```

Without the reward referencing `ee_pose`, the policy would *see* the target but have no
incentive to go to it. Rewards are what turn "aware of the goal" into "pursuing the goal."

> `body_names=["ee_link"]` must match a real body in your USD (same exact-name discipline
> as joints/command body). And `command_name` must match the name you gave the command in
> CommandsCfg ("ee_pose"). A mismatch here = silent failure or error.

---

## 8. Corrected version of your code

```python
# rewards for reach task

from isaaclab.managers import RewardTermCfg as RewardTerm      # fixed: managers, Cfg
from isaaclab.utils import configclass
from isaaclab.envs import mdp as env_mdp
from isaaclab.managers import SceneEntityCfg                    # usually from managers


@configclass
class RewardsCfg:
    """Reward configuration for the MDP."""

    # ---- task terms (the actual objective) ----
    end_effector_position_tracking = RewardTerm(
        func=env_mdp.position_command_error,
        weight=-0.2,                                            # coarse pull toward target
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["ee_link"]),
            "command_name": "ee_pose",
        },
    )

    end_effector_position_tracking_fine_grained = RewardTerm(
        func=env_mdp.position_command_error_tanh,
        weight=0.1,                                             # precision bonus (positive!)
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["ee_link"]),
            "command_name": "ee_pose",
            "std": 0.1,
        },
    )

    # ---- shaping/penalty terms (refine HOW it moves) ----
    action_rate = RewardTerm(
        func=env_mdp.action_rate_l2,
        weight=-0.0001,
    )

    joint_vel = RewardTerm(
        func=env_mdp.joint_vel_l2,
        weight=-0.0001,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
```

---

## 9. What's MISSING for a full reach task (worth knowing)

Your rewards track **position** but not **orientation**. Your command (`ee_pose`) includes
a target orientation too (the fixed pitch=pi/2, varying yaw). If you want the arm to match
the target's *facing*, not just its location, you'd add an orientation-tracking term, e.g.:

```python
end_effector_orientation_tracking = RewardTerm(
    func=env_mdp.orientation_command_error,   # verify exact name in your version
    weight=-0.1,
    params={
        "asset_cfg": SceneEntityCfg("robot", body_names=["ee_link"]),
        "command_name": "ee_pose",
    },
)
```

Whether you need it depends on your task: if only *reaching the point* matters, position
tracking is enough; if the gripper must *approach at the right angle* (e.g. to grasp),
add orientation tracking. Decide deliberately.

---

## 10. Designing your OWN reward (transferable recipe)

For any new task, this is the repeatable pattern:

1. **Identify the task term(s).** What's the actual goal? Reward closeness to it
   (negative error, or positive when achieved). Give it the biggest weight.
2. **Add a fine-grained bonus** if precision matters (the tanh trick) — positive, medium.
3. **Add shaping penalties** for undesirable side-behaviors (jerk, speed, energy,
   collisions) — negative, *tiny*, so they guide without dominating.
4. **Tune by ratio, not absolute values.** What matters is how weights compare to each
   other. Start with the task term ~10-100x bigger than shaping terms.
5. **Watch for exploits.** If the agent finds a dumb shortcut (freezes to avoid a penalty,
   or games a poorly-shaped term), your weights/terms need rebalancing. This is normal —
   reward design is iterative.

---

## 11. Cheat sheet

- **Reward** = per-step score; the agent maximizes its total. Encodes what you want.
- **weight sign** = encourage (+) vs. discourage (−).
- **weight magnitude** = priority; compare terms by ratio (−0.2 ≫ −0.0001).
- **task reward** = the goal; **shaping reward** = nudges toward nice behavior (keep tiny).
- **`position_command_error`** = coarse distance penalty (long-range pull).
- **`position_command_error_tanh`** = precision bonus near the target (std = how tight);
  positive on purpose.
- **`action_rate_l2`** = penalize jerky command changes; **`joint_vel_l2`** = penalize
  fast motion.
- **`command_name`** = the wire linking rewards to the goal defined in CommandsCfg.
- **Missing here:** orientation tracking — add it if the gripper's facing matters.

---

## 12. Verify against YOUR Isaac Lab version

1. Fix typos: `managers` (not `magaers`), `RewardTermCfg` (not `RewardTermCgf`).
2. `SceneEntityCfg` import — usually `from isaaclab.managers import SceneEntityCfg`,
   not `isaaclab.scene`. Confirm with autocomplete.
3. Confirm function names exist: `position_command_error`,
   `position_command_error_tanh`, `action_rate_l2`, `joint_vel_l2`, and (if added)
   the orientation-tracking function — use `inspect.signature` / autocomplete.
4. `body_names=["ee_link"]` must match your USD; `command_name="ee_pose"` must match
   CommandsCfg.
```