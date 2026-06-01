# Curriculum in Isaac Lab — A Reference Guide (Reach Task)

A beginner-friendly reference for `CurriculumCfg`: what a curriculum is, the "learn to
walk before you run" idea, how `modify_reward_weight` changes the rules mid-training,
why these specific weights *increase* over time, and how to design your own curriculum.

---

## 1. What is a "curriculum"?

A **curriculum** changes the task's difficulty or rules **as training progresses** —
just like school: you don't start a child on calculus, you start with counting and ramp
up. The agent learns the easy version first, then the rules tighten once it has the
basics down.

This is the one manager that's explicitly **time-aware**: its terms fire based on *how
many training steps have elapsed*, not on what the agent senses or does. That's the
defining feature of a curriculum term — it watches the training clock.

> Mental model: observations/actions/rewards define the task *right now*; the curriculum
> defines how that task *evolves* over the course of training.

---

## 2. The core idea here: relax penalties early, tighten them later

Look at what your two terms do. Both target shaping penalties (`action_rate`,
`joint_vel`) and change their weight to `-0.005` after `4500` steps.

Recall from the rewards file: those shaping penalties *started* very small (`-0.0001`).
This curriculum **increases** them (to `-0.005`, i.e. 50× stronger) once 4500 steps have
passed. The strategy behind that:

- **Early training (steps 0-4500):** penalties are tiny, so the agent is free to flail,
  explore, and figure out the *main task* — reaching the target — without being nagged
  about smoothness. Priority: learn to reach at all.
- **Later training (after 4500):** now that it can reach, crank up the smoothness/speed
  penalties so it refines *how* it reaches — cleaner, calmer motion.

In one line: **let it learn the goal first, then demand good form.** If you'd imposed
strong smoothness penalties from step 0, the agent might play it so safe (barely moving
to avoid the penalty) that it never learns to reach in the first place — the reward-exploit
trap from the rewards guide. The curriculum sidesteps that by *staging* the difficulty.

---

## 3. What `modify_reward_weight` does

This is the operation in your `func`. It reaches into the **reward manager** and
**overwrites the weight** of a named reward term, once the step threshold is hit.

Reading your params:
- `"term_name": "action_rate"` → **which** reward term to modify. This string must
  EXACTLY match the term name in your `RewardsCfg` (you named it `action_rate` there —
  good, they match).
- `"weight": -0.005` → the **new** weight to apply.
- `"num_steps": 4500` → **when** to apply it (after 4500 training steps).

So your first term means: *"once training reaches 4500 steps, change the `action_rate`
reward's weight from its starting −0.0001 to −0.005."* The second does the same for
`joint_vel`.

> The link works by NAME. `term_name` here ↔ the attribute name in RewardsCfg. If you
> rename a reward term, you must update its `term_name` here too, or the curriculum
> silently targets nothing / errors.

---

## 4. The tree structure

```
CurriculumCfg
│
├── action_rate   (curriculum term)
│     ├─ func   = modify_reward_weight
│     └─ params = { term_name: "action_rate", weight: -0.005, num_steps: 4500 }
│                          │                                         │
│                   targets the reward term            fires after 4500 steps
│
└── joint_vel     (curriculum term)
      ├─ func   = modify_reward_weight
      └─ params = { term_name: "joint_vel", weight: -0.005, num_steps: 4500 }
```

Each curriculum term points at a reward term by name and rewrites its weight at a
chosen step count.

---

## 5. How it fits with the other managers (the timeline view)

```
 training step:  0 ─────────────── 4500 ──────────────────────►
                 │                   │
 RewardsCfg:     action_rate weight = -0.0001  (tiny, set at start)
                 │                   │
 CurriculumCfg:  (waiting...)        ▼ fires: weight → -0.005 (50x stronger)
                 │                   │
 effect:    "explore, learn to reach"  "now move smoothly & calmly"
```

The reward file sets the *starting* weights; the curriculum file *rewrites* them on a
schedule. They work as a pair — curriculum terms are meaningless without the reward terms
they point to.

---

## 6. Other things a curriculum can do (beyond reward weights)

`modify_reward_weight` is the most common, but the curriculum concept is general. Typical
patterns (verify exact function availability in your version):

| Goal                                  | Approach                                                        |
|---------------------------------------|-----------------------------------------------------------------|
| Make the task physically harder       | Widen command ranges over time (closer → farther targets)       |
| Add disturbances gradually            | Increase push strength / noise as training matures              |
| Tighten precision demands             | Shrink the tanh `std` so "close enough" gets stricter           |
| Stage reward emphasis (your case)     | `modify_reward_weight` to ramp shaping penalties up             |

The unifying principle: **start easy to get a foothold, then ramp difficulty to refine.**

### Sample: ramping difficulty by widening the target range
```python
# (illustrative — confirm function name in your version)
expand_targets = CurriculumTerm(
    func=env_mdp.modify_command_range,    # name varies by version
    params={
        "command_name": "ee_pose",
        "ranges": {...wider ranges...},
        "num_steps": 6000,
    },
)
```
Use this when you want the arm to master near targets before being asked to reach far
ones.

---

## 7. When do you NOT need a curriculum?

- **Simple tasks that train fine without staging** (cartpole had no curriculum — it's
  easy enough to learn directly).
- **When you can't clearly say what "easy first" means** for your task. A bad curriculum
  is worse than none. Only add one when you have a concrete "learn X before Y" story.

A curriculum is optional. Add it when training is unstable, the agent gets stuck on an
exploit, or you can see a clear easy→hard progression. Otherwise, skip it and keep the
task simpler.

---

## 8. Designing your OWN curriculum (transferable recipe)

1. **Train without a curriculum first.** See how far plain training gets. Often it's
   enough — don't add complexity you don't need.
2. **Identify the staging story.** "The agent should learn ___ before being asked to
   ___." If you can't fill that in, you don't need a curriculum yet.
3. **Pick the lever.** Reward weights (`modify_reward_weight`), command ranges,
   disturbance levels, precision tolerances.
4. **Choose the schedule (`num_steps`).** When is the agent "ready" for the harder
   phase? Too early = it wasn't ready and destabilizes; too late = wasted training.
   `num_steps` is a tuning knob — expect to adjust it.
5. **Verify the names line up.** `term_name` must match RewardsCfg exactly.

---

## 9. Cheat sheet

- **Curriculum** = changes task difficulty/rules over training time ("walk before run").
- **Time-aware** = the only manager driven by elapsed training steps (`num_steps`).
- **`modify_reward_weight`** = overwrite a named reward term's weight at a step threshold.
- **Your setup** = ramp shaping penalties UP (−0.0001 → −0.005 at step 4500): explore
  first, refine form later.
- **`term_name`** = links to the matching attribute name in RewardsCfg (by name!).
- **Optional** = skip it for simple tasks or when there's no clear easy→hard story.
- **Principle** = easy foothold first, then ramp difficulty to polish behavior.

---

## 10. Verify against YOUR Isaac Lab version

1. `term_name` values (`"action_rate"`, `"joint_vel"`) must EXACTLY match the attribute
   names in your `RewardsCfg`. They do in your current files — keep them in sync if you
   rename.
2. Confirm `modify_reward_weight` params with
   `inspect.signature(env_mdp.modify_reward_weight)` (param could be `num_steps` vs a
   different schedule arg across versions).
3. For other curriculum levers (command ranges, disturbances), verify the exact function
   exists before using — names vary more for these than for `modify_reward_weight`.
4. Sanity-check the logic: you're making penalties *stronger* over time (more negative).
   Confirm that's your intent (it's the standard "refine later" pattern, so likely yes).
```