# Observations in Isaac Lab — A Reference Guide (Reach Task)

A beginner-friendly reference for understanding `ObservationsCfg`: what observations
are, how they're structured, what "relative" and "pose" mean, how the data becomes a
tensor, and when to add advanced groups like a **critic** or **camera** group.

---

## 1. What is an "observation"?

Observations are the agent's **senses** — the *only* information the policy receives
to decide its next action. The agent is effectively blind to everything not listed
here. So choosing observations = choosing what the robot is allowed to "know".

For a reach task, the arm needs to know four things:

| Term            | Plain meaning                                  | Why it's needed                          |
|-----------------|------------------------------------------------|------------------------------------------|
| `joint_pos`     | Where each joint currently is (angles)         | To know its own body posture             |
| `joint_vel`     | How fast each joint is moving                  | To anticipate momentum / avoid overshoot |
| `pose_command`  | Where the target is (the goal pose)            | So it knows WHERE to reach               |
| `actions`       | What it did on the previous step               | For smoother, more consistent motion     |

Without `pose_command`, the arm would be reaching blindly — that term is the wire
that connects your CommandsCfg goal into the policy's senses.

---

## 2. The tree structure

`ObservationsCfg` is organized as **groups → terms**. A group is a bundle of
observations meant for one consumer (the policy, the critic, a camera encoder...).
Each group contains individual terms.

```
ObservationsCfg
│
└── PolicyCfg  (group: what the learning policy sees)
    │
    ├── joint_pos        (term)  ← joint angles      + optional noise
    ├── joint_vel        (term)  ← joint velocities  + optional noise
    ├── pose_command     (term)  ← the target pose (the goal)
    ├── actions          (term)  ← previous action
    │
    └── __post_init__()          ← group-level settings
        ├── enable_corruption = False   (master switch for noise)
        └── concatenate_terms = True    (flatten terms into one vector)
```

Then at the bottom, the group is **instantiated**:

```python
policy: PolicyCfg = PolicyCfg()
```

Why nested (groups inside the config) instead of a flat list? Because you can have
**more than one group**, each feeding a different part of your learning setup. That's
what sections 5 and 6 are about.

---

## 3. What "relative" means (and a quick pose primer)

You mentioned being light on poses — here's the foundation.

### Position vs. Orientation = a "pose"
A **pose** is two things bundled together:
- **Position**: where something is in space — three numbers `(x, y, z)`, in meters.
- **Orientation**: which way it's facing — expressed either as
  - **roll / pitch / yaw** (three angles, easy for humans to read), or
  - a **quaternion** (four numbers `w, x, y, z` — harder to read but what computers
    use internally because it avoids math glitches that Euler angles suffer from).

So a full pose is often 7 numbers internally: 3 position + 4 quaternion.

### "Relative" (the `_rel` in `joint_pos_rel`)
"Relative" means **measured as a difference from a reference**, not as an absolute value.

- `joint_pos` (absolute) → "this joint is at 0.62 radians."
- `joint_pos_rel` (relative) → "this joint is 0.12 radians **away from its default
  rest position**."

Example: if a joint's default (rest) angle is `0.50 rad` and it's currently at
`0.62 rad`, then:
- absolute value = `0.62`
- relative value = `0.62 − 0.50 = 0.12`

**Why relative is preferred for learning:** it centers the numbers around zero (the
rest pose), which makes the data easier and faster for the neural network to learn
from. Networks learn best when inputs hover around 0 rather than at arbitrary offsets.
Same idea for `joint_vel_rel`.

---

## 4. From config to tensor (worked example + concatenation)

Remember: Isaac Lab trains **many environments in parallel** (e.g. thousands of arms
at once). So every observation isn't one number — it's a column of numbers, one row
per environment. These live in **PyTorch tensors** (grid-like data containers the GPU
can crunch all at once).

### Step A — each term has a size
For a 6-joint UR arm:

| Term           | Size (per environment) | What the numbers are                          |
|----------------|------------------------|-----------------------------------------------|
| `joint_pos`    | 6                      | one relative angle per joint                  |
| `joint_vel`    | 6                      | one relative velocity per joint               |
| `pose_command` | 7                      | target pose: 3 position + 4 quaternion        |
| `actions`      | 6                      | previous action, one per joint                |
| **TOTAL**      | **25**                 | (verify the pose size for your version)       |

> Note: the pose command size depends on the command term — a position+quaternion
> pose is 7. If your version outputs position+Euler it could differ. Confirm with the
> joint/command-listing trick you've been using.

### Step B — `concatenate_terms = True` glues them into one flat vector
Because you set `concatenate_terms = True`, the four terms are laid end-to-end into a
single 25-long vector **per environment**:

```
[ joint_pos(6) | joint_vel(6) | pose_command(7) | actions(6) ]  =  25 values
```

### Step C — stack all environments → the final tensor
With, say, 4 environments, the observation tensor has shape `(4, 25)` — 4 rows
(one per env), 25 columns (the concatenated values). A toy snapshot:

```
            ── joint_pos (6) ──   ── joint_vel (6) ──   ─ pose_command (7) ─       ── actions (6) ──
env 0:  [  0.01  -0.12  0.05 ...   0.00   0.03 -0.01 ...   0.50 0.00 0.30  1 0 0 0   0.2  -0.1 0.0 ... ]
env 1:  [ -0.04   0.09  0.11 ...  -0.02   0.00  0.04 ...   0.62 0.15 0.28  1 0 0 0  -0.1   0.3 0.1 ... ]
env 2:  [  0.00   0.02 -0.03 ...   0.01  -0.01  0.00 ...   0.41 -0.10 0.45 1 0 0 0   0.0   0.0 0.2 ... ]
env 3:  [  0.07  -0.05  0.08 ...   0.03   0.02 -0.02 ...   0.55 0.05 0.20  1 0 0 0   0.1  -0.2 0.0 ... ]
         └──────────────────────────── shape: (4, 25) ────────────────────────────┘
```

That `(num_envs, 25)` tensor is exactly what gets fed into the policy network each step.

> If `concatenate_terms = False` instead, the terms stay **separate**, handed to the
> network as a labeled dictionary `{"joint_pos": ..., "joint_vel": ...}`. You'd use
> False when terms shouldn't be mashed together — most importantly, images (see §6).

### A note on the noise + `enable_corruption`
Your terms have `noise = Unoise(n_min=-0.01, n_max=0.01)` — a tiny random jitter added
to mimic imperfect real-world sensors (this is **domain randomization**, and it makes
the trained policy more robust). BUT noise only actually applies if
`enable_corruption = True`. With it `False` (as in your file), the noise is **defined
but inert** — clean readings. Common to keep False while debugging/evaluating and flip
True for robust training. Make this a conscious choice.

---

## 5. The CRITIC group (asymmetric actor-critic)

### The idea
PPO has two networks: the **policy** (the "actor" — decides actions) and the **critic**
(the "value function" — estimates how good a situation is, used only during training to
guide learning). The critic's output is never deployed on the real robot — it's a
training aid.

Because the critic is only used in simulation during training, you can **feed it extra
"privileged" information** the policy doesn't get — exact object positions, true
velocities, things a real-world sensor couldn't measure. This is called
**asymmetric actor-critic**: the critic sees more, learns a better value estimate, and
that makes the policy train faster — yet the policy itself stays deployable because it
only relies on realistic sensors.

### When to use it
- Your task has hard-to-observe info that *would* help judge progress (exact target
  distance, contact forces, hidden object poses).
- You want faster/more stable training without making the policy depend on info a real
  robot won't have.
- Skip it for simple tasks (like cartpole) where the policy already sees everything.

### Sample code
```python
@configclass
class ObservationsCfg:
    """Observation configuration for the MDP."""

    # ---- what the deployed policy sees (realistic sensors only) ----
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos     = ObsTerm(func=env_mdp.joint_pos_rel,
                                noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel     = ObsTerm(func=env_mdp.joint_vel_rel,
                                noise=Unoise(n_min=-0.01, n_max=0.01))
        pose_command  = ObsTerm(func=env_mdp.generated_commands,
                                params={"command_name": "ee_pose"})
        actions       = ObsTerm(func=env_mdp.last_actions)

        def __post_init__(self):
            self.enable_corruption = True      # noise ON for robust policy
            self.concatenate_terms = True

    # ---- what the critic sees: everything above PLUS privileged extras ----
    @configclass
    class CriticCfg(ObsGroup):
        joint_pos     = ObsTerm(func=env_mdp.joint_pos_rel)   # no noise — clean
        joint_vel     = ObsTerm(func=env_mdp.joint_vel_rel)
        pose_command  = ObsTerm(func=env_mdp.generated_commands,
                                params={"command_name": "ee_pose"})
        actions       = ObsTerm(func=env_mdp.last_actions)
        # PRIVILEGED: exact end-effector pose in the world (a real robot
        # wouldn't have this perfectly, but the critic may use it in sim)
        # ee_pose_w   = ObsTerm(func=<exact-pose-function-for-your-version>)

        def __post_init__(self):
            self.enable_corruption = False     # critic gets clean truth
            self.concatenate_terms = True

    # instantiate both groups
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
```

> The RL library must be told to use the critic group (skrl/rsl_rl support this).
> Naming the group `critic` is the usual convention the wrappers look for — verify
> the exact expected name for your library/version.

---

## 6. The CAMERA group (vision-based policies)

### The idea
Instead of (or in addition to) joint numbers, the policy can learn from **images** — a
camera mounted in the scene or on the robot. The policy then learns to act from pixels,
closer to how a human sees. This requires a **camera sensor** defined in your scene
config, and a convolutional network (CNN) to process the image.

### When to use it
- The task genuinely needs vision (objects whose position isn't otherwise known;
  cluttered scenes; "pick the red block").
- You want sim-to-real transfer where the real robot will use a camera.
- **Avoid** if joint/state observations already capture everything — vision is far
  slower to train and heavier on the GPU. For a basic reach-to-a-known-target, state
  observations are plenty.

### Sample code
```python
from isaaclab.managers import SceneEntityCfg

@configclass
class CameraCfg(ObsGroup):
    """Image observations for a vision policy."""
    # pulls an RGB image from a camera sensor named "camera" in the scene
    image = ObsTerm(
        func=env_mdp.image,
        params={"sensor_cfg": SceneEntityCfg("camera"), "data_type": "rgb"},
    )

    def __post_init__(self):
        # DO NOT flatten an image into the state vector — keep it as an image
        # so a CNN can process its 2D structure. Hence concatenate = False.
        self.concatenate_terms = False
        self.enable_corruption = False
```

Key contrast: state terms use `concatenate_terms = True` (flatten to a vector);
image groups use `False` (preserve the 2D grid for a CNN). Mixing a flattened image
into the same vector as joint angles would destroy the spatial structure the CNN needs.

---

## 7. Quick decision guide — which group(s) do I need?

| Situation                                              | Groups to use                     |
|--------------------------------------------------------|-----------------------------------|
| Simple task, policy already sees all it needs          | `policy` only                     |
| Want faster/more stable training via privileged info   | `policy` + `critic` (asymmetric)  |
| Task needs vision / training from pixels                | `policy` (+ `camera`) (+ `critic`)|
| Sim-to-real with a real camera                          | `camera`-based + careful noise    |

---

## 8. Cheat sheet

- **Observation** = what the agent senses; the only info the policy gets.
- **Group** = a bundle of terms for one consumer (`policy`, `critic`, `camera`).
- **Term** = one piece of sensed data (a joint, the command, the last action...).
- **`_rel` / relative** = measured as a difference from a reference (usually the
  default/rest pose); centers data near 0 for easier learning.
- **Pose** = position `(x,y,z)` + orientation (roll/pitch/yaw, or a 4-number quaternion).
- **Tensor shape** = `(num_envs, total_obs_size)`; one row per parallel environment.
- **`concatenate_terms = True`** = glue terms into one flat vector (state). `False` =
  keep separate (needed for images).
- **`enable_corruption`** = master ON/OFF switch for the `noise` on terms. False = noise
  is inert.
- **Critic group** = privileged extra info for the value function only; keeps the policy
  deployable (asymmetric actor-critic).
- **Camera group** = image observations for vision policies; don't concatenate images.

---

## 9. Things to verify against YOUR Isaac Lab version
(consistent with the import/spelling gotchas you've already hit)

1. `generated_commands` param name: `"command_name"` (singular) vs `"command_names"`
   (plural list) — check with `inspect.signature`.
2. The `Unoise` import path — it's `from isaaclab.utils.noise import UniformNoiseCfg
   as Unoise`, not `from isaaclab.utils import Unoise`.
3. The exact function for a privileged "world pose" critic term in your version.
4. The exact group name your RL library expects for the critic.
5. Watch the typo class: `managers` (not `managhers`).
```

Save and verify everything against your actual version before relying on it.