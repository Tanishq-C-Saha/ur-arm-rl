# Custom Reward Functions (`mdp/rewards.py`) — A Reference Guide (Reach Task)

A beginner-friendly reference for the file that holds the **actual math** behind reward
terms. Your `RewardsCfg` referenced functions like `position_command_error` by name —
THIS file is where those functions are defined. Covers how a reward function is shaped,
the all-environments-at-once tensor logic, frame transforms (base → world), the tanh
trick in code, and a real bug to fix.

---

## 1. Config vs. function — two different files

There are two layers, and it's important to keep them straight:

- **`RewardsCfg`** (the config) = *which* rewards exist, their **weights**, and **params**.
  It's the "what and how much."
- **`mdp/rewards.py`** (this file) = the **math** each reward computes. It's the "how."

`RewardsCfg` points at these functions via `func=env_mdp.position_command_error`. So this
file is the engine room; the config is the control panel.

> Note: Isaac Lab ships many common reward functions already (that's why your config could
> use `action_rate_l2`, `joint_vel_l2` without you writing them). You only define here the
> ones you need that aren't built-in — like the command-tracking rewards for your task.

---

## 2. The universal shape of a reward function

Every reward function follows the same contract:

```python
def some_reward(env, ...params...) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]      # 1. grab the thing from the scene
    ...                                    # 2. compute some per-env quantity
    return <tensor of shape (num_envs,)>   # 3. one reward number PER environment
```

The critical detail: it returns a **tensor with one value per environment**, NOT a single
number. You're training thousands of robots at once, so every reward is computed for all
of them simultaneously on the GPU. That's why you see `dim=1` reductions and tensor slicing
everywhere instead of plain Python loops — looping over 4096 envs would be far too slow;
tensor ops do them all in parallel.

The `env` argument is the gateway to everything: `env.scene[...]` for assets,
`env.command_manager.get_command(...)` for the current goal, etc.

---

## 3. `joint_pos_target_l2` (the simple example)

```python
def joint_pos_target_l2(env, target, asset_cfg) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    return torch.sum(torch.square(joint_pos - target), dim=1)
```

Step by step:
- `env.scene[asset_cfg.name]` — fetch the robot articulation from the scene.
- `asset.data.joint_pos[:, asset_cfg.joint_ids]` — current joint angles. The `[:, ids]`
  means "all environments (`:`), only the selected joints (`ids`)."
- `wrap_to_pi(...)` — wraps angles into the range (−π, π) so an angle is always measured
  consistently (e.g. 370° and 10° aren't treated as wildly different).
- `torch.square(joint_pos - target)` — squared distance from the target angle (the "L2"
  in the name = squared/Euclidean).
- `torch.sum(..., dim=1)` — sum across the joints, leaving one number **per environment**
  (`dim=1` is the joints axis; collapsing it gives shape `(num_envs,)`).

This isn't used in your reach task directly, but it's the clean template the others follow.

---

## 4. `position_command_error` — the core reach reward

This computes how far the end-effector is from the commanded target. The tricky part is a
**coordinate frame conversion**, so let's go slow.

```python
asset: RigidObject = env.scene[asset_cfg.name]
command = env.command_manager.get_command(command_name)   # the ee_pose target

des_pos_b = command[:, :3]    # desired position, in the robot's BASE frame (first 3 nums)
des_pos_w = combine_frame_transforms(                       # convert base → WORLD frame
    asset.data.root_state_w[:, :3],     # robot base position in world
    asset.data.root_state_w[:, 3:7],    # robot base orientation in world (quaternion)
    des_pos_b,                          # the target, expressed in base frame
)
cur_pos_w = asset.data.body_state_w[:, asset_cfg.body_ids[0], :3]   # ee position in world
return torch.sum(torch.square(cur_pos_w - des_pos_w), dim=1)        # squared distance
```

### Why the frame conversion? (the key concept)
Recall from the commands guide: the target pose is defined in the robot's **base frame**
(relative to the robot's own origin). But the end-effector's actual position is reported in
the **world frame**. You can't compare a base-frame point to a world-frame point directly —
they're in different coordinate systems. So:

- `des_pos_b` = target, in base frame ("30 cm in front of *me*").
- `combine_frame_transforms(base_pos_w, base_quat_w, des_pos_b)` = re-expresses that target
  in world coordinates ("...which is at world point X"). It takes the robot base's world
  position + orientation and uses them to transform the base-frame point into the world.
- `cur_pos_w` = where the end-effector actually is, in world.
- Now both are in world → subtract → squared distance.

Mental picture: "30 cm in front of me" means a different world spot depending on where I'm
standing and which way I'm facing. The transform does that "where am I standing/facing"
math so the two points are comparable.

### The slicing
- `command[:, :3]` — the first 3 numbers of the command are position (x, y, z). (The rest,
  `[3:7]`, would be the orientation quaternion — used by an orientation reward if you add one.)
- `root_state_w[:, :3]` = base position; `root_state_w[:, 3:7]` = base orientation quaternion.
- `body_state_w[:, body_ids[0], :3]` = the end-effector body's world position. `body_ids[0]`
  is the first (and here only) body you selected with `body_names=["ee_link"]`.

This returns squared distance per env. Weighted negative in the config, so bigger distance
= bigger penalty = the policy is pushed to shrink it. The coarse, long-range pull.

---

## 5. `position_command_error_tanh` — the precision bonus (with a BUG)

Same setup (fetch command, convert frames), but a different final calculation meant to give
a sharper signal when *close* to the target.

### ⚠️ The bug
```python
error = torch.norm(torch.square(cur_pos_w - des_pos_w), dim=1)   # WRONG
```
This squares the difference AND then takes the norm — effectively distorting the distance
(it ends up like a norm of squared components, not the actual distance). Compare to the
correct distance you want for tanh. **Fix it to:**
```python
error = torch.norm(cur_pos_w - des_pos_w, dim=1)                 # correct distance
```
`torch.norm` already computes "square each component, sum, square-root" — that IS the
Euclidean distance. Adding `torch.square` inside squares twice and warps the error fed to
tanh, quietly hurting the precision signal. (The non-tanh function above correctly uses
`torch.sum(torch.square(...))`; the tanh version should use a plain `torch.norm` of the
*raw* difference.)

### What the tanh line does
```python
return -torch.tanh(error / std)
```
- `error / std` — scales the distance by `std` (your config passed `std=0.1`). Smaller std
  = the function reacts to smaller distances = stricter "close."
- `torch.tanh(...)` — the tanh function rises from 0 toward 1 as its input grows, flattening
  out. So small error → near 0; larger error → toward 1.
- The leading `-` makes it a **penalty that shrinks as you get closer**: at the target,
  error≈0 → output≈0 (no penalty); far away → output≈−1 (max penalty in this term).

> Heads-up on sign vs. config: this function returns a NEGATIVE value, but your
> `RewardsCfg` gave this term a POSITIVE weight (+0.1). Negative-value × positive-weight =
> a negative contribution — i.e. it behaves as another (finer) penalty, not a bonus.
> Whether you want "fine penalty" or "fine bonus" is a design choice: some implementations
> write the tanh term to RETURN positive (e.g. `1 - tanh(...)`) and pair it with a positive
> weight to make a true bonus. Decide which you intend and make the sign/weight consistent.
> The important thing is that the *combination* of return-sign and weight gives the effect
> you want. Verify against the behavior you observe in training.

---

## 6. The imports (what each is for)

```python
from isaaclab.assets import Articulation, RigidObject   # asset types (for type hints)
from isaaclab.managers import SceneEntityCfg             # the asset/body selector
from isaaclab.utils.math import wrap_to_pi               # angle wrapping
from isaaclab.utils.math import (
    combine_frame_transforms,   # base-frame → world-frame conversion (used above)
    quat_error_magnitude,       # angular distance between two orientations (for ORIENTATION reward)
    quat_mul,                   # quaternion multiplication (orientation math)
)
```

Note you imported `quat_error_magnitude` and `quat_mul` but don't use them yet. Those are
exactly the tools you'd need for an **orientation-tracking reward** (the missing piece
flagged in the rewards guide). So this import list hints you were planning to add
orientation tracking — good. Until you write that function, those two imports are unused
(harmless, but a linter will flag them).

### Sample: orientation tracking (using those imports)
```python
def orientation_command_error(env, command_name, asset_cfg) -> torch.Tensor:
    """Penalize orientation error between the command and the end-effector."""
    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_quat_b = command[:, 3:7]                              # desired orientation (base)
    # convert desired orientation to world using the base orientation:
    des_quat_w = quat_mul(asset.data.root_state_w[:, 3:7], des_quat_b)
    cur_quat_w = asset.data.body_state_w[:, asset_cfg.body_ids[0], 3:7]  # ee orientation (world)
    return quat_error_magnitude(cur_quat_w, des_quat_w)       # angular distance
# (verify exact API in your version before relying on it)
```

---

## 7. Cheat sheet

- **This file = the math**; `RewardsCfg` = which/weight/params. `func=` links them.
- **Every reward returns a `(num_envs,)` tensor** — one number per parallel env (GPU
  parallel; that's why it's tensor ops, not loops).
- **`env.scene[name]`** fetches an asset; **`env.command_manager.get_command(name)`** gets
  the current goal.
- **`[:, :3]`** = position; **`[:, 3:7]`** = orientation quaternion (of a 7-num pose).
- **Frame transform** (`combine_frame_transforms`) converts the base-frame command into
  world coords so it's comparable to the world-frame end-effector position.
- **`torch.norm(diff, dim=1)`** = Euclidean distance (already squares+sums+roots). Don't
  also `torch.square` inside it — that's the bug.
- **tanh term** = `-tanh(error/std)`: ~0 at target, toward −1 far away; `std` sets how
  tight "close" is. Make return-sign × config-weight produce the effect you intend.
- **`quat_error_magnitude` / `quat_mul`** = orientation-reward tools (imported, not yet used).

---

## 8. Fix list / verify for YOUR file

1. **Fix the tanh error line**: `torch.norm(torch.square(...))` →
   `torch.norm(cur_pos_w - des_pos_w, dim=1)`.
2. **Decide tanh sign vs. weight**: confirm whether you want a fine *penalty* (current:
   negative return × positive weight) or a true *bonus* (return positive, e.g.
   `1 - tanh(...)`, × positive weight). Make it intentional.
3. **Unused imports** `quat_error_magnitude`, `quat_mul` — either add the orientation
   reward (§6) or remove them to keep things clean.
4. **Verify** `combine_frame_transforms`, `quat_mul`, `quat_error_magnitude` signatures in
   your Isaac Lab version (`inspect.signature`), and that `body_state_w` / `root_state_w`
   are the correct data fields in your version (some versions split these differently).
5. **`body_ids[0]`** assumes exactly one body selected via `body_names=["ee_link"]` —
   correct for a single end-effector; just be aware if you ever select multiple.
```