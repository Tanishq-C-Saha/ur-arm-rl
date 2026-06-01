# Reward Functions — Worked Tensor Example ("Watch the Numbers")

A companion to the `RewardFunctions_Reference` doc. Here we push **concrete numbers**
through `position_command_error` and `position_command_error_tanh`, printing the tensor
and its **shape** at every step, so you can *see* what the math is doing — including how
tanh behaves and why the bug matters.

We'll use **3 environments** (instead of 4096) so the tensors fit on screen. Everything
generalizes: just imagine 4096 rows instead of 3.

> Setup simplification: assume the robot base sits at the world origin with no rotation,
> so the **base frame = world frame** and the frame transform is the identity (we cover
> the non-trivial transform separately in §5). This lets us focus on the error/tanh math
> with clean numbers.

---

## 1. The starting tensors (shape `(num_envs, 3)`)

Three environments, each with a desired end-effector position (from the command) and a
current end-effector position (where the arm actually is). Position = 3 numbers (x, y, z).

```python
# desired target positions, one row per env        shape: (3, 3)
des_pos_w = tensor([[0.50,  0.00,  0.30],     # env 0: target
                    [0.60,  0.10,  0.40],     # env 1: target
                    [0.55,  0.00,  0.20]])    # env 2: target

# current end-effector positions, one row per env  shape: (3, 3)
cur_pos_w = tensor([[0.48,  0.02,  0.30],     # env 0: very close
                    [0.40, -0.05,  0.35],     # env 1: far off
                    [0.55,  0.00,  0.20]])    # env 2: bang on target
```

Read the rows: env 0 is nearly there, env 1 is way off, env 2 is perfect. Watch how the
math turns that into reward numbers.

---

## 2. `position_command_error` — step by step

### Step 1: the difference vector
```python
diff = cur_pos_w - des_pos_w        # shape stays (3, 3)
diff = tensor([[-0.02,  0.02,  0.00],     # env 0
               [-0.20, -0.15, -0.05],     # env 1
               [ 0.00,  0.00,  0.00]])    # env 2
```
Each row is "how wrong is this env, per axis." Shape unchanged: `(3, 3)`.

### Step 2: square each component
```python
sq = torch.square(diff)             # shape stays (3, 3)
sq = tensor([[0.0004, 0.0004, 0.0000],    # env 0
             [0.0400, 0.0225, 0.0025],    # env 1
             [0.0000, 0.0000, 0.0000]])   # env 2
```
Squaring does two things: makes everything positive (no negative errors cancelling) and
punishes big errors disproportionately (0.20 → 0.04). Still `(3, 3)`.

### Step 3: sum across axes (`dim=1`) — THE SHAPE CHANGE
```python
err = torch.sum(sq, dim=1)          # (3, 3) ──collapse the 3 columns──► (3,)
err = tensor([0.0008,  0.0650,  0.0000])
#              env 0    env 1    env 2
```
**This is the key shape change.** `dim=1` is the axis across the 3 position components;
summing it collapses each row of 3 numbers into 1 number. Result shape: `(3,)` — exactly
one reward value per environment, which is the contract every reward function must meet.

This value is **squared distance**. (The real distances are √0.0008 ≈ 0.028 m, √0.065 ≈
0.255 m, 0 m — but the function returns the squared version.)

### Step 4: the config applies the weight
Your `RewardsCfg` gave this term `weight = -0.2`. The manager multiplies:
```python
contribution = -0.2 * err
             = tensor([-0.00016, -0.01300,  0.00000])
#                        env 0     env 1     env 2
```
Env 1 (far off) gets the biggest penalty (−0.013); env 2 (perfect) gets 0. The negative
sign means "the further you are, the more this hurts" → the policy is pushed to shrink the
distance. 

---

## 3. `position_command_error_tanh` — step by step (CORRECTED version)

Same `diff` as before. Now the precision-focused path.

### Step 1: the actual distance (`torch.norm`)
```python
error = torch.norm(diff, dim=1)     # (3, 3) ──collapse──► (3,)
error = tensor([0.0283,  0.2550,  0.0000])
#                env 0    env 1    env 2
```
`torch.norm(..., dim=1)` computes √(x² + y² + z²) per row — the true Euclidean distance.
Note shape goes `(3,3) → (3,)` here, same collapse as the sum did. These are real meters:
env 0 is 2.8 cm off, env 1 is 25.5 cm off, env 2 is dead on.

### Step 2: scale by `std` (you passed `std = 0.1`)
```python
scaled = error / std                # shape stays (3,)
scaled = tensor([0.283,  2.550,  0.000])
```
Dividing by `std` sets the "ruler." With std = 0.1, an error of 0.1 m maps to 1.0 — right
in tanh's sensitive zone (see §4). Smaller std = stricter (the same distance maps to a
bigger number, saturating tanh sooner).

### Step 3: tanh, then negate
```python
t = torch.tanh(scaled)              # shape (3,)
t = tensor([0.2757,  0.9879,  0.0000])

result = -t                         # shape (3,)
result = tensor([-0.2757, -0.9879,  0.0000])
#                  env 0     env 1    env 2
```
At the target (env 2) → 0. Close (env 0) → small −0.28. Far (env 1) → nearly −1
(saturated). Shape stays `(3,)`.

---

## 4. WHY tanh? (the curve, and "finer gradient when small")

Here's the tanh penalty across a range of distances (std = 0.1), so you can see the shape:

| distance (m) | error/std | tanh  | −tanh (the penalty) |
|--------------|-----------|-------|----------------------|
| 0.00         | 0.0       | 0.000 | **0.000**            |
| 0.02         | 0.2       | 0.197 | −0.197               |
| 0.05         | 0.5       | 0.462 | −0.462               |
| 0.10         | 1.0       | 0.762 | −0.762               |
| 0.20         | 2.0       | 0.964 | −0.964               |
| 0.50         | 5.0       | 1.000 | −1.000 (maxed out)   |

A rough picture of the curve (penalty magnitude vs. distance):

```
penalty
 1.0 |                       ______________   ← saturates: far away, all
     |                 _____/                    distances look "equally bad"
 0.8 |             ___/
     |          __/
 0.5 |        _/
     |      _/   ← steepest here: small distance changes
 0.2 |    _/        produce big penalty changes (FINE gradient)
     |  _/
 0.0 |_/______________________________________ distance
     0   0.05  0.10  0.15  0.20  0.30 ...
```

The insight (this is the docstring's "finer gradient when the error is small"):

- **Near the target**, tanh is steep — slope ≈ 1. So a tiny improvement (say 0.03 m → 0.01
  m) changes the penalty noticeably. The policy gets a strong "keep going, you're getting
  warmer" signal exactly when it's close. That's what drives *precision*.
- **Far from the target**, tanh is flat — it saturates near −1. At 0.3 m vs 0.5 m vs 1.0 m,
  the penalty is basically the same (−1). So this term gives almost no directional signal
  when far away.

That's why you pair it with `position_command_error` (the squared-distance term): the
squared term provides the strong **long-range pull** (it keeps growing with distance),
while the tanh term provides the **fine, near-target gradient** the squared term lacks.
Coarse pull + fine polish.

`std` shifts where "steep" lives: smaller std → the steep region is tighter to the target
(stricter precision); larger std → more forgiving.

---

## 5. The bug, in numbers (why it quietly hurts)

The buggy line was:
```python
error = torch.norm(torch.square(diff), dim=1)    # squares, THEN norms
```

Run env 0 through both to see the damage:

```python
diff[0]            = [-0.02, 0.02, 0.00]

# CORRECT:  norm of the raw diff
correct = sqrt((-0.02)^2 + 0.02^2 + 0^2)
        = sqrt(0.0008) = 0.0283      # real distance: 2.8 cm

# BUGGY:    square first, then norm of the squares
squares = [0.0004, 0.0004, 0.0000]
buggy   = sqrt(0.0004^2 + 0.0004^2 + 0^2)
        = sqrt(0.00000032) = 0.000566   # ~50x too small!
```

Now feed each into tanh (std = 0.1):

| env | correct dist | correct −tanh | buggy "dist" | buggy −tanh |
|-----|--------------|---------------|--------------|-------------|
| 0   | 0.0283       | **−0.276**    | 0.000566     | **−0.0057** |
| 1   | 0.2550       | **−0.988**    | 0.0459       | **−0.430**  |

See the problem: the buggy version makes every error look far smaller than it really is, so
tanh barely activates. Env 0's precision penalty collapses from −0.276 to −0.006 — the
"get precisely on target" signal nearly vanishes. The code still runs, no crash — it just
trains worse, in a way that's hard to notice. That's exactly why silent math bugs are
dangerous, and why seeing the numbers is worth it.

---

## 6. The frame transform, in numbers (§ the part we simplified away)

We assumed base = world above. Here's what `combine_frame_transforms` actually does when
the robot base is NOT at the origin. Take a **translation-only** example (base not rotated):

```python
# robot base sits at world position (1.0, 2.0, 0.0), no rotation
base_pos_w  = [1.0, 2.0, 0.0]

# command says: target is 0.5 m in front, 0.3 m up — IN THE BASE FRAME
des_pos_b   = [0.50, 0.00, 0.30]

# combine_frame_transforms re-expresses that in WORLD coords.
# with no rotation, it's just base_pos + des_pos_b:
des_pos_w   = [1.0+0.50, 2.0+0.00, 0.0+0.30] = [1.50, 2.00, 0.30]
```

So "0.5 m in front of me" becomes world point (1.50, 2.00, 0.30) because the robot is
standing at (1.0, 2.0, 0.0). If the base were also **rotated**, the transform would rotate
the `[0.50, 0.00, 0.30]` vector by the base orientation quaternion before adding — so
"in front of me" points wherever the robot is facing. That rotation is why the function
needs the base's orientation quaternion (`root_state_w[:, 3:7]`), not just its position.

This is the step that makes the base-frame command comparable to the world-frame
end-effector position — without it, you'd be subtracting points in two different coordinate
systems, which is meaningless.

---

## 7. Shape journey at a glance

```
command[:, :3]          (num_envs, 3)     desired position, base frame
   │ combine_frame_transforms
   ▼
des_pos_w               (num_envs, 3)     desired position, world frame
cur_pos_w               (num_envs, 3)     current ee position, world frame
   │ subtract
   ▼
diff                    (num_envs, 3)     per-axis error
   │
   ├─ square → sum(dim=1)  ─────────────► (num_envs,)   squared distance   [position_command_error]
   │
   └─ norm(dim=1) → /std → tanh → negate ► (num_envs,)   tanh penalty       [..._tanh, corrected]
```

The recurring move: start with `(num_envs, 3)` spatial data, collapse the `3` axis with a
`dim=1` reduction (`sum` or `norm`) to land at `(num_envs,)` — one number per environment,
which is what every reward function must return.

---

## 8. Try it yourself

Paste this into a quick script (no Isaac Sim needed — pure PyTorch) to watch it live:

```python
import torch

des = torch.tensor([[0.50, 0.00, 0.30],
                    [0.60, 0.10, 0.40],
                    [0.55, 0.00, 0.20]])
cur = torch.tensor([[0.48, 0.02, 0.30],
                    [0.40,-0.05, 0.35],
                    [0.55, 0.00, 0.20]])
std = 0.1

diff = cur - des
print("diff", diff, diff.shape)

# position_command_error
sq_err = torch.sum(torch.square(diff), dim=1)
print("squared-distance err", sq_err, sq_err.shape)
print("weighted (-0.2)", -0.2 * sq_err)

# position_command_error_tanh (corrected)
dist = torch.norm(diff, dim=1)
print("distance", dist, dist.shape)
print("-tanh(dist/std)", -torch.tanh(dist / std))

# the BUG, for contrast
buggy = torch.norm(torch.square(diff), dim=1)
print("buggy 'distance'", buggy)
print("buggy -tanh", -torch.tanh(buggy / std))
```

Change the `cur` numbers and re-run — move env 0 closer to its target and watch the tanh
penalty shrink toward 0. That hands-on fiddling builds the intuition faster than anything.
```