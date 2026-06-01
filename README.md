# UR10 Reach — Deep RL with Isaac Lab

<!-- Replace the placeholders below with your own media once you have them.
     Suggested: training reward curve, a GIF of the robot reaching a target.
     Put files in docs/images/ and update the src= paths. -->
<!--
<p align="center">
  <img src="docs/images/demo.gif" alt="Robot arm reaching target" width="600"/>
</p>
-->

<p align="center">
  <img src="docs/images/learned_policy.png" alt="Learned Policy " width="500"/>
</p>

---

A deep RL project where a **UR10 arm with a Robotiq 2F-140 gripper** learns to
reach randomly sampled 3-D pose targets using **Proximal Policy Optimisation (PPO)**.

Training runs 4096 parallel environments in Isaac Sim using the
[Isaac Lab](https://github.com/isaac-sim/IsaacLab) framework and the
[skrl](https://skrl.readthedocs.io) RL library. The policy converges in roughly
**30 000 timesteps** (~a few minutes on a modern GPU) to reliably hitting the
commanded end-effector position and orientation.

Built on top of the Isaac Lab *Manager-based* task template as an external project —
the robot, rewards, and curriculum are all my own.

---

## What it does

The environment generates a random pose target (position + orientation) for the
robot's end-effector at the start of each episode. The agent receives joint
positions, joint velocities, the pose command, and its last action as observations,
and outputs joint-position targets for the 6 arm joints.

Reward shaping uses a combination of:
- **Squared L2 distance** to the target — pulls the arm from far away
- **Tanh-scaled distance** — gives a sharp gradient when the arm is close, pushing
  toward precision
- **Orientation error** — penalises misaligned end-effector orientation
- **Action-rate and joint-velocity penalties** with a two-stage curriculum ramp —
  trains the arm to move smoothly rather than jerkily

---

## Setup

### Requirements

| Dependency | Version |
|---|---|
| NVIDIA Isaac Sim (binary install) | 5.1 |
| Isaac Lab | 2.3.2 |
| skrl | 2.0.0 |
| Python | 3.11 (bundled) |
| PyTorch | bundled with Isaac Sim |

Isaac Sim must be the **binary** installation at `~/isaac-sim`.

I use two shell aliases — add these to your `~/.bashrc` or `~/.zshrc`:

```bash
alias ipy='~/isaac-sim/python.sh'
alias ipip='~/isaac-sim/python.sh -m pip'
```

### Install

```bash
git clone <repo-url>
cd Reach

# Install the task package into Isaac Sim's Python
ipip install -e source/Reach
```

### Robot asset

`UR_with_Gripper.usd` is **not included** in this repo (`.gitignore` blocks all
`.usd` files). Place it at the repo root:

```
Reach/
└── UR_with_Gripper.usd    ← put it here
```

Then open
[ur_gripper.py](source/Reach/Reach/tasks/manager_based/reach/ur_gripper.py)
and update **line 11** to your path:

```python
usd_path = f"/home/<your-username>/Reach/UR_with_Gripper.usd",
```

The table in the scene is fetched from NVIDIA's Nucleus server automatically —
no manual setup needed as long as Isaac Sim has a network connection.

---

## Train

```bash
ipy scripts/skrl/train.py \
    --task Template-Reach-v0 \
    --num_envs 4096 \
    --headless
```

> **Always use `--headless`** when training with many environments — the rendering
> window fights for GPU resources and causes hangs. See
> [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

Logs and checkpoints land in `logs/skrl/reach_ur10/<timestamp>/`.

Resume from a checkpoint:

```bash
ipy scripts/skrl/train.py \
    --task Template-Reach-v0 \
    --num_envs 4096 \
    --headless \
    --checkpoint logs/skrl/reach_ur10/<run>/checkpoints/best_agent.pt
```

Reduce `--num_envs` (e.g. `512`) for faster feedback loops or lower VRAM usage.

---

## Play / evaluate

```bash
ipy scripts/skrl/play.py \
    --task Template-Reach-Play-v0 \
    --num_envs 1 \
    --checkpoint logs/skrl/reach_ur10/<run>/checkpoints/best_agent.pt
```

Drop `--headless` to watch the robot in the viewport.

---

## Project layout

```
Reach/
├── scripts/skrl/
│   ├── train.py                  PPO training entry point
│   └── play.py                   Evaluation / rollout entry point
│
├── source/Reach/Reach/tasks/manager_based/reach/
│   ├── __init__.py               Task registration (Template-Reach-v0)
│   ├── reach_env_cfg.py          Environment config dataclass
│   ├── ur_gripper.py             Robot ArticulationCfg + USD path
│   ├── agents/skrl_ppo_cfg.yaml  PPO hyperparameters
│   │
│   ├── managers/                 Isaac Lab manager configs
│   │   ├── scenes.py             Robot, table, lights, ground
│   │   ├── observations.py       Joint pos/vel, pose command, last action
│   │   ├── actions.py            6-DOF joint-position action space
│   │   ├── commands.py           Random end-effector pose targets
│   │   ├── events.py             Episode reset (random joint-scale)
│   │   ├── rewards.py            Reward term configs
│   │   ├── terminations.py       Timeout termination
│   │   └── curriculums.py        Action-smoothness curriculum
│   │
│   └── mdp/
│       └── rewards.py            Custom reward functions (L2, tanh, orientation)
│
├── docs/
│   ├── images/                   Screenshots, GIFs for this README
│   └── TROUBLESHOOTING.md        Version-drift bugs and fixes (skrl 2.0, IsaacLab 2.3)
│
├── logs/                         Training runs  [gitignored]
├── outputs/                      Hydra outputs  [gitignored]
└── UR_with_Gripper.usd           Robot USD      [gitignored — provide separately]
```

---

## Current status

- **Reach task trains successfully** — converges reliably with 4096 envs in headless mode.
- **Smoothness tuning in progress** — the curriculum ramps action-rate and joint-velocity
  penalties to reduce jitter, still being dialled in.
- **Pick-and-place planned** — next step is adding a grasping phase.

---

## Known issues / version compatibility

Isaac Sim 5.1 + skrl 2.0 introduced several breaking changes from the template's
assumed versions. All fixes are already applied in this repo.
Full details in [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

---

## Credits

Task template from [Isaac Lab](https://github.com/isaac-sim/IsaacLab) —
*External project, Manager-based, skrl, PPO*.

```
Copyright (c) 2022-2025, The Isaac Lab Project Developers
Licensed under BSD 3-Clause
```

Original reward functions, robot config, curriculum, and managers are my own
and are licensed under MIT — see [LICENSE](LICENSE).
