# Troubleshooting / Version-Drift Notes

Bugs encountered building this project on **Isaac Sim 5.1 / Isaac Lab 2.3.2 / skrl 2.0.0**
and how each was fixed. Intended to save others debugging time on the same stack.

Each entry is **Problem → Cause → Fix**, with file references to where the fix lives in
this repo.

---

## 1. `AttributeError: 'PPO' object has no attribute 'set_running_mode'`

**File:** `scripts/skrl/play.py`

**Problem:**  
Running the play script crashed immediately with:
```
AttributeError: 'PPO' object has no attribute 'set_running_mode'
```

**Cause:**  
skrl 2.0 removed `agent.set_running_mode("eval")`. The Isaac Lab template was
written for an older skrl API.

**Fix:**  
Replace with the new method that also propagates to models:
```python
# OLD (skrl < 2.0)
runner.agent.set_running_mode("eval")

# NEW (skrl 2.0) — confirmed in play.py:210
runner.agent.enable_training_mode(enabled=False, apply_to_models=True)
```

---

## 2. `TypeError` on `agent.act()` — wrong number of arguments

**File:** `scripts/skrl/play.py`

**Problem:**  
The inference loop crashed on the `act()` call with a `TypeError` about unexpected
positional arguments.

**Cause:**  
skrl 2.0's PPO `act()` signature changed to accept observations and states as
**separate arguments** (to support asymmetric actor-critic), plus explicit
`timestep` and `timesteps` keyword arguments.

**Fix:**  
Pass `obs` twice (since this env has no separate state tensor) and supply the
required keyword arguments:
```python
# OLD (skrl < 2.0)
outputs = runner.agent.act(obs, timestep=0, timesteps=0)

# NEW (skrl 2.0) — confirmed in play.py:222
outputs = runner.agent.act(obs, obs, timestep=0, timesteps=0)
```

---

## 3. `ValueError` from `combine_frame_transforms` — too many values to unpack

**File:** `source/Reach/Reach/tasks/manager_based/reach/mdp/rewards.py`

**Problem:**  
Reward functions that used `combine_frame_transforms()` failed with:
```
ValueError: too many values to unpack (expected 1)
```
or the variable silently held a tuple instead of a position tensor, causing
downstream shape errors.

**Cause:**  
`isaaclab.utils.math.combine_frame_transforms()` now returns a **tuple**
`(pos_world, quat_world)`. Older code assigned the return value directly to a
single variable.

**Fix:**  
Unpack the return value explicitly:
```python
# OLD
des_pos_w = combine_frame_transforms(root_pos, root_quat, des_pos_b)

# NEW — confirmed in mdp/rewards.py:45 and :60
des_pos_w, _ = combine_frame_transforms(
    asset.data.root_state_w[:, :3],
    asset.data.root_state_w[:, 3:7],
    des_pos_b
)
```

---

## 4. `ImportError` — circular import in the managers package

**File:** `source/Reach/Reach/tasks/manager_based/reach/managers/rewards.py`

**Problem:**  
Importing the task failed with:
```
ImportError: cannot import name 'mdp' from 'Reach.tasks.manager_based.reach.managers'
```

**Cause:**  
`managers/rewards.py` originally used `from . import mdp`, which tells Python to
look for an `mdp` sub-module *inside* the `managers/` package. There is no such
module — `mdp/` lives one level up in `reach/`.

**Fix:**  
Change to a relative import that goes up one level:
```python
# OLD (looks inside managers/)
from . import mdp

# NEW (goes up to reach/, then imports mdp/) — confirmed in managers/rewards.py:7
from .. import mdp
```

---

## 5. skrl 2.0 YAML — `input: STATES` in policy network

**File:** `source/Reach/Reach/tasks/manager_based/reach/agents/skrl_ppo_cfg.yaml`

**Problem:**  
The policy (actor) network received no useful input — training failed to improve or
produced NaN rewards from the start.

**Cause:**  
The model instantiator key for the policy network's input changed from `STATES` to
`OBSERVATIONS` in skrl 2.0. With `input: STATES`, the policy received the wrong
(or empty) tensor.

**Fix:**  
```yaml
# OLD
models:
  policy:
    network:
      - name: net
        input: STATES   # wrong for skrl 2.0 policy

# NEW — confirmed in skrl_ppo_cfg.yaml (policy section)
models:
  policy:
    network:
      - name: net
        input: OBSERVATIONS
```

Note: The **value (critic)** network uses `input: STATES` — this is intentional
and correct for an asymmetric-critic setup.

### Related deprecations (may show warnings in skrl 2.0)

| Old field name | New field name |
|---|---|
| `lambda` | `gae_lambda` |
| `state_preprocessor` | `observation_preprocessor` |
| `state_preprocessor_kwargs` | `observation_preprocessor_kwargs` |

The current `skrl_ppo_cfg.yaml` still uses the old names for these fields. They
appear to be accepted (possibly with a deprecation warning) in skrl 2.0. If you
see warnings or unexpected behaviour, rename them to the new forms.

---

## 6. USD joint/body name mismatch

**File:** `source/Reach/Reach/tasks/manager_based/reach/ur_gripper.py`

**Problem:**  
Environment initialisation failed with errors about a joint not being found, or
the robot spawned in a strange pose.

**Cause:**  
The initial joint-state config used `shoulder_tilt_joint` — a name that does not
exist in the actual USD. The correct joint name from the UR10 USD is
`shoulder_lift_joint`.

**Lesson:** Always verify joint and body names against what the USD actually contains.
In Isaac Sim, open the USD in the Stage panel and expand the articulation tree to
read the exact names. The `robot.data.joint_names` tensor also prints them at
runtime.

**Fix:**  
Correct name in `ur_gripper.py` init state (confirmed — current code uses the
right name):
```python
init_state = ArticulationCfg.InitialStateCfg(
    joint_pos={
        "shoulder_lift_joint": -1.712,   # not shoulder_tilt_joint
        ...
    }
)
```

---

## 7. Table fails to load — Nucleus network issues

**File:** `source/Reach/Reach/tasks/manager_based/reach/managers/scenes.py`

**Problem:**  
Isaac Sim hung on startup or printed errors like `Could not resolve asset path`
for the table USD.

**Cause:**  
The table is loaded from NVIDIA's Nucleus asset server:
```python
usd_path = f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"
```
`ISAAC_NUCLEUS_DIR` resolves to a network path. If Isaac Sim cannot reach the
Nucleus server (no network, corporate firewall, or first-run cache miss) the fetch
hangs or fails.

**Fix / workaround:**
1. Make sure Isaac Sim is connected to the internet on first run so it can cache
   the asset.
2. If you cannot use Nucleus, replace the table with a local USD or a simpler
   `sim_utils.CuboidCfg` placeholder in `scenes.py`.

---

## 8. GPU hang / OOM when training with the rendering window open

**Problem:**  
Starting a training run with many environments (`--num_envs 4096`) without
`--headless` caused the simulation to hang, the GPU to become unresponsive, or the
process to be killed by the OOM killer.

**Cause:**  
The Isaac Sim rendering window consumes significant GPU memory and cycles. With
4096 parallel physics simulations, the GPU is already near capacity — adding
rendering on top pushes it over.

**Fix:**  
Always add `--headless` for training:
```bash
ipy scripts/skrl/train.py --task Template-Reach-v0 --num_envs 4096 --headless
```

For evaluation you can drop `--headless` and use a small `--num_envs 1` to watch
the policy run in the viewport without overloading the GPU.

---

## General debugging tips

- **Check joint names at runtime:** Add a `print(env.scene["robot"].data.joint_names)`
  call early in training to see exactly what names Isaac Lab resolved from the USD.
- **Check body names:** Similarly, `print(env.scene["robot"].data.body_names)` for
  end-effector links.
- **Reduce envs first:** Always debug new reward functions with `--num_envs 16` to
  get fast iteration before scaling up.
- **skrl version check:** `ipy -c "import skrl; print(skrl.__version__)"` — confirm
  you have 2.0.0 before reporting any of the above as still broken.
