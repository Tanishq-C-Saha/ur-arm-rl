# Registration (`__init__.py`) in Isaac Lab — A Reference Guide (Reach Task)

A beginner-friendly reference for the file that **registers** your task with the system.
This is the gate between "I wrote a bunch of config files" and "Isaac Lab can actually
find, list, and run my task by name." Covers what `gym.register` does, every field, the
entry-point strings, why there are two registrations, and how this connects to
`list_envs.py` and `train.py`.

---

## 1. What this file does (the big idea)

You've written all the managers and the env config — but Isaac Lab doesn't *know they
exist* yet. Nothing scans your folders looking for tasks. You have to **announce** your
task to the system, by name, with a recipe for how to build it. That announcement is
**registration**, and it's what this file does.

After this file runs, you can refer to your task anywhere just by its string id
(`"Template-Reach-v0"`) — in `list_envs.py`, in `train.py --task=...`, in
`play.py --task=...`. The id becomes the handle for the whole task.

> Analogy: you built a dish (the configs). Registration is putting it on the **menu** with
> a name and the recipe, so anyone can order it by name without knowing the kitchen.

This uses **Gymnasium** (`gym`), the standard RL environment interface. `gym.register`
adds your task to Gymnasium's global registry of known environments.

---

## 2. Where this file lives and how it gets run

This is an `__init__.py` — the file Python runs automatically when its package is
imported. It typically sits in your task's package, e.g.:

```
source/Reach/Reach/tasks/manager_based/reach/__init__.py   ← THIS FILE
                                              ├── reach_env_cfg.py   (ReachEnvCfg)
                                              ├── managers...        (the manager files)
                                              └── agents/            (skrl_ppo_cfg.yaml)
```

Because it's `__init__.py`, simply importing the package triggers the `gym.register`
calls. That's why scripts do `import Reach.tasks  # noqa: F401` (you saw that exact line in
`play.py`) — importing the package runs this file, which registers the tasks, which makes
them show up. The `# noqa: F401` just tells linters "yes, this import looks unused, but it
has a side effect (registration), leave it alone."

---

## 3. `gym.register` field by field

```python
gym.register(
    id="Template-Reach-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:ReachEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)
```

### `id="Template-Reach-v0"`
The **public name** of your task — the string you pass to `--task`. The `-v0` is a version
suffix (Gymnasium convention; bump to `-v1` if you make breaking changes later). This is
the name that will appear in `list_envs.py`.

### `entry_point="isaaclab.envs:ManagerBasedRLEnv"`
**Which environment CLASS to build.** The `module:Class` format means "in module
`isaaclab.envs`, use the class `ManagerBasedRLEnv`." Because you chose the Manager-based
workflow, the engine is Isaac Lab's generic `ManagerBasedRLEnv` — it reads your managers
and runs the MDP loop. (A Direct-workflow task would point at its own custom env class
instead.) You saw this exact entry point in the `list_envs` output for every
manager-based task.

### `disable_env_checker=True`
Turns off Gymnasium's generic sanity checker. Isaac Lab envs are vectorized (thousands of
parallel envs) and don't fit the checker's assumptions, so it's disabled. Standard for
Isaac Lab — leave it True.

### `kwargs={...}` — the recipe pointers
These tell the engine WHERE to find your configs. They're the crucial links:

**`env_cfg_entry_point`** — points to your environment config class:
```python
f"{__name__}.reach_env_cfg:ReachEnvCfg"
```
`__name__` is this package's name (resolved automatically), so this reads as
"in `<this package>.reach_env_cfg`, use class `ReachEnvCfg`." This is the wire from the
registered name to all your managers (via the env config that instantiates them).

> The filename `reach_env_cfg` here MUST match your actual env config filename, and
> `ReachEnvCfg` must match the class name in it. Mismatch = the task registers but fails
> to load when you try to run it.

**`skrl_cfg_entry_point`** — points to the RL hyperparameter file:
```python
f"{agents.__name__}:skrl_ppo_cfg.yaml"
```
This finds `skrl_ppo_cfg.yaml` inside the `agents` package (imported at the top via
`from . import agents`). That YAML holds PPO's training settings (learning rate, rollout
length, network sizes, etc.) — separate from the env so you can tune training without
touching the task. The key name `skrl_cfg_entry_point` is what `train.py`/`play.py` look
up when `--algorithm PPO` (the default) is used.

---

## 4. Why TWO registrations? (`-v0` vs `-Play-v0`)

```python
id="Template-Reach-v0"        → env_cfg ... :ReachEnvCfg        (training)
id="Template-Reach-Play-v0"   → env_cfg ... :ReachEnvCfg_PLAY   (watching)
```

Two task names, pointing at your two env config classes:

- **`Template-Reach-v0`** → `ReachEnvCfg` — the full training setup (4096 envs, noise on if
  you enable it). Used by `train.py`.
- **`Template-Reach-Play-v0`** → `ReachEnvCfg_PLAY` — the lightweight viewing variant
  (1 env, corruption off) you built by subclassing. Used by `play.py` to watch a trained
  policy cleanly.

This is exactly the `-v0` / `-Play-v0` pairing you saw all over the `list_envs` output for
the built-in tasks. Everything else in the two registrations is identical — only the `id`
and the `env_cfg_entry_point` class differ. The skrl config is shared (same training
hyperparameters describe the agent in both).

---

## 5. The connection chain (how a name becomes a running task)

```
--task=Template-Reach-v0
        │
        ▼
gym.register id  "Template-Reach-v0"
        │  entry_point → ManagerBasedRLEnv   (the engine)
        │  env_cfg_entry_point → ReachEnvCfg  (your task definition)
        │        │
        │        └── instantiates all managers (actions, obs, rewards, ...)
        │                + the scene (spawns the UR robot)
        │
        └  skrl_cfg_entry_point → skrl_ppo_cfg.yaml  (how PPO trains)
```

So this small file is the hub: it binds **a name** to **an engine + your config + the
training settings**. Without it, your perfectly-written configs are invisible.

---

## 6. After this file: confirming registration

Once this `__init__.py` is in place and the package is imported by the scripts:

```bash
ipy scripts/list_envs.py          # should now list BOTH Template-Reach-v0
                                  # and Template-Reach-Play-v0
```

Seeing both names is the proof registration worked (the same way `Template-Cartpole-v0`
appeared for your cartpole project). Then:

```bash
ipy scripts/skrl/train.py --task=Template-Reach-v0 --headless
ipy scripts/skrl/play.py  --task=Template-Reach-Play-v0
```

---

## 7. Cheat sheet

- **Registration** = announcing your task to Gymnasium by name, with a build recipe.
- **`__init__.py`** = runs on import; that's why scripts do `import <pkg>.tasks  # noqa`.
- **`id`** = the public task name used with `--task` (the `-v0` is a version tag).
- **`entry_point`** = which env CLASS/engine (`ManagerBasedRLEnv` for manager-based).
- **`disable_env_checker=True`** = standard for Isaac Lab's vectorized envs.
- **`env_cfg_entry_point`** = `module:Class` path to your env config (ties in all managers).
- **`skrl_cfg_entry_point`** = path to the PPO hyperparameter YAML in `agents/`.
- **Two registrations** = `-v0` (train → `ReachEnvCfg`) and `-Play-v0`
  (watch → `ReachEnvCfg_PLAY`).

---

## 8. Verify against YOUR project

1. **`reach_env_cfg` filename** in the entry point must match your actual env config file
   name; **`ReachEnvCfg` / `ReachEnvCfg_PLAY`** must match the class names in it.
2. **`agents` package exists** with `skrl_ppo_cfg.yaml` inside it (the
   `from . import agents` at the top must resolve). Confirm the YAML filename matches.
3. **This `__init__.py` is in the package that gets imported** by the scripts (the
   `import <pkg>.tasks` line). If your task isn't appearing in `list_envs.py`, the package
   isn't being imported, or this file isn't in it.
4. **Project's `list_envs.py` search pattern** — recall the template's note: it may filter
   for ids starting with `"Template-"`. Your ids do start with `Template-`, so they'll
   show; if you rename them, update that filter too.
5. Confirm `Template-Reach-v0` is the id you actually want (vs. a cleaner name like
   `Isaac-Reach-UR-v0`) — purely your choice, just be consistent across commands.
```