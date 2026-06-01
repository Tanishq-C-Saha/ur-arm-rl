# Environment Config in Isaac Lab — A Reference Guide (Reach Task)

A beginner-friendly reference for the **environment configuration** — the file that ties
every manager + the scene into one runnable task. Covers what `__post_init__` does, the
simulation timing knobs (`decimation`, `dt`, `episode_length_s`), how this relates to the
scene config, and — importantly — the **name-mismatch bugs** to fix in your version.

---

## 1. What this file is

If the manager files (commands, observations, rewards, etc.) are the individual *parts*,
this file is the **assembly line**. `ReachEnvCfg` instantiates every manager and the
scene, sets the global simulation timing, and hands the finished package to Isaac Lab to
run. It's the direct equivalent of the `CartpoleEnvCfg` you studied earlier.

Nothing new is *defined* here — it's all *wiring together* things defined elsewhere.

```
ReachEnvCfg  (the whole task)
├── scene        ← the physical world + robot   (ReachSceneCfg)
├── observations ← what the agent senses        (ObservationsCfg)
├── actions      ← what it controls             (ActionsCfg)
├── commands     ← the goal generator           (CommandsCfg)
├── events       ← reset / setup                (EventsCfg)
├── rewards      ← the scoring                  (RewardsCfg)
├── terminations ← when an episode ends         (TerminationsCfg)
├── curriculum   ← difficulty over time         (CurriculumCfg)
└── __post_init__← global timing / viewer settings
```

---

## 2. ⚠️ Name mismatches to fix FIRST (these will crash on import)

Your import block and the class names must match EXACTLY. Right now several don't —
Python will raise `ImportError` / `cannot import name ...`. Compare what you import vs.
what you actually named the classes in earlier files:

| You import here | What you named it earlier            | Fix                              |
|-----------------|--------------------------------------|----------------------------------|
| `CommandCfg`    | `CommandsCfg` (commands file)        | import + use `CommandsCfg`       |
| `EventCfg`      | `EventsCfg` (events file)            | import + use `EventsCfg`         |

Also check these (depending on your file layout):

- **`ReachSceneCfg`** — you import it from `.managers`, but a *scene* config usually lives
  in its own scene file, not in the managers module. Make sure `ReachSceneCfg` actually
  exists where you're importing it from. (You haven't shown me a scene file yet — see §6;
  this is the biggest missing piece.)
- **`from .managers import (...)`** — confirm all these classes really live in a
  `managers.py` (or `managers/` package) at this location. Your earlier files were
  separate; if they're separate modules, the import paths differ.

And use the corrected names consistently in the body too:

```python
commands: CommandsCfg = CommandsCfg()   # not CommandCfg
events:   EventsCfg   = EventsCfg()     # not EventCfg
```

> This is the same exact-name discipline that's bitten you throughout: a config is only
> connected if the names line up perfectly. Fix these before anything else.

---

## 3. Instantiating the managers

Each line like this:

```python
observations: ObservationsCfg = ObservationsCfg()
```

does two things: declares the field with its type (`: ObservationsCfg`) and creates an
instance (`= ObservationsCfg()`). That instance is what actually gets used at runtime.
Every manager you wrote gets one line here. If a manager isn't listed, it isn't part of
the task — so this list is the definitive "what's in my task" inventory.

Note your task includes a `commands` and `curriculum` manager (cartpole had neither) —
that's correct for a reach task, which needs goal generation and benefits from staged
difficulty.

---

## 4. The scene line (robots count + spacing)

```python
scene: ReachSceneCfg = ReachSceneCfg(num_envs=4096, env_spacing=2.0)
```

- `num_envs=4096` → train **4096 arms in parallel** (the massive parallelism that makes
  GPU training fast — same idea as cartpole's 4096).
- `env_spacing=2.0` → place each environment 2.0 meters apart so they don't physically
  overlap in the shared simulation world.

You can override `num_envs` from the command line at run time (`--num_envs 64`) for quick
debugging — the CLI value wins over this default.

---

## 5. `__post_init__` — the global settings (timing knobs)

`__post_init__` runs automatically right after the config is created. It's where the
*simulation-wide* settings live (things that aren't any single manager's job). Walking
yours:

### `self.decimation = 2`
**Decimation = how many physics steps happen per agent decision.** With `decimation=2`,
physics ticks twice for every one action the policy chooses. Why? Physics needs fine time
steps for stability, but the agent doesn't need to make a decision that often — so the
agent "decides" at a coarser rate while physics runs fine underneath. Saves computation
and is usually more stable for learning.

### `self.sim.dt = 1 / 60`
**dt = the physics time step**, here 1/60 second (60 physics ticks per simulated second).
Smaller dt = more accurate but slower physics.

### Relationship between them (worth internalizing)
- Physics step = `dt` = 1/60 s.
- Agent decision happens every `decimation` physics steps = every 2 × (1/60) = 1/30 s.
- So the **agent acts at 30 Hz** while **physics runs at 60 Hz**.

### `self.sim.render_interval = self.decimation`
How often the viewport redraws — tied to decimation so rendering aligns with agent steps.
Rendering every physics step would be wasteful.

### `self.episode_length_s = 5`
Each episode lasts **5 seconds** of simulated time before timing out (then the reset event
fires and a new episode begins). For a reach task with targets resampling every 4 s, this
gives the arm time to reach at least one target per episode. Worth sanity-checking this
against your command's `resampling_time_range` (you set 4.0 s) so episodes are long enough
to actually attempt the goal.

### `self.viewer.eye = (3.5, 3.5, 3.5)`
Pure cosmetics — where the camera sits when you watch in the GUI (x, y, z position looking
at the scene). Doesn't affect training at all.

---

## 6. The MISSING piece: the scene config

You reference `ReachSceneCfg`, but I haven't seen it defined. This is essential — it's the
physical world, and crucially it's **where your UR robot actually gets placed into the
scene.** It should look something like (adapt to your files):

```python
from isaaclab.scene import InteractiveSceneCfg
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from .ur_gripper import UR_GRIPPER_CFG    # your robot config

@configclass
class ReachSceneCfg(InteractiveSceneCfg):
    """Scene for the reach task."""

    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    # the UR robot — placed into each environment
    robot: ArticulationCfg = UR_GRIPPER_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )

    # a light so you can see
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.9, 0.9, 0.9)),
    )
```

Key detail: `prim_path="{ENV_REGEX_NS}/Robot"` — the `{ENV_REGEX_NS}` placeholder is what
makes the robot get cloned into *all* 4096 environments automatically. The `asset_name`
your managers refer to as `"robot"` must match the attribute name here (`robot`). This is
the wire connecting every manager's `"robot"` reference to the actual articulation.

---

## 7. How everything connects (the full picture)

```
ReachEnvCfg  ─ assembles ─►
   │
   ├── ReachSceneCfg ── places UR_GRIPPER_CFG as "robot" into 4096 envs
   │
   ├── CommandsCfg ── generates ee_pose targets (in "robot" base frame)
   │       │
   ├── ObservationsCfg ── feeds ee_pose + joint state to the policy
   │       │
   ├── ActionsCfg ── policy output drives "robot" joints
   │       │
   ├── RewardsCfg ── scores ee_link distance to ee_pose
   │       │
   ├── EventsCfg ── resets "robot" joints each episode (randomized)
   │       │
   ├── TerminationsCfg ── ends episode (timeout / out of bounds)
   │       │
   └── CurriculumCfg ── ramps shaping penalties after 4500 steps

   __post_init__ ── physics 60 Hz, agent 30 Hz, 5 s episodes
```

The string `"robot"` and the command name `"ee_pose"` are the threads stitching all the
separate files into one coherent task. Get those names consistent and the machine runs.

---

## 8. Cheat sheet

- **Env config** = the assembler; instantiates every manager + scene, sets global timing.
- **Each `name: Cfg = Cfg()` line** = one manager included in the task (the task inventory).
- **`num_envs`** = parallel environments (4096); **`env_spacing`** = meters between them.
- **`decimation`** = physics steps per agent decision (2 → agent at half the physics rate).
- **`sim.dt`** = physics time step (1/60 s → 60 Hz physics; agent acts at 30 Hz here).
- **`episode_length_s`** = seconds per episode before timeout/reset (5 s).
- **`viewer.eye`** = camera position for watching; cosmetic only.
- **Scene config** = the world + where your robot is placed; `{ENV_REGEX_NS}` clones it
  into all envs; its `robot` attribute name links to every manager's `"robot"` reference.

---

## 9. Fix list for YOUR file (in priority order)

1. **`CommandCfg` → `CommandsCfg`** (import + usage) — matches your commands file.
2. **`EventCfg` → `EventsCfg`** (import + usage) — matches your events file.
3. **Confirm `ReachSceneCfg` exists** and is imported from the right module (likely a
   scene file, not `.managers`). Define it if missing (§6) — without it nothing spawns.
4. **Confirm the `from .managers import (...)` path** actually contains all those classes;
   if your manager files are separate modules, adjust the imports accordingly.
5. **Confirm `ManagerBasedRLEnvCfg` includes a `commands` field** in your version (it
   should) so the commands manager is recognized.
6. Sanity-check `episode_length_s` (5 s) vs. command resampling (4 s) — fine as is, but be
   aware they interact.
```