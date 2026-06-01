# config classes for the reach task scene

from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from .. ur_gripper import UR_GRIPPER_CFG
import isaaclab.sim as sim_utils
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR


@configclass
class ReachSceneCfg(InteractiveSceneCfg):

    #ground plane 
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn = sim_utils.GroundPlaneCfg(),
        init_state = AssetBaseCfg.InitialStateCfg(
            pos = (0.0 , 0.0 , -1.05),
        )
    )

    #robot 
    robot : AssetBaseCfg = UR_GRIPPER_CFG.replace(
        prim_path = "{ENV_REGEX_NS}/Robot",
    )

    #lights
    dome_light : AssetBaseCfg = AssetBaseCfg(
        prim_path = "/World/DomeLight",
        spawn = sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=5000.0),
    )

    #table
    table : AssetBaseCfg = AssetBaseCfg(
        prim_path = "{ENV_REGEX_NS}/Table",
        spawn = sim_utils.UsdFileCfg(
            usd_path = f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd",
        ),
        init_state = AssetBaseCfg.InitialStateCfg(
            pos = (0.55, 0.0, 0.0),
            rot = (0.7071, 0.0, 0.0, 0.7071),
        ),
    )

    # plane 
    plane : AssetBaseCfg = AssetBaseCfg(
        prim_path = "/World/Groundplane",
        init_state = AssetBaseCfg.InitialStateCfg(
            pos = [0.0, 0.0, -1.05],),
            spawn = sim_utils.GroundPlaneCfg(),
    )

    




