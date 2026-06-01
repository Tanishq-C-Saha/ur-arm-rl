# actions for reach task

from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.utils import configclass
from isaaclab.envs import mdp as env_mdp





@configclass
class ActionsCfg:
    """Action configuration for the MDP."""
    
    arm_action : ActionTerm = env_mdp.JointPositionActionCfg(
        asset_name = "robot",
        joint_names = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
        scale = 1,
        use_default_offset = True,
        debug_vis = True,
    )


