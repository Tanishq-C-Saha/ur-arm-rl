# rewards for reach task

from isaaclab.managers import RewardTermCfg as RewardTerm
from isaaclab.utils import configclass
from isaaclab.envs import mdp as env_mdp
from isaaclab.managers import SceneEntityCfg
from .. import mdp


@configclass
class RewardsCfg : 
    '''Reward configuration for the MDP.'''
    
    # task terms
    end_effector_position_tracking = RewardTerm(
        func = mdp.position_command_error,
        weight = -0.2,
        params = {
            "asset_cfg" : SceneEntityCfg("robot", body_names=["ee_link"]),
            "command_name" : "ee_pose",
        }
    )

    end_effector_position_tracking_fine_grained = RewardTerm(
        func = mdp.position_command_error_tanh,
        weight = 0.1,
        params = {
            "asset_cfg" : SceneEntityCfg("robot", body_names=["ee_link"]),
            "command_name" : "ee_pose",
            "std" : 0.1,
        }
    )

    end_effector_orientation_tracking = RewardTerm(
        func=mdp.orientation_command_error,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["ee_link"]),
            "command_name": "ee_pose",
        },
    )


    # action penalty 
    action_rate = RewardTerm(
        func = env_mdp.action_rate_l2,
        weight = -0.0001,
    )

    joint_vel = RewardTerm(
        func = env_mdp.joint_vel_l2,
        weight = -0.0001,
        params = {
            "asset_cfg" : SceneEntityCfg("robot")
        }
    )
        