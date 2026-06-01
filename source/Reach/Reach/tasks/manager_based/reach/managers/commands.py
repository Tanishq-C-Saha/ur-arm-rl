# commands for reach task 

from isaaclab.managers import CommandTermCfg as CommandTerm
from isaaclab.utils import configclass
import math
from isaaclab.envs import mdp as env_mdp


@configclass 
class CommandsCfg: 
    """Command configuration for the MDP."""
    
    ee_pose = env_mdp.UniformPoseCommandCfg(
        asset_name = "robot",
        body_name = "ee_link",
        resampling_time_range = (6.0 , 6.0),
        debug_vis = True,
        #ranges of the poses that can be commanded 
        ranges = env_mdp.UniformPoseCommandCfg.Ranges(
            pos_x = (0.35 , 0.65),
            pos_y = (-0.2 , 0.2),
            pos_z = (0.15, 0.5),
            roll = (0.0 , 0.0),
            pitch = ( math.pi/2, math.pi/2),
            yaw = (-math.pi , math.pi),
        ),
    )


