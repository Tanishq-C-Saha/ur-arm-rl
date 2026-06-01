# events for reach task 


from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass
from isaaclab.envs import mdp as env_mdp


@configclass
class EventsCfg:
    """Event configuration for the MDP."""

    # reset robot pose at the beginning of each episode
    reset_robot_joints = EventTerm(
        func = env_mdp.reset_joints_by_scale,
        mode = "reset",
        params = {
            "position_range" : (0.75,1.25),
            "velocity_range" : (0.0 ,0.0),
        }
    )