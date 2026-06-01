# observations for reach task

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.utils import configclass
from isaaclab.envs import mdp as env_mdp
from isaaclab.utils.noise import UniformNoiseCfg as Unoise



@configclass
class ObservationsCfg:
    """Observation configuration for the MDP."""

    
    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        joint_pos = ObsTerm(func=env_mdp.joint_pos_rel , noise = Unoise(n_min = -0.01 , n_max = 0.01))
        joint_vel = ObsTerm(func=env_mdp.joint_vel_rel , noise = Unoise(n_min = -0.01 , n_max = 0.01))
        pose_command = ObsTerm(func=env_mdp.generated_commands , params = {"command_name" : "ee_pose"})
        actions = ObsTerm(func=env_mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()
