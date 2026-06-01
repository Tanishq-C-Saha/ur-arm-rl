# curriculum for reach task 

from isaaclab.managers import CurriculumTermCfg as CurriculumTerm
from isaaclab.utils import configclass
from isaaclab.envs import mdp as env_mdp


@configclass
class CurriculumsCfg : 
    """Curriculum configuration for the MDP."""

    action_rate_1 = CurriculumTerm(
        func = env_mdp.modify_reward_weight,
        params = {
            "term_name" : "action_rate",
            "weight" : -0.005,
            "num_steps" : 4500,
        }
    )

    action_rate_2 = CurriculumTerm(
        func = env_mdp.modify_reward_weight,
        params = {
            "term_name" : "action_rate",
            "weight" : -0.01,
            "num_steps" : 9000,
        }
    )


    joint_vel_1 = CurriculumTerm(
        func = env_mdp.modify_reward_weight,
        params = {
            "term_name" : "joint_vel",
            "weight" : -0.005,
            "num_steps" : 4500,
        }
    )

    joint_vel_2 = CurriculumTerm(
        func = env_mdp.modify_reward_weight,
        params = {
            "term_name" : "joint_vel",
            "weight" : -0.01,
            "num_steps" : 9000,
        }
    )


