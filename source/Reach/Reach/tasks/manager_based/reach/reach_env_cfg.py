# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from . managers import (
    ActionsCfg,
    CommandsCfg,
    CurriculumsCfg,
    EventsCfg,
    ObservationsCfg,
    RewardsCfg,
    ReachSceneCfg,
    TerminationsCfg,
)

from .ur_gripper import UR_GRIPPER_CFG


from . import mdp



##
# Environment configuration
##


@configclass
class ReachEnvCfg(ManagerBasedRLEnvCfg):

    # Scene settings
    #? how many robots and how far apart
    scene: ReachSceneCfg = ReachSceneCfg(num_envs=4096, env_spacing=2.0)
    
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()

    # MDP settings
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum : CurriculumsCfg = CurriculumsCfg()

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""
        # general settings
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 18

        # viewer settings
        self.viewer.eye = (3.5, 3.5, 3.5)

        # simulation settings
        self.sim.dt = 1 / 60
        

@configclass
class ReachEnvCfg_PLAY(ReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # override settings for play mode
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5
    
        #disable noise for play mode
        self.observations.policy.enable_corruption = False
    
    