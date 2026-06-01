''' Configuration of the UR robotic arm '''

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg


UR_GRIPPER_CFG = ArticulationCfg(
 
    spawn = sim_utils.UsdFileCfg(
        # NOTE: update this path to match your local clone location.
        # The USD file is not tracked by git; see README.md > "Robot asset" for details.
        usd_path = f"/home/tanu/Reach/UR_with_Gripper.usd",
        activate_contact_sensors = False,
        rigid_props = sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled = True,
            max_linear_velocity = 1000.0,
            max_angular_velocity = 1000.0,
            max_depenetration_velocity = 5.0,
        ),
        articulation_props = sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions = True,
            solver_position_iteration_count = 8,
            solver_velocity_iteration_count = 0
        ),

    ),

    init_state = ArticulationCfg.InitialStateCfg(
        joint_pos = {
            "shoulder_pan_joint": 0.0,
            "shoulder_lift_joint": -1.712,
            "elbow_joint": 1.712,
            "wrist_1_joint": 0.0,
            "wrist_2_joint": 0.0,
            "wrist_3_joint": 0.0
        }
    ),


    actuators = {
        "arm" : ImplicitActuatorCfg(
            joint_names_expr = [".*"],
            effort_limit = 87.0,
            stiffness = 800.0,
            damping = 40.0,
        ),
        "gripper" : ImplicitActuatorCfg(
            joint_names_expr = ["finger_joint"],
            stiffness = 280.0,
            damping = 28.0,
        ),
    }

)