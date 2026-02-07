"""Configuration for the CASTBot robot (6 wheel joints).
Actuators are torque-producing DC motors commanded by angular rate (rad/s).
"""

from isaaclab.actuators import DCMotorCfg,ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
import isaaclab.sim as sim_utils

# from isaaclab.actuators import ImplicitActuatorCfg

# EDIT: set the path to your CASTBot USD currently keeping it to be hardcoded for demonstration
USD_PATH = r"C:\\ISAAC_research\\CASTBOT\\CASTBot_USD_v2\\CASTBot_In_Env.usd"

# WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../"))


# Joint names for the six wheels (edit if your USD uses different names)
LEFT_WHEELS  = ["FL_Wheel", "BL_Wheel"]
RIGHT_WHEELS = ["FR_Wheel", "BR_Wheel"]
STEER_JOINTS = ["Front_Center", "Back_Center"]

# # Motor/actuator tuning (these are placeholders—tune to your hardware/scene)
# MAX_TORQUE = 20.0        # Nm per wheel
# VEL_LIMIT = 100.0        # rad/s clamp
# GEAR_RATIO = 1.0         # unitless gear ratio
# DAMPING = 10000            # extra joint damping in the motor model (stability)
# FRICTION = 0.0           # viscous friction term in the motor model

# DC motor tuning for wheels (start conservative)
MAX_TORQUE   = 25.0      # Nm per wheel
VEL_LIMIT    = 50.0      # rad/s
GEAR_RATIO   = 1.0
DAMPING  = 0.5       # Nm*s/rad (motor model)
FRICTION = 0.05      # viscous friction

CASTBOT_CFG = ArticulationCfg(
    # Spawn from USD
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=100.0,
            max_angular_velocity=100.0,
            max_depenetration_velocity=5.0,
            enable_gyroscopic_forces=True,
            disable_gravity=False,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=1,
            sleep_threshold=0.005,
            stabilization_threshold=0.001,
        ),
    ),

    # Initial pose/state
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.01),
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={
            "FL_Wheel": 0.0,
            "FR_Wheel": 0.0,
            "BL_Wheel": 0.0,
            "BR_Wheel": 0.0,
            "Back_Center": 0.25,
            "Front_Center": -0.25,
        },
        joint_vel={
            "FL_Wheel": 0.0,
            "FR_Wheel": 0.0,
            "BL_Wheel": 0.0,
            "BR_Wheel": 0.0,
            "Back_Center": 0.0,
            "Front_Center": 0.0,
        },
    ),

    # Actuators: DC motors commanded by angular rate (velocity),
    # producing torque/effort to track the commanded speed.
    actuators={
        "drive": ImplicitActuatorCfg(
            joint_names_expr=["FL_Wheel", "BL_Wheel", "FR_Wheel", "BR_Wheel"],
            effort_limit=40000.0,
            velocity_limit=10.0,
            stiffness=1000.0,
            damping=DAMPING,
        ),
        },
        # "right_wheels": ImplicitActuatorCfg(
        #     joint_names_expr=RIGHT_WHEELS,
        #     effort_limit=40000.0,
        #     velocity_limit=10.0,
        #     stiffness=1000.0,
        #     damping=DAMPING,
        # ),
        # "left_wheels": DCMotorCfg(
        #     joint_names_expr=LEFT_WHEELS,
        #     control_type="velocity",      # command units: rad/s
        #     max_torque=MAX_TORQUE,        # Nm clamp (torque produced by the motor)
        #     velocity_limit=VEL_LIMIT,     # rad/s clamp
        #     gear_ratio=GEAR_RATIO,
        #     damping=DAMPING,              # additional damping for stability
        #     viscous_friction=FRICTION,    # optional viscous friction
        # ),
        # "right_wheels": DCMotorCfg(
        #     joint_names_expr=RIGHT_WHEELS,
        #     control_type="velocity",
        #     max_torque=MAX_TORQUE,
        #     velocity_limit=VEL_LIMIT,
        #     gear_ratio=GEAR_RATIO,
        #     damping=DAMPING,
        #     viscous_friction=FRICTION,
        # ),
    # },

    # Keep a margin to joint limits (0..1). <1 helps training stability.
    soft_joint_pos_limit_factor=0.9,
)

"""Usage notes:
- Ensure the joint names match your USD exactly; edit LEFT_WHEELS/RIGHT_WHEELS if needed.
- control_type='velocity' means actions are angular rates (rad/s); the DC motor model
  applies torques to achieve those rates, i.e., “force mode that takes angular rate”.
- Tune MAX_TORQUE, VEL_LIMIT, DAMPING, and FRICTION to your robot and scene.
- If your USD robot is not the default prim inside the file, set UsdFileCfg.prim_path accordingly.
"""