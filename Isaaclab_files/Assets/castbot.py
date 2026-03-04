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
        pos=(0.0, 0.0, 0.35),
        # rot=(1.0, 0.0, 0.0, 0.0),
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

    # Adding new parameters based on the following logic for Pololu 25D 12V MP gearmotor with 34:1 gearbox and an added 4:1 or 8:1 stage.
    #     Assumptions (approximate, based on typical Pololu 25D 12V MP 34:1 data):

    #     Output (34:1) free speed ≈ 380 rpm → 39.79 rad/s
    #     Output (34:1) stall torque ≈ 0.90 N·m
    #     Stall current ≈ 5 A → R ≈ 12 V / 5 A = 2.4 Ω
    #     Motor electrical damping b_mot ≈ (Kt·Kv)/R ≈ 1/R ≈ 0.4167 N·m·s/rad (SI units)
    #     Extra stage efficiencies: 4:1 ≈ 0.90, 8:1 ≈ 0.85
    #     Effort limit set to 80 percent of total estimated stall torque
    #     Stiffness kept at 0 for velocity-style control
    #     Damping set to reflected electrical damping at the wheel: b_out ≈ b_mot × (total ratio)^2 × (extra-stage efficiency)
    #     Computed limits:

    #     With 4:1 after 34:1 (total ratio 136:1):
    #     velocity_limit ≈ 39.79/4 = 9.95 rad/s
    #     effort_limit ≈ 0.8 × (0.90 N·m × 4 × 0.90) = 2.59 N·m
    #     damping ≈ 0.4167 × (136^2) × 0.90 ≈ 6.94e3 N·m·s/rad → use 7000
    #     With 8:1 after 34:1 (total ratio 272:1):
    #     velocity_limit ≈ 39.79/8 = 4.97 rad/s
    #     effort_limit ≈ 0.8 × (0.90 N·m × 8 × 0.85) = 4.90 N·m
    #     damping ≈ 0.4167 × (272^2) × 0.85 ≈ 2.62e4 N·m·s/rad → use 26200 

    actuators={
        "drive": ImplicitActuatorCfg(
            joint_names_expr=["FL_Wheel", "BL_Wheel", "FR_Wheel", "BR_Wheel"],
            effort_limit=2.60,
            velocity_limit=9.95,
            stiffness=0.0,
            damping=7000.0,
        ),
        # "center":ImplicitActuatorCfg(
        #     joint_names_expr=["Front_Center", "Back_Center"],
        #     effort_limit=40000.0,
        #     velocity_limit=2.0,
        #     stiffness=1000.0,
        #     damping=100000.0,
        # ),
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