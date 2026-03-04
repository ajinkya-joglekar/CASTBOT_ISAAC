# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

'''Updated config file ''' 
from __future__ import annotations

import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.sim import PhysxCfg

# Robot asset config (your CASTBOT_CFG now uses spawn.prim_path="/World/CASTBot").
# Adjust this import path to your project structure.
from isaaclab_assets.robots.castbot import CASTBOT_CFG
# Import rough terrain config
from isaaclab.terrains import TerrainImporterCfg,TerrainGeneratorCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG  # isort: skip
from isaaclab.terrains.height_field import HfRandomUniformTerrainCfg
# from isaaclab.terrains.config.  


# Waypoint markers (two types: marker0 = current target/red, marker1 = future/green)
from .waypoint import WAYPOINT_CFG
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg


# Optional contact sensor to avoid crashing when needed
from isaaclab.sensors import ContactSensor, ContactSensorCfg


import logging
import inspect

# Set up logging to console
logger = logging.getLogger(__name__)

@configclass #Decorator over the dataclass
class CastbotRlEnvCfg(DirectRLEnvCfg):
    """Config for skid-steer CASTBot path-following.
    DirectRLEnvCfg is a @dataclass
    eg.
    @dataclass 
    class Animal:
        type: string
        num_legs: int 

    class Dog(Animal):
       breed: string

    dog =  Dog(breed="pug",num_legs=4,type="dog")

    This inheritance needs no __init__

    @configclass is similar wrapper over @dataclass so we pass this later to the CastbotEnv
    """
    print("*********Invoking RL CONFIG BASE for castbot")
    # Actions: [v_left, v_right] in rad/s
    decimation = 8
    episode_length_s = 25.0
    action_space = 2
    observation_space = 8
    state_space = 0

    # Physics/render
    sim: SimulationCfg = SimulationCfg(dt=0.005, render_interval=decimation,
    physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
            ),
    physx=PhysxCfg(
            # CRITICAL: Increase these two for rough terrain + multi-robot
            gpu_max_rigid_contact_count=2**23,  # Increase to 8M+
            gpu_max_rigid_patch_count=2**16,    # Increase to 65k+
            
            # Keep these high for stability
            gpu_found_lost_pairs_capacity=2**21,
            gpu_found_lost_aggregate_pairs_capacity=2**21,
            gpu_total_aggregate_pairs_capacity=2**21,
        ),
    )
    # Robot per-env placement
    robot_cfg: ArticulationCfg = CASTBOT_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*", history_length=3, update_period=0.005, track_air_time=True
    )
    
    # Scene replication
    env_spacing = 10.0
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=10, env_spacing=env_spacing, replicate_physics=True)
    
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        num_envs=scene.num_envs, # OK because scene is defined above
        env_spacing=env_spacing,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    # Waypoint
    waypoint_cfg = WAYPOINT_CFG

    # Wheel DOF names (must match articulation DOF names)
    left_wheel_names = ["FL_Wheel", "BL_Wheel"]
    right_wheel_names = ["FR_Wheel", "BR_Wheel"]
    center_joint_names = ["Front_Center", "Back_Center"]

    ''' We can also add other config parameters here like, max wheel rate, clamp on velocity or height of base etc.'''



@configclass #Decorator over the dataclass
class CastbotRlEnvCfgRough(CastbotRlEnvCfg):
    """Config for skid-steer CASTBot path-following with rough terrain
    """
    print('USING RL ENV CONFIG ROUGH')
    # Terrain description
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=ROUGH_TERRAINS_CFG.replace(curriculum=True),
        max_init_terrain_level=2,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
        ),
        debug_vis=False,
    )


@configclass #Decorator over the dataclass
class CastbotRlEnvCfgUneven(CastbotRlEnvCfg):
    """Config for skid-steer CASTBot path-following with rough terrain
    """
    print('USING RL ENV CONFIG UNEVEN')

    SIMPLE_ROUGH_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    num_rows=5,
    num_cols=5,
    sub_terrains={
        "mild_bumps": HfRandomUniformTerrainCfg(
            proportion=1.0,
            noise_range=(0.02, 0.05), # 2cm to 5cm undulations
            noise_step=0.01,
        )
        },
    )

    # Terrain description
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=SIMPLE_ROUGH_CFG,
        vertical_offset=0.005,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
        ),
        debug_vis=False,
    )

    # Robot per-env placement
    # robot_cfg: ArticulationCfg = CASTBOT_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    # Scene replication
    # env_spacing = 10.0
    # scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=10, env_spacing=env_spacing, replicate_physics=True)

    # # Waypoint
    # waypoint_cfg = WAYPOINT_CFG

    # # Wheel DOF names (must match articulation DOF names)
    # left_wheel_names = ["FL_Wheel", "BL_Wheel"]
    # right_wheel_names = ["FR_Wheel", "BR_Wheel"]
    # center_joint_names = ["Front_Center", "Back_Center"]

    ''' We can also add other config parameters here like, max wheel rate, clamp on velocity or height of base etc.'''
