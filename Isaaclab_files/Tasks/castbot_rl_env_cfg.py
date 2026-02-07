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
from isaaclab.utils import configclass

# Robot asset config (your CASTBOT_CFG now uses spawn.prim_path="/World/CASTBot").
# Adjust this import path to your project structure.
from isaaclab_assets.robots.castbot import CASTBOT_CFG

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
    # Actions: [v_left, v_right] in rad/s
    decimation = 4
    episode_length_s = 20.0
    action_space = 2
    observation_space = 8
    state_space = 0

    # Physics/render
    sim: SimulationCfg = SimulationCfg(dt=1 / 60.0, render_interval=decimation)

    # Robot per-env placement
    robot_cfg: ArticulationCfg = CASTBOT_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    # Scene replication
    env_spacing = 10.0
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=10, env_spacing=env_spacing, replicate_physics=True)

    # Waypoint
    waypoint_cfg = WAYPOINT_CFG

    # Wheel DOF names (must match articulation DOF names)
    left_wheel_names = ["FL_Wheel", "BL_Wheel"]
    right_wheel_names = ["FR_Wheel", "BR_Wheel"]
    center_joint_names = ["Front_Center", "Back_Center"]

    ''' We can also add other config parameters here like, max wheel rate, clamp on velocity or height of base etc.'''
