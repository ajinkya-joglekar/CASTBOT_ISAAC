# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
'''Updated file for castbot'''
# castbot_rl_env.py
# Direct RL task for CASTBot (Isaac Lab).
# Actions (dim=4): [v_left, v_right, steer_front, steer_back]
#   - v_left / v_right: wheel angular-rate targets (rad/s)
#   - steer_front / steer_back: steering joint position targets (rad)

from __future__ import annotations

import gymnasium as gym
import torch
import torch
from collections.abc import Sequence
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.sensors import ContactSensor
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils import configclass
from .castbot_rl_env_cfg import CastbotRlEnvCfg, CastbotRlEnvCfgRough, CastbotRlEnvCfgUneven #CastbotRlEnvCfg,CastbotRlEnvCfgRough  # your cfg from castbot_rl_env_cfg.py
from math import pi

# Robot asset config (your CASTBOT_CFG now uses spawn.prim_path="/World/CASTBot").
# Adjust this import path to your project structure.
from isaaclab_assets.robots.castbot import CASTBOT_CFG

from isaaclab.terrains import TerrainImporter


# Waypoint markers (two types: marker0 = current target/red, marker1 = future/green)
from .waypoint import WAYPOINT_CFG
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

# Optional contact sensor to avoid crashing when needed
from isaaclab.sensors import ContactSensor, ContactSensorCfg



import logging
import inspect

class CastbotRlEnv(DirectRLEnv):
    """Skid-steer Direct RL environment for CASTBot with waypoint tracking."""
    cfg: CastbotRlEnvCfg | CastbotRlEnvCfgRough | CastbotRlEnvCfgUneven # WORK IN PROGRESS || Trouble with just invoking castbotrlenvcfg

    def __init__(self, cfg: CastbotRlEnvCfg | CastbotRlEnvCfgRough | CastbotRlEnvCfgUneven, render_mode: str | None = None, **kwargs):
        '''
        As we invoke the DirectRLEnv, it is our superclass for simulating parallel envs where following methods are overridden
        through dynamic dispatching.
        _setup_scene	Where you instantiate your robot and sensors.
        _pre_physics_step	Where you apply actions (e.g., set_joint_velocity_targets).
        _apply_action	Specifically for processing the action tensor into the simulation.
        _get_observations	Where you fill the self.obs_buf.
        _get_rewards	Where you calculate and fill self.reward_buf.
        _reset_idx	Crucial for skid-steer: resetting robot pose and clearing velocity buffers.
        '''    
        super().__init__(cfg, render_mode, **kwargs) 

        # Define joints for left right and center joints
        self._left_wheel_idx, _ = self.castbot.find_joints(self.cfg.left_wheel_names)
        self._right_wheel_idx, _ = self.castbot.find_joints(self.cfg.right_wheel_names)
        self._wheel_ids = torch.tensor(self._left_wheel_idx + self._right_wheel_idx) # This needs to be a torch tensor
        self._center_dof_idx, _ = self.castbot.find_joints(self.cfg.center_joint_names)

        # Skid-steer command/state buffers
        self._wheel_action = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32)
        self._left_cmd = torch.zeros((self.num_envs, 1), device=self.device, dtype=torch.float32)
        self._right_cmd = torch.zeros((self.num_envs, 1), device=self.device, dtype=torch.float32)

        # Action to hold the joint positions (Front center and back center)
        self._center_joint_action = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)


        # Task bookkeeping
        self._goal_reached = torch.zeros((self.num_envs), device=self.device, dtype=torch.int32)
        self.task_completed = torch.zeros((self.num_envs), device=self.device, dtype=torch.bool)
        self._num_goals = 10
        self._target_positions = torch.zeros((self.num_envs, self._num_goals, 2), device=self.device, dtype=torch.float32)
        self._markers_pos = torch.zeros((self.num_envs, self._num_goals, 3), device=self.device, dtype=torch.float32)
        self.env_spacing = self.cfg.env_spacing
        self.course_length_coefficient = 2.5
        self.course_width_coefficient = 2.0
        self.position_tolerance = 0.25
        self.goal_reached_bonus = 10.0
        self.position_progress_weight = 1.0
        self.heading_coefficient = 0.25
        self.heading_progress_weight = 0.05
        self._target_index = torch.zeros((self.num_envs), device=self.device, dtype=torch.int32)

        # Skid-steer kinematic parameters (can be moved into cfg if desired)
        self.track_width = getattr(self.cfg, "track_width", 0.5)    # meters
        self.wheel_radius = getattr(self.cfg, "wheel_radius", 0.05) # meters
        self.v_scale = getattr(self.cfg, "v_scale", 1.0)            # m/s per unit action
        self.w_scale = getattr(self.cfg, "w_scale", 1.0)            # rad/s yaw per unit action
        self.omega_max = getattr(self.cfg, "omega_max", 10.0) 

        # Wheel indices
        self._left_idx: list[int] = []
        self._right_idx: list[int] = []

        # Integrated wheel angle targets (implicit actuators)
        self._wheel_pos_targets: torch.Tensor | None = None

        # Waypoint state
        # self._num_goals = self.num_goals
        self._target_positions = torch.zeros((self.num_envs, self._num_goals, 2), device=self.device, dtype=torch.float32)
        self._target_index = torch.zeros((self.num_envs), device=self.device, dtype=torch.int32)
        self._position_error_vector = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)
        self._position_error = torch.zeros((self.num_envs), device=self.device, dtype=torch.float32)
        self._previous_position_error = torch.zeros_like(self._position_error)
        self.task_completed = torch.zeros((self.num_envs), device=self.device, dtype=torch.bool)

        # Markers and positions
        # self.waypoints: VisualizationMarkers | None = None
        self._markers_pos = torch.zeros((self.num_envs, self._num_goals, 3), device=self.device, dtype=torch.float32)

        # Contact sensor
        self._contact_sensor: ContactSensor | None = None

    # ------------------------------- Scene -------------------------------- #

    def _setup_scene(self):
        # Large ground plane
        # spawn_ground_plane(
        #     prim_path="/World/ground",
        #     cfg=GroundPlaneCfg(
        #         size=(500.0, 500.0),
        #         color=(0.2, 0.2, 0.2),
        #         physics_material=sim_utils.RigidBodyMaterialCfg(
        #             friction_combine_mode="multiply",
        #             restitution_combine_mode="multiply",
        #             static_friction=1.0,
        #             dynamic_friction=1.0,
        #             restitution=0.0,
        #         ),
        #     ),
        # )

        # Create rough terrain from cfg
        # self.terrain = TerrainImporter(self.cfg.terrain)
        # # Register with the scene
        # self.scene.terrains["terrain"] = self.terrain
        print(f"************ cfg.terrain {self.cfg.terrain}")
        #Logger to check what env is getting invoked
        print(f" num_envs={self.cfg.scene.num_envs}, env_spacing={self.cfg.scene.env_spacing}")
        # exit()

        # terrain_cfg = self.cfg.terrain.replace(num_envs=self.cfg.scene.num_envs,env_spacing=self.cfg.scene.env_spacing,)

        # self._terrain = terrain_cfg.class_type(terrain_cfg)
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)

        # Register terrain in the scene (recommended)
        # self.scene.terrains["terrain"] = self._terrain

        # Robot
        self.castbot = Articulation(self.cfg.robot_cfg)
        # self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.waypoints = VisualizationMarkers(self.cfg.waypoint_cfg)
        self.object_state = []
        

        # Scene
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations["castbot"] = self.castbot

        # Lighting
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    # ----------------------------- RL Loop -------------------------------- #

    def _pre_physics_step(self, actions: torch.Tensor) -> None:

        ''' TO DO: Try changing the action space to directly command left and right velocities?'''
        # Interpret actions as forward linear velocity (v) and yaw rate (w)
        v = actions[:, 0] * self.v_scale           # m/s
        w = actions[:, 1] * self.w_scale           # rad/s

        # Differential drive mapping: left/right linear velocities
        v_left = v - (w * self.track_width / 2.0)
        v_right = v + (w * self.track_width / 2.0)

        # Convert to wheel angular velocities (rad/s)
        omega_left = v_left / self.wheel_radius
        omega_right = v_right / self.wheel_radius

        # Clamp wheel speeds
        omega_left = torch.clamp(omega_left, -self.omega_max, self.omega_max)
        omega_right = torch.clamp(omega_right, -self.omega_max, self.omega_max)

        # print(f"Vel:{v} | Omega:{w} | Omega_left: {omega_left} | Omega_right: {omega_right}")

        # Store side-level commands for observations
        self._left_cmd = omega_left.unsqueeze(-1)
        self._right_cmd = omega_right.unsqueeze(-1)

        # print(omega_left.shape)

        # ### Testing hardcoded values for the controller
        # omega_test = torch.full((self.num_envs, 2), 1.0, device=self.device, dtype=torch.float32)
        # omega_left = omega_test[:, 0]
        # omega_right = omega_test[:, 1]


        # Build per-joint command vector: [FL, BL, FR, BR]
        self._wheel_action[:, 0] = omega_left
        self._wheel_action[:, 1] = omega_left
        self._wheel_action[:, 2] = -omega_right
        self._wheel_action[:, 3] = -omega_right

        ### Testing out constant hold position target for center joints
        self._center_joint_action[:,0] = -0.25 - 0.25
        self._center_joint_action[:,1] = 0.25 + 0.25 

    def _apply_action(self) -> None:
        self.castbot.set_joint_velocity_target(self._wheel_action, joint_ids=self._wheel_ids)
        self.castbot.set_joint_position_target(self._center_joint_action,joint_ids=self._center_dof_idx)
        # velocities =  self.castbot.data.default_joint_vel[self.castbot._ALL_INDICES].clone()
        # self.castbot.write_joint_state_to_sim(self._center_joint_action,0,env_ids=self.castbot._ALL_INDICES)

    def _get_observations(self) -> dict:
        current_target_positions = self._target_positions[self.castbot._ALL_INDICES, self._target_index]
        self._position_error_vector = current_target_positions - self.castbot.data.root_pos_w[:, :2]
        self._previous_position_error = getattr(self, "_position_error", torch.zeros_like(self._position_error_vector[:, 0]))
        self._position_error = torch.norm(self._position_error_vector, dim=-1)

        heading = self.castbot.data.heading_w
        target_heading_w = torch.atan2(
            current_target_positions[:, 1] - self.castbot.data.root_pos_w[:, 1],
            current_target_positions[:, 0] - self.castbot.data.root_pos_w[:, 0],
        )
        self.target_heading_error = torch.atan2(
            torch.sin(target_heading_w - heading),
            torch.cos(target_heading_w - heading),
        )

        obs = torch.cat(
            (
                self._position_error.unsqueeze(dim=1),
                torch.cos(self.target_heading_error).unsqueeze(dim=1),
                torch.sin(self.target_heading_error).unsqueeze(dim=1),
                self.castbot.data.root_lin_vel_b[:, 0].unsqueeze(dim=1),
                self.castbot.data.root_lin_vel_b[:, 1].unsqueeze(dim=1),
                self.castbot.data.root_ang_vel_w[:, 2].unsqueeze(dim=1),
                self._left_cmd,   # commanded left wheel angular velocity
                self._right_cmd,  # commanded right wheel angular velocity
            ),
            dim=-1,
        )

        if torch.any(obs.isnan()):
            raise ValueError("Observations cannot be NAN")
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        position_progress_rew = self._previous_position_error - self._position_error
        target_heading_rew = torch.exp(-torch.abs(self.target_heading_error) / self.heading_coefficient)

        goal_reached = self._position_error < self.position_tolerance
        self._target_index = self._target_index + goal_reached
        self.task_completed = self._target_index > (self._num_goals - 1)
        self._target_index = self._target_index % self._num_goals

        composite_reward = (
            position_progress_rew * self.position_progress_weight +
            target_heading_rew * self.heading_progress_weight +
            goal_reached * self.goal_reached_bonus
        )

        # Visualize the active waypoint marker per env
        one_hot_encoded = torch.nn.functional.one_hot(self._target_index.long(), num_classes=self._num_goals)
        marker_indices = one_hot_encoded.view(-1).tolist()
        self.waypoints.visualize(marker_indices=marker_indices)

        if torch.any(composite_reward.isnan()):
            raise ValueError("Rewards cannot be NAN")
        return composite_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        too_far = self._position_error > 3
        timeout = self.episode_length_buf > self.max_episode_length
        task_failed = too_far | timeout
        return task_failed, self.task_completed

    ''' Original code block for reset function
    # def _reset_idx(self, env_ids: Sequence[int] | None):
    #     # If the env_id sequence collection type is not passed
    #     if env_ids is None:
    #         env_ids = self.castbot._ALL_INDICES
    #     super()._reset_idx(env_ids)

    #     num_reset = len(env_ids)
    #     default_state = self.castbot.data.default_root_state[env_ids]
    #     castbot_pose = default_state[:, :7]
    #     castbot_velocities = default_state[:, 7:]
    #     joint_positions = self.castbot.data.default_joint_pos[env_ids]
    #     joint_velocities = self.castbot.data.default_joint_vel[env_ids]

    #     # Place robot near each env origin with some offset/randomization
    #     castbot_pose[:, :3] += self.scene.env_origins[env_ids]
    #     castbot_pose[:, 0] -= self.env_spacing / 2
    #     castbot_pose[:, 1] += 0.15 * torch.rand((num_reset), dtype=torch.float32, device=self.device) * self.course_width_coefficient

    #     # Random yaw initialization
    #     angles = torch.pi / 6.0 * torch.rand((num_reset), dtype=torch.float32, device=self.device) + torch.pi
    #     castbot_pose[:, 3] = torch.cos(angles * 0.5)
    #     castbot_pose[:, 6] = torch.sin(angles * 0.5)

    #     # Write initial state to sim
    #     self.castbot.write_root_pose_to_sim(castbot_pose, env_ids)
    #     self.castbot.write_root_velocity_to_sim(castbot_velocities, env_ids)
    #     self.castbot.write_joint_state_to_sim(joint_positions, joint_velocities, None, env_ids)

    #     # Initialize waypoints
    #     self._target_positions[env_ids, :, :] = 0.0
    #     self._markers_pos[env_ids, :, :] = 0.0
    #     spacing = 2 / self._num_goals
    #     target_positions = torch.arange(-0.8, 1.1, spacing, device=self.device) * self.env_spacing / self.course_length_coefficient
    #     self._target_positions[env_ids, :len(target_positions), 0] = target_positions
    #     self._target_positions[env_ids, :, 1] = torch.rand((num_reset, self._num_goals), dtype=torch.float32, device=self.device) + self.course_length_coefficient
    #     self._target_positions[env_ids, :] += self.scene.env_origins[env_ids, :2].unsqueeze(1)

    #     self._target_index[env_ids] = 0
    #     self._markers_pos[env_ids, :, :2] = self._target_positions[env_ids]
    #     visualize_pos = self._markers_pos.view(-1, 3)
    #     self.waypoints.visualize(translations=visualize_pos)

    #     # Initialize error buffers
    #     current_target_positions = self._target_positions[self.castbot._ALL_INDICES, self._target_index]
    #     self._position_error_vector = current_target_positions[:, :2] - self.castbot.data.root_pos_w[:, :2]
    #     self._position_error = torch.norm(self._position_error_vector, dim=-1)
    #     self._previous_position_error = self._position_error.clone()

    #     heading = self.castbot.data.heading_w[:]
    #     target_heading_w = torch.atan2(
    #         self._target_positions[:, 0, 1] - self.castbot.data.root_pos_w[:, 1],
    #         self._target_positions[:, 0, 0] - self.castbot.data.root_pos_w[:, 0],
    #     )
    #     self._heading_error = torch.atan2(torch.sin(target_heading_w - heading), torch.cos(target_heading_w - heading))
    #     self._previous_heading_error = self._heading_error.clone()
    '''

    def _terrain_height(self, xy: torch.Tensor) -> torch.Tensor:
        """Return terrain height (z) for given XY world positions.
        Handles different Isaac Lab versions by trying common sampler method names.
        Falls back to zeros if no terrain sampler exists.
        xy: [N, 2]
        """
        if hasattr(self, "_terrain") and self._terrain is not None:
            # Try common sampler methods
            if hasattr(self._terrain, "sample_height"):
                return self._terrain.sample_height(xy)
            if hasattr(self._terrain, "get_height"):
                return self._terrain.get_height(xy)
            if hasattr(self._terrain, "raycast_height"):
                return self._terrain.raycast_height(xy)
        # Flat fallback
        return torch.zeros((xy.shape[0],), device=self.device, dtype=torch.float32)

    def _reset_idx(self, env_ids: Sequence[int] | None):
        # Select envs to reset
        if env_ids is None:
            env_ids = self.castbot._ALL_INDICES
        super()._reset_idx(env_ids)

        num_reset = len(env_ids)
        default_state = self.castbot.data.default_root_state[env_ids]
        castbot_pose = default_state[:, :7].clone()       # [num_reset, 7] (pos + quat)
        castbot_velocities = default_state[:, 7:].clone() # [num_reset, 6] (lin + ang vel)
        joint_positions = self.castbot.data.default_joint_pos[env_ids]
        joint_velocities = self.castbot.data.default_joint_vel[env_ids]

        # 1) Place robot near each env origin (closer to future waypoints)
        castbot_pose[:, :3] += self.scene.env_origins[env_ids]
        # Slightly left of center along X, small Y jitter
        castbot_pose[:, 0] -= 0.25 * self.env_spacing
        castbot_pose[:, 1] += 0.1 * torch.rand((num_reset), device=self.device, dtype=torch.float32)

        # Yaw: face "forward" with optional small noise (adjust bias to pi if your asset faces -X)
        yaw_bias = getattr(self.cfg, "reset_yaw_bias", 0.0)
        yaw_noise = getattr(self.cfg, "reset_yaw_noise_range", 0.0)  # e.g., 0.1 for ±0.05 rad
        yaw = yaw_bias + (torch.rand((num_reset), device=self.device) - 0.5) * yaw_noise
        castbot_pose[:, 3] = torch.cos(yaw * 0.5)   # qw
        castbot_pose[:, 4:6] = 0.0                  # qx, qy (pure yaw)
        castbot_pose[:, 6] = torch.sin(yaw * 0.5)   # qz

        # Set Z from terrain height so robot sits just above ground
        robot_xy = castbot_pose[:, :2]                               # [num_reset, 2]
        ground_z = self._terrain_height(robot_xy)                    # [num_reset]
        base_clearance = getattr(self.cfg, "spawn_clearance_z", 0.02)  # 2 cm default
        castbot_pose[:, 2] = ground_z + base_clearance

        # 2) Write robot state to sim
        self.castbot.write_root_pose_to_sim(castbot_pose, env_ids)
        self.castbot.write_root_velocity_to_sim(castbot_velocities, env_ids)
        self.castbot.write_joint_state_to_sim(joint_positions, joint_velocities, None, env_ids)

        # 3) Build waypoints close to the robot, and set their Z to terrain height
        self._target_positions[env_ids, :, :] = 0.0
        self._markers_pos[env_ids, :, :] = 0.0

        # Close spacing parameters (override via cfg if desired)
        wp_spacing_x = getattr(self.cfg, "wp_spacing_x", 0.5)      # meters between waypoints
        wp_start_ahead = getattr(self.cfg, "wp_start_ahead", 1.0)  # first waypoint 1 m ahead
        wp_y_jitter = getattr(self.cfg, "wp_y_jitter", 0.2)        # ±0.1 m lateral jitter
        wp_z_offset_range = getattr(self.cfg, "wp_z_offset_range", 0.0)  # optional ±offset for raised/recessed markers

        # Compute per-env waypoints relative to robot spawn XY
        offsets_x = torch.arange(0, self._num_goals, device=self.device, dtype=torch.float32) * wp_spacing_x + wp_start_ahead
        target_x = castbot_pose[:, 0].unsqueeze(1) + offsets_x.unsqueeze(0)                                               # [num_reset, num_goals]
        target_y = castbot_pose[:, 1].unsqueeze(1) + (torch.rand((num_reset, self._num_goals), device=self.device) - 0.5) * wp_y_jitter

        self._target_positions[env_ids, :, 0] = target_x
        self._target_positions[env_ids, :, 1] = target_y

        # Sample terrain height for each waypoint and set marker Z
        wp_xy = self._target_positions[env_ids].reshape(-1, 2)   # [(num_reset * num_goals), 2]
        wp_z = self._terrain_height(wp_xy)                       # [(num_reset * num_goals)]
        if wp_z_offset_range > 0.0:
            wp_z = wp_z + (torch.rand_like(wp_z) - 0.5) * wp_z_offset_range

        self._markers_pos[env_ids, :, :2] = self._target_positions[env_ids]
        self._markers_pos[env_ids, :, 2] = wp_z.view(num_reset, self._num_goals)

        # Reset target index
        self._target_index[env_ids] = 0

        # Visualize markers at computed XYZ
        visualize_pos = self._markers_pos.view(-1, 3)
        self.waypoints.visualize(translations=visualize_pos)

        # 4) Initialize error buffers using the current targets
        current_target_positions = self._target_positions[self.castbot._ALL_INDICES, self._target_index]  # [num_envs, 2]
        self._position_error_vector = current_target_positions[:, :2] - self.castbot.data.root_pos_w[:, :2]
        self._position_error = torch.norm(self._position_error_vector, dim=-1)
        self._previous_position_error = self._position_error.clone()

        heading = self.castbot.data.heading_w[:]
        target_heading_w = torch.atan2(
            current_target_positions[:, 1] - self.castbot.data.root_pos_w[:, 1],
            current_target_positions[:, 0] - self.castbot.data.root_pos_w[:, 0],
        )
        self._heading_error = torch.atan2(torch.sin(target_heading_w - heading), torch.cos(target_heading_w - heading))
        self._previous_heading_error = self._heading_error.clone()