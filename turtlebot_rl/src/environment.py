

import gymnasium as gym
from gymnasium import spaces
import pybullet as p
import pybullet_data
import numpy as np
import os

class TurtleBot3Env(gym.Env):
    def __init__(self):
        super(TurtleBot3Env, self).__init__()

        # 1. Define Action and Observation Space
        self.action_space = spaces.Discrete(5)
        # 24 LiDAR rays + 1 distance to goal + 1 angle to goal = 26 inputs
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(26,), dtype=np.float32)

        # 2. Physics Setup
        self.client = p.connect(p.GUI) 
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)

        # 3. Load Environment and Robot
        p.loadURDF("plane.urdf")
        self.create_arena()
        self.add_room_obstacles()
        # USE THE FULL PATH TO YOUR URDF
        urdf_path = os.path.expanduser("~/turtlebot3_ws/src/turtlebot3/turtlebot3_description/urdf/turtlebot3_burger.urdf")
        self.robot = p.loadURDF(urdf_path, [0, 0, 0.01]) # Assigned to self.robot!

        # 4. Goal Setup
        visual_shape_id = p.createVisualShape(shapeType=p.GEOM_SPHERE, radius=0.1, rgbaColor=[1, 0, 0, 1])
        self.goal_marker = p.createMultiBody(baseVisualShapeIndex=visual_shape_id, basePosition=[0, 0, 0])
        
        self.goal_x, self.goal_y = 2.0, 2.0
        self.prev_distance = 0

    def create_arena(self):
        # Creates thin walls for a 5x5m box
        wall_extents = [[0.05, 2.5, 0.1], [0.05, 2.5, 0.1], [2.5, 0.05, 0.1], [2.5, 0.05, 0.1]]
        wall_positions = [[2.5, 0, 0.1], [-2.5, 0, 0.1], [0, 2.5, 0.1], [0, -2.5, 0.1]]
        for pos, ext in zip(wall_positions, wall_extents):
            col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=ext)
            p.createMultiBody(0, col_id, basePosition=pos)

    def add_room_obstacles(self):
        # Define obstacle positions [x, y, z] and sizes [width, length, height]
        # These represent a simple room layout (e.g., a table and two pillars)
        obstacles = [
            {'pos': [1.0, 1.0, 0.25], 'size': [0.3, 0.3, 0.25]},  # Pillar 1
            {'pos': [-1.0, -1.0, 0.25], 'size': [0.3, 0.3, 0.25]}, # Pillar 2
            {'pos': [0.0, 1.5, 0.25], 'size': [0.8, 0.2, 0.25]},   # Long Bench
            {'pos': [-1.5, 0.5, 0.25], 'size': [0.2, 0.6, 0.25]}   # Side Wall Segment
        ]

        for obs in obstacles:
            # Create the physical 'hitbox'
            col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=obs['size'])
            # Create the visual 'look' (Gray color)
            vis_id = p.createVisualShape(p.GEOM_BOX, halfExtents=obs['size'], rgbaColor=[0.5, 0.5, 0.5, 1])
            # Spawn it into the world
            p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col_id, 
                          baseVisualShapeIndex=vis_id, basePosition=obs['pos'])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Reset robot position
        p.resetBasePositionAndOrientation(self.robot, [0, 0, 0.05], [0, 0, 0, 1])
        
        # Randomize Goal
        self.goal_x = np.random.uniform(-2, 2)
        self.goal_y = np.random.uniform(-2, 2)
        p.resetBasePositionAndOrientation(self.goal_marker, [self.goal_x, self.goal_y, 0.01], [0, 0, 0, 1])
        
        self.prev_distance = np.linalg.norm([self.goal_x, self.goal_y])
        return self._get_obs(), {}

    def step(self, action):
        # 1. Convert action to integer (safety for SB3)
        action = int(action)

        # 2. Map actions to speeds
        # 0: Forward, 1: Backward, 2: Left, 3: Right, 4: Stop
        speeds = {0: (5, 5), 1: (-5, -5), 2: (-3, 3), 3: (3, -3), 4: (0, 0)}
        l_speed, r_speed = speeds[action]

        # 3. Apply Motor Control
        p.setJointMotorControl2(self.robot, 1, p.VELOCITY_CONTROL, targetVelocity=l_speed)
        p.setJointMotorControl2(self.robot, 2, p.VELOCITY_CONTROL, targetVelocity=r_speed)
        p.stepSimulation()

        # 4. Get New Observations
        obs = self._get_obs()
        dist = obs[-2] # Distance to goal
        
        # --- REPLACE THE OLD COLLIDED LINE WITH THIS ---
        contacts = p.getContactPoints(self.robot)
        collided = False
        for contact in contacts:
            # contact[2] is the ID of the object hit. 0 is usually the floor.
            if contact[2] != 0: 
                collided = True
                break

        # 5. NEW REWARD LOGIC
        progress = self.prev_distance - dist
        terminated = False

        if action == 4: # Stop
            reward = -0.5 # Small penalty to discourage standing still
        else:
            # Increase multiplier to 15 to make progress more noticeable
            reward = progress * 15 

        # 6. Check Terminal States
        if collided:
            reward = -150 # Heavier penalty for hitting walls
            terminated = True
        elif dist < 0.2:
            reward = 500 # Much larger bonus for reaching the goal
            terminated = True

        self.prev_distance = dist
        return obs, reward, terminated, False, {}

    def _get_obs(self):
        # LiDAR Ray Casting
        pos, ori = p.getBasePositionAndOrientation(self.robot)
        ray_from = [pos[0], pos[1], pos[2] + 0.1]
        ray_to = []
        for i in range(24):
            angle = (2 * np.pi * i) / 24 + p.getEulerFromQuaternion(ori)[2]
            ray_to.append([pos[0] + np.cos(angle) * 3.5, pos[1] + np.sin(angle) * 3.5, pos[2] + 0.1])
        
        results = p.rayTestBatch([ray_from]*24, ray_to)
        lidar_readings = [res[2] * 3.5 for res in results]
        
        # Goal Information
        dist = np.linalg.norm([self.goal_x - pos[0], self.goal_y - pos[1]])
        goal_angle = np.arctan2(self.goal_y - pos[1], self.goal_x - pos[0]) - p.getEulerFromQuaternion(ori)[2]
        
        return np.append(lidar_readings, [dist, goal_angle]).astype(np.float32)
