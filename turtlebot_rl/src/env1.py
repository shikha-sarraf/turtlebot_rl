import gymnasium as gym
from gymnasium import spaces
import pybullet as p
import pybullet_data
import numpy as np
import os

class TurtleBot3Env(gym.Env):
    def __init__(self):
        super(TurtleBot3Env, self).__init__()

        self.action_space = spaces.Discrete(4)  # 0=forward, 1=left, 2=right, 3=reverse
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(26,), dtype=np.float32
        )

        self.urdf_path = os.path.expanduser(
            "~/turtlebot3_ws/src/turtlebot3/turtlebot3_description/urdf/turtlebot3_burger.urdf"
        )
        if not os.path.exists(self.urdf_path):
            raise FileNotFoundError(f"URDF not found at: {self.urdf_path}")

        self.client = p.connect(p.GUI)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        self.robot = None
        self.goal_marker = None
        self.obstacle_ids = []
        self.wall_ids = []
        self.goal_x, self.goal_y = 0.8, 0.0
        self.prev_distance = 0.0
        self.step_count = 0
        self.MAX_STEPS = 1000
        self.stuck_steps = 0
        self.last_pos = [0, 0]

        self._build_world()

    def _build_world(self):
        p.resetSimulation()
        p.setGravity(0, 0, -9.8)
        p.loadURDF("plane.urdf")
        self.wall_ids = self._create_arena()
        self.obstacle_ids = self._add_poles()
        self.robot = p.loadURDF(self.urdf_path, [0, 0, 0.05])
        visual_shape_id = p.createVisualShape(
            shapeType=p.GEOM_SPHERE, radius=0.08, rgbaColor=[1, 0, 0, 1]
        )
        self.goal_marker = p.createMultiBody(
            baseVisualShapeIndex=visual_shape_id, basePosition=[0, 0, 0]
        )
        p.resetDebugVisualizerCamera(
            cameraDistance=7, cameraYaw=0,
            cameraPitch=-60, cameraTargetPosition=[0, 0, 0]
        )

    def _create_arena(self):
        ids = []
        wall_extents  = [[0.05, 2.5, 0.1], [0.05, 2.5, 0.1],
                         [2.5, 0.05, 0.1], [2.5, 0.05, 0.1]]
        wall_positions = [[2.5, 0, 0.1], [-2.5, 0, 0.1],
                          [0, 2.5, 0.1],  [0, -2.5, 0.1]]
        for pos, ext in zip(wall_positions, wall_extents):
            col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=ext)
            vis_id = p.createVisualShape(p.GEOM_BOX, halfExtents=ext,
                                         rgbaColor=[0.8, 0.8, 0.8, 1])
            body_id = p.createMultiBody(0, col_id, vis_id, basePosition=pos)
            ids.append(body_id)
        return ids

    def _add_poles(self):
        ids = []
        # Same positions as the furniture in the original environment
        pole_positions = [
            [-0.5,  2.0],   # was tableCoffeeGlass
            [-1.2,  0.3],   # was loungeDesignChair
            [ 1.0,  0.5],   # was desk
            [-1.0, -1.2],   # was bookcaseClosedDoors
            [ 1.5, -1.5],   # was pottedPlant
        ]
        pole_radius = 0.1
        pole_height = 0.5

        for px, py in pole_positions:
            col_id = p.createCollisionShape(
                p.GEOM_CYLINDER,
                radius=pole_radius,
                height=pole_height
            )
            vis_id = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=pole_radius,
                length=pole_height,
                rgbaColor=[0.4, 0.4, 0.9, 1]   # blue poles, easy to see
            )
            body_id = p.createMultiBody(
                0, col_id, vis_id,
                basePosition=[px, py, pole_height / 2]
            )
            ids.append(body_id)
        return ids

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.stuck_steps = 0
        self.last_pos = [0, 0]

        p.resetBasePositionAndOrientation(self.robot, [0, 0, 0.05], [0, 0, 0, 1])
        p.resetBaseVelocity(self.robot, [0, 0, 0], [0, 0, 0])

        # Random goal position, at least 0.5m from start
        while True:
            self.goal_x = np.random.uniform(-1.8, 1.8)
            self.goal_y = np.random.uniform(-1.8, 1.8)
            if np.linalg.norm([self.goal_x, self.goal_y]) > 0.5:
                break

        p.resetBasePositionAndOrientation(
            self.goal_marker, [self.goal_x, self.goal_y, 0.1], [0, 0, 0, 1]
        )
        self.prev_distance = np.linalg.norm([self.goal_x, self.goal_y])
        return self._get_obs(), {}

    def step(self, action):
        action = int(action)
        self.step_count += 1

        # 0=forward, 1=turn left, 2=turn right, 3=reverse
        speeds = {
            0: (10, 10),    # forward
            1: (-8, 8),     # turn left
            2: (8, -8),     # turn right
            3: (-6, -6),    # reverse
        }
        l_speed, r_speed = speeds[action]

        p.setJointMotorControl2(self.robot, 1, p.VELOCITY_CONTROL, targetVelocity=l_speed)
        p.setJointMotorControl2(self.robot, 2, p.VELOCITY_CONTROL, targetVelocity=r_speed)
        for _ in range(4):
            p.stepSimulation()

        obs = self._get_obs()
        dist = obs[-2]

        # Stuck detection
        pos, _ = p.getBasePositionAndOrientation(self.robot)
        moved = ((pos[0] - self.last_pos[0])**2 + (pos[1] - self.last_pos[1])**2) ** 0.5
        lin_vel, ang_vel = p.getBaseVelocity(self.robot)
        is_spinning = abs(ang_vel[2]) > 0.1
        if moved < 0.01 and not is_spinning:
            self.stuck_steps += 1
        else:
            self.stuck_steps = 0
            self.last_pos = [pos[0], pos[1]]

        # Collision detection
        valid_bodies = set(self.wall_ids + self.obstacle_ids)
        contacts = p.getContactPoints(self.robot)
        collided = any(c[2] in valid_bodies and c[9] > 0.1 for c in contacts)

        # Reward
        progress = self.prev_distance - dist
        goal_angle = obs[-1]
        heading_bonus = 0.3 * (1 - abs(goal_angle) / np.pi)

        terminated = False
        truncated = self.step_count >= self.MAX_STEPS

        reward = progress * 15
        reward += heading_bonus
        reward -= 0.02           # time penalty

        if collided:
            reward -= 5

        if self.stuck_steps >= 80:
            reward -= 10
            terminated = True

        if dist < 0.5:
            reward = 200
            terminated = True

        self.prev_distance = dist
        return obs, reward, terminated, truncated, {}

    def _get_obs(self):
        pos, ori = p.getBasePositionAndOrientation(self.robot)
        ray_from = [pos[0], pos[1], pos[2] + 0.1]
        yaw = p.getEulerFromQuaternion(ori)[2]

        ray_to = [
            [pos[0] + np.cos((2 * np.pi * i / 24) + yaw) * 3.5,
             pos[1] + np.sin((2 * np.pi * i / 24) + yaw) * 3.5,
             pos[2] + 0.1]
            for i in range(24)
        ]

        results = p.rayTestBatch([ray_from] * 24, ray_to)
        lidar_readings = [res[2] * 3.5 for res in results]

        dist = np.linalg.norm([self.goal_x - pos[0], self.goal_y - pos[1]])
        goal_angle = np.arctan2(self.goal_y - pos[1], self.goal_x - pos[0]) - yaw

        return np.array(lidar_readings + [dist, goal_angle], dtype=np.float32)

    def close(self):
        if p.isConnected(self.client):
            p.disconnect(self.client)
            