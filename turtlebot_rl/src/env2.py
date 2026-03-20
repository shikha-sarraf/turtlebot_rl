import gymnasium as gym
from gymnasium import spaces
import pybullet as p
import pybullet_data
import numpy as np
import os

# TurtleBot3 Burger physical parameters
WHEEL_RADIUS    = 0.033   # metres
WHEEL_SEPARATION = 0.160  # metres (distance between left and right wheels)
MAX_LINEAR_VEL  = 0.22    # m/s  (TurtleBot3 burger hardware limit)
MAX_ANGULAR_VEL = 2.84    # rad/s (TurtleBot3 burger hardware limit)

class TurtleBot3EnvContinuous(gym.Env):
    """
    Continuous action space environment for TurtleBot3 Burger.

    Action space : Box(2,)  — [linear_velocity, angular_velocity]
                   linear  in [-MAX_LINEAR_VEL,  MAX_LINEAR_VEL]  (m/s)
                   angular in [-MAX_ANGULAR_VEL, MAX_ANGULAR_VEL] (rad/s)

    Differential drive kinematics converts (v, w) → (v_left, v_right):
        v_left  = (v - w * L/2) / R   (rad/s for PyBullet joint)
        v_right = (v + w * L/2) / R

    Observation space : Box(26,)
        obs[0:24] — 24 lidar ray distances (m), max range 3.5 m
        obs[24]   — Euclidean distance to goal (m)
        obs[25]   — angle to goal relative to robot heading (rad)
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode="human"):
        super(TurtleBot3EnvContinuous, self).__init__()
        self.render_mode = render_mode

        # Continuous action: [linear_vel (m/s), angular_vel (rad/s)]
        self.action_space = spaces.Box(
            low  = np.array([-MAX_LINEAR_VEL,  -MAX_ANGULAR_VEL], dtype=np.float32),
            high = np.array([ MAX_LINEAR_VEL,   MAX_ANGULAR_VEL], dtype=np.float32),
            dtype=np.float32
        )

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(26,), dtype=np.float32
        )

        self.urdf_path = os.path.expanduser(
            "~/turtlebot3_ws/src/turtlebot3/turtlebot3_description/urdf/turtlebot3_burger.urdf"
        )
        if not os.path.exists(self.urdf_path):
            raise FileNotFoundError(f"URDF not found at: {self.urdf_path}")

        self.client = p.connect(p.GUI if self.render_mode == "human" else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        self.robot       = None
        self.goal_marker = None
        self.obstacle_ids = []
        self.wall_ids     = []

        self.goal_x       = 0.8
        self.goal_y       = 0.0
        self.prev_distance = 0.0
        self.step_count   = 0
        self.MAX_STEPS    = 1000
        self.stuck_steps  = 0
        self.last_pos     = [0.0, 0.0]

        self._build_world()

    # ------------------------------------------------------------------ #
    #  World construction                                                  #
    # ------------------------------------------------------------------ #

    def _build_world(self):
        p.resetSimulation()
        p.setGravity(0, 0, -9.8)
        p.loadURDF("plane.urdf")
        self.wall_ids     = self._create_arena()
        self.obstacle_ids = self._add_poles()
        self.robot        = p.loadURDF(self.urdf_path, [0, 0, 0.05])

        vis_id = p.createVisualShape(
            shapeType=p.GEOM_SPHERE, radius=0.08, rgbaColor=[1, 0, 0, 1]
        )
        self.goal_marker = p.createMultiBody(
            baseVisualShapeIndex=vis_id, basePosition=[0, 0, 0]
        )
        if self.render_mode == "human":
            p.resetDebugVisualizerCamera(
                cameraDistance=7, cameraYaw=0,
                cameraPitch=-60, cameraTargetPosition=[0, 0, 0]
            )

    def _create_arena(self):
        ids = []
        wall_extents  = [[0.05, 2.5, 0.1], [0.05, 2.5, 0.1],
                         [2.5, 0.05, 0.1],  [2.5, 0.05, 0.1]]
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
        pole_positions = [
            [-0.5,  2.0],
            [-1.2,  0.3],
            [ 1.0,  0.5],
            [-1.0, -1.2],
            [ 1.5, -1.5],
        ]
        for px, py in pole_positions:
            col_id = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.1, height=0.5)
            vis_id = p.createVisualShape(p.GEOM_CYLINDER, radius=0.1, length=0.5,
                                          rgbaColor=[0.4, 0.4, 0.9, 1])
            body_id = p.createMultiBody(0, col_id, vis_id,
                                         basePosition=[px, py, 0.25])
            ids.append(body_id)
        return ids

    # ------------------------------------------------------------------ #
    #  Differential drive kinematics                                       #
    # ------------------------------------------------------------------ #

    def _diff_drive(self, linear_vel, angular_vel):
        """
        Convert (v, w) → (omega_left, omega_right) in rad/s for PyBullet.

        v_left  = v - w * (L/2)    [m/s]
        v_right = v + w * (L/2)    [m/s]
        omega   = v_wheel / R      [rad/s]
        """
        v_left  = linear_vel  - angular_vel * (WHEEL_SEPARATION / 2.0)
        v_right = linear_vel  + angular_vel * (WHEEL_SEPARATION / 2.0)
        omega_left  = v_left  / WHEEL_RADIUS
        omega_right = v_right / WHEEL_RADIUS
        return omega_left, omega_right

    # ------------------------------------------------------------------ #
    #  Gym interface                                                        #
    # ------------------------------------------------------------------ #

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count  = 0
        self.stuck_steps = 0
        self.last_pos    = [0.0, 0.0]
        self.pos_history = []  # track recent positions for oscillation detection

        # Keep robot at current position — only reset velocity
        pos, ori = p.getBasePositionAndOrientation(self.robot)
        if pos[0] == 0 and pos[1] == 0:
            # First reset — start from origin
            p.resetBasePositionAndOrientation(self.robot, [0, 0, 0.05], [0, 0, 0, 1])
        else:
            # Subsequent resets — stay at current position
            p.resetBasePositionAndOrientation(self.robot, [pos[0], pos[1], 0.05], ori)
        p.resetBaseVelocity(self.robot, [0, 0, 0], [0, 0, 0])

        pole_positions = [[-0.5, 2.0], [-1.2, 0.3], [1.0, 0.5], [-1.0, -1.2], [1.5, -1.5]]
        while True:
            # 50% chance — spawn goal just behind a random pole
            if np.random.rand() < 0.5:
                px, py = pole_positions[np.random.randint(len(pole_positions))]
                # Pick a random direction and place goal 0.5-0.9m behind the pole
                angle = np.random.uniform(0, 2 * np.pi)
                dist_behind = np.random.uniform(0.5, 0.9)
                self.goal_x = px + np.cos(angle) * dist_behind
                self.goal_y = py + np.sin(angle) * dist_behind
                # Clamp to arena bounds
                self.goal_x = np.clip(self.goal_x, -1.8, 1.8)
                self.goal_y = np.clip(self.goal_y, -1.8, 1.8)
            else:
                self.goal_x = np.random.uniform(-1.8, 1.8)
                self.goal_y = np.random.uniform(-1.8, 1.8)

            if np.linalg.norm([self.goal_x, self.goal_y]) < 0.5:
                continue
            # Make sure goal is not inside any pole
            too_close = any(
                np.linalg.norm([self.goal_x - px, self.goal_y - py]) < 0.4
                for px, py in pole_positions
            )
            if not too_close:
                break

        p.resetBasePositionAndOrientation(
            self.goal_marker, [self.goal_x, self.goal_y, 0.1], [0, 0, 0, 1]
        )
        self.prev_distance = np.linalg.norm([self.goal_x, self.goal_y])
        return self._get_obs(), {}

    def step(self, action):
        self.step_count += 1

        # Clip action to valid range
        linear_vel  = float(np.clip(action[0], -MAX_LINEAR_VEL,  MAX_LINEAR_VEL))
        angular_vel = float(np.clip(action[1], -MAX_ANGULAR_VEL, MAX_ANGULAR_VEL))

        # Convert to wheel velocities via differential drive kinematics
        omega_left, omega_right = self._diff_drive(linear_vel, angular_vel)

        # Apply to PyBullet joints
        # Joint 1 = left wheel, Joint 2 = right wheel
        p.setJointMotorControl2(self.robot, 1, p.VELOCITY_CONTROL,
                                targetVelocity=omega_left)
        p.setJointMotorControl2(self.robot, 2, p.VELOCITY_CONTROL,
                                targetVelocity=omega_right)

        for _ in range(4):
            p.stepSimulation()

        obs  = self._get_obs()
        dist = obs[-2]

        # Stuck detection
        pos, _ = p.getBasePositionAndOrientation(self.robot)
        moved  = ((pos[0] - self.last_pos[0])**2 +
                  (pos[1] - self.last_pos[1])**2) ** 0.5
        _, ang_vel = p.getBaseVelocity(self.robot)
        is_spinning = abs(ang_vel[2]) > 0.1

        if moved < 0.008 and not is_spinning:   # tighter threshold for continuous
            self.stuck_steps += 1
        else:
            self.stuck_steps = 0
            self.last_pos    = [pos[0], pos[1]]

        # Oscillation detection — penalise revisiting same spot repeatedly
        self.pos_history.append([pos[0], pos[1]])
        if len(self.pos_history) > 30:
            self.pos_history.pop(0)
        oscillating = False
        if len(self.pos_history) == 30:
            recent = np.array(self.pos_history)
            spread = np.max(recent, axis=0) - np.min(recent, axis=0)
            if spread[0] < 0.3 and spread[1] < 0.3:  # stuck in small area
                oscillating = True

        # Collision detection
        valid_bodies = set(self.wall_ids + self.obstacle_ids)
        contacts     = p.getContactPoints(self.robot)
        collided     = any(c[2] in valid_bodies and c[9] > 0.1 for c in contacts)

        # ── Reward ──────────────────────────────────────────────────────
        progress     = self.prev_distance - dist
        goal_angle   = obs[-1]
        lidar_min    = min(obs[:24])  # closest obstacle

        terminated = False
        truncated  = self.step_count >= self.MAX_STEPS

        reward  = progress * 15
        reward -= 0.02                          # time penalty
        if oscillating:
            reward -= 1.0                       # penalise oscillating in same area

        # Obstacle proximity penalty — discourage getting too close
        if lidar_min < 0.3:
            reward -= 0.5 * (0.3 - lidar_min)  # scales up as robot gets closer

        # Spinning penalty — discourage orbiting
        if abs(angular_vel) > 2.0 and abs(linear_vel) < 0.05:
            reward -= 0.5  # penalise spinning on the spot

        if collided:
            reward -= 10

        if self.stuck_steps >= 50:
            reward    -= 10
            terminated = True

        if dist < 0.5:
            # Check line of sight to goal — no obstacle between robot and goal
            pos, _ = p.getBasePositionAndOrientation(self.robot)
            ray_result = p.rayTest(
                [pos[0], pos[1], pos[2] + 0.1],
                [self.goal_x, self.goal_y, 0.1]
            )
            goal_clear = ray_result[0][0] not in set(self.wall_ids + self.obstacle_ids)
            if goal_clear:
                reward     = 200
                terminated = True

        self.prev_distance = dist
        return obs, reward, terminated, truncated, {}

    def _get_obs(self):
        pos, ori = p.getBasePositionAndOrientation(self.robot)
        ray_from = [pos[0], pos[1], pos[2] + 0.1]
        yaw      = p.getEulerFromQuaternion(ori)[2]

        ray_to = [
            [pos[0] + np.cos((2 * np.pi * i / 24) + yaw) * 3.5,
             pos[1] + np.sin((2 * np.pi * i / 24) + yaw) * 3.5,
             pos[2] + 0.1]
            for i in range(24)
        ]

        results        = p.rayTestBatch([ray_from] * 24, ray_to)
        lidar_readings = [res[2] * 3.5 for res in results]

        dist       = np.linalg.norm([self.goal_x - pos[0], self.goal_y - pos[1]])
        goal_angle = np.arctan2(self.goal_y - pos[1],
                                self.goal_x - pos[0]) - yaw

        return np.array(lidar_readings + [dist, goal_angle], dtype=np.float32)

    def close(self):
        if p.isConnected(self.client):
            p.disconnect(self.client)