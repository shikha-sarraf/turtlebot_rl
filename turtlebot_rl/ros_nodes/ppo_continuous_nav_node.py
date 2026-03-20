#!/usr/bin/env python3
import sys
sys.path.insert(0, '/home/shikha/rl_env/lib/python3.12/site-packages')

import rclpy
from rclpy.node import Node
import numpy as np
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist, Point
from nav_msgs.msg import Odometry
from stable_baselines3 import PPO
from scipy.spatial.transform import Rotation
import os

class PPOContinuousNavigator(Node):
    def __init__(self):
        super().__init__('ppo_continuous_navigator')

        # Load continuous model
        model_path = os.path.expanduser(
            "~/turtlebot_rl/scripts/models/ppo_turtlebot_continuous"
        )
        self.model = PPO.load(model_path)
        self.get_logger().info("PPO Continuous model loaded!")

        self.goal_x = 1.0
        self.goal_y = 1.0
        self.goal_reached = False

        self.robot_x   = 0.0
        self.robot_y   = 0.0
        self.robot_yaw = 0.0
        self.lidar_readings = [3.5] * 24

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(LaserScan, '/scan', self.lidar_callback, 10)
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.create_subscription(Point, '/goal', self.goal_callback, 10)

        self.timer = self.create_timer(0.1, self.control_loop)
        self.get_logger().info("PPO Continuous Navigator ready!")

    def goal_callback(self, msg):
        self.goal_x = msg.x
        self.goal_y = msg.y
        self.goal_reached = False
        self.get_logger().info(f"New goal: ({self.goal_x:.2f}, {self.goal_y:.2f})")

    def lidar_callback(self, msg):
        ranges = np.array(msg.ranges)
        ranges = np.where(np.isinf(ranges), 3.5, ranges)
        ranges = np.where(np.isnan(ranges), 3.5, ranges)
        ranges = np.clip(ranges, 0.0, 3.5)
        indices = np.linspace(0, len(ranges) - 1, 24, dtype=int)
        self.lidar_readings = ranges[indices].tolist()

    def odom_callback(self, msg):
        self.robot_x = msg.pose.pose.position.x
        self.robot_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        r = Rotation.from_quat([q.x, q.y, q.z, q.w])
        self.robot_yaw = r.as_euler('xyz')[2]

    def get_obs(self):
        dist = np.linalg.norm([
            self.goal_x - self.robot_x,
            self.goal_y - self.robot_y
        ])
        goal_angle = np.arctan2(
            self.goal_y - self.robot_y,
            self.goal_x - self.robot_x
        ) - self.robot_yaw
        goal_angle = np.arctan2(np.sin(goal_angle), np.cos(goal_angle))
        obs = self.lidar_readings + [dist, goal_angle]
        return np.array(obs, dtype=np.float32)

    def control_loop(self):
        if self.goal_reached:
            self.stop_robot()
            return

        obs = self.get_obs()
        dist = obs[-2]

        if dist < 0.5:
            self.get_logger().info("GOAL REACHED!")
            self.goal_reached = True
            self.stop_robot()
            return

        # PPO outputs [linear_vel, angular_vel] directly
        action, _ = self.model.predict(obs, deterministic=True)

        # Clip to TurtleBot3 burger limits
        linear  = float(np.clip(action[0], -0.22, 0.22))
        angular = float(np.clip(action[1], -2.84, 2.84))

        twist = Twist()
        twist.linear.x  = linear
        twist.angular.z = angular
        self.cmd_pub.publish(twist)

        self.get_logger().debug(
            f"Action: linear={linear:.3f}, angular={angular:.3f}, dist={dist:.2f}"
        )

    def stop_robot(self):
        twist = Twist()
        twist.linear.x  = 0.0
        twist.angular.z = 0.0
        self.cmd_pub.publish(twist)

def main(args=None):
    rclpy.init(args=args)
    node = PPOContinuousNavigator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_robot()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
