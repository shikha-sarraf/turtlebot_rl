#!/usr/bin/env python3
import sys
sys.path.insert(0, '/home/shikha/rl_env/lib/python3.12/site-packages')

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, Point
from tf2_ros import TransformBroadcaster
from geometry_msgs.msg import TransformStamped
import pybullet as p
import pybullet_data
import numpy as np
import os
import math

class PyBulletROS2Bridge(Node):
    def __init__(self):
        super().__init__("pybullet_bridge")

        # PyBullet setup
        self.client = p.connect(p.GUI)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)
        p.loadURDF("plane.urdf")

        self.urdf_path = os.path.expanduser(
            "~/turtlebot3_ws/src/turtlebot3/turtlebot3_description/urdf/turtlebot3_burger.urdf"
        )
        self.robot = p.loadURDF(self.urdf_path, [0, 0, 0.05])

        # Add walls
        self._create_arena()

        # Add poles at same positions as env1.py
        self._add_poles()

        # Goal marker
        self.goal_x = self.declare_parameter("goal_x", 1.0).value
        self.goal_y = self.declare_parameter("goal_y", 1.0).value
        vis_id = p.createVisualShape(p.GEOM_SPHERE, radius=0.08, rgbaColor=[1, 0, 0, 1])
        self.goal_marker = p.createMultiBody(baseVisualShapeIndex=vis_id,
                                              basePosition=[self.goal_x, self.goal_y, 0.1])
        self.get_logger().info(f"Goal set to ({self.goal_x}, {self.goal_y})")

        p.resetDebugVisualizerCamera(cameraDistance=7, cameraYaw=0,
                                      cameraPitch=-60, cameraTargetPosition=[0, 0, 0])

        # ROS2 publishers
        self.scan_pub  = self.create_publisher(LaserScan, "/scan", 10)
        self.goal_pub = self.create_publisher(Point, "/goal", 10)
        self.odom_pub  = self.create_publisher(Odometry, "/odom", 10)
        self.tf_broadcaster = TransformBroadcaster(self)

        # ROS2 subscriber for cmd_vel
        self.create_subscription(Twist, "/cmd_vel", self.cmd_vel_callback, 10)

        self.left_speed  = 0.0
        self.right_speed = 0.0

        # Timer — 10Hz
        self.create_timer(0.1, self.update)
        self.get_logger().info("PyBullet ROS2 Bridge ready!")

    def _create_arena(self):
        wall_extents  = [[0.05, 2.5, 0.1], [0.05, 2.5, 0.1],
                         [2.5, 0.05, 0.1],  [2.5, 0.05, 0.1]]
        wall_positions = [[2.5, 0, 0.1], [-2.5, 0, 0.1],
                          [0, 2.5, 0.1],  [0, -2.5, 0.1]]
        for pos, ext in zip(wall_positions, wall_extents):
            col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=ext)
            vis_id = p.createVisualShape(p.GEOM_BOX, halfExtents=ext, rgbaColor=[0.8, 0.8, 0.8, 1])
            p.createMultiBody(0, col_id, vis_id, basePosition=pos)

    def _add_poles(self):
        pole_positions = [[-0.5, 2.0], [-1.2, 0.3], [1.0, 0.5], [-1.0, -1.2], [1.5, -1.5]]
        for px, py in pole_positions:
            col_id = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.1, height=0.5)
            vis_id = p.createVisualShape(p.GEOM_CYLINDER, radius=0.1, length=0.5, rgbaColor=[0.4, 0.4, 0.9, 1])
            p.createMultiBody(0, col_id, vis_id, basePosition=[px, py, 0.25])

    def cmd_vel_callback(self, msg):
        # Convert linear/angular to left/right wheel speeds
        linear  = msg.linear.x
        angular = msg.angular.z
        wheel_separation = 0.16   # TurtleBot3 burger wheel separation in meters
        self.left_speed  = (linear - angular * wheel_separation / 2.0) * 30
        self.right_speed = (linear + angular * wheel_separation / 2.0) * 30

    def update(self):
        # Apply wheel velocities
        p.setJointMotorControl2(self.robot, 1, p.VELOCITY_CONTROL, targetVelocity=self.left_speed)
        p.setJointMotorControl2(self.robot, 2, p.VELOCITY_CONTROL, targetVelocity=self.right_speed)

        # Step simulation
        for _ in range(4):
            p.stepSimulation()

        # Get robot state
        pos, ori = p.getBasePositionAndOrientation(self.robot)
        yaw = p.getEulerFromQuaternion(ori)[2]

        now = self.get_clock().now().to_msg()

        # Publish /scan
        self._publish_scan(pos, yaw, now)

        # Publish /odom
        self._publish_odom(pos, ori, now)

        # Broadcast TF
        self._broadcast_tf(pos, ori, now)

        # Check goal reached
        dist = np.linalg.norm([self.goal_x - pos[0], self.goal_y - pos[1]])
        if dist < 0.5:
            self.get_logger().info("GOAL REACHED! Spawning new goal...")
            self._new_goal()

    def _publish_scan(self, pos, yaw, stamp):
        ray_from = [pos[0], pos[1], pos[2] + 0.1]
        angles = [2 * np.pi * i / 24 for i in range(24)]
        ray_to = [
            [pos[0] + np.cos(a + yaw) * 3.5,
             pos[1] + np.sin(a + yaw) * 3.5,
             pos[2] + 0.1]
            for a in angles
        ]
        results = p.rayTestBatch([ray_from] * 24, ray_to)
        ranges = [res[2] * 3.5 for res in results]

        scan = LaserScan()
        scan.header.stamp = stamp
        scan.header.frame_id = "base_scan"
        scan.angle_min = 0.0
        scan.angle_max = 2.0 * math.pi
        scan.angle_increment = 2.0 * math.pi / 24
        scan.range_min = 0.12
        scan.range_max = 3.5
        scan.ranges = [float(r) for r in ranges]
        self.scan_pub.publish(scan)

    def _publish_odom(self, pos, ori, stamp):
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_footprint"
        odom.pose.pose.position.x = float(pos[0])
        odom.pose.pose.position.y = float(pos[1])
        odom.pose.pose.position.z = float(pos[2])
        odom.pose.pose.orientation.x = float(ori[0])
        odom.pose.pose.orientation.y = float(ori[1])
        odom.pose.pose.orientation.z = float(ori[2])
        odom.pose.pose.orientation.w = float(ori[3])
        self.odom_pub.publish(odom)

    def _broadcast_tf(self, pos, ori, stamp):
        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = "odom"
        tf.child_frame_id = "base_footprint"
        tf.transform.translation.x = float(pos[0])
        tf.transform.translation.y = float(pos[1])
        tf.transform.translation.z = float(pos[2])
        tf.transform.rotation.x = float(ori[0])
        tf.transform.rotation.y = float(ori[1])
        tf.transform.rotation.z = float(ori[2])
        tf.transform.rotation.w = float(ori[3])
        self.tf_broadcaster.sendTransform(tf)

    def _new_goal(self):
        while True:
            self.goal_x = float(np.random.uniform(-1.8, 1.8))
            self.goal_y = float(np.random.uniform(-1.8, 1.8))
            if np.linalg.norm([self.goal_x, self.goal_y]) > 0.5:
                break
        p.resetBasePositionAndOrientation(
            self.goal_marker, [self.goal_x, self.goal_y, 0.1], [0, 0, 0, 1])
        # Robot stays at current position — no reset
        self.get_logger().info(f"New goal: ({self.goal_x:.2f}, {self.goal_y:.2f})")
        goal_msg = Point()
        goal_msg.x = self.goal_x
        goal_msg.y = self.goal_y
        self.goal_pub.publish(goal_msg)

    def destroy_node(self):
        if p.isConnected(self.client):
            p.disconnect(self.client)
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = PyBulletROS2Bridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
