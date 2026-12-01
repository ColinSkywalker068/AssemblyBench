#!/usr/bin/env python3
"""Exercise one standard-mode episode through EFE's HTTP SDK."""
import argparse
import json

import numpy as np

from assemblybench.standard.client import Robot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--output", help="optional directory for the RGB-D frames and MP4")
    args = parser.parse_args()

    robot = Robot(args.base)
    spec = robot.spec()
    cameras = ["table", "left_wrist_camera", "right_wrist_camera"]
    initial = robot.get_obs(cameras=cameras, depth=True)
    goal = initial.group("joint_target", now=True)
    joints = spec["action_types"]["joint_position"]["layout"]
    limits = np.array([spec["action_types"]["joint_position"]["limits"][joint] for joint in joints])
    groups = {joint["name"]: joint["group"] for joint in spec["robot_spec"]["joints"]}
    arms = np.array([groups[joint].endswith("_arm") for joint in joints])
    goal[arms] += .01
    goal[~arms] += .02 * (limits[~arms, 1] - goal[~arms])
    goal = np.clip(goal, *limits.T)
    moved = robot.submit("joint_position", [goal], dt=.1, interpolate="linear", cameras=cameras, video="both")
    fk = robot.fk(moved.group("joint_pos", now=True), links=spec["kinematics"]["tcp_frames"])
    held = robot.hold(.04, cameras=[], video="none")
    if args.output:
        initial.save(f"{args.output}/initial")
        moved.save(f"{args.output}/joint_chunk")
    print(json.dumps({"robot": spec["robot"], "joints": len(joints), "motion_s": moved.meta["duration_s"],
                      "hold_s": held.meta["duration_s"], "control_steps": held.meta["control_steps"],
                      "wrists": fk["poses"]}, indent=2))


if __name__ == "__main__":
    main()
