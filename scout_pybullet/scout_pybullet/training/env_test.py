#!/usr/bin/env python3

import numpy as np
import copy

from scout_pybullet.GymEnv.scout_bezier_env import scoutBezierEnv
from scout_pybullet.utils.gui import GUI
from scout_pybullet.Kinematics.ScoutKinematics import ScoutModel
from scout_pybullet.Gait.Bezier import BezierGait
from scout_pybullet.GymEnv.helpers.scout_env_randomizer import ScoutEnvRandomizer

# TESTING
from scout_pybullet.Controllers.BezierController import BezierStepper

import os
from ament_index_python.packages import get_package_prefix

import argparse

# ARGUMENTS
descr = "Scout Environment Tester (No Joystick)."
parser = argparse.ArgumentParser(description=descr)
parser.add_argument("-hf", "--HeightField", help="Use HeightField", action="store_true")
parser.add_argument(
    "-r", "--DebugRack", help="Put Spot on an Elevated Rack", action="store_true"
)
parser.add_argument(
    "-p", "--DebugPath", help="Draw Spot's Foot Path", action="store_true"
)
parser.add_argument(
    "-ay", "--AutoYaw", help="Automatically Adjust Spot's Yaw", action="store_true"
)
parser.add_argument(
    "-ar",
    "--AutoReset",
    help="Automatically Reset Environment When Spot Falls",
    action="store_true",
)
parser.add_argument(
    "-dr",
    "--DontRandomize",
    help="Do NOT Randomize State and Environment.",
    action="store_true",
)
ARGS = parser.parse_args()


def main():
    """The main() function."""

    print("STARTING SPOT TEST ENV")
    seed = 0
    max_timesteps = 4e6

    # Find abs path to this file
    install_path = get_package_prefix("scout_pybullet")
    workspace_path = os.path.dirname(os.path.dirname(install_path))
    source_path = os.path.join(workspace_path, "src", "scout", "scout_pybullet")

    results_path = os.path.join(source_path, "results")
    models_path = os.path.join(source_path, "models")

    if not os.path.exists(results_path):
        os.makedirs(results_path)

    if not os.path.exists(models_path):
        os.makedirs(models_path)

    if ARGS.DebugRack:
        on_rack = True
    else:
        on_rack = False

    if ARGS.DebugPath:
        draw_foot_path = True
    else:
        draw_foot_path = False

    if ARGS.HeightField:
        height_field = True
    else:
        height_field = False

    if ARGS.DontRandomize:
        env_randomizer = None
    else:
        env_randomizer = ScoutEnvRandomizer()

    env = scoutBezierEnv(
        render=True,
        on_rack=on_rack,
        height_field=height_field,
        draw_foot_path=draw_foot_path,
        env_randomizer=env_randomizer,
        max_episode_steps=int(max_timesteps),
    )

    # Set seeds
    np.random.seed(seed)

    state_dim = env.observation_space.shape[0]
    print("STATE DIM: {}".format(state_dim))
    action_dim = env.action_space.shape[0]
    print("ACTION DIM: {}".format(action_dim))

    state, _ = env.reset(seed=seed)

    g_u_i = GUI(env.scout.quadruped)

    spot = ScoutModel()
    T_bf0 = spot.WorldToFoot
    T_bf = copy.deepcopy(T_bf0)

    bzg = BezierGait(dt=env._time_step)

    bz_step = BezierStepper(dt=env._time_step, mode=0)

    action = env.action_space.sample()

    FL_phases = []
    FR_phases = []
    BL_phases = []
    BR_phases = []

    FL_Elbow = []

    yaw = 0.0
    truncated = False

    print("STARTED SPOT TEST ENV")
    while not truncated:
        bz_step.ramp_up()

        (
            pos,
            orn,
            StepLength,
            LateralFraction,
            YawRate,
            StepVelocity,
            ClearanceHeight,
            PenetrationDepth,
        ) = bz_step.StateMachine()

        (
            pos,
            orn,
            StepLength,
            LateralFraction,
            YawRate,
            StepVelocity,
            ClearanceHeight,
            PenetrationDepth,
            SwingPeriod,
        ) = g_u_i.UserInput()

        # Update Swing Period
        bzg.Tswing = SwingPeriod

        yaw = env.return_yaw()

        P_yaw = 5.0

        if ARGS.AutoYaw:
            YawRate += -yaw * P_yaw

        bz_step.StepLength = StepLength
        bz_step.LateralFraction = LateralFraction
        bz_step.YawRate = YawRate
        bz_step.StepVelocity = StepVelocity

        contacts = state[-4:]

        FL_phases.append(env.scout.LegPhases[0])
        FR_phases.append(env.scout.LegPhases[1])
        BL_phases.append(env.scout.LegPhases[2])
        BR_phases.append(env.scout.LegPhases[3])

        # Get Desired Foot Poses
        T_bf = bzg.GenerateTrajectory(
            StepLength,
            LateralFraction,
            YawRate,
            StepVelocity,
            T_bf0,
            T_bf,
            ClearanceHeight,
            PenetrationDepth,
            contacts,
        )
        joint_angles = spot.IK(orn, pos, T_bf)

        FL_Elbow.append(np.degrees(joint_angles[0][-1]))

        env.pass_joint_angles(joint_angles.reshape(-1))
        # Get External Observations
        env.scout.GetExternalObservations(bzg, bz_step)
        # Step
        state, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            print("DONE")
            if terminated:
                print("Reset due to robot failure")
            if truncated:
                print("Reset due to time out")
            if ARGS.AutoReset:
                env.reset()

    env.close()
    print(joint_angles)


if __name__ == "__main__":
    main()
