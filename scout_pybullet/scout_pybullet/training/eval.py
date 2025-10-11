#!/usr/bin/env python3

import numpy as np

from scout_pybullet.Agents.ars import ARSAgent, Normalizer, Policy
from scout_pybullet.Kinematics.ScoutKinematics import ScoutModel
from scout_pybullet.Gait.Bezier import BezierGait
from scout_pybullet.Controllers.BezierController import BezierStepper
from scout_pybullet.GymEnv.scout_bezier_env import scoutBezierEnv
from scout_pybullet.GymEnv.helpers.scout_env_randomizer import ScoutEnvRandomizer

import matplotlib.pyplot as plt
from ament_index_python.packages import get_package_prefix

import os
import glob
import re

import argparse

# ARGUMENTS
descr = "Scout Agent Evaluator."
parser = argparse.ArgumentParser(description=descr)
parser.add_argument("-hf", "--HeightField", help="Use HeightField", action="store_true")
parser.add_argument(
    "-nr", "--DontRender", help="Don't Render environment", action="store_true"
)
parser.add_argument(
    "-r", "--DebugRack", help="Put Scout on an Elevated Rack", action="store_true"
)
parser.add_argument(
    "-p", "--DebugPath", help="Draw Scout's Foot Path", action="store_true"
)
parser.add_argument(
    "-gui", "--GUI", help="Control The Robot Yourself With a GUI", action="store_true"
)
parser.add_argument(
    "-nc", "--NoContactSensing", help="Disable Contact Sensing", action="store_true"
)
parser.add_argument("-a", "--AgentNum", help="Agent Number To Load")
parser.add_argument(
    "-dr",
    "--DontRandomize",
    help="Do NOT Randomize State and Environment.",
    action="store_true",
)
parser.add_argument(
    "-pp",
    "--PlotPolicy",
    help="Plot Policy Output after each Episode.",
    action="store_true",
)
parser.add_argument(
    "-ta", "--TrueAction", help="Plot Action as seen by the Robot.", action="store_true"
)
parser.add_argument(
    "-save",
    "--SaveData",
    help="Save the Policy Output to a .npy file in the results folder.",
    action="store_true",
)
parser.add_argument("-s", "--Seed", help="Seed (Default: 0).")
ARGS = parser.parse_args()


def main():
    """The main() function."""

    print("STARTING SCOUT ARS")

    # TRAINING PARAMETERS
    seed = 0
    if ARGS.Seed:
        seed = ARGS.Seed

    max_timesteps = 4e6
    file_name = "scout_ars_"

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

    if ARGS.NoContactSensing:
        contacts = False
    else:
        contacts = True

    if ARGS.DontRender:
        render = False
    else:
        render = True

    if ARGS.DontRandomize:
        env_randomizer = None
    else:
        env_randomizer = ScoutEnvRandomizer()

    # Get path
    install_path = get_package_prefix("scout_pybullet")
    workspace_path = os.path.dirname(os.path.dirname(install_path))
    source_path = os.path.join(workspace_path, "src", "scout", "scout_pybullet")
    results_path = os.path.join(source_path, "results")
    if contacts:
        models_path = os.path.join(source_path, "models/contact")
    else:
        models_path = os.path.join(source_path, "models/no_contact")

    if not os.path.exists(results_path):
        os.makedirs(results_path)

    if not os.path.exists(models_path):
        os.makedirs(models_path)

    env = scoutBezierEnv(
        render=render,
        on_rack=on_rack,
        height_field=height_field,
        draw_foot_path=draw_foot_path,
        contacts=contacts,
        env_randomizer=env_randomizer,
    )

    # Set seeds
    np.random.seed(seed)

    state_dim = env.observation_space.shape[0]
    print("STATE DIM: {}".format(state_dim))
    action_dim = env.action_space.shape[0]
    print("ACTION DIM: {}".format(action_dim))

    env.reset()

    scout = ScoutModel()

    bz_step = BezierStepper(dt=env._time_step)
    bzg = BezierGait(dt=env._time_step)

    # Initialize Normalizer
    normalizer = Normalizer(state_dim)

    # Initialize Policy
    policy = Policy(state_dim, action_dim)

    # to GUI or not to GUI
    if ARGS.GUI:
        gui = True
    else:
        gui = False

    # Initialize Agent with normalizer, policy and gym env
    agent = ARSAgent(normalizer, policy, env, bz_step, bzg, scout, gui)
    if ARGS.AgentNum:
        agent_num = ARGS.AgentNum
        specific_pattern = file_name + f"{agent_num}_r*" + "_policy"
        specific_models = glob.glob(os.path.join(models_path, specific_pattern))

        if specific_models:
            # Found using new naming (if multiple match the number, take the first one)
            model_to_load = specific_models[0].replace("_policy", "")
            print(
                f"Loading specified agent (new naming): {os.path.basename(model_to_load)}"
            )
        else:
            print(f"Warning: Specified agent '{agent_num}' not found.")
    else:
        pattern = file_name + "*_policy"
        model_files = glob.glob(os.path.join(models_path, pattern))

        if model_files:
            # Sort files by episode number
            def get_episode_num(filepath):
                filename = os.path.basename(filepath)
                # Look for number between prefix and '_r' (new naming) or just after prefix (old naming)
                match = re.search(file_name + r"(\d+)(_r|-)", filename)
                if match:
                    return int(match.group(1))
                return -1

            model_files.sort(key=get_episode_num, reverse=True)
            model_to_load = model_files[0].replace("_policy", "")
            print(f"Loading latest existing agent: {os.path.basename(model_to_load)}")
        else:
            print("No agent found. Starting with initial policy.")

    if model_to_load:
        agent.load(model_to_load)
        policy = agent.policy

    env.reset()
    episode_reward = 0
    episode_timesteps = 0
    episode_num = 0

    print("STARTED SCOUT TEST SCRIPT")

    t = 0
    while t < (int(max_timesteps)):
        episode_reward, episode_timesteps = agent.deployTG()

        t += episode_timesteps
        # episode_reward = agent.train()
        # +1 to account for 0 indexing.
        # +0 on ep_timesteps since it will increment +1 even if done=True
        print(
            "Total T: {} Episode Num: {} Episode T: {} Reward: {}".format(
                t, episode_num, episode_timesteps, episode_reward
            )
        )
        episode_num += 1

        # Plot Policy Output
        if ARGS.PlotPolicy or ARGS.TrueAction or ARGS.SaveData:
            if ARGS.TrueAction:
                action_name = "robot_act"
                action = np.array(agent.true_action_history)
            else:
                action_name = "agent_act"
                action = np.array(agent.action_history)

            if ARGS.SaveData:
                if height_field:
                    terrain_name = "rough_"
                else:
                    terrain_name = "flat_"
                np.save(
                    results_path + "/" + "policy_out_" + terrain_name + action_name,
                    action,
                )

                print("SAVED DATA")

            ClearHeight_act = action[:, 0]
            BodyHeight_act = action[:, 1]
            Residuals_act = action[:, 2:]

            plt.plot(ClearHeight_act, label="Clearance Height Mod", color="black")
            plt.plot(BodyHeight_act, label="Body Height Mod", color="darkviolet")

            # FL
            plt.plot(Residuals_act[:, 0], label="Residual: FL (x)", color="limegreen")
            plt.plot(Residuals_act[:, 1], label="Residual: FL (y)", color="lime")
            plt.plot(Residuals_act[:, 2], label="Residual: FL (z)", color="green")

            # FR
            plt.plot(
                Residuals_act[:, 3], label="Residual: FR (x)", color="lightskyblue"
            )
            plt.plot(Residuals_act[:, 4], label="Residual: FR (y)", color="dodgerblue")
            plt.plot(Residuals_act[:, 5], label="Residual: FR (z)", color="blue")

            # BL
            plt.plot(Residuals_act[:, 6], label="Residual: BL (x)", color="firebrick")
            plt.plot(Residuals_act[:, 7], label="Residual: BL (y)", color="crimson")
            plt.plot(Residuals_act[:, 8], label="Residual: BL (z)", color="red")

            # BR
            plt.plot(Residuals_act[:, 9], label="Residual: BR (x)", color="gold")
            plt.plot(Residuals_act[:, 10], label="Residual: BR (y)", color="orange")
            plt.plot(Residuals_act[:, 11], label="Residual: BR (z)", color="coral")

            plt.xlabel("Epoch Iteration")
            plt.ylabel("Action Value")
            plt.title("Policy Output")
            plt.legend()
            plt.show()

    env.close()


if __name__ == "__main__":
    main()
