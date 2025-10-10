#!/usr/bin/env python3

import numpy as np
from ament_index_python.packages import get_package_prefix

from scout_pybullet.utils.gui import GUI
from scout_pybullet.GymEnv.scout_bezier_env import scoutBezierEnv
from scout_pybullet.Kinematics.ScoutKinematics import ScoutModel
from scout_pybullet.Gait.Bezier import BezierGait
from scout_pybullet.Controllers.BezierController import BezierStepper
from scout_pybullet.GymEnv.helpers.scout_env_randomizer import ScoutEnvRandomizer

from scout_pybullet.Agents.ars import ARSAgent, Normalizer, Policy, ParallelWorker

# Multiprocessing package for python
# Parallelization improvements based on:
# https://github.com/bulletphysics/bullet3/blob/master/examples/pybullet/gym/pybullet_envs/ARS/ars.py
import multiprocessing as mp
from multiprocessing import Pipe

import os

import argparse

# ARGUMENTS
descr = "Scout ARS Agent Trainer."
parser = argparse.ArgumentParser(description=descr)
parser.add_argument("-hf", "--HeightField", help="Use HeightField", action="store_true")
parser.add_argument(
    "-nc", "--NoContactSensing", help="Disable Contact Sensing", action="store_true"
)
parser.add_argument(
    "-dr",
    "--DontRandomize",
    help="Do NOT Randomize State and Environment.",
    action="store_true",
)
parser.add_argument("-s", "--Seed", help="Seed (Default: 0).")
ARGS = parser.parse_args()

# Messages for Pipe
_RESET = 1
_CLOSE = 2
_EXPLORE = 3


def main():
    """The main() function."""
    # Hold mp pipes
    mp.freeze_support()

    print("STARTING SCOUT TRAINING ENV")
    seed = 0
    if ARGS.Seed:
        seed = int(ARGS.Seed)
    print("SEED: {}".format(seed))
    max_timesteps = 4e6
    eval_freq = 1e1
    save_model = True
    file_name = "scout_ars_"

    if ARGS.HeightField:
        height_field = True
    else:
        height_field = False

    if ARGS.NoContactSensing:
        contacts = False
    else:
        contacts = True

    if ARGS.DontRandomize:
        env_randomizer = None
        rand_name = "norand_"
    else:
        env_randomizer = ScoutEnvRandomizer()
        rand_name = "rand_"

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
        render=False,
        on_rack=False,
        height_field=height_field,
        draw_foot_path=False,
        contacts=contacts,
        env_randomizer=env_randomizer,
    )

    # Set seeds
    np.random.seed(seed)

    state_dim = env.observation_space.shape[0]
    print("STATE DIM: {}".format(state_dim))
    action_dim = env.action_space.shape[0]
    print("ACTION DIM: {}".format(action_dim))

    env.reset(seed=seed)

    g_u_i = GUI(env.scout.quadruped)

    scout = ScoutModel()
    T_bf = scout.WorldToFoot

    bz_step = BezierStepper(dt=env._time_step)
    bzg = BezierGait(dt=env._time_step)

    # Initialize Normalizer
    normalizer = Normalizer(state_dim)

    # Initialize Policy
    policy = Policy(state_dim, action_dim, seed=seed)

    # Initialize Agent with normalizer, policy and gym env
    agent = ARSAgent(normalizer, policy, env, bz_step, bzg, scout)
    agent_num = 0
    if os.path.exists(models_path + "/" + file_name + str(agent_num) + "_policy"):
        print("Loading Existing agent")
        agent.load(models_path + "/" + file_name + str(agent_num))

    env.reset(
        seed=seed,
        options={
            "desired_velocity": agent.desired_velocity,
            "desired_rate": agent.desired_rate,
        },
    )

    episode_reward = 0
    episode_timesteps = 0
    episode_num = 0

    # Create mp pipes
    num_processes = policy.num_deltas
    processes = []
    childPipes = []
    parentPipes = []

    # Store mp pipes
    for _ in range(num_processes):
        parentPipe, childPipe = Pipe()
        parentPipes.append(parentPipe)
        childPipes.append(childPipe)

    # Start multiprocessing
    # Start multiprocessing
    for proc_num in range(num_processes):
        p = mp.Process(
            target=ParallelWorker, args=(childPipes[proc_num], env, state_dim)
        )
        p.start()
        processes.append(p)

    print("STARTED SCOUT TRAINING ENV")
    t = 0
    while t < (int(max_timesteps)):
        # Maximum timesteps per rollout

        episode_reward, episode_timesteps = agent.train_parallel(parentPipes)
        t += episode_timesteps
        # episode_reward = agent.train()
        # +1 to account for 0 indexing.
        # +0 on ep_timesteps since it will increment +1 even if done=True
        print(
            "Total T: {} Episode Num: {} Episode T: {} Reward: {:.2f} REWARD PER STEP: {:.2f}".format(
                t + 1,
                episode_num,
                episode_timesteps,
                episode_reward,
                episode_reward / float(episode_timesteps),
            )
        )

        # Store Results (concat)
        if episode_num == 0:
            res = np.array(
                [[episode_reward, episode_reward / float(episode_timesteps)]]
            )
        else:
            new_res = np.array(
                [[episode_reward, episode_reward / float(episode_timesteps)]]
            )
            res = np.concatenate((res, new_res))

        # Also Save Results So Far (Overwrite)
        # Results contain 2D numpy array of total reward for each ep
        # and reward per timestep for each ep
        np.save(
            results_path + "/" + str(file_name) + rand_name + "seed" + str(seed), res
        )

        # Evaluate episode
        if (episode_num + 1) % eval_freq == 0:
            if save_model:
                agent.save(models_path + "/" + str(file_name) + str(episode_num))

        episode_num += 1

    # Close pipes and hence envs
    for parentPipe in parentPipes:
        parentPipe.send([_CLOSE, "pay2"])

    for p in processes:
        p.join()


if __name__ == "__main__":
    main()
