#  Copyright (c) Meta Platforms, Inc. and affiliates.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
#

"""Optional simulator imports used only when constructing a MaMuJoCo task."""

from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
from gymnasium_robotics import mamujoco_v1
from pettingzoo.utils.wrappers import BaseParallelWrapper


def agent_groups(env):
    """Share a policy only across agents with matching input and output shapes."""
    groups = {}
    for agent in env.possible_agents:
        key = (env.observation_space(agent).shape, env.action_space(agent).shape)
        groups.setdefault(key, []).append(agent)
    if len(groups) == 1:
        return {"agent": env.possible_agents}
    return {f"group_{i}": members for i, members in enumerate(groups.values())}


class _WithoutInfo(BaseParallelWrapper):
    """TorchRL infers a fixed schema at reset. MuJoCo adds diagnostics on step."""

    def reset(self, seed=None, options=None):
        obs, _ = super().reset(seed=seed, options=options)
        return obs, {agent: {} for agent in obs}

    def step(self, actions):
        obs, rewards, terminated, truncated, _ = super().step(actions)
        return obs, rewards, terminated, truncated, {agent: {} for agent in obs}


def _segmented_env(scenario, agent_conf, max_cycles):
    # Upstream writes the same XML filename in site-packages in every worker.
    from gymnasium_robotics.envs.multiagent_mujoco import (
        many_segment_ant,
        many_segment_swimmer,
    )

    try:
        agents, segments = map(int, agent_conf.split("x"))
    except (AttributeError, ValueError) as error:
        raise ValueError(
            f"{scenario} requires an NxM agent_conf, e.g. '2x2'"
        ) from error
    # A one-segment Swimmer would have two joints named rot0.
    if min(agents, segments) < 1 or (
        scenario == "ManySegmentSwimmer" and agents * segments < 2
    ):
        raise ValueError(f"Invalid agent_conf for {scenario}: {agent_conf}")
    generator, task = {
        "ManySegmentAnt": (many_segment_ant, "Ant-v5"),
        "ManySegmentSwimmer": (many_segment_swimmer, "Swimmer-v5"),
    }[scenario]
    with TemporaryDirectory() as directory:
        xml_file = str(Path(directory) / "model.xml")
        generator.gen_asset(agents * segments, xml_file)
        return gym.make(
            task,
            xml_file=xml_file,
            render_mode="rgb_array",
            max_episode_steps=max_cycles,
        )


def make_parallel_env(scenario, agent_conf, agent_obsk, max_cycles):
    if type(max_cycles) is not int or max_cycles < 1:
        raise ValueError("max_cycles must be a positive integer")
    if agent_obsk is not None and (type(agent_obsk) is not int or agent_obsk < 0):
        raise ValueError("agent_obsk must be a non-negative integer or None")
    gym_env = None
    if scenario in ("ManySegmentAnt", "ManySegmentSwimmer"):
        gym_env = _segmented_env(scenario, agent_conf, max_cycles)
    elif scenario == "CoupledHalfCheetah":
        # The built-in constructor hard-codes a 1000-step limit.
        from gymnasium_robotics.envs.multiagent_mujoco.coupled_half_cheetah import (
            CoupledHalfCheetahEnv,
        )

        gym_env = gym.wrappers.TimeLimit(
            CoupledHalfCheetahEnv(render_mode="rgb_array"), max_episode_steps=max_cycles
        )

    factorization = None
    if scenario == "Pusher" and agent_conf == "3p" and agent_obsk is not None:
        from gymnasium_robotics.envs.multiagent_mujoco.obsk import get_parts_and_edges

        # Robotics 1.4.3 sorts by label. Only disambiguate the two mislabeled
        # shoulder nodes (Farama-Foundation/Gymnasium-Robotics#403).
        parts, edges, global_nodes = get_parts_and_edges(scenario, agent_conf)
        shoulders = {
            node.act_ids: node
            for node in parts[0]
            if node.label == "r_wrist_roll_joint"
            and node.act_ids == node.qpos_ids == node.qvel_ids
            and node.act_ids in (0, 1)
        }
        if len(shoulders) == 2:
            shoulders[0].label = "r_shoulder_pan_joint"
            shoulders[1].label = "r_shoulder_lift_joint"
            factorization = {
                "partition": parts,
                "edges": edges,
                "globals": global_nodes,
            }

    env = mamujoco_v1.parallel_env(
        agent_factorization=factorization,
        scenario=scenario,
        agent_conf=agent_conf,
        agent_obsk=agent_obsk,
        gym_env=gym_env,
        max_episode_steps=max_cycles,
        render_mode="rgb_array",
    )
    return _WithoutInfo(env)
