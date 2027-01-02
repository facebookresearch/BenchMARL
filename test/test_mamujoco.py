#  Copyright (c) Meta Platforms, Inc. and affiliates.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
#

from contextlib import closing
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
import pytest
import torch

from benchmarl.environments import MaMuJoCoTask, task_config_registry
from torchrl.envs import Compose, SerialEnv, TransformedEnv

# Keep this list independent of the task registry so a dropped task fails the test.
# Each entry gives the default partition, number of agents and episode limit.
_DEFAULTS = {
    "ant": ("4x2", 4, 1000),
    "coupled_half_cheetah": ("1p1", 2, 1000),
    "half_cheetah": ("2x3", 2, 1000),
    "hopper": ("3x1", 3, 1000),
    "humanoid": ("9|8", 2, 1000),
    "humanoid_standup": ("9|8", 2, 1000),
    "inverted_double_pendulum": (None, 1, 1000),
    "inverted_pendulum": (None, 1, 1000),
    "many_segment_ant": ("2x1", 2, 1000),
    "many_segment_swimmer": ("2x2", 2, 1000),
    "pusher": ("3p", 3, 100),
    "reacher": ("2x1", 2, 50),
    "swimmer": ("2x1", 2, 1000),
    "walker2d": ("2x3", 2, 1000),
}

_requires_mamujoco = pytest.mark.skipif(
    find_spec("gymnasium_robotics") is None or find_spec("pettingzoo") is None,
    reason="MaMuJoCo dependencies not installed",
)


def _make_env(task):
    make_env = task.get_env_fun(
        num_envs=1, continuous_actions=True, seed=17, device="cpu"
    )
    base = make_env()
    return TransformedEnv(base, Compose(*task.get_env_transforms(base)))


def test_mamujoco_registry():
    registered = {k for k in task_config_registry if k.startswith("mamujoco/")}
    assert registered == {f"mamujoco/{name}" for name in _DEFAULTS}


@_requires_mamujoco
@pytest.mark.parametrize("scenario", _DEFAULTS)
def test_mamujoco_defaults(scenario):
    partition, count, limit = _DEFAULTS[scenario]
    task = task_config_registry[f"mamujoco/{scenario}"].get_from_yaml()
    assert task.config["agent_conf"] == partition
    assert task.config["agent_obsk"] == 1
    assert task.config["max_cycles"] == limit
    assert task.supports_continuous_actions()
    assert not task.supports_discrete_actions()

    # Run the short Reacher and Pusher defaults in full. Use a short override
    # elsewhere so that tasks with early termination can reach the time limit.
    if limit == 1000:
        task.config["max_cycles"] = 2
    with closing(_make_env(task)) as env:
        groups = task.group_map(env)
        agents = sorted(a for members in groups.values() for a in members)
        assert agents == [f"agent_{i}" for i in range(count)]
        assert task.info_spec(env) is None
        td = env.reset(seed=17)
        for group in groups:
            assert "info" not in td[group].keys()
        horizon = task.config["max_cycles"]
        for t in range(horizon):
            td.update(env.full_action_spec.zero())
            step = env.step(td)["next"]
            assert step["truncated"].item() == (t == horizon - 1)
            assert not step["terminated"].item()
            td = step
        assert step["state"].dtype == torch.float32
        assert torch.isfinite(step["state"]).all()
        for group, agents in groups.items():
            assert "info" not in step[group].keys()
            obs = step[group, "observation"]
            assert obs.dtype == torch.float32
            assert obs.shape[0] == len(agents)
            assert torch.isfinite(obs).all()
            assert torch.isfinite(step[group, "reward"]).all()


def _check_pusher_obs(actual, native, agent, radius, data):
    """Check reordered channels by MuJoCo joint name, all others against Robotics."""
    if agent == "agent_0":
        # Local joints contribute position and velocity in joint-name order.
        start = 0
        expected = []
        for name in ("shoulder_lift", "shoulder_pan", "upper_arm_roll"):
            joint = data.joint(f"r_{name}_joint")
            expected.extend((joint.qpos[0], joint.qvel[0]))
    elif agent == "agent_1" and radius >= 2:
        # The elbow sees the affected shoulders at distances two and three.
        # Non-local joints contribute only their positions.
        start = 4
        names = ["shoulder_lift", "wrist_flex"]
        if radius >= 3:
            names.extend(("shoulder_pan", "wrist_roll"))
        expected = [data.joint(f"r_{name}_joint").qpos[0] for name in names]
    else:
        np.testing.assert_allclose(actual, native)
        return

    stop = start + len(expected)
    np.testing.assert_allclose(actual[:start], native[:start])
    np.testing.assert_allclose(actual[start:stop], expected)
    np.testing.assert_allclose(actual[stop:], native[stop:])


@_requires_mamujoco
@pytest.mark.parametrize(
    "task_name,scenario,agent_conf,agent_obsk",
    [
        ("half_cheetah", "HalfCheetah", "2x3", 1),
        ("half_cheetah", "HalfCheetah", "6x1", 0),
        ("half_cheetah", "HalfCheetah", "6x1", 1),
        ("ant", "Ant", "2x4d", 1),
        ("hopper", "Hopper", "3x1", 1),
        ("pusher", "Pusher", "3p", 1),
        ("pusher", "Pusher", "3p", 2),
        ("pusher", "Pusher", "3p", 3),
    ],
)
def test_matches_mamujoco(task_name, scenario, agent_conf, agent_obsk):
    from gymnasium_robotics import mamujoco_v1

    task = task_config_registry[f"mamujoco/{task_name}"].get_from_yaml()
    task.config.update(agent_conf=agent_conf, agent_obsk=agent_obsk, max_cycles=2)
    with closing(_make_env(task)) as env, closing(
        mamujoco_v1.parallel_env(
            scenario=scenario,
            agent_conf=agent_conf,
            agent_obsk=agent_obsk,
            max_episode_steps=2,
        )
    ) as reference:
        groups = task.group_map(env)
        agents = reference.possible_agents
        assert sorted(a for members in groups.values() for a in members) == sorted(
            agents
        )
        assert task.max_steps(env) == 2

        def check_obs(td, obs):
            np.testing.assert_allclose(td["state"], reference.state())
            for group, members in groups.items():
                for i, agent in enumerate(members):
                    actual = td[group, "observation"][i]
                    if scenario == "Pusher":
                        _check_pusher_obs(
                            actual,
                            obs[agent],
                            agent,
                            agent_obsk,
                            reference.unwrapped.single_agent_env.unwrapped.data,
                        )
                    else:
                        np.testing.assert_allclose(actual, obs[agent])

        td = env.reset(seed=23)
        obs, _ = reference.reset(seed=23)
        check_obs(td, obs)

        # Asymmetric endpoints keep the middle action nonzero for odd-sized
        # action spaces, including the single elbow actuator in Pusher.
        sizes = [reference.action_space(a).shape[0] for a in agents]
        controls = torch.linspace(-0.3, 0.25, sum(sizes)).split(sizes)
        for scale in (0, 1):
            actions = {a: scale * control for a, control in zip(agents, controls)}
            for group, members in groups.items():
                td[group, "action"] = torch.stack([actions[a] for a in members])
            td = env.step(td)["next"]
            obs, rewards, terminated, truncated, _ = reference.step(
                {a: action.numpy() for a, action in actions.items()}
            )
            check_obs(td, obs)
            for group, members in groups.items():
                np.testing.assert_allclose(
                    td[group, "reward"][:, 0], [rewards[a] for a in members]
                )
            assert td["terminated"].item() == all(terminated.values())
            assert td["truncated"].item() == all(truncated.values())
        assert td["truncated"].item()
        td = env.reset(seed=23)
        assert not td["done"].item()
        obs, _ = reference.reset(seed=23)
        check_obs(td, obs)


@_requires_mamujoco
def test_mamujoco_render():
    task = MaMuJoCoTask.HALF_CHEETAH.get_from_yaml()
    with closing(_make_env(task)) as env:
        assert task.has_render(env)
        td = env.reset(seed=17)
        frame = np.asarray(task.render_callback(None, env, td))
        assert frame.ndim == 3 and frame.shape[-1] == 3
        assert frame.dtype == np.uint8
        assert frame.size > 0
        assert np.any(frame != frame[0, 0])


@_requires_mamujoco
def test_single_segment_ant():
    from torchrl.envs import check_env_specs

    task = MaMuJoCoTask.MANY_SEGMENT_ANT.get_from_yaml()
    task.config.update(agent_conf="1x1", max_cycles=3)
    with closing(_make_env(task)) as env:
        assert env.full_action_spec["agent", "action"].shape == (1, 4)
        check_env_specs(env)


@_requires_mamujoco
def test_worker_seeds(experiment_config, monkeypatch):
    from benchmarl.algorithms import MappoConfig
    from benchmarl.experiment import Experiment
    from benchmarl.models import MlpConfig

    task = MaMuJoCoTask.HALF_CHEETAH.get_from_yaml()
    task.config["max_cycles"] = 3
    experiment_config.on_policy_collected_frames_per_batch = 8
    experiment_config.on_policy_n_envs_per_worker = 2
    experiment_config.loggers = []
    experiment_config.create_json = False
    experiment_config.checkpoint_interval = 0
    experiment_config.evaluation = False
    experiment_config.render = False

    def collect(seed):
        with closing(
            Experiment(
                task=task,
                algorithm_config=MappoConfig.get_from_yaml(),
                model_config=MlpConfig.get_from_yaml(),
                seed=seed,
                config=experiment_config,
            )
        ) as experiment:
            batch = next(iter(experiment.collector))
            truncated = batch["next", "truncated"]
            assert not truncated[:, :2].any()
            assert truncated[:, 2].all()
            # The first observation and the first one after truncation.
            return batch["state"][:, [0, 3]].clone()

    states = collect(17)
    assert (states[0] != states[1]).any(dim=-1).all()
    assert torch.equal(states, collect(17))
    assert (states != collect(18)).any(dim=-1).all()

    # Inherit the default used by other tasks. They must keep their own seeding.
    monkeypatch.delattr(type(task), "seed_batched_envs")
    with patch.object(
        SerialEnv, "set_seed", autospec=True, side_effect=SerialEnv.set_seed
    ) as seed_env:
        collect(17)
        seed_env.assert_not_called()


@_requires_mamujoco
@pytest.mark.parametrize(
    "setting,value",
    [
        ("agent_conf", None),
        ("agent_conf", "0x2"),
        ("agent_conf", "1x1"),
        ("agent_obsk", -1),
        ("max_cycles", 0),
        ("max_cycles", -1),
    ],
)
def test_invalid_config(setting, value):
    task = MaMuJoCoTask.MANY_SEGMENT_SWIMMER.get_from_yaml()
    task.config[setting] = value
    with pytest.raises(ValueError, match=setting):
        _make_env(task)
