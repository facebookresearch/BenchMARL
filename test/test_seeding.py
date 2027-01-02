#  Copyright (c) Meta Platforms, Inc. and affiliates.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

import os
from types import SimpleNamespace

import pytest
import torch

from benchmarl.experiment import Experiment
from tensordict import TensorDict
from torchrl.data import Composite, Unbounded
from torchrl.envs import EnvBase, RewardSum


class RandomInitEnv(EnvBase):
    """Single env whose initial observation is random, seeded via _set_seed."""

    def __init__(self, seed=None, seedable=True):
        super().__init__()
        self.seedable = seedable
        self._generator = torch.Generator()
        if seed is not None:
            self.set_seed(seed)
        else:
            self._generator.manual_seed(int.from_bytes(os.urandom(4)))
        self.observation_spec = Composite(
            {"agents": Composite({"observation": Unbounded((1, 2))}, shape=(1,))},
            shape=(),
        )
        self.action_spec = Composite(
            {"agents": Composite({"action": Unbounded((1, 1))}, shape=(1,))}, shape=()
        )
        self.reward_spec = Composite(
            {"agents": Composite({"reward": Unbounded((1, 1))}, shape=(1,))}, shape=()
        )
        self.done_spec = Composite(
            {"done": Unbounded((1,), dtype=torch.bool)}, shape=()
        )

    def _set_seed(self, seed):
        if not self.seedable:
            raise NotImplementedError
        if seed is not None:
            self._generator.manual_seed(seed)

    def _reset(self, tensordict=None, **kwargs):
        return TensorDict(
            {
                "agents": TensorDict(
                    {"observation": torch.randn(1, 2, generator=self._generator)},
                    batch_size=(1,),
                ),
                "done": torch.zeros(1, dtype=torch.bool),
            },
            batch_size=(),
        )

    def _step(self, tensordict):
        td = self._reset()
        td.set(("agents", "reward"), torch.zeros(1, 1))
        return td


class FakeTask:
    def __init__(self, seedable=True):
        self.seedable = seedable

    def get_env_fun(self, num_envs, continuous_actions, seed, device):
        # Unseedable envs (MeltingPot) drop the seed, like the real task
        return lambda: RandomInitEnv(
            seed=seed if self.seedable else None, seedable=self.seedable
        )

    def get_env_transforms(self, env):
        return []

    def get_reward_sum_transform(self, env):
        return RewardSum(
            in_keys=[("agents", "reward")], out_keys=[("agents", "episode_reward")]
        )

    def observation_spec(self, env):
        return env.observation_spec

    def info_spec(self, env):
        return Composite(shape=env.batch_size)

    def state_spec(self, env):
        return Composite(shape=env.batch_size)

    def action_mask_spec(self, env):
        return Composite(shape=env.batch_size)

    def action_spec(self, env):
        return env.action_spec

    def group_map(self, env):
        return {"agents": ["agent_0"]}

    def max_steps(self, env):
        return 10


def make_experiment(seed=0, parallel=False, seedable=True, n_envs=4):
    experiment = Experiment.__new__(Experiment)
    experiment.task = FakeTask(seedable=seedable)
    experiment.seed = seed
    experiment.continuous_actions = True
    experiment.algorithm_config = SimpleNamespace(on_policy=lambda: True)
    experiment.model_config = SimpleNamespace(is_rnn=False)
    experiment.config = SimpleNamespace(
        evaluation_episodes=1,
        sampling_device="cpu",
        parallel_collection=parallel,
        n_envs_per_worker=lambda on_policy: n_envs,
    )
    experiment._setup_task()
    return experiment


@pytest.mark.parametrize("parallel", [False, True])
def test_batched_workers_distinct_and_reproducible(parallel):
    n_envs = 2 if parallel else 4
    obs = []
    for _ in range(2):
        experiment = make_experiment(parallel=parallel, n_envs=n_envs)
        env = experiment.env_func()
        obs.append(env.reset()["agents", "observation"])
        env.close()
        experiment.test_env.close()
    # Workers start from distinct initial states
    assert len(torch.unique(obs[0], dim=0)) == n_envs
    # Same experiment seed reproduces them exactly
    assert torch.equal(obs[0], obs[1])


def test_unseedable_env_still_works():
    # MeltingPot-like envs raise on set_seed; they keep working unseeded
    experiment = make_experiment(seedable=False)
    env = experiment.env_func()
    assert env.reset()["agents", "observation"].shape == (4, 1, 2)
    env.close()
    experiment.test_env.close()


def test_no_seed_workers_distinct():
    experiment = make_experiment(seed=None)
    env = experiment.env_func()
    obs = env.reset()["agents", "observation"]
    assert len(torch.unique(obs, dim=0)) == 4
    env.close()
    experiment.test_env.close()
