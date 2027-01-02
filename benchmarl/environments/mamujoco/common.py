#  Copyright (c) Meta Platforms, Inc. and affiliates.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
#

from typing import Callable, List, Optional

from torchrl.envs import DoubleToFloat, EnvBase, PettingZooWrapper, Transform

from benchmarl.environments.common import Task
from benchmarl.environments.pettingzoo.common import PettingZooClass
from benchmarl.utils import DEVICE_TYPING


class MaMuJoCoClass(PettingZooClass):
    """Cooperative MuJoCo control with local observations and a global state."""

    seed_batched_envs = True

    def get_env_fun(
        self,
        num_envs: int,
        continuous_actions: bool,
        seed: Optional[int],
        device: DEVICE_TYPING,
    ) -> Callable[[], EnvBase]:
        from ._env import agent_groups, make_parallel_env

        config = self.config.copy()
        scenario = "".join(part.capitalize() for part in self.name.split("_"))

        def make_env():
            env = make_parallel_env(scenario=scenario, **config)
            try:
                return PettingZooWrapper(
                    env=env,
                    group_map=agent_groups(env),
                    return_state=True,
                    seed=seed,
                    device=device,
                )
            except Exception:
                env.close()
                raise

        return make_env

    def get_env_transforms(self, env: EnvBase) -> List[Transform]:
        return [DoubleToFloat()]

    def supports_continuous_actions(self) -> bool:
        return True

    def supports_discrete_actions(self) -> bool:
        return False

    def has_state(self) -> bool:
        return True

    def info_spec(self, env: EnvBase):
        return None

    @staticmethod
    def env_name() -> str:
        return "mamujoco"


class MaMuJoCoTask(Task):
    """Multi-Agent MuJoCo tasks from Gymnasium-Robotics.

    Each scenario has one default configuration. To use six agents instead
    of two in HalfCheetah, load the task and change its partition before
    creating the experiment:

    .. code-block:: python

        from benchmarl.environments import MaMuJoCoTask

        task = MaMuJoCoTask.HALF_CHEETAH.get_from_yaml()
        task.config["agent_conf"] = "6x1"

    See the `MaMuJoCo documentation <https://robotics.farama.org/envs/MaMuJoCo/>`_
    for valid partitions. The two inverted pendulum tasks are single-agent.
    A null observation radius or partition selects single-agent control in
    the native API. ManySegment tasks require a partition to build the model.

    Agents with equal observation and action shapes form a group. Each agent
    sees a local observation, receives the shared reward and can use the
    global state for centralized training. The adapter omits simulator
    info fields because their keys change between reset and step.
    Pusher uses the joint names for shoulder lift and pan to keep the local
    observation order stable across workers on Gymnasium-Robotics 1.4.3.
    """

    ANT = None
    COUPLED_HALF_CHEETAH = None
    HALF_CHEETAH = None
    HOPPER = None
    HUMANOID = None
    HUMANOID_STANDUP = None
    INVERTED_DOUBLE_PENDULUM = None
    INVERTED_PENDULUM = None
    MANY_SEGMENT_ANT = None
    MANY_SEGMENT_SWIMMER = None
    PUSHER = None
    REACHER = None
    SWIMMER = None
    WALKER2D = None

    @staticmethod
    def associated_class():
        return MaMuJoCoClass
