#  Copyright (c) Meta Platforms, Inc. and affiliates.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

import copy

import pytest
import torch
from benchmarl.algorithms import IppoConfig
from benchmarl.environments import VmasTask
from benchmarl.environments.vmas.common import VmasClass
from benchmarl.experiment import Experiment
from torchrl.envs.transforms import Compose, VecNorm
from utils import _has_vmas


class VecNormVmasClass(VmasClass):
    nested = False

    def get_env_transforms(self, env):
        vecnorm = VecNorm(in_keys=[("agents", "observation")])
        return [Compose(vecnorm)] if self.nested else [vecnorm]


class NestedVecNormVmasClass(VecNormVmasClass):
    nested = True


def _make_experiment(
    experiment_config, mlp_sequence_config, save_folder, cls=VecNormVmasClass
):
    task = VmasTask.BALANCE.get_from_yaml()
    task = cls(name=task.name, config=task.config)
    config = copy.deepcopy(experiment_config)
    save_folder.mkdir(parents=True, exist_ok=True)
    config.save_folder = str(save_folder)
    config.render = False
    config.max_n_iters = 2
    return Experiment(
        algorithm_config=IppoConfig.get_from_yaml(),
        model_config=mlp_sequence_config,
        seed=0,
        config=config,
        task=task,
    )


def _vecnorm(transforms):
    return next(m for m in transforms.modules() if isinstance(m, VecNorm))


def _vecnorm_state(transforms):
    return _vecnorm(transforms).state_dict()["_extra_state"]


def _assert_same_state(state_1, state_2):
    assert state_1 is not None and state_2 is not None
    assert state_1.keys() == state_2.keys()
    for key in state_1:
        assert torch.equal(state_1[key], state_2[key])


@pytest.mark.skipif(not _has_vmas, reason="VMAS not found")
@pytest.mark.parametrize("cls", [VecNormVmasClass, NestedVecNormVmasClass])
def test_eval_transforms_synced_and_checkpointed(
    experiment_config, mlp_sequence_config, tmp_path, cls
):
    experiment = _make_experiment(
        experiment_config, mlp_sequence_config, tmp_path / "train", cls
    )
    experiment.run()

    # Evaluation uses the VecNorm statistics learned in training...
    experiment.evaluate()
    train_state = _vecnorm_state(experiment._train_env_transforms)
    test_state = _vecnorm_state(experiment._test_env_transforms)
    _assert_same_state(train_state, test_state)

    # ...and does not update them (test transforms are always frozen).
    assert _vecnorm(experiment._test_env_transforms).frozen
    assert not _vecnorm(experiment._train_env_transforms).frozen
    experiment.evaluate()
    _assert_same_state(test_state, _vecnorm_state(experiment._test_env_transforms))

    # Extra envs get cloned transforms, not the live training ones.
    extra_env = experiment.env_func()
    assert _vecnorm(extra_env.transform) is not _vecnorm(
        experiment._train_env_transforms
    )

    # Checkpoint round-trip preserves the transform state in both envs.
    checkpoint = (
        experiment.folder_name
        / "checkpoints"
        / f"checkpoint_{experiment.total_frames}.pt"
    )
    state_dict = torch.load(checkpoint, weights_only=False)
    assert "env_transforms" in state_dict
    restored = _make_experiment(
        experiment_config, mlp_sequence_config, tmp_path / "restored", cls
    )
    restored.load_state_dict(state_dict)
    _assert_same_state(train_state, _vecnorm_state(restored._test_env_transforms))
    _assert_same_state(train_state, _vecnorm_state(restored._train_env_transforms))

    # Old checkpoints without env transform state still load.
    del state_dict["env_transforms"]
    restored_old = _make_experiment(
        experiment_config, mlp_sequence_config, tmp_path / "restored_old", cls
    )
    restored_old.load_state_dict(state_dict)
    _assert_same_state(train_state, _vecnorm_state(restored_old._test_env_transforms))
