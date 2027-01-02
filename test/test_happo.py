#  Copyright (c) Meta Platforms, Inc. and affiliates.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
#

from dataclasses import replace

import pytest
import torch
from benchmarl.algorithms import EnsembleAlgorithmConfig, HappoConfig, MappoConfig
from benchmarl.algorithms.happo import HappoLoss
from benchmarl.environments import VmasTask
from benchmarl.environments.vmas.common import VmasClass
from benchmarl.experiment import Experiment
from benchmarl.hydra_config import load_algorithm_config_from_hydra
from benchmarl.models import Deepsets, DeepsetsConfig, Mlp, MlpConfig
from hydra import compose, initialize
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor
from torch import nn
from torch.distributions import Categorical
from torchrl.data import Composite, Unbounded
from torchrl.envs.transforms import UnsqueezeTransform
from torchrl.modules import IndependentNormal, MaskedCategorical, ProbabilisticActor
from utils import _has_vmas


def _loss_and_batch(continuous=False, **kwargs):
    torch.manual_seed(23)
    if continuous:
        net = nn.Sequential(nn.Linear(4, 4), NormalParamExtractor())
        keys = ["loc", "scale"]
        distribution = IndependentNormal
    else:
        net = nn.Linear(4, 3)
        keys = ["logits"]
        distribution = Categorical
    actor = ProbabilisticActor(
        module=TensorDictModule(net, ["obs"], keys),
        in_keys=keys,
        out_keys=["action"],
        distribution_class=distribution,
        return_log_prob=True,
        log_prob_key="log_prob",
    )
    critic = TensorDictModule(nn.Linear(4, 1), ["obs"], ["state_value"])
    loss = HappoLoss(
        actor_network=actor, critic_network=critic, clip_epsilon=0.2, **kwargs
    )
    loss.set_keys(sample_log_prob="log_prob")
    batch = TensorDict({"obs": torch.randn(2, 3, 4)}, batch_size=[2])
    with torch.no_grad():
        actor(batch)
        critic(batch)
    batch["advantage"] = torch.tensor([[2.0, -1.0, 3.0], [-2.0, 1.0, -3.0]]).unsqueeze(
        -1
    )
    batch["value_target"] = torch.zeros(2, 3, 1)
    return loss, batch


@pytest.mark.parametrize("continuous", [False, True])
def test_surrogate_and_stop_gradient(continuous):
    loss, batch = _loss_and_batch(continuous, clip_value=True, entropy_coeff=0.03)
    ratios = torch.tensor([[1.5, 1.5, 0.9], [0.5, 0.5, 1.1]])
    batch["log_prob"] -= ratios.log()
    factor = torch.tensor([[1.5, 0.7, 1.3], [1.2, 0.4, 2.0]], requires_grad=True)
    batch[loss.factor_key] = factor
    advantage = batch["advantage"].squeeze(-1)
    expected = -factor.detach() * torch.minimum(
        ratios * advantage, ratios.clamp(0.8, 1.2) * advantage
    )
    result = loss(batch)
    torch.testing.assert_close(result["loss_objective"], expected.mean())
    torch.testing.assert_close(result["clip_fraction"], torch.tensor(4 / 6))
    assert result["loss_critic"].ndim == 0
    assert result["value_clip_fraction"] == 0
    for i in range(3):
        selected = loss.forward_actor(batch, agent_index=i)
        torch.testing.assert_close(selected["loss_objective"], expected[:, i].mean())
        torch.testing.assert_close(selected["factor_mean"], factor[:, i].mean())
        torch.testing.assert_close(
            selected["loss_entropy"], -0.03 * selected["entropy"]
        )
        assert "loss_critic" not in selected.keys()
    result["loss_objective"].backward()
    assert factor.grad is None
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in loss.actor_network_params.values(True, True)
    )
    assert all(p.grad is None for p in loss.critic_network_params.values(True, True))


def test_normalization_and_behavior_correction():
    loss, batch = _loss_and_batch(
        normalize_advantage=True,
        normalize_advantage_exclude_dims=(-2,),
        max_importance_ratio=1.5,
        entropy_bonus=False,
        reduction="none",
    )
    # The ratio is 2.0 before the correction. Its 0.75 multiplier also
    # applies to the clipped ratio of 1.2.
    batch["log_prob"] -= torch.tensor(2.0).log()
    batch[loss.factor_key] = torch.tensor([0.5, 2.0])
    advantage = batch["advantage"][:, 1]
    normalized = (advantage - advantage.mean()) / advantage.std()
    expected = -torch.minimum(1.5 * normalized, 0.9 * normalized)
    result = loss.forward_actor(batch, agent_index=1)
    torch.testing.assert_close(
        result["loss_objective"], expected * batch[loss.factor_key].unsqueeze(-1)
    )
    assert "loss_entropy" not in result.keys()


@pytest.mark.parametrize("bound", [0.0, -1.0, float("nan")])
def test_invalid_log_ratio_clamp(bound):
    with pytest.raises(ValueError, match="log_ratio_clamp must be positive"):
        _loss_and_batch(log_ratio_clamp=bound)


@pytest.mark.parametrize("index", [-1, 3])
def test_invalid_agent_index(index):
    loss, batch = _loss_and_batch()
    with pytest.raises(IndexError, match="agent_index"):
        loss.forward_actor(batch, agent_index=index)


@pytest.mark.parametrize("sequence", [False, True])
def test_actor_metrics(sequence):
    loss, batch = _loss_and_batch()
    if sequence:
        batch = torch.stack([batch, batch.clone()], dim=1)
    keys = {"factor_mean", "factor_max", "factor_min", "ESS", "loss_objective"}
    assert keys <= set(loss.out_keys)
    assert len(loss.out_keys) == len(set(loss.out_keys))
    for index in (None, 1):
        result = loss.forward_actor(batch, agent_index=index)
        assert keys <= set(result.keys())
        torch.testing.assert_close(result["ESS"], torch.tensor(1.0))


def test_factor_broadcast_and_numerical_guards():
    loss, batch = _loss_and_batch(factor_key=("weights", "factor"))
    advantage = batch["advantage"]
    assert loss._prepare_factor(batch, advantage).eq(1).all()
    for shape in [(2,), (2, 1), (2, 3), (2, 3, 1)]:
        factor = torch.full(shape, 2.0, dtype=torch.float64, requires_grad=True)
        batch.set(loss.factor_key, factor)
        actual = loss._prepare_factor(batch, advantage)
        torch.testing.assert_close(actual, torch.full_like(advantage, 2))
        assert not actual.requires_grad
    batch.set(loss.factor_key, torch.tensor([[torch.nan, torch.inf, -torch.inf]] * 2))
    batch["log_prob"] = torch.tensor(
        [[torch.nan, torch.inf, -torch.inf], [1e6, -1e6, 0.0]]
    )
    result = loss.forward_actor(batch)
    assert result["factor_mean"] == 1
    assert all(value.isfinite().all() for value in result.values())
    result["loss_objective"].backward()
    assert all(
        p.grad.isfinite().all() for p in loss.actor_network_params.values(True, True)
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("clip_epsilon", 0.0),
        ("clip_epsilon", -0.1),
        ("entropy_coef", -1.0),
        ("critic_coef", -1.0),
        ("lmbda", -0.1),
        ("lmbda", 1.1),
        ("factor_clip", 0.99),
        ("loss_critic_type", "unknown"),
    ],
)
def test_invalid_config(key, value):
    config = replace(HappoConfig.get_from_yaml(), **{key: value})
    with pytest.raises(ValueError, match=key):
        config.get_algorithm(experiment=None)


def test_hydra_overrides():
    with initialize(version_base=None, config_path="../benchmarl/conf"):
        cfg = compose(
            config_name="config",
            overrides=[
                "task=vmas/balance",
                "algorithm=happo",
                "algorithm.fixed_order=true",
                "algorithm.factor_clip=5.0",
            ],
        )
    assert load_algorithm_config_from_hydra(cfg.algorithm) == replace(
        HappoConfig.get_from_yaml(), fixed_order=True, factor_clip=5.0
    )


GROUPS = {"group_1": ["agent_0", "agent_1"], "group_2": ["agent_2"]}


@pytest.fixture
def make_experiment(experiment_config):
    if not _has_vmas:
        pytest.skip("VMAS not found")
    config = replace(
        experiment_config,
        max_n_iters=1,
        on_policy_collected_frames_per_batch=8,
        on_policy_minibatch_size=8,
        evaluation=False,
        render=False,
        loggers=[],
        create_json=False,
        checkpoint_interval=0,
        share_policy_params=False,
        prefer_continuous_actions=False,
        lr=0.005,
    )

    def make(
        algorithm=None,
        model=None,
        task=VmasTask.NAVIGATION,
        groups=None,
        n_agents=3,
        **options,
    ):
        task = task.get_from_yaml()
        task.config.update(max_steps=4, n_agents=n_agents)
        if groups is not None:
            task.config["group_map"] = groups
        return Experiment(
            task=task,
            algorithm_config=algorithm or HappoConfig.get_from_yaml(),
            model_config=model
            or MlpConfig(
                num_cells=[8], activation_class=nn.Tanh, layer_class=nn.Linear
            ),
            config=replace(config, **options),
            seed=17,
        )

    return make


def _group_batch(exp, batch, group="agents"):
    return exp.algorithm.process_batch(
        group, batch.exclude(*exp._get_excluded_keys(group))
    )


def test_process_batch_before_loss_setup(make_experiment, monkeypatch):
    exp = make_experiment()
    try:
        batch = next(iter(exp.collector)).detach()
        reference = _group_batch(exp, batch.clone())
        for losses in ({}, None):
            if losses is None:
                monkeypatch.delattr(exp, "losses")
            else:
                monkeypatch.setattr(exp, "losses", losses)
            result = _group_batch(exp, batch.clone())
            for key in ("advantage", "value_target"):
                torch.testing.assert_close(
                    result["agents", key], reference["agents", key]
                )
    finally:
        exp.close()


def test_double_precision_factors(make_experiment):
    exp = make_experiment()
    try:
        group = "agents"
        loss = exp.losses[group]
        assert loss.factor_key == (group, "happo_factor")
        batch = next(iter(exp.collector)).detach()
        data = _group_batch(exp, batch).apply(
            lambda t: t.double() if t.is_floating_point() else t
        )
        loss.double()
        exp.algorithm.on_train_batch_start(batch)
        before = loss.compute_action_log_prob(data)
        exp.algorithm.train_group(group, data)
        after = loss.compute_action_log_prob(data)
        assert data[loss.factor_key].is_contiguous()
        assert data[loss.factor_key].dtype == torch.float64
        assert loss.forward_actor(data)["factor_mean"].dtype == torch.float64
        product = torch.ones_like(before[..., :1])
        for i, factor in zip(
            exp.algorithm._last_agent_orders[group], exp.algorithm._last_factors[group]
        ):
            torch.testing.assert_close(factor, product, atol=1e-12, rtol=1e-12)
            product *= (after - before)[..., i : i + 1].exp()
        torch.testing.assert_close(
            exp.algorithm._cross_group_log_factor.exp(), product, atol=1e-12, rtol=1e-12
        )
    finally:
        exp.close()


@pytest.mark.parametrize("fixed", [True, False])
def test_sequential_product(make_experiment, fixed):
    config = replace(HappoConfig.get_from_yaml(), fixed_order=fixed)
    exp = make_experiment(
        config, max_n_iters=5, on_policy_n_minibatch_iters=2, on_policy_minibatch_size=4
    )
    algo = exp.algorithm
    loss = exp.losses["agents"]
    orders = set()
    try:
        for batch in exp.collector:
            algo.on_train_batch_start(batch)
            data = _group_batch(exp, batch.detach())
            before = loss.compute_action_log_prob(data)
            metrics = algo.train_group("agents", data)
            after = loss.compute_action_log_prob(data)
            ratios = (after - before).exp()
            order = algo._last_agent_orders["agents"]
            orders.add(tuple(order))
            assert sorted(order) == [0, 1, 2]
            product = torch.ones_like(ratios[..., :1])
            for step, agent in enumerate(order):
                factor = algo._last_factors["agents"][step]
                torch.testing.assert_close(factor, product)
                assert not factor.requires_grad
                if step:
                    # Simultaneous MAPPO would use unit weights for every actor.
                    assert not torch.allclose(factor, torch.ones_like(factor))
                product *= ratios[..., agent : agent + 1]
            torch.testing.assert_close(algo._cross_group_log_factor.exp(), product)
            assert {
                "loss_critic",
                "loss_objective",
                "grad_norm_loss_critic",
                "factor_max",
            } <= set(metrics.keys())
            assert metrics.batch_size == (1,)
            assert all(v.shape == (1,) and v.isfinite().all() for v in metrics.values())
            exp.collector.update_policy_weights_()
    finally:
        exp.close()
    if fixed:
        assert orders == {(0, 1, 2)}
    else:
        assert len(orders) > 1


@pytest.mark.parametrize("weight_decay", [0.0, 1e-2])
@pytest.mark.parametrize(
    "model",
    ["mlp_sequence_config", "gru_mlp_sequence_config", "lstm_mlp_sequence_config"],
)
def test_agent_isolation(make_experiment, request, monkeypatch, weight_decay, model):
    exp = make_experiment(
        replace(HappoConfig.get_from_yaml(), fixed_order=True, entropy_coef=0.01),
        model=request.getfixturevalue(model),
        adam_extra_kwargs={"weight_decay": weight_decay, "amsgrad": True},
        max_n_iters=2,
        on_policy_minibatch_size=4,
    )
    params = list(exp.losses["agents"].actor_network_params.values(True, True))
    assert {id(p) for p in params} == {
        id(p) for p in exp.algorithm._stacked_params["agents"]
    }
    optimizers = [
        exp.optimizers["agents"][f"loss_objective_agent_{i}"] for i in range(3)
    ]
    assert len({id(opt) for opt in optimizers}) == 3
    snapshots = []
    steps = []

    def before_step(optimizer, args, kwargs):
        i = optimizers.index(optimizer)
        steps.append(i)
        snapshots[:] = [p.detach().clone() for p in params]
        assert any(p.grad[i].count_nonzero() for p in params)
        for param in params:
            for j in range(3):
                if j != i:
                    assert not param.grad[j].count_nonzero()

    for optimizer in optimizers:
        optimizer.register_step_pre_hook(before_step)

    def after_step(batch, group):
        i = steps[-1]
        assert any(not torch.equal(p[i], old[i]) for p, old in zip(params, snapshots))
        for param, old in zip(params, snapshots):
            state = optimizers[i].state[param]
            assert state["step"].item() == steps.count(i)
            for j in range(3):
                if j != i:
                    assert torch.equal(param[j], old[j])
                    assert not state["exp_avg"][j].count_nonzero()
                    assert not state["exp_avg_sq"][j].count_nonzero()
                    assert not state["max_exp_avg_sq"][j].count_nonzero()
        return TensorDict({"active_agent": torch.tensor(float(i))}, batch_size=[])

    def after_group(metrics, group):
        assert metrics["active_agent"].item() == 1
        assert metrics["loss_critic"].isfinite().all()

    monkeypatch.setattr(exp, "_on_train_step", after_step)
    monkeypatch.setattr(exp, "_on_train_end", after_group)
    exp.run()
    assert steps == [0, 0, 1, 1, 2, 2] * 2
    for optimizer in optimizers:
        for param in params:
            assert optimizer.state[param]["step"].item() == 4


def test_deepsets_agent_isolation(make_experiment, monkeypatch):
    # Treat each VMAS observation as a singleton set for the DeepSets actor.
    monkeypatch.setattr(
        VmasClass,
        "get_env_transforms",
        lambda self, env: [UnsqueezeTransform(-2, in_keys=[("agents", "observation")])],
    )
    exp = make_experiment(
        replace(HappoConfig.get_from_yaml(), fixed_order=True),
        model=replace(
            DeepsetsConfig.get_from_yaml(),
            local_nn_num_cells=[],
            global_nn_num_cells=[],
            out_features_local_nn=3,
        ),
        adam_extra_kwargs={"weight_decay": 1e-2},
        max_n_iters=2,
    )
    algo = exp.algorithm
    actor = exp.losses["agents"].actor_network
    branches = next(
        m.local_deepsets for m in actor.modules() if isinstance(m, Deepsets)
    )
    assert isinstance(branches, nn.ModuleList)
    assert not algo._stacked_params["agents"]
    params = [list(branch.parameters()) for branch in branches]
    # A zero gradient on an active weight must still allow weight decay.
    for branch in params:
        branch[0].register_hook(torch.zeros_like)

    step_actor = algo._step_actor
    steps = [0, 0, 0]

    def check_step(group, agent, optimizer):
        before = {p: p.detach().clone() for branch in params for p in branch}
        step_actor(group, agent, optimizer)
        steps[agent] += 1
        for i, branch in enumerate(params):
            owner = exp.optimizers[group][f"loss_objective_agent_{i}"]
            for p in branch:
                if i != agent:
                    assert torch.equal(p, before[p])
                    assert p not in optimizer.state
                if steps[i]:
                    assert owner.state[p]["step"].item() == steps[i]
                else:
                    assert p not in owner.state
        weight = params[agent][0]
        assert not weight.grad.count_nonzero()
        assert not torch.equal(weight, before[weight])

    monkeypatch.setattr(algo, "_step_actor", check_step)
    exp.run()
    assert steps == [2, 2, 2]


def test_message_passing_isolation(make_experiment, mlp_sequence_config, monkeypatch):
    exp = make_experiment(model=mlp_sequence_config)
    actor = exp.losses["agents"].actor_network
    encoder = next(m for m in actor.modules() if isinstance(m, Mlp))

    def share_features(module, inputs, output):
        # Emulate a message-passing layer that reads other agents' embeddings.
        x = output[module.out_key]
        output[module.out_key] = x + x.mean(-2, keepdim=True)

    encoder.register_forward_hook(share_features)
    algo = exp.algorithm
    step_actor = algo._step_actor
    stacked = algo._stacked_params["agents"]
    assert stacked

    def check_step(group, agent, optimizer):
        before = [p.detach().clone() for p in stacked]
        step_actor(group, agent, optimizer)
        for p, old in zip(stacked, before):
            for j in range(3):
                if j != agent:
                    assert torch.equal(p[j], old[j])
                    assert not optimizer.state[p]["exp_avg"][j].count_nonzero()

    monkeypatch.setattr(algo, "_step_actor", check_step)
    exp.run()


def test_three_agent_contrast_with_mappo(make_experiment):
    happo = make_experiment(replace(HappoConfig.get_from_yaml(), fixed_order=True))
    mappo = make_experiment(MappoConfig.get_from_yaml())
    try:
        batch = next(iter(happo.collector)).detach()
        data = _group_batch(happo, batch)
        loss = happo.losses["agents"]
        baseline = mappo.losses["agents"]
        baseline.load_state_dict(loss.state_dict())
        # Direct forward can also compute GAE and the value target on demand.
        result = loss(data.exclude(("agents", "advantage"), ("agents", "value_target")))
        simultaneous = baseline(data)
        for key in ("loss_objective", "loss_critic"):
            torch.testing.assert_close(result[key], simultaneous[key])
        happo.algorithm.on_train_batch_start(batch)
        happo.algorithm.train_group("agents", data)
        ratios = (loss.compute_action_log_prob(data) - data["agents", "log_prob"]).exp()
        for i in (1, 2):
            factor = happo.algorithm._last_factors["agents"][i]
            torch.testing.assert_close(factor, ratios[..., :i].prod(-1, keepdim=True))
            assert not torch.allclose(factor, torch.ones_like(factor))
        # The last factor is still in the training batch. Only HAPPO uses it.
        baseline.load_state_dict(loss.state_dict())
        unit = baseline(data)["loss_objective"]
        torch.testing.assert_close(
            loss.forward_actor(data.exclude(loss.factor_key))["loss_objective"], unit
        )
        assert not torch.isclose(loss.forward_actor(data)["loss_objective"], unit)
    finally:
        happo.close()
        mappo.close()


def test_single_agent_matches_mappo(make_experiment, monkeypatch):
    happo = make_experiment(n_agents=1)
    mappo = make_experiment(MappoConfig.get_from_yaml(), n_agents=1)
    try:
        batch = next(iter(happo.collector)).detach()
        data = _group_batch(happo, batch)
        hap_loss = happo.losses["agents"]
        map_loss = mappo.losses["agents"]
        map_loss.load_state_dict(hap_loss.state_dict())

        # Feed the same minibatch in the same order to both optimizers, including
        # the separately sampled HAPPO critic, for a bitwise comparison.
        def ordered_sample(buffer):
            sample = buffer.sample

            def sample_in_order():
                minibatch = sample()
                return minibatch[minibatch["index"].argsort()]

            return sample_in_order

        for exp in (happo, mappo):
            buffer = exp.replay_buffers["agents"]
            monkeypatch.setattr(buffer, "sample", ordered_sample(buffer))
        happo.algorithm.on_train_batch_start(batch)
        result = happo.algorithm.train_group("agents", data.clone())
        baseline = mappo._train_group("agents", data.clone())
        for key in ("loss_objective", "loss_entropy", "loss_critic"):
            assert torch.equal(result[key], baseline[key])
        torch.testing.assert_close(
            dict(hap_loss.named_parameters()),
            dict(map_loss.named_parameters()),
            rtol=0,
            atol=0,
        )
    finally:
        happo.close()
        mappo.close()


@pytest.mark.parametrize(
    "cross_group,fixed", [(True, True), (True, False), (False, False)]
)
def test_cross_group_product(make_experiment, cross_group, fixed, monkeypatch):
    config = replace(
        HappoConfig.get_from_yaml(), cross_group_factor=cross_group, fixed_order=fixed
    )
    exp = make_experiment(config, groups=GROUPS, max_n_iters=6)
    algo = exp.algorithm
    orders = []
    product = None
    train = algo.train_group

    def check_group(group, batch):
        nonlocal product
        if len(orders) % 2 == 0 or not cross_group:
            product = torch.ones(*batch.batch_size, 1)
        orders.append(group)
        loss = exp.losses[group]
        before = loss.compute_action_log_prob(batch)
        result = train(group, batch)
        torch.testing.assert_close(algo._last_factors[group][0], product)
        after = loss.compute_action_log_prob(batch)
        product *= (after - before).exp().prod(-1, keepdim=True)
        if cross_group:
            torch.testing.assert_close(algo._cross_group_log_factor.exp(), product)
            assert not torch.allclose(product, torch.ones_like(product))
        return result

    monkeypatch.setattr(algo, "train_group", check_group)
    exp.run()
    permutations = set(zip(orders[::2], orders[1::2]))
    if cross_group and not fixed:
        assert permutations == {tuple(GROUPS), tuple(reversed(GROUPS))}
    else:
        assert permutations == {tuple(GROUPS)}


def test_shared_actor_and_factor_clip(make_experiment):
    config = replace(HappoConfig.get_from_yaml(), fixed_order=True, factor_clip=1.01)
    with pytest.warns(UserWarning, match="share_policy_params=False") as warnings:
        exp = make_experiment(config, groups=GROUPS, share_policy_params=True)
    assert sum("share_policy_params=False" in str(w.message) for w in warnings) == 1
    algo = exp.algorithm
    exp.run()
    assert algo._last_agent_orders == {"group_1": [None], "group_2": [None]}
    factor = algo._last_factors["group_2"][0]
    assert factor.min() >= 1 / config.factor_clip
    assert factor.max() <= config.factor_clip
    assert (factor != 1).any()
    ratios = torch.tensor([1e5, -1e5, torch.inf, -torch.inf, torch.nan])
    bounded = algo._update_log_factor(torch.zeros_like(ratios), ratios)
    torch.testing.assert_close(bounded.exp(), torch.tensor([1.01, 1 / 1.01, 1, 1, 1]))


def test_masked_categorical(make_experiment):
    exp = make_experiment(groups=GROUPS)
    try:
        algorithm = exp.algorithm
        group = "group_1"
        n = exp.action_spec[group, "action"].space.n
        algorithm.action_mask_spec = Composite(
            {
                group: Composite(
                    {"action_mask": Unbounded(shape=(2, n), dtype=torch.bool)},
                    shape=(2,),
                )
            }
        )
        batch = next(iter(exp.collector)).detach()
        mask = torch.ones(*batch.batch_size, 2, n, dtype=torch.bool)
        mask[..., 0] = False
        batch.set((group, "action_mask"), mask)
        policy = algorithm._get_policy_for_loss(
            group, exp.model_config, continuous=False
        )
        dist = policy.get_dist(batch)
        assert isinstance(dist, MaskedCategorical)
        assert dist.probs[..., 0].eq(0).all()
        batch.set((group, "action"), dist.sample())
        batch.set((group, "log_prob"), dist.log_prob(batch[group, "action"]).detach())
        loss, _ = algorithm._get_loss(group, policy, continuous=False)
        torch.testing.assert_close(
            loss.compute_action_log_prob(batch), batch[group, "log_prob"]
        )
        batch.set((group, "advantage"), torch.ones(*batch.batch_size, 2, 1))
        assert loss.forward_actor(batch, 1)["loss_objective"].isfinite()
        unmasked = algorithm._get_policy_for_loss(
            "group_2", exp.model_config, continuous=False
        )
        assert isinstance(unmasked.get_dist(batch), Categorical)
    finally:
        exp.close()


@pytest.mark.parametrize(
    "task,continuous,tanh",
    [
        (VmasTask.BALANCE, True, True),
        (VmasTask.BALANCE, False, False),
        (VmasTask.NAVIGATION, True, False),
        (VmasTask.NAVIGATION, False, False),
    ],
)
def test_vmas_minibatch_advantage(make_experiment, task, continuous, tanh):
    config = replace(
        HappoConfig.get_from_yaml(), minibatch_advantage=True, use_tanh_normal=tanh
    )
    exp = make_experiment(
        config,
        task=task,
        prefer_continuous_actions=continuous,
        on_policy_minibatch_size=4,
    )
    exp.run()
    assert exp.total_frames == 8
    assert all(p.isfinite().all() for p in exp.losses["agents"].parameters())


def test_unshared_critics(make_experiment):
    exp = make_experiment(
        replace(HappoConfig.get_from_yaml(), share_param_critic=False)
    )
    params = list(exp.losses["agents"].critic_network_params.values(True, True))
    before = [p.detach().clone() for p in params]
    exp.run()
    for i in range(3):
        assert any(not torch.equal(p[i], old[i]) for p, old in zip(params, before))
    assert all(p.isfinite().all() for p in params)


def test_global_state_critic(make_experiment, monkeypatch):
    # Use the concatenated observations as the global state for both GAE inputs.
    def state_spec(self, env):
        obs = self.observation_spec(env)["agents", "observation"]
        return Composite(state=Unbounded(shape=(obs.shape.numel(),)))

    def add_state(batch):
        for td in (batch, batch["next"]):
            td["state"] = td["agents", "observation"].flatten(-2)

    monkeypatch.setattr(VmasClass, "state_spec", state_spec)
    exp = make_experiment()
    monkeypatch.setattr(exp, "_on_batch_collected", add_state)
    loss = exp.losses["agents"]
    assert loss.critic_network.in_keys == ["state"]
    params = list(loss.critic_network_params.values(True, True))
    before = [p.detach().clone() for p in params]
    exp.run()
    assert any(not torch.equal(p, old) for p, old in zip(params, before))
    assert all(p.isfinite().all() for p in params)


def test_collect_with_grad(make_experiment, monkeypatch):
    exp = make_experiment(
        collect_with_grad=True, prefer_continuous_actions=True, max_n_iters=2
    )
    collected = []

    def check_collection(batch):
        collected.append(batch["agents", "log_prob"].requires_grad)

    monkeypatch.setattr(exp, "_on_batch_collected", check_collection)
    exp.run()
    assert collected == [True, True]
    assert exp.total_frames == 16
    factors = exp.algorithm._last_factors["agents"]
    assert all(not f.requires_grad and f.isfinite().all() for f in factors)
    assert not torch.allclose(factors[-1], torch.ones_like(factors[-1]))


@pytest.mark.parametrize(
    "model", ["gru_mlp_sequence_config", "lstm_mlp_sequence_config"]
)
def test_recurrent_factor_resets(make_experiment, request, monkeypatch, model):
    # Six time steps per batch straddle four-step episodes.
    exp = make_experiment(
        model=request.getfixturevalue(model),
        max_n_iters=3,
        on_policy_collected_frames_per_batch=12,
        on_policy_minibatch_size=6,
    )
    algo = exp.algorithm
    train = algo.train_group
    starts = []

    def check_group(group, batch):
        assert batch.batch_size == (2, 6)
        starts.append(batch["is_init"][:, 0].all().item())
        assert batch["is_init"][:, 1:].any()
        loss = exp.losses[group]
        before = loss.compute_action_log_prob(batch)
        metrics = train(group, batch)
        ratios = (loss.compute_action_log_prob(batch) - before).exp()
        product = torch.ones_like(ratios[..., :1])
        assert len(algo._last_factors[group]) == 3
        for agent, factor in zip(
            algo._last_agent_orders[group], algo._last_factors[group]
        ):
            assert factor.isfinite().all()
            torch.testing.assert_close(factor, product)
            product *= ratios[..., agent : agent + 1]
        torch.testing.assert_close(algo._cross_group_log_factor.exp(), product)
        assert not torch.allclose(product, torch.ones_like(product))
        assert all(v.isfinite().all() for v in metrics.values())
        return metrics

    monkeypatch.setattr(algo, "train_group", check_group)
    exp.run()
    assert starts == [True, False, True]


def test_ensemble(make_experiment):
    config = EnsembleAlgorithmConfig(
        {"group_1": HappoConfig.get_from_yaml(), "group_2": MappoConfig.get_from_yaml()}
    )
    exp = make_experiment(config, groups=GROUPS)
    initial = {
        g: [p.detach().clone() for p in loss.parameters()]
        for g, loss in exp.losses.items()
    }
    exp.run()
    assert len(exp.algorithm.algorithms_map["group_1"]._last_factors["group_1"]) == 2
    for group, loss in exp.losses.items():
        assert any(
            not torch.equal(p, old) for p, old in zip(loss.parameters(), initial[group])
        )


def test_checkpoint(make_experiment):
    exp = make_experiment(checkpoint_at_end=True)
    exp.run()
    path = exp.folder_name / "checkpoints" / "checkpoint_8.pt"
    loaded = Experiment.reload_from_file(str(path), experiment_patch={"max_n_iters": 2})
    assert loaded.algorithm_config == exp.algorithm_config
    assert loaded.total_frames == 8
    assert loaded.n_iters_performed == 1
    torch.testing.assert_close(
        dict(exp.losses["agents"].named_parameters()),
        dict(loaded.losses["agents"].named_parameters()),
        rtol=0,
        atol=0,
    )
    loaded.run()
    assert loaded.n_iters_performed == 2
