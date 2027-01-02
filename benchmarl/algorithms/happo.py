#  Copyright (c) Meta Platforms, Inc. and affiliates.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
#

import math
import warnings
from dataclasses import dataclass, MISSING
from typing import Dict, Iterable, List, Optional, Tuple, Type

import torch
from tensordict import TensorDict, TensorDictBase
from tensordict.nn import dispatch, TensorDictModule, TensorDictSequential
from tensordict.utils import NestedKey
from torchrl.objectives import ClipPPOLoss

from benchmarl.algorithms.common import Algorithm, AlgorithmConfig
from benchmarl.algorithms.mappo import Mappo


class HappoLoss(ClipPPOLoss):
    """Clipped PPO weighted by the detached probability ratios of earlier agents."""

    def __init__(
        self,
        actor_network=None,
        critic_network=None,
        *,
        factor_key: NestedKey = "happo_factor",
        log_ratio_clamp: float = 20.0,
        **kwargs,
    ):
        if not log_ratio_clamp > 0:
            raise ValueError("log_ratio_clamp must be positive")
        super().__init__(actor_network, critic_network, **kwargs)
        self.factor_key = factor_key
        self.log_ratio_clamp = log_ratio_clamp

    @ClipPPOLoss.out_keys.getter
    def out_keys(self):
        if self._out_keys is None:
            super().out_keys.extend(["factor_mean", "factor_max", "factor_min"])
        return self._out_keys

    def _prepare_factor(
        self, tensordict: TensorDictBase, advantage: torch.Tensor
    ) -> torch.Tensor:
        factor = tensordict.get(self.factor_key, None)
        if factor is None:
            return torch.ones_like(advantage)
        factor = factor.detach().to(device=advantage.device, dtype=advantage.dtype)
        factor = torch.where(torch.isfinite(factor), factor, 1.0)
        while factor.ndim < advantage.ndim:
            factor = factor.unsqueeze(-1)
        return factor.expand_as(advantage)

    @torch.no_grad()
    def compute_action_log_prob(self, tensordict: TensorDictBase) -> torch.Tensor:
        """Re-evaluate the collected actions without overwriting rollout fields."""
        log_prob, _, _ = self._get_cur_log_prob(tensordict.clone(False))
        if isinstance(log_prob, TensorDictBase):
            # Sum action heads and event dimensions, preserving the agent axis.
            log_prob = sum(
                head.reshape(
                    *tensordict.batch_size, head.shape[tensordict.ndim], -1
                ).sum(-1)
                for head in log_prob.values(True, True)
            )
        return log_prob.detach()

    def _compute_advantage(self, tensordict: TensorDictBase) -> None:
        if self.critic_network is None:
            raise RuntimeError("Computing an advantage requires a critic.")
        self.value_estimator(
            tensordict,
            params=self._cached_critic_network_params_detached,
            target_params=self.target_critic_network_params,
        )

    def forward_actor(
        self, tensordict: TensorDictBase, agent_index: Optional[int] = None
    ) -> TensorDictBase:
        """Compute only the selected actor's surrogate and entropy losses."""
        tensordict = tensordict.clone(False)
        advantage = tensordict.get(
            self.tensor_keys.advantage, None, as_padded_tensor=True
        )
        update_norm = advantage is None
        if advantage is None:
            self._compute_advantage(tensordict)
            advantage = tensordict.get(self.tensor_keys.advantage)
        if agent_index is not None and not 0 <= agent_index < advantage.shape[-2]:
            raise IndexError(
                f"agent_index {agent_index} is out of bounds for {advantage.shape[-2]} agents"
            )
        advantage = self._maybe_normalize_advantage(
            advantage, tensordict, update_norm=update_norm
        )
        adv_shape = advantage.shape[:-1]
        log_weight, dist, kl_approx, log_is_weight = self._log_weight(
            tensordict, adv_shape=adv_shape
        )
        factor = self._prepare_factor(tensordict, advantage)
        if agent_index is not None:
            index = (..., slice(agent_index, agent_index + 1), slice(None))
            log_weight = log_weight[index]
            if log_is_weight is not None:
                log_is_weight = log_is_weight[index]
            kl_approx = kl_approx[index]
            advantage = advantage[index]
            factor = factor[index]

        log_weight_clip = log_weight.clamp(*self._clip_bounds)
        clip_fraction = (log_weight_clip != log_weight).to(log_weight.dtype).mean()
        if log_is_weight is not None:
            log_weight = log_weight + log_is_weight
            log_weight_clip = log_weight_clip + log_is_weight

        bound = self.log_ratio_clamp
        log_ratio = log_weight.nan_to_num().clamp(-bound, bound)
        ratio = log_ratio.exp()
        ratio_clip = log_weight_clip.nan_to_num().clamp(-bound, bound).exp()
        weighted_advantage = factor * advantage
        gain = torch.minimum(
            ratio * weighted_advantage, ratio_clip * weighted_advantage
        )
        with torch.no_grad():
            lw = log_ratio.squeeze(-1)
            ess = (2 * lw.logsumexp(0) - (2 * lw).logsumexp(0)).exp() / lw.shape[0]
            kl = torch.where(torch.isfinite(kl_approx), kl_approx, 0.0).mean()

        out = TensorDict(
            {
                "loss_objective": self._reduce_loss(-gain, tensordict).squeeze(-1),
                "clip_fraction": clip_fraction,
                "kl_approx": kl,
                "ESS": ess.mean(),
                "max_ratio": ratio.detach().max(),
                "mean_ratio": ratio.detach().mean(),
                "factor_mean": factor.mean(),
                "factor_max": factor.max(),
                "factor_min": factor.min(),
            },
            batch_size=[],
        )
        if self.entropy_bonus:
            entropy = self._get_entropy(dist, adv_shape=adv_shape)
            if agent_index is not None:
                entropy = entropy[index]
            loss_entropy = self._weighted_loss_entropy(entropy)
            if isinstance(entropy, TensorDictBase):
                entropy = entropy.sum(dim="feature", reduce=True)
            out.set("entropy", entropy.detach().mean())
            out.set(
                "loss_entropy", self._reduce_loss(loss_entropy, tensordict).squeeze(-1)
            )
        self._clear_weakrefs(
            tensordict,
            out,
            "actor_network_params",
            "critic_network_params",
            "target_actor_network_params",
            "target_critic_network_params",
        )
        return out

    def forward_critic(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Evaluate the centralized critic once for the entire group."""
        tensordict = tensordict.clone(False)
        loss, clip_fraction, variance = self.loss_critic(tensordict)
        out = TensorDict(
            {"loss_critic": self._reduce_loss(loss, tensordict).squeeze(-1)},
            batch_size=[],
        )
        if clip_fraction is not None:
            out.set("value_clip_fraction", clip_fraction)
        if variance is not None:
            out.set("explained_variance", variance)
        return out

    @dispatch
    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        if tensordict.get(self.tensor_keys.advantage, None) is None:
            # Keep the value target generated alongside the advantage for the critic.
            tensordict = tensordict.clone(False)
            self._compute_advantage(tensordict)
        out = self.forward_actor(tensordict)
        if self._has_critic:
            out.update(self.forward_critic(tensordict))
        return out


class Happo(Mappo):
    """Heterogeneous-Agent PPO with sequential policy updates and a centralized critic.

    HetMAPPO updates independent policies simultaneously. HAPPO
    (`Kuba et al. <https://arxiv.org/abs/2109.11251>`__) updates them in
    sequence, weighting each agent's advantage by the product of the preceding
    agents' new-to-old action probability ratios on the same rollout.
    Set ``experiment.share_policy_params=False`` for independent actors.
    A shared policy is updated once per group. Custom actors using an
    ``nn.ModuleList`` of length ``n_agents`` should store one branch per
    agent in group order, as in DeepSets and GNNs.

    Args:
        share_param_critic (bool): Share one centralized value function across
            agents in a group. Otherwise, each agent has its own centralized critic.
        clip_epsilon (float): PPO clipping threshold for the active policy's ratio.
        entropy_coef (float): Weight of the entropy bonus in the actor objective.
        critic_coef (float): Multiplier for the value loss.
        loss_critic_type (str): Value loss function, one of "l1", "l2" or "smooth_l1".
        lmbda (float): Lambda for generalized advantage estimation (GAE).
        scale_mapping (str): Function mapping raw policy outputs to positive
            standard deviations, such as "softplus" or "biased_softplus_1.0".
        use_tanh_normal (bool): Use a TanhNormal bounded by the action domain
            for continuous actions. Otherwise, use an IndependentNormal.
        minibatch_advantage (bool): Compute GAE in minibatches of complete
            trajectories to reduce peak memory use.
        fixed_order (bool): Train agents and groups in their declared order.
            Otherwise, shuffle agents and, when sharing factors, groups.
        factor_clip (float, optional): Bound the cumulative ratio between
            the reciprocal of this value and the value itself. If omitted,
            only the numerical log-ratio bound applies.
        cross_group_factor (bool): Carry the ratio across groups in the same batch.
        **kwargs: Arguments passed to :class:`~benchmarl.algorithms.Algorithm`,
            including the experiment.
    """

    log_ratio_clamp = 20.0

    def __init__(
        self,
        share_param_critic: bool,
        clip_epsilon: float,
        entropy_coef: float,
        critic_coef: float,
        loss_critic_type: str,
        lmbda: float,
        scale_mapping: str,
        use_tanh_normal: bool,
        minibatch_advantage: bool,
        fixed_order: bool,
        factor_clip: Optional[float],
        cross_group_factor: bool,
        **kwargs,
    ):
        if not clip_epsilon > 0:
            raise ValueError("clip_epsilon must be positive")
        if not entropy_coef >= 0:
            raise ValueError("entropy_coef must be non-negative")
        if not critic_coef >= 0:
            raise ValueError("critic_coef must be non-negative")
        if not 0.0 <= lmbda <= 1.0:
            raise ValueError("lmbda must be in [0, 1]")
        if factor_clip is not None and not factor_clip >= 1.0:
            raise ValueError("factor_clip must be at least 1")
        if loss_critic_type not in ("l1", "l2", "smooth_l1"):
            raise ValueError("loss_critic_type must be l1, l2 or smooth_l1")

        super().__init__(
            share_param_critic=share_param_critic,
            clip_epsilon=clip_epsilon,
            entropy_coef=entropy_coef,
            critic_coef=critic_coef,
            loss_critic_type=loss_critic_type,
            lmbda=lmbda,
            scale_mapping=scale_mapping,
            use_tanh_normal=use_tanh_normal,
            minibatch_advantage=minibatch_advantage,
            **kwargs,
        )
        self.fixed_order = fixed_order
        self.factor_clip = factor_clip
        self.cross_group_factor = cross_group_factor
        self._cross_group_log_factor = None
        self._last_agent_orders = {}
        self._last_factors = {}
        self._stacked_params = {}

        if self.experiment_config.share_policy_params and any(
            len(agents) > 1 for agents in self.group_map.values()
        ):
            warnings.warn(
                "Canonical HAPPO uses heterogeneous actors (experiment.share_policy_params=False) "
                "for sequential updates within a group. With share_policy_params=True, "
                "each group's shared policy is updated as a single unit. Cumulative "
                "importance factors still propagate across groups when cross_group_factor=True.",
                stacklevel=2,
            )

    def _get_loss(
        self, group: str, policy_for_loss: TensorDictModule, continuous: bool
    ) -> Tuple[HappoLoss, bool]:
        return super()._get_loss(
            group,
            policy_for_loss,
            continuous,
            loss_class=HappoLoss,
            factor_key=(group, "happo_factor"),
            log_ratio_clamp=self.log_ratio_clamp,
        )

    def _has_action_mask(self, group: str) -> bool:
        return (
            self.action_mask_spec is not None and group in self.action_mask_spec.keys()
        )

    def process_batch(self, group: str, batch: TensorDictBase) -> TensorDictBase:
        # In an ensemble the outer algorithm owns the cached loss and trained critic.
        if hasattr(self.experiment, "losses") and group in self.experiment.losses:
            loss = self.experiment.losses[group]
        else:
            loss = self.get_loss_and_updater(group)[0]
        return self._process_batch(group, batch, loss)

    def _sequential(self, group: str) -> bool:
        return (
            not self.experiment_config.share_policy_params
            and len(self.group_map[group]) > 1
        )

    def _get_parameters(self, group: str, loss: HappoLoss) -> Dict[str, Iterable]:
        params = super()._get_parameters(group, loss)
        if not self._sequential(group):
            return params

        n_agents = len(self.group_map[group])

        # A leading dimension of n_agents alone could also be a hidden layer width.
        # Only TensorDict subtrees batched over agents identify stacked parameters.
        def stacked(subtree):
            if subtree.batch_size == torch.Size([n_agents]):
                yield from subtree.values(True, True)
            else:
                for child in subtree.values():
                    if isinstance(child, TensorDictBase):
                        yield from stacked(child)

        self._stacked_params[group] = list(stacked(loss.actor_network_params))
        actors = params.pop("loss_objective")

        # DeepSets and GNNs stack outputs of separate agent modules. Backward
        # through torch.stack gives the other branches zero gradients, which
        # would still create Adam state and apply weight decay. Keep those
        # parameters out of the optimizer, even when an active gradient is zero.
        owners = {}

        def find_branches(module):
            for child in module.children():
                # TensorDictSequential stores its pipeline stages in a ModuleList.
                if (
                    isinstance(child, torch.nn.ModuleList)
                    and not isinstance(module, TensorDictSequential)
                    and len(child) == n_agents
                ):
                    for i, branch in enumerate(child):
                        for param in branch.parameters():
                            owners.setdefault(param, set()).add(i)
                else:
                    find_branches(child)

        find_branches(loss.actor_network)
        for param in self._stacked_params[group]:
            owners.pop(param, None)
        for i in range(n_agents):
            params[f"loss_objective_agent_{i}"] = [
                p for p in actors if p not in owners or i in owners[p]
            ]
        return params

    def on_train_batch_start(self, batch: TensorDictBase) -> None:
        self._cross_group_log_factor = None

    def get_group_train_order(self, groups: List[str]) -> List[str]:
        if self.cross_group_factor and not self.fixed_order and len(groups) > 1:
            return [groups[i] for i in torch.randperm(len(groups)).tolist()]
        return list(groups)

    def _safe_grad_clip(self, optimizer: torch.optim.Optimizer) -> float:
        if not any(
            p.grad is not None for g in optimizer.param_groups for p in g["params"]
        ):
            return 0.0
        return self.experiment._grad_clip(optimizer)

    @torch.no_grad()
    def _step_actor(self, group, agent_index, optimizer):
        if agent_index is None or not any(
            g.get("weight_decay", 0) for g in optimizer.param_groups
        ):
            optimizer.step()
            return

        # Adam applies weight decay even to slices whose gradients are zero.
        snapshots = [
            (p, p.clone()) for p in self._stacked_params[group] if p.grad is not None
        ]
        optimizer.step()
        for param, before in snapshots:
            state = optimizer.state[param]
            for inactive in (slice(None, agent_index), slice(agent_index + 1, None)):
                param[inactive].copy_(before[inactive])
                for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if key in state:
                        state[key][inactive].zero_()

    def _update_log_factor(self, log_factor, log_ratio):
        log_ratio = torch.where(torch.isfinite(log_ratio), log_ratio, 0.0)
        log_factor = log_factor + log_ratio.clamp(
            -self.log_ratio_clamp, self.log_ratio_clamp
        )
        bound = (
            math.log(self.factor_clip)
            if self.factor_clip is not None
            else self.log_ratio_clamp
        )
        return log_factor.clamp(-bound, bound).detach()

    def _minibatches(self, group, batch):
        buffer = self.experiment.replay_buffers[group]
        buf_batch = batch if self.has_rnn else batch.reshape(-1)
        buffer.empty()
        buffer.extend(buf_batch.to(buffer.storage.device))
        config = self.experiment_config
        n_epochs = config.n_optimizer_steps(self.on_policy)
        n_minibatches = -(
            -config.train_batch_size(self.on_policy)
            // config.train_minibatch_size(self.on_policy)
        )
        for _ in range(n_epochs * n_minibatches):
            yield buffer.sample().to(self.device)

    def train_group(self, group: str, group_batch: TensorDictBase) -> TensorDictBase:
        loss = self.experiment.losses[group]
        optimizers = self.experiment.optimizers[group]
        n_agents = len(self.group_map[group])
        batch_shape = group_batch.batch_size
        advantage = group_batch[group, "advantage"]
        previous = self._cross_group_log_factor
        if (
            self.cross_group_factor
            and previous is not None
            and previous.shape[:-1] == batch_shape
        ):
            log_factor = previous.to(advantage)
        else:
            log_factor = advantage.new_zeros((*batch_shape, 1))

        if self._sequential(group):
            order = (
                list(range(n_agents))
                if self.fixed_order
                else torch.randperm(n_agents).tolist()
            )
        else:
            order = [None]
        self._last_agent_orders[group] = order
        self._last_factors[group] = []
        actor_tds = []
        for agent in order:
            old_lp = loss.compute_action_log_prob(group_batch)
            if agent is not None:
                old_lp = old_lp[..., agent : agent + 1]
            factor = log_factor.exp()
            self._last_factors[group].append(factor)
            group_batch.set(
                loss.factor_key,
                factor.unsqueeze(-1).expand(*batch_shape, n_agents, 1).contiguous(),
            )

            key = "loss_objective" if agent is None else f"loss_objective_agent_{agent}"
            optimizer = optimizers[key]
            active_params = [
                p
                for g in optimizer.param_groups
                for p in g["params"]
                if p.requires_grad
            ]
            for subdata in self._minibatches(group, group_batch):
                values = loss.forward_actor(subdata, agent_index=agent)
                step_td = values.detach()
                actor_loss = self.process_loss_vals(group, values)["loss_objective"]
                optimizer.zero_grad()
                actor_loss.backward(inputs=active_params)
                if agent is not None:
                    # Message passing can backpropagate into other agents'
                    # encoders. Exclude those slices before clipping the norm.
                    for p in self._stacked_params[group]:
                        if p.grad is not None:
                            p.grad[:agent].zero_()
                            p.grad[agent + 1 :].zero_()
                norm = self._safe_grad_clip(optimizer)
                step_td.set(
                    "grad_norm_loss_objective",
                    torch.tensor(norm, device=self.device, dtype=torch.float32),
                )
                self._step_actor(group, agent, optimizer)
                optimizer.zero_grad()
                callback_loss = self.experiment._on_train_step(subdata, group)
                if callback_loss is not None:
                    step_td.update(callback_loss)
                actor_tds.append(step_td)

            new_lp = loss.compute_action_log_prob(group_batch)
            if agent is None:
                log_ratio = (new_lp - old_lp).sum(dim=-1, keepdim=True)
            else:
                log_ratio = new_lp[..., agent : agent + 1] - old_lp
            log_factor = self._update_log_factor(log_factor, log_ratio)

        if self.cross_group_factor:
            self._cross_group_log_factor = log_factor

        critic_tds = []
        if loss._has_critic:
            optimizer = optimizers["loss_critic"]
            for subdata in self._minibatches(group, group_batch):
                values = loss.forward_critic(subdata)
                step_td = values.detach()
                optimizer.zero_grad()
                values["loss_critic"].backward()
                norm = self._safe_grad_clip(optimizer)
                step_td.set(
                    "grad_norm_loss_critic",
                    torch.tensor(norm, device=self.device, dtype=torch.float32),
                )
                optimizer.step()
                optimizer.zero_grad()
                critic_tds.append(step_td)

        # Actor and critic can have different step counts and metric shapes.
        metrics = {}
        for step_td in actor_tds + critic_tds:
            for key, value in step_td.items():
                metrics.setdefault(key, []).append(value.mean())
        return TensorDict(
            {
                key: torch.stack(values).mean().reshape(1)
                for key, values in metrics.items()
            },
            batch_size=[1],
        )


@dataclass
class HappoConfig(AlgorithmConfig):
    """Configuration dataclass for :class:`~benchmarl.algorithms.Happo`."""

    share_param_critic: bool = MISSING
    clip_epsilon: float = MISSING
    entropy_coef: float = MISSING
    critic_coef: float = MISSING
    loss_critic_type: str = MISSING
    lmbda: float = MISSING
    scale_mapping: str = MISSING
    use_tanh_normal: bool = MISSING
    minibatch_advantage: bool = MISSING
    fixed_order: bool = MISSING
    factor_clip: Optional[float] = MISSING
    cross_group_factor: bool = MISSING

    @staticmethod
    def associated_class() -> Type[Algorithm]:
        return Happo

    @staticmethod
    def supports_continuous_actions() -> bool:
        return True

    @staticmethod
    def supports_discrete_actions() -> bool:
        return True

    @staticmethod
    def on_policy() -> bool:
        return True

    @staticmethod
    def has_centralized_critic() -> bool:
        return True
