from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

import config
from part2_rl.rewards import compute_rewards, consistency_rate


def ce_weight_for_epoch(epoch: int, total_epochs: int, ce_final: float, ce_start: float = 1.0) -> float:
    if total_epochs <= 1:
        return float(ce_start)
    frac = float(epoch - 1) / float(total_epochs - 1)
    return float(ce_start + frac * (ce_final - ce_start))


@dataclass
class RLTrainerConfig:
    beta: float = 0.5
    ce_final: float = 0.3
    pg_w: float = 1.0
    ent_w: float = 0.01
    baseline: str = "ema"
    group: int = 4
    algo: str = "reinforce"
    ppo_clip: float = 0.2
    ppo_epochs: int = 2
    ema_decay: float = 0.9
    grad_clip: float = 1.0
    views: tuple[str, ...] = config.TRAIN_VIEWS


class RLTrainer:
    # One-step (contextual bandit) RL correction on top of cross-entropy.
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device, cfg: RLTrainerConfig):
        if cfg.baseline not in ("ema", "group"):
            raise ValueError(f"Unknown baseline: {cfg.baseline}")
        if cfg.algo not in ("reinforce", "ppo"):
            raise ValueError(f"Unknown algo: {cfg.algo}")
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.cfg = cfg
        self.ema_baseline = None

    def _forward_views(self, batch: dict) -> torch.Tensor:
        logits_list = [self.model(batch["views"][k].to(self.device)) for k in self.cfg.views]
        return torch.stack(logits_list, dim=0)

    def _sample_and_advantage(self, logits: torch.Tensor, y: torch.Tensor):
        dist = torch.distributions.Categorical(logits=logits)
        if self.cfg.baseline == "group":
            actions = dist.sample((self.cfg.group,))
            log_probs = dist.log_prob(actions)
            rewards = compute_rewards(actions, y, beta=self.cfg.beta)
            adv = (rewards - rewards.mean(dim=0, keepdim=True)).detach()
        else:
            actions = dist.sample()
            log_probs = dist.log_prob(actions)
            rewards = compute_rewards(actions, y, beta=self.cfg.beta)
            batch_mean = float(rewards.mean().item())
            if self.ema_baseline is None:
                self.ema_baseline = batch_mean
            else:
                self.ema_baseline = self.cfg.ema_decay * self.ema_baseline + (1.0 - self.cfg.ema_decay) * batch_mean
            adv = (rewards - self.ema_baseline).detach()
        return actions, log_probs, rewards, adv, dist.entropy().mean()

    def _step_opt(self, loss: torch.Tensor) -> None:
        self.optimizer.zero_grad()
        loss.backward()
        if self.cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self.optimizer.step()

    def train_step(self, batch: dict, ce_w: float) -> dict:
        y = batch["y"].to(self.device)
        v_count = len(self.cfg.views)
        y_rep = y.repeat(v_count)

        if self.cfg.algo == "reinforce":
            logits = self._forward_views(batch)
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_rep)
            actions, log_probs, rewards, adv, ent = self._sample_and_advantage(logits, y)
            pg_loss = -(adv * log_probs).mean()
            loss = ce_w * ce_loss + self.cfg.pg_w * pg_loss - self.cfg.ent_w * ent
            self._step_opt(loss)
        else:
            with torch.no_grad():
                old_logits = self._forward_views(batch)
                actions, old_log_probs, rewards, adv, _ = self._sample_and_advantage(old_logits, y)
                old_log_probs = old_log_probs.detach()

            for _ in range(max(1, self.cfg.ppo_epochs)):
                logits = self._forward_views(batch)
                ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_rep)
                dist = torch.distributions.Categorical(logits=logits)
                new_log_probs = dist.log_prob(actions)
                ent = dist.entropy().mean()
                ratio = torch.exp((new_log_probs - old_log_probs).clamp(-10.0, 10.0))
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.ppo_clip, 1.0 + self.cfg.ppo_clip) * adv
                pg_loss = -torch.minimum(surr1, surr2).mean()
                loss = ce_w * ce_loss + self.cfg.pg_w * pg_loss - self.cfg.ent_w * ent
                self._step_opt(loss)

        return {
            "loss": float(loss.item()),
            "ce_loss": float(ce_loss.item()),
            "pg_loss": float(pg_loss.item()),
            "entropy": float(ent.item()),
            "mean_reward": float(rewards.mean().item()),
            "consistency_rate": consistency_rate(actions),
        }

    def train_epoch(self, loader, epoch: int, total_epochs: int) -> dict:
        self.model.train()
        ce_w = ce_weight_for_epoch(epoch, total_epochs, self.cfg.ce_final)
        keys = ("loss", "ce_loss", "pg_loss", "entropy", "mean_reward", "consistency_rate")
        totals = {k: 0.0 for k in keys}
        total_n = 0

        for batch in loader:
            bs = int(batch["y"].shape[0])
            stats = self.train_step(batch, ce_w=ce_w)
            for k in keys:
                totals[k] += stats[k] * bs
            total_n += bs

        denom = max(1, total_n)
        out = {k: totals[k] / denom for k in keys}
        out["ce_w"] = ce_w
        return out


@torch.no_grad()
def eval_orig_and_swap(model: nn.Module, loader, device: torch.device) -> dict:
    model.eval()
    ys, ps_orig, ps_swap = [], [], []
    has_swap = False
    for batch in loader:
        ys.append(batch["y"].numpy())
        x_orig = batch["views"]["original"].to(device)
        ps_orig.append(model(x_orig).argmax(dim=1).cpu().numpy())
        if "swap_other_class" in batch["views"]:
            has_swap = True
            x_swap = batch["views"]["swap_other_class"].to(device)
            ps_swap.append(model(x_swap).argmax(dim=1).cpu().numpy())

    y_true = np.concatenate(ys)
    y_orig = np.concatenate(ps_orig)
    out = {
        "val_acc": float(accuracy_score(y_true, y_orig)),
        "val_macro_f1": float(f1_score(y_true, y_orig, average="macro", zero_division=0)),
        "val_swap_acc": float(accuracy_score(y_true, np.concatenate(ps_swap))) if has_swap else float("nan"),
    }
    return out
