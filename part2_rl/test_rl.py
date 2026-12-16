import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from part2_rl.rewards import compute_rewards, consistency_rate
from part2_rl.trainer import RLTrainer, RLTrainerConfig, ce_weight_for_epoch


def test_rewards_exact():
    y = torch.tensor([1, 2, 0, 3])
    actions = torch.tensor([
        [1, 0, 0, 0],
        [1, 0, 0, 1],
        [1, 0, 0, 2],
        [1, 0, 1, 3],
    ])
    r = compute_rewards(actions, y, beta=0.5)
    expected = torch.tensor([
        [1.0, -1.0, 1.0 - 0.5 / 3.0, -1.5],
        [1.0, -1.0, 1.0 - 0.5 / 3.0, -1.5],
        [1.0, -1.0, 1.0 - 0.5 / 3.0, -1.5],
        [1.0, -1.0, -1.5, 0.5],
    ])
    assert r.shape == actions.shape
    assert torch.allclose(r, expected, atol=1e-6), f"Mismatch:\n{r}\nvs\n{expected}"
    assert abs(consistency_rate(actions) - 0.5) < 1e-6


def test_rewards_beta_zero_and_single_view():
    y = torch.tensor([0, 1])
    actions = torch.tensor([[0, 2], [1, 1]])
    r0 = compute_rewards(actions, y, beta=0.0)
    assert torch.allclose(r0, torch.tensor([[1.0, -1.0], [-1.0, 1.0]]))

    single = torch.tensor([[0, 2]])
    r1 = compute_rewards(single, y, beta=0.5)
    assert torch.allclose(r1, torch.tensor([[1.0, -1.0]]))
    assert abs(consistency_rate(single) - 1.0) < 1e-6


def test_rewards_group_shape():
    y = torch.tensor([1, 0])
    a0 = torch.tensor([[1, 0], [1, 0], [1, 0]])
    a1 = torch.tensor([[1, 1], [2, 0], [1, 2]])
    grouped = torch.stack([a0, a1], dim=0)
    r = compute_rewards(grouped, y, beta=0.5)
    assert r.shape == (2, 3, 2)
    assert torch.allclose(r[0], compute_rewards(a0, y, beta=0.5), atol=1e-6)
    assert torch.allclose(r[1], compute_rewards(a1, y, beta=0.5), atol=1e-6)
    assert abs(consistency_rate(grouped) - 0.5) < 1e-6


def test_ce_annealing():
    assert abs(ce_weight_for_epoch(1, 8, 0.3) - 1.0) < 1e-6
    assert abs(ce_weight_for_epoch(8, 8, 0.3) - 0.3) < 1e-6
    assert abs(ce_weight_for_epoch(1, 1, 0.3) - 1.0) < 1e-6


def _make_toy_data(n_train=120, n_val=80, d=8, num_classes=4, seed=42):
    g = torch.Generator().manual_seed(seed)
    centers = torch.eye(num_classes, d) * 2.5

    def build(n):
        y = torch.arange(n) % num_classes
        x0 = centers[y] + 0.4 * torch.randn((n, d), generator=g)
        x1 = centers[y] + 0.4 * torch.randn((n, d), generator=g)
        return {"views": {"original": x0, "bg_swap": x1}, "y": y}

    return build(n_train), build(n_val)


def test_pure_pg_learns_above_chance():
    train_batch, val_batch = _make_toy_data(seed=42)
    for baseline in ("ema", "group"):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
        opt = torch.optim.AdamW(model.parameters(), lr=2e-2)
        cfg = RLTrainerConfig(
            beta=0.0, ce_final=0.0, pg_w=1.0, ent_w=0.01,
            baseline=baseline, group=4, algo="reinforce",
            views=("original", "bg_swap"),
        )
        trainer = RLTrainer(model, opt, torch.device("cpu"), cfg)
        for _ in range(120):
            trainer.train_step(train_batch, ce_w=0.0)
        with torch.no_grad():
            preds = model(val_batch["views"]["original"]).argmax(dim=1)
            acc = float((preds == val_batch["y"]).float().mean().item())
        assert acc > 0.65, f"Pure PG ({baseline}) failed to beat chance: acc={acc:.3f}"


def test_pg_ce_gradient_cosine_similarity():
    torch.manual_seed(7)
    np.random.seed(7)
    train_batch, _ = _make_toy_data(n_train=64, seed=7)
    x = train_batch["views"]["original"]
    y = train_batch["y"]

    model = nn.Linear(8, 4)
    logits = model(x)
    ce_loss = F.cross_entropy(logits, y)
    ce_grads = torch.autograd.grad(ce_loss, model.parameters(), retain_graph=True)
    ce_vec = torch.cat([g.reshape(-1) for g in ce_grads])

    dist = torch.distributions.Categorical(logits=logits)
    samples = dist.sample((512,))
    log_probs = dist.log_prob(samples)
    rewards = torch.where(samples == y.unsqueeze(0), 1.0, -1.0).float()
    adv = (rewards - rewards.mean(dim=0, keepdim=True)).detach()
    pg_loss = -(adv * log_probs).mean()
    pg_grads = torch.autograd.grad(pg_loss, model.parameters())
    pg_vec = torch.cat([g.reshape(-1) for g in pg_grads])

    cos = float(F.cosine_similarity(ce_vec.unsqueeze(0), pg_vec.unsqueeze(0)).item())
    assert cos > 0.5, f"Expected positive PG/CE cosine similarity > 0.5, got {cos:.4f}"


def test_ppo_step_updates():
    train_batch, _ = _make_toy_data(n_train=32, seed=99)
    for baseline in ("ema", "group"):
        torch.manual_seed(99)
        model = nn.Linear(8, 4)
        w_before = model.weight.detach().clone()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        cfg = RLTrainerConfig(
            beta=0.5, ce_final=0.3, pg_w=1.0, ent_w=0.01,
            baseline=baseline, group=4, algo="ppo", ppo_clip=0.2, ppo_epochs=2,
            views=("original", "bg_swap"),
        )
        trainer = RLTrainer(model, opt, torch.device("cpu"), cfg)
        stats = trainer.train_step(train_batch, ce_w=0.5)
        assert np.isfinite(stats["loss"])
        assert not torch.allclose(model.weight, w_before)


def main():
    test_rewards_exact()
    test_rewards_beta_zero_and_single_view()
    test_rewards_group_shape()
    test_ce_annealing()
    test_pure_pg_learns_above_chance()
    test_pg_ce_gradient_cosine_similarity()
    test_ppo_step_updates()
    print("[test_rl] ALL RL TESTS PASSED")


if __name__ == "__main__":
    main()
