import torch


def compute_rewards(actions: torch.Tensor, y: torch.Tensor, beta: float = 0.5) -> torch.Tensor:
    if actions.ndim == 2:
        v = actions.shape[0]
        correct = torch.where(actions == y.unsqueeze(0), 1.0, -1.0).float()
        if v <= 1:
            return correct
        disagree = (actions.unsqueeze(0) != actions.unsqueeze(1)).float().sum(dim=0) / float(v - 1)
        return correct - float(beta) * disagree

    if actions.ndim == 3:
        v = actions.shape[1]
        correct = torch.where(actions == y.view(1, 1, -1), 1.0, -1.0).float()
        if v <= 1:
            return correct
        disagree = (actions.unsqueeze(1) != actions.unsqueeze(2)).float().sum(dim=1) / float(v - 1)
        return correct - float(beta) * disagree

    raise ValueError(f"Expected 2D (V,B) or 3D (G,V,B) actions, got {tuple(actions.shape)}")


def consistency_rate(actions: torch.Tensor) -> float:
    if actions.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (V,B) or 3D (G,V,B) actions, got {tuple(actions.shape)}")
    ref = actions.select(-2, 0).unsqueeze(-2)
    return float((actions == ref).all(dim=-2).float().mean().item())
