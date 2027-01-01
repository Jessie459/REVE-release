"""Velocity extrapolation at skipped timesteps (Sec. 4.3)."""

import torch

# (timestep, velocity) of the two most recent evaluations, oldest first: [(t2, v(t2)), (t1, v(t1))]
History = list[tuple[float, torch.Tensor]]


def extrapolation_increment(history: History, t: float) -> torch.Tensor:
    """v_delta(t) = (t - t1) / (t1 - t2) * (v(t1) - v(t2)) (Eq. 5)."""
    (t2, v2), (t1, v1) = history
    # v(t1) + v_delta(t) is evaluated in the model's precision, as in the paper's experiments
    linear_extrapolation = v1 + (t - t1) * ((v1 - v2) / (t1 - t2))
    return linear_extrapolation.float() - v1.float()


def approximate_velocity(history: History, t: float, alpha: float, edit_mask: torch.Tensor) -> torch.Tensor:
    """Extrapolate the velocities of edit tokens (Eq. 4) and reuse those of non-edit tokens."""
    latest = history[-1][1]
    extrapolated = latest.float() + alpha * extrapolation_increment(history, t)
    return torch.where(edit_mask[None, :, None], extrapolated.to(latest.dtype), latest)
