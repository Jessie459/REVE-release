"""Euler sampling with REVE (Algorithm 1)."""

from collections.abc import Callable

import torch

from .config import REVEConfig, StepType
from .region_partitioning import partition_regions
from .temporal_acceleration import approximate_velocity


def sample(
    latents: torch.Tensor,
    reference: torch.Tensor,
    timesteps: torch.Tensor,
    predict_velocity: Callable[[torch.Tensor, int, torch.Tensor | None], torch.Tensor],
    grid_size: tuple[int, int],
    config: REVEConfig | None = None,
) -> torch.Tensor:
    """Integrate the flow ODE from noise (t = 1) to the edited image (t = 0).

    Args:
        latents: initial noise x(1), [1, L, D] image tokens.
        reference: reference image tokens x_ref, [1, L, D].
        timesteps: the T + 1 decreasing timesteps from 1 to 0.
        predict_velocity: `(x, step, edit_mask) -> v`. Runs the DiT at a 1-indexed step. With
            `edit_mask=None` this is a full-image evaluation returning all L velocities; otherwise it
            is an edit-region evaluation returning only the velocities of the edit tokens.
        grid_size: (height, width) of the token grid, height * width = L.
        config: REVE hyperparameters; None runs the unaccelerated model.
    """
    edit_mask = None
    velocity = None
    history = []  # the two most recent evaluations

    for step in range(1, len(timesteps)):
        t = timesteps[step - 1].item()
        step_type = config.step_type(step) if config is not None else StepType.FULL

        if step_type is StepType.FULL:
            velocity = predict_velocity(latents, step, None)
            if config is not None and step in config.partition_steps:
                edit_mask = partition_regions(
                    latents,
                    reference,
                    velocity,
                    t,
                    grid_size,
                    config.tau,
                    config.min_region_tokens,
                    config.max_hole_tokens,
                )
        elif step_type is StepType.EDIT:
            # non-edit tokens keep the velocity of the most recent full-image evaluation
            velocity = velocity.clone()
            velocity[:, edit_mask] = predict_velocity(latents, step, edit_mask)
        else:
            velocity = approximate_velocity(history, t, config.alpha(t), edit_mask)

        if step_type is not StepType.SKIP:
            history = [*history[-1:], (t, velocity)]
        latents = latents + velocity * (timesteps[step] - timesteps[step - 1])

    return latents
