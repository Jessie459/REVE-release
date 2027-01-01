"""Region partitioning by velocity agreement (Sec. 4.1)."""

import numpy as np
import torch
from scipy import ndimage

EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


def reference_velocity(latents: torch.Tensor, reference: torch.Tensor, t: float) -> torch.Tensor:
    """Velocity that transports x(t) to x_ref along a straight trajectory."""
    return (latents - reference) / t


def agreement_scores(velocity: torch.Tensor, ref_velocity: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-token agreement A(t) between the predicted and the reference velocity, [B, L, D] -> [B, L]."""
    velocity, ref_velocity = velocity.float(), ref_velocity.float()
    difference = (velocity - ref_velocity).norm(dim=-1)
    return 1.0 - difference / (velocity.norm(dim=-1) + ref_velocity.norm(dim=-1) + eps)


def partition_regions(
    latents: torch.Tensor,
    reference: torch.Tensor,
    velocity: torch.Tensor,
    t: float,
    grid_size: tuple[int, int],
    tau: float,
    min_region_tokens: int = 0,
    max_hole_tokens: int = 0,
) -> torch.Tensor:
    """Mask M(t) = 1[A(t) < tau] over the L image tokens; True marks an edit token."""
    scores = agreement_scores(velocity, reference_velocity(latents, reference, t))
    mask = (scores[0] < tau).reshape(grid_size).cpu().numpy()
    mask = clean_mask(mask, min_region_tokens, max_hole_tokens).reshape(-1)
    if not mask.any():
        mask[0] = True  # the DiT needs at least one image token
    return torch.from_numpy(mask).to(latents.device)


def clean_mask(mask: np.ndarray, min_region_tokens: int, max_hole_tokens: int) -> np.ndarray:
    """Remove isolated edit tokens, then fill small holes that do not touch the image border."""
    mask = mask.copy()

    regions, _ = ndimage.label(mask, structure=EIGHT_CONNECTED)
    too_small = np.bincount(regions.ravel()) < min_region_tokens
    too_small[0] = False  # label 0 is the background
    mask[too_small[regions]] = False

    holes, _ = ndimage.label(~mask, structure=EIGHT_CONNECTED)
    fill = np.bincount(holes.ravel()) <= max_hole_tokens
    border = np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]])
    fill[border] = False
    fill[0] = False
    mask[fill[holes]] = True
    return mask
