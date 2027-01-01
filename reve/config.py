"""Schedule and hyperparameters of REVE."""

from dataclasses import dataclass
from enum import Enum


class StepType(Enum):
    FULL = "full-image evaluation"
    EDIT = "edit-region evaluation"
    SKIP = "skipped timestep"


@dataclass(frozen=True)
class REVEConfig:
    """Hyperparameters of REVE; the defaults are the paper's setting for all three models.

    Denoising steps are 1-indexed, as in the paper: step 1 starts from pure noise (t = 1). A step
    that is in neither `full_steps` nor `edit_steps` is a skipped timestep.
    """

    num_inference_steps: int = 28

    # Schedule (T_full, T_edit, T_part)
    full_steps: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 16, 27, 28)
    edit_steps: tuple[int, ...] = (9, 12, 20, 24)
    partition_steps: tuple[int, ...] = (6, 16)

    # Region partitioning
    tau: float = 0.82  # tokens whose agreement score is below tau are edit tokens
    min_region_tokens: int = 4  # remove connected edit regions smaller than this
    max_hole_tokens: int = 16  # fill holes in the edit region up to this size

    # Temporally adaptive velocity extrapolation: alpha(t) = (1 - t) ** gamma
    gamma: float = 0.5

    def __post_init__(self):
        full, edit, partition = set(self.full_steps), set(self.edit_steps), set(self.partition_steps)
        steps = range(1, self.num_inference_steps + 1)
        if not (full | edit) <= set(steps):
            raise ValueError(f"full_steps and edit_steps must lie in [1, {self.num_inference_steps}]")
        if full & edit:
            raise ValueError(f"steps {sorted(full & edit)} are in both full_steps and edit_steps")
        if not partition <= full:
            raise ValueError("regions can only be partitioned at full-image evaluations")

        first_accelerated = next((step for step in steps if step not in full), None)
        if first_accelerated is not None and not any(step < first_accelerated for step in partition):
            raise ValueError(f"no region partitioning before step {first_accelerated}, the first accelerated step")
        first_skipped = next((step for step in steps if step not in full | edit), None)
        if first_skipped is not None and first_skipped < 3:
            raise ValueError("velocity extrapolation needs two evaluations before the first skipped timestep")

        if not 0 < self.tau < 1:
            raise ValueError("tau must be in (0, 1)")
        if self.gamma <= 0:
            raise ValueError("gamma must be positive")

    def step_type(self, step: int) -> StepType:
        if step in self.full_steps:
            return StepType.FULL
        if step in self.edit_steps:
            return StepType.EDIT
        return StepType.SKIP

    def alpha(self, t: float) -> float:
        """Weight of the extrapolation increment at timestep t (Eq. 6)."""
        return (1.0 - t) ** self.gamma
