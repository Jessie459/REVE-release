"""Image editing pipelines."""

from .base import EditingPipeline
from .boogu_image_edit import BooguImageEditPipeline
from .longcat_image_edit import LongCatImageEditPipeline
from .step1x_edit import Step1XEditPipeline

MODELS: dict[str, type[EditingPipeline]] = {
    "step1x-edit": Step1XEditPipeline,
    "boogu-image-edit": BooguImageEditPipeline,
    "longcat-image-edit": LongCatImageEditPipeline,
}


def load_pipeline(model: str, **kwargs) -> EditingPipeline:
    """Load one of `MODELS`; see `EditingPipeline` for the keyword arguments."""
    return MODELS[model](**kwargs)
