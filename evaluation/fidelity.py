"""PSNR, SSIM, and LPIPS of accelerated outputs against the unaccelerated outputs of the same model."""

import lpips
import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity


class ImageFidelity:
    """PSNR, SSIM, and LPIPS (AlexNet) between two images."""

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    def to_lpips_input(self, image: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(image.astype(np.float32)).permute(2, 0, 1)[None].to(self.device) / 127.5 - 1

    @torch.no_grad()
    def __call__(self, accelerated: Image.Image, unaccelerated: Image.Image) -> dict[str, float]:
        x, y = (np.asarray(image.convert("RGB"), dtype=np.float64) for image in (accelerated, unaccelerated))
        mse = float(((x - y) ** 2).mean())
        # averaged over all pixels; scikit-image's own mean leaves out a 3-pixel border
        _, ssim_map = structural_similarity(y, x, data_range=255, channel_axis=2, full=True)
        return {
            "PSNR": 10 * np.log10(255**2 / mse) if mse > 0 else float("inf"),
            "SSIM": float(ssim_map.mean()),
            "LPIPS": self.lpips(self.to_lpips_input(x), self.to_lpips_input(y)).item(),
        }
