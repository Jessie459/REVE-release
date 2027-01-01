"""Latency measurement of DiT evaluations, as reported in the paper."""

import torch


class DiTTimer:
    """Times every DiT call on the GPU. Text encoding and VAE coding are not included."""

    def __init__(self):
        self.milliseconds: list[float] = []

    def reset(self):
        self.milliseconds = []

    def __call__(self, function, *args, **kwargs):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        output = function(*args, **kwargs)
        end.record()
        end.synchronize()
        self.milliseconds.append(start.elapsed_time(end))
        return output

    def summary(self) -> dict:
        return {"dit_calls": len(self.milliseconds), "dit_seconds": sum(self.milliseconds) / 1000}
