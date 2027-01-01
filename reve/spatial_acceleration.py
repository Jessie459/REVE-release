"""Key-value cache for edit-region evaluations (Sec. 4.2).

An edit-region evaluation passes only the instruction tokens and the edit tokens through the
transformer blocks. The reference image and the non-edit tokens still take part in attention through
the keys and values cached at the most recent full-image evaluation.
"""

import torch


class KVCache:
    """Per-block keys and values of all image tokens. Use one cache per guidance branch.

    Keys and values have shape [batch, heads, tokens, dim], with the instruction tokens first.
    """

    def __init__(self):
        self._blocks: dict = {}

    def store(self, block, key: torch.Tensor, value: torch.Tensor, text_length: int):
        """Full-image evaluation: cache the image tokens' keys and values."""
        self._blocks[block] = (key[:, :, text_length:].clone(), value[:, :, text_length:].clone())

    def complete(self, block, key: torch.Tensor, value: torch.Tensor, text_length: int, edit_index: torch.Tensor):
        """Edit-region evaluation: extend [instruction, edit] keys and values to the full sequence.

        `edit_index` holds the positions of the edit tokens among all image tokens.
        """
        full = []
        for current, cached in zip((key, value), self._blocks[block]):
            tokens = torch.cat([current[:, :, :text_length], cached], dim=2)
            tokens[:, :, text_length + edit_index] = current[:, :, text_length:]
            full.append(tokens)
        return tuple(full)
