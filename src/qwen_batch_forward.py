"""Batch one decode token per row with the pinned Qwen2 DynamicCache API."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from src.decode_batching import DecodeRow, DecodedBatch, MAX_DECODE_BATCH

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class QwenBatchForward:
    def __init__(self, target: Qwen2ForCausalLM, device: str):
        self._target = target
        self._device = device

    def __call__(self, rows: Sequence[DecodeRow]) -> DecodedBatch:
        import torch
        from transformers.cache_utils import DynamicCache

        if not 2 <= len(rows) <= MAX_DECODE_BATCH or any(row.length < 1 for row in rows):
            raise ValueError("Batched decode needs two to four nonempty request histories.")
        lengths = tuple(row.length for row in rows)
        with torch.inference_mode():
            tokens, positions, mask, packed = self._pack(torch, DynamicCache, rows, lengths)
            logits, updated_layers = self._run_model(tokens, positions, mask, packed, max(lengths))
            ids = self._read_tokens(logits)
        return DecodedBatch(
            ids,
            lambda index: self._compact(torch, DynamicCache, updated_layers, max(lengths), index, lengths[index]),
        )

    def _pack(self, torch, cache_type, rows, lengths):
        target_config = self._target.config
        histories = []
        for row in rows:
            cache = row.cache
            if (
                not isinstance(cache, cache_type) or any(cache.is_sliding)
                or cache.get_seq_length() != row.length
            ):
                raise ValueError("Expected an independent full-attention DynamicCache for each row.")
            history = tuple(cache)
            if len(history) != target_config.num_hidden_layers:
                raise ValueError("Request cache has the wrong number of layers.")
            histories.append(history)

        width = max(lengths)
        equal_lengths = min(lengths) == width
        packed_layers = []
        for layer in zip(*histories, strict=True):
            pairs = []
            for record, length in zip(layer, lengths, strict=True):
                keys, values, sliding = record
                if (
                    sliding is not None or keys.shape != values.shape or keys.ndim != 4
                    or keys.shape[0] != 1 or keys.shape[-2] != length
                    or keys.dtype != torch.float16 or values.dtype != torch.float16
                    or keys.device != values.device or keys.device != layer[0][0].device
                    or keys.shape[1] != layer[0][0].shape[1] or keys.shape[-1] != layer[0][0].shape[-1]
                ):
                    raise ValueError("Invalid FP16 request KV tensor geometry.")
                pairs.append((keys, values))
            packed_pair = []
            for tensors in zip(*pairs, strict=True):
                if equal_lengths:
                    packed_pair.append(torch.cat(tensors, dim=0))
                else:
                    shape = (len(rows), tensors[0].shape[1], width, tensors[0].shape[-1])
                    batch = tensors[0].new_zeros(shape)
                    for index, (tensor, length) in enumerate(zip(tensors, lengths, strict=True)):
                        batch[index:index + 1, :, width - length:, :].copy_(tensor)
                    packed_pair.append(batch)
            packed_layers.append(tuple(packed_pair))

        tokens = torch.tensor([[row.last_token] for row in rows], dtype=torch.long, device=self._device)
        positions = torch.tensor([[length] for length in lengths], dtype=torch.long, device=self._device)
        mask = None
        if not equal_lengths:
            # For the single query per row, all real history and the appended token
            # are visible. Keys in the left padding must be invisible to SDPA.
            columns = torch.arange(0, width + 1, dtype=torch.long, device=self._device)
            mask = (columns[None, :] >= width - positions)[:, None, None, :]
        return tokens, positions, mask, cache_type(ddp_cache_data=packed_layers, config=target_config)

    def _run_model(self, tokens, positions, mask, packed, width):
        output = self._target(
            input_ids=tokens, position_ids=positions, attention_mask=mask,
            past_key_values=packed, use_cache=True,
        )
        updated = output.past_key_values
        batch_size = tokens.shape[0]
        if updated is not packed or updated.get_seq_length() != width + 1:
            raise RuntimeError("Qwen returned an unexpected batched cache.")
        layers = tuple(updated)
        if any(keys.shape[0] != batch_size or keys.shape[-2] != width + 1
               or keys.shape != values.shape for keys, values, _ in layers):
            raise RuntimeError("Batched cache layer geometry changed during decode.")
        if output.logits.ndim != 3 or tuple(output.logits.shape[:2]) != (batch_size, 1):
            raise RuntimeError("Qwen must return one vocabulary row per decoder.")
        return output.logits, layers

    def _read_tokens(self, logits) -> tuple[int, ...]:
        # Only the token IDs cross the device boundary. torch.argmax chooses the
        # first vocabulary index in a tie.
        return tuple(logits[:, -1, :].argmax(dim=-1).tolist())

    def _compact(self, torch, cache_type, layers, width, index, length):
        start = width - length
        with torch.inference_mode():
            # Clone the retained suffix of every layer, including the appended token.
            # A view alone would keep the padded batch and other rows alive.
            pairs = [
                (keys[index:index + 1, :, start:, :].clone(),
                 values[index:index + 1, :, start:, :].clone())
                for keys, values, _ in layers
            ]
            return cache_type(ddp_cache_data=pairs, config=self._target.config)
