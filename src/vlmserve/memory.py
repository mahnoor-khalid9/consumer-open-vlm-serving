"""The memory-management mechanism: run decoder layers that live in CPU RAM on the GPU, one at a time.

FlexGen [Sheng et al., ICML 2023] treats GPU memory, CPU RAM and disk as one hierarchy. Here two levels are used:

    GPU memory   small, fast: the GPU computes only on data that is here
    CPU RAM      large, slower: streamed layers wait here and are copied over PCIe when they run

StreamedLayer   wraps one decoder layer whose home is CPU RAM. Every time it runs:
                  1. bring in  copy its weights CPU RAM -> GPU memory
                  2. compute   run the layer for every sequence of the batch
                  3. evict     drop the GPU copy; weights never change, so nothing is written back
                               (a clean page: it can be dropped and read again later)
                With pinned=True the home is page-locked memory: the OS may not page it out while the GPU's DMA
                engine reads it (the I/O interlock), so the copy needs no staging buffer.
CpuEmbedding    a lookup table kept in CPU RAM: each token needs one row, so only those rows cross PCIe.
TransferStats   bytes copied and seconds spent copying vs computing; an optional observer sees every layer.
"""
import time
from typing import Callable, Optional

import torch
from torch import nn


class TransferStats:
    """What crossed PCIe and where the time went, since the last reset()."""

    def __init__(self):
        self.observer: Optional[Callable] = None     # called after every streamed layer (the live monitor)
        self.step = 0                                # generation step, set by the caller
        self.reset()

    def reset(self):
        self.bytes_copied = 0
        self.copy_seconds = 0.0
        self.compute_seconds = 0.0

    def as_dict(self) -> dict:
        return {"gb_copied": round(self.bytes_copied / 1e9, 3), "copy_s": round(self.copy_seconds, 3),
                "compute_s": round(self.compute_seconds, 3)}


class StreamedLayer(nn.Module):
    """A decoder layer stored in CPU RAM and copied to the GPU only while it computes."""

    def __init__(self, layer: nn.Module, index: int, device: torch.device, stats: TransferStats, pinned: bool = True):
        super().__init__()
        self.layer, self.index, self.device, self.stats = layer, index, device, stats
        self.tensors = list(layer.parameters()) + list(layer.buffers())
        self.nbytes = sum(t.numel() * t.element_size() for t in self.tensors)
        self.home = [t.data.pin_memory() if pinned else t.data.cpu() for t in self.tensors]
        self._point_at(self.home)

    def _point_at(self, storage):
        for tensor, data in zip(self.tensors, storage):
            tensor.data = data

    def forward(self, *args, **kwargs):
        start = time.perf_counter()
        self._point_at([h.to(self.device, non_blocking=True) for h in self.home])     # bring in
        torch.cuda.synchronize(self.device)
        copied = time.perf_counter()
        output = self.layer(*args, **kwargs)                                           # compute
        torch.cuda.synchronize(self.device)
        computed = time.perf_counter()
        allocated = torch.cuda.memory_allocated(self.device)                           # this layer still on the GPU
        self._point_at(self.home)                                                      # evict
        self.stats.bytes_copied += self.nbytes
        self.stats.copy_seconds += copied - start
        self.stats.compute_seconds += computed - copied
        if self.stats.observer:
            self.stats.observer(index=self.index, copy_s=copied - start, compute_s=computed - copied,
                                allocated=allocated, step=self.stats.step)
        return output


class CpuEmbedding(nn.Module):
    """An embedding table served from CPU RAM: look up on the CPU, send only the needed rows to the GPU."""

    def __init__(self, table: nn.Module, device: torch.device, stats: TransferStats):
        super().__init__()
        self.table, self.device, self.stats = table, device, stats

    def forward(self, token_ids):
        rows = self.table(token_ids.to("cpu"))
        self.stats.bytes_copied += rows.numel() * rows.element_size()
        return rows.to(self.device)
