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
                With from_disk=True the home is the checkpoint file itself (memory-mapped): the OS page cache keeps
                what fits in RAM and reads the rest from disk again, so the model may be larger than CPU RAM.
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
        self.read_seconds = 0.0                      # disk (or page cache) -> CPU RAM, --from-disk only
        self.copy_seconds = 0.0
        self.compute_seconds = 0.0

    def as_dict(self) -> dict:
        return {"gb_copied": round(self.bytes_copied / 1e9, 3), "read_s": round(self.read_seconds, 3),
                "copy_s": round(self.copy_seconds, 3),
                "compute_s": round(self.compute_seconds, 3)}


class StreamedLayer(nn.Module):
    """A decoder layer stored in CPU RAM and copied to the GPU only while it computes."""

    def __init__(self, layer: nn.Module, index: int, device: torch.device, stats: TransferStats, pinned: bool = True,
                 dtype: torch.dtype | None = None, from_disk: bool = False):
        super().__init__()
        self.layer, self.index, self.device, self.stats = layer, index, device, stats
        self.tensors = list(layer.parameters()) + list(layer.buffers())
        self.from_disk = from_disk
        if from_disk:       # the file's own pages, kept as stored; converted on the GPU after each copy
            self.home, self.gpu_dtype = [t.data for t in self.tensors], dtype
        else:               # converted one layer at a time, so loading never holds a converted copy of the model
            home = [cast(t.data, dtype) for t in self.tensors]
            self.home, self.gpu_dtype = [h.pin_memory() if pinned else h for h in home], None
        self.nbytes = sum(h.numel() * h.element_size() for h in self.home)
        self._point_at(self.home)

    def _point_at(self, storage):
        for tensor, data in zip(self.tensors, storage):
            tensor.data = data

    def forward(self, *args, **kwargs):
        start = time.perf_counter()
        source = self.home
        if self.from_disk:  # read: disk (or the page cache) -> a page-locked staging copy in CPU RAM
            source = [torch.empty_like(h, pin_memory=True).copy_(h) for h in self.home]
        read = time.perf_counter()
        self._point_at([cast(h.to(self.device, non_blocking=True), self.gpu_dtype) for h in source])  # bring in
        torch.cuda.synchronize(self.device)
        copied = time.perf_counter()
        output = self.layer(*args, **kwargs)                                           # compute
        torch.cuda.synchronize(self.device)
        computed = time.perf_counter()
        allocated = torch.cuda.memory_allocated(self.device)                           # this layer still on the GPU
        self._point_at(self.home)                                                      # evict
        self.stats.bytes_copied += self.nbytes
        self.stats.read_seconds += read - start
        self.stats.copy_seconds += copied - read
        self.stats.compute_seconds += computed - copied
        if self.stats.observer:
            self.stats.observer(index=self.index, read_s=read - start, copy_s=copied - read, compute_s=computed - copied,
                                allocated=allocated, step=self.stats.step, nbytes=self.nbytes)
        return output


class CpuEmbedding(nn.Module):
    """An embedding table served from CPU RAM: look up on the CPU, send only the needed rows to the GPU."""

    def __init__(self, table: nn.Module, device: torch.device, stats: TransferStats, dtype: torch.dtype | None = None):
        super().__init__()
        self.table, self.device, self.stats, self.dtype = table, device, stats, dtype

    def forward(self, token_ids):
        rows = cast(self.table(token_ids.to("cpu")), self.dtype)     # the table itself stays as stored on disk
        self.stats.bytes_copied += rows.numel() * rows.element_size()
        return rows.to(self.device)


def cast(data: torch.Tensor, dtype: torch.dtype | None) -> torch.Tensor:
    """Floating-point data in the serving precision; integer buffers keep their type."""
    return data.to(dtype) if dtype is not None and data.is_floating_point() else data
