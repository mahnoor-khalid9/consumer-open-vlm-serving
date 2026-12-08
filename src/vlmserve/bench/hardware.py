"""The machine and the measured speed between the levels of its memory hierarchy (FlexGen's Table 1).

    CPU RAM -> GPU   copy 1 GiB from pageable and from pinned (page-locked) RAM. Pageable memory may be paged
                     out, so the driver first copies it into a pinned staging buffer; pinned memory is read by the
                     GPU's DMA engine directly. The difference is the price of not locking the pages.
    PCIe link        current and maximum generation and width (a laptop link may slow down to save power)
"""
import os
import time

import pynvml
import torch

GIB = 2 ** 30


class HardwareProbe:
    def __init__(self, index: int = 0):
        pynvml.nvmlInit()
        self.gpu = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.device = torch.device(f"cuda:{index}")

    @staticmethod
    def cpu_name() -> str:
        try:
            return next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
        except (OSError, StopIteration):
            return "unknown CPU"

    def copy_gb_s(self, source: torch.Tensor, repeats: int = 10) -> float:
        target = torch.empty_like(source, device=self.device)
        target.copy_(source)                                     # warm-up
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        for _ in range(repeats):
            target.copy_(source, non_blocking=True)
        torch.cuda.synchronize(self.device)
        return repeats * source.nbytes / 1e9 / (time.perf_counter() - start)

    def report(self) -> str:
        g = self.gpu
        pageable = torch.ones(GIB, dtype=torch.uint8)
        pinned = pageable.pin_memory()
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GIB
        return "\n".join([
            f"GPU   {torch.cuda.get_device_name(self.device)}   "
            f"{torch.cuda.get_device_properties(self.device).total_memory / GIB:.1f} GiB",
            f"CPU   {self.cpu_name()}   {ram:.1f} GiB RAM",
            f"PCIe  Gen{pynvml.nvmlDeviceGetCurrPcieLinkGeneration(g)} x{pynvml.nvmlDeviceGetCurrPcieLinkWidth(g)} now, "
            f"max Gen{pynvml.nvmlDeviceGetMaxPcieLinkGeneration(g)} x{pynvml.nvmlDeviceGetMaxPcieLinkWidth(g)}",
            f"CPU RAM -> GPU, pageable  {self.copy_gb_s(pageable):6.2f} GB/s",
            f"CPU RAM -> GPU, pinned    {self.copy_gb_s(pinned):6.2f} GB/s   (what streamed layers use by default)",
        ])
