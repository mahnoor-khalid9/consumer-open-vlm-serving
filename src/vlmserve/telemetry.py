"""What the GPU driver (NVML) and the OS report about this process: memory, PCIe traffic, power and energy.

    GpuTelemetry.sample()   one reading: GPU memory (whole GPU and this process), this process's CPU RAM,
                            GPU utilization, PCIe CPU -> GPU GB/s, power (W), energy counter (J), clock, temperature
    EnergyMeter             energy and time of one request, from the GPU's cumulative energy counter

The energy counter covers the whole GPU, so it is only attributable to one request when nothing else uses the GPU.
CPU energy needs root (RAPL) and is not measured.
"""
import os
import threading
import time

import psutil
import pynvml

MIB = 2 ** 20


def _or_none(read):
    try:
        return read()
    except pynvml.NVMLError:          # not every GPU reports every counter (laptops, older cards, some VMs)
        return None


class GpuTelemetry:
    def __init__(self, index: int = 0):
        pynvml.nvmlInit()
        self.gpu = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.process = psutil.Process(os.getpid())
        self.name = pynvml.nvmlDeviceGetName(self.gpu)

    def energy_j(self):
        mj = _or_none(lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(self.gpu))
        return None if mj is None else mj / 1000

    def process_gpu_mib(self):
        for p in _or_none(lambda: pynvml.nvmlDeviceGetComputeRunningProcesses(self.gpu)) or []:
            if p.pid == self.process.pid and p.usedGpuMemory:
                return round(p.usedGpuMemory / MIB)
        return None

    def sample(self) -> dict:
        memory = pynvml.nvmlDeviceGetMemoryInfo(self.gpu)
        rx = _or_none(lambda: pynvml.nvmlDeviceGetPcieThroughput(self.gpu, pynvml.NVML_PCIE_UTIL_RX_BYTES))
        power = _or_none(lambda: pynvml.nvmlDeviceGetPowerUsage(self.gpu))
        energy = self.energy_j()
        return {"gpu_used_mib": round(memory.used / MIB), "gpu_total_mib": round(memory.total / MIB),
                "proc_gpu_mib": self.process_gpu_mib(), "rss_mib": round(self.process.memory_info().rss / MIB),
                "util_pct": _or_none(lambda: pynvml.nvmlDeviceGetUtilizationRates(self.gpu).gpu),
                "pcie_rx_gb_s": None if rx is None else round(rx * 1024 / 1e9, 2),          # driver reports KB/s
                "power_w": None if power is None else round(power / 1000, 1),
                "energy_j": None if energy is None else round(energy, 1),
                "temp_c": _or_none(lambda: pynvml.nvmlDeviceGetTemperature(self.gpu, pynvml.NVML_TEMPERATURE_GPU)),
                "sm_mhz": _or_none(lambda: pynvml.nvmlDeviceGetClockInfo(self.gpu, pynvml.NVML_CLOCK_SM))}


class EnergyMeter:
    """with EnergyMeter(telemetry) as m: ...   then m.joules and m.seconds (joules is None if unsupported)."""

    def __init__(self, telemetry: GpuTelemetry):
        self.telemetry, self.joules, self.seconds = telemetry, None, 0.0

    def __enter__(self):
        self.start_j, self.start_t = self.telemetry.energy_j(), time.perf_counter()
        return self

    def __exit__(self, *exc):
        end_j = self.telemetry.energy_j()
        self.seconds = time.perf_counter() - self.start_t
        if self.start_j is not None and end_j is not None:
            self.joules = end_j - self.start_j
        return False


class Sampler(threading.Thread):
    """Publishes a telemetry sample every `interval` seconds until the process ends."""

    def __init__(self, telemetry: GpuTelemetry, publish, interval: float = 1.0):
        super().__init__(daemon=True)
        self.telemetry, self.publish, self.interval = telemetry, publish, interval

    def run(self):
        while True:
            start = time.time()
            self.publish("sample", **self.telemetry.sample())
            time.sleep(max(0.0, self.interval - (time.time() - start)))
