"""macOS query measurements. Device activity includes other applications."""

import ctypes as ct
import os
import re
import subprocess
import threading
import time
from typing import NamedTuple

from footprint import _reader, _UsageV4


class DiskUsage(NamedTuple):
    """One process only. System swap and SSD wear require separate measurements."""

    read_bytes: int
    write_bytes: int
    logical_writes: int

    def since(self, earlier):
        diff = DiskUsage(
            *(now - start for now, start in zip(self, earlier, strict=True))
        )
        if min(diff) < 0:
            raise ValueError("Process counters went backwards")
        return diff

    def label(self):
        return (
            f"read {self.read_bytes / 1e9:.3f} GB · "
            f"wrote {self.write_bytes / 1e6:.3f} MB · "
            f"logical writes {self.logical_writes / 1e6:.3f} MB"
        )


def process_io():
    """Darwin SDK sys/resource.h rusage_info_v4 fields after ri_uuid."""

    sample = _UsageV4()
    if _reader()(os.getpid(), 4, ct.byref(sample)):
        raise OSError(ct.get_errno(), "proc_pid_rusage failed")
    counts = sample.through_logical_writes
    return DiskUsage(counts[16], counts[17], counts[27])


def disk_read_bytes():
    return process_io().read_bytes


def device_busy():
    output = subprocess.check_output(
        ["/usr/sbin/ioreg", "-r", "-c", "AGXAccelerator", "-l", "-d", "1"],
        timeout=2,
    )
    values = re.findall(rb'"Device Utilization %"=(\d+)', output)
    if len(values) != 1 or not 0 <= int(values[0]) <= 100:
        raise ValueError("Expected one Apple GPU activity counter")
    return int(values[0])


class DeviceSamples:
    """Poll outside the generation thread. Do not keep registry output."""

    def __init__(self, interval=0.25):
        self.interval = interval
        self.busy = []
        self.failed = 0
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop.is_set():
            start = time.monotonic()
            try:
                self.busy.append(device_busy())
            except (OSError, ValueError, subprocess.SubprocessError):
                self.failed += 1
            self.stop.wait(max(0.05, self.interval - (time.monotonic() - start)))

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.worker.join()
