"""macOS query measurements. Device activity includes other applications."""

import ctypes as ct
import os
import re
import subprocess
import threading
import time

from footprint import _reader, _UsageV4


def disk_read_bytes():
    """Darwin rusage_info_v4, ri_diskio_bytesread after ri_child_elapsed_abstime."""
    sample = _UsageV4()
    if _reader()(os.getpid(), 4, ct.byref(sample)):
        raise OSError(ct.get_errno(), "proc_pid_rusage failed")
    return int(sample.through_logical_writes[16])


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
