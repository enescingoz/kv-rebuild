"""Save the running process footprint with a checkpoint before a long job exits."""

import ctypes as ct
import os
import sys
from functools import lru_cache


class _UsageV4(ct.Structure):
    # Darwin SDK sys/resource.h, struct rusage_info_v4. Preserve the versioned
    # layout. Only the lifetime peak leaves this function.
    _fields_ = [
        ("uuid", ct.c_uint8 * 16),
        ("through_logical_writes", ct.c_uint64 * 28),
        ("lifetime_max_phys_footprint", ct.c_uint64),
        ("through_runnable_time", ct.c_uint64 * 6),
    ]


@lru_cache(maxsize=1)
def _reader():
    call = ct.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pid_rusage
    call.argtypes = [ct.c_int, ct.c_int, ct.POINTER(_UsageV4)]
    call.restype = ct.c_int
    return call


def peak_bytes():
    """macOS lifetime peak through this instant. Other platforms have no sample."""
    if sys.platform != "darwin":
        return None
    usage = _UsageV4()
    if _reader()(os.getpid(), 4, ct.byref(usage)) != 0:
        code = ct.get_errno()
        raise OSError(code, os.strerror(code))
    if usage.lifetime_max_phys_footprint <= 0:
        raise RuntimeError("Missing macOS process peak")
    return usage.lifetime_max_phys_footprint
