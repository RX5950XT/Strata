"""Make a file of a given length without writing its bytes, for tests that stand in for multi-GB model files.

On Linux and macOS `truncate` already leaves a hole.  On Windows, Python's truncate goes through the C runtime's
_chsize_s, which writes every zero byte (a 40 GB stand-in wrote 40 GB to the drive), and the sparse flag does not stop
it.  There the file is marked sparse and its end is set with SetEndOfFile: nothing is written or allocated."""
from __future__ import annotations

import os
from pathlib import Path


def sparse_file(path, size: int) -> Path:
    """Create `path` (or keep the bytes it has) and make it `size` bytes long, reading back as zeros past its data."""
    p = Path(path)
    with open(p, "r+b" if p.exists() else "wb") as f:
        if os.name != "nt":
            f.truncate(size)
            return p
        import ctypes
        import msvcrt
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID,
                                        wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
        k32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.POINTER(ctypes.c_longlong), wintypes.DWORD]
        k32.SetEndOfFile.argtypes = [wintypes.HANDLE]
        f.flush()
        h = msvcrt.get_osfhandle(f.fileno())
        done = wintypes.DWORD()
        k32.DeviceIoControl(h, 0x900C4, None, 0, None, 0, ctypes.byref(done), None)   # FSCTL_SET_SPARSE; FAT has none: still no writes
        if not (k32.SetFilePointerEx(h, size, None, 0) and k32.SetEndOfFile(h)):
            raise ctypes.WinError(ctypes.get_last_error())
    return p
