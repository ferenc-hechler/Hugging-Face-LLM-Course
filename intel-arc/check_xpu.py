#!/usr/bin/env python3
"""
check_xpu.py
Diagnose script for PyTorch XPU on Linux/WSL.
Read-only: prints environment, library load checks, and torch XPU status.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import platform
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path


def run(cmd: list[str]) -> tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except Exception as e:
        return 1, "", f"{type(e).__name__}: {e}"


def hr(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def print_env() -> None:
    hr("System / Python")
    print(f"Platform         : {platform.platform()}")
    print(f"Python           : {sys.version.splitlines()[0]}")
    print(f"Executable       : {sys.executable}")
    print(f"Prefix           : {sys.prefix}")
    print(f"VIRTUAL_ENV      : {os.environ.get('VIRTUAL_ENV', '<unset>')}")

    hr("Relevant Environment Variables")
    keys = [
        "LD_LIBRARY_PATH",
        "LIBRARY_PATH",
        "PATH",
        "ONEAPI_DEVICE_SELECTOR",
        "SYCL_DEVICE_FILTER",
        "UR_ADAPTERS_FORCE_LOAD",
        "ZE_ENABLE_PCI_ID_DEVICE_ORDER",
    ]
    for k in keys:
        v = os.environ.get(k)
        if v is None:
            print(f"{k:28}: <unset>")
        elif len(v) > 220:
            print(f"{k:28}: {v[:220]} ... (truncated)")
        else:
            print(f"{k:28}: {v}")


def try_load(libname: str) -> None:
    found = ctypes.util.find_library(libname)
    print(f"\n[{libname}]")
    print(f"find_library      : {found if found else '<not found>'}")

    candidates = []
    if found:
        candidates.append(found)

    # common explicit names
    explicit = {
        "ze_loader": ["libze_loader.so.1", "libze_loader.so"],
        "OpenCL": ["libOpenCL.so.1", "libOpenCL.so"],
        "ur_loader": ["libur_loader.so.0", "libur_loader.so"],
        "sycl": ["libsycl.so.9", "libsycl.so"],
    }.get(libname, [])
    candidates.extend(explicit)

    tried = set()
    loaded_any = False
    for c in candidates:
        if c in tried:
            continue
        tried.add(c)
        try:
            ctypes.CDLL(c, mode=ctypes.RTLD_GLOBAL)
            print(f"ctypes load       : OK ({c})")
            loaded_any = True
            break
        except OSError as e:
            print(f"ctypes load       : FAIL ({c}) -> {e}")

    if not loaded_any and not candidates:
        print("ctypes load       : skipped (no candidates)")


def print_ldconfig_matches() -> None:
    hr("ldconfig cache matches")
    if shutil.which("ldconfig") is None:
        print("ldconfig not found.")
        return
    rc, out, err = run(["ldconfig", "-p"])
    if rc != 0:
        print(f"ldconfig -p failed: {err or '<no stderr>'}")
        return

    needles = ("libze_loader", "libOpenCL", "libur_loader", "libsycl", "libigc", "libze_intel_gpu")
    lines = [ln for ln in out.splitlines() if any(n in ln for n in needles)]
    if not lines:
        print("No relevant libraries found in ldconfig cache.")
        return
    for ln in lines:
        print(ln)


def torch_checks() -> None:
    hr("PyTorch / XPU checks")
    try:
        import torch  # noqa: PLC0415

        print(f"torch.__version__ : {getattr(torch, '__version__', '<unknown>')}")
        print(f"torch.version.cuda: {getattr(getattr(torch, 'version', None), 'cuda', None)}")
        print(f"has torch.xpu     : {hasattr(torch, 'xpu')}")

        if not hasattr(torch, "xpu"):
            print("torch.xpu is missing in this build.")
            return

        try:
            avail = torch.xpu.is_available()
            print(f"torch.xpu.is_available(): {avail}")
        except Exception as e:
            print(f"torch.xpu.is_available(): EXCEPTION -> {type(e).__name__}: {e}")
            return

        try:
            count = torch.xpu.device_count()
            print(f"torch.xpu.device_count(): {count}")
        except Exception as e:
            print(f"torch.xpu.device_count(): EXCEPTION -> {type(e).__name__}: {e}")
            count = 0

        if count and count > 0:
            for i in range(count):
                try:
                    name = torch.xpu.get_device_name(i)
                except Exception as e:
                    name = f"<error: {type(e).__name__}: {e}>"
                print(f"device[{i}]        : {name}")

            # tiny allocation smoke test
            try:
                x = torch.tensor([1.0, 2.0, 3.0], device="xpu")
                y = x * 2
                print(f"xpu tensor smoke   : OK ({y.tolist()})")
            except Exception as e:
                print(f"xpu tensor smoke   : FAIL -> {type(e).__name__}: {e}")

    except Exception as e:
        print(f"import torch failed: {type(e).__name__}: {e}")


def torch_lib_ldd() -> None:
    hr("ldd on torch core library")
    if shutil.which("ldd") is None:
        print("ldd not found.")
        return
    try:
        import torch  # noqa: PLC0415

        torch_dir = Path(torch.__file__).resolve().parent
        candidate = torch_dir / "lib" / "libtorch_python.so"
        if not candidate.exists():
            print(f"Not found: {candidate}")
            return
        rc, out, err = run(["ldd", str(candidate)])
        if rc != 0:
            print(f"ldd failed: {err or '<no stderr>'}")
            return
        needles = ("sycl", "ur_loader", "ze_loader", "OpenCL", "igc")
        lines = [ln for ln in out.splitlines() if any(n in ln for n in needles)]
        if not lines:
            print("No relevant lines matched; full ldd output omitted.")
            return
        for ln in lines:
            print(ln)
    except Exception as e:
        print(f"Unable to inspect torch library: {type(e).__name__}: {e}")


def main() -> int:
    print(textwrap.dedent("""\
        check_xpu.py - PyTorch XPU diagnostics
        (No changes are made to the system)
    """))
    print_env()

    hr("ctypes library load checks")
    for lib in ["ze_loader", "OpenCL", "ur_loader", "sycl"]:
        try_load(lib)

    print_ldconfig_matches()
    torch_checks()
    torch_lib_ldd()

    hr("Done")
    print("If XPU is unavailable, compare output between:")
    print("  1) clean shell (without oneAPI setvars)")
    print("  2) shell after: source /opt/intel/oneapi/setvars.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
