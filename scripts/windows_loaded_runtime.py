#!/usr/bin/env python3
"""Fail if an installed wheel loads old or unexpected Windows runtimes."""
from __future__ import annotations
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import sys

from audit_windows_runtime import file_versions, pe_header
from repair_windows_wheel import microsoft_signed


def loaded_modules() -> list[Path]:
    ps = ctypes.WinDLL('psapi', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    ps.EnumProcessModules.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE), wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    ps.EnumProcessModules.restype = wintypes.BOOL
    ps.GetModuleFileNameExW.argtypes = [wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    ps.GetModuleFileNameExW.restype = wintypes.DWORD
    modules = (wintypes.HMODULE * 4096)()
    needed = wintypes.DWORD()
    proc = kernel.GetCurrentProcess()
    if not ps.EnumProcessModules(proc, modules, ctypes.sizeof(modules), ctypes.byref(needed)):
        raise ctypes.WinError(ctypes.get_last_error())
    if needed.value > ctypes.sizeof(modules):
        raise RuntimeError('loaded module list exceeds buffer')
    result = []
    for module in modules[:needed.value // ctypes.sizeof(wintypes.HMODULE)]:
        buf = ctypes.create_unicode_buffer(32768)
        if not ps.GetModuleFileNameExW(proc, module, buf, len(buf)):
            raise ctypes.WinError(ctypes.get_last_error())
        result.append(Path(buf.value).resolve())
    return result


def validate(paths: list[Path], package: Path, minimum: tuple[int, ...]) -> list[dict]:
    reports = []
    wanted = ('msvcp140-', 'vcomp140-', 'vcruntime140', 'vcruntime140_1')
    seen = set()
    for path in paths:
        name = path.name.lower()
        key = next((x for x in wanted if (name.startswith(x) if x.endswith('-') else name == x + '.dll')), None)
        if key is None:
            continue
        if key in seen:
            raise ValueError(f'multiple loaded modules for {key}')
        seen.add(key)
        if key.endswith('-') and not path.is_relative_to(package.parent / 'robustcov.libs'):
            raise ValueError(f'app-local runtime loaded from unexpected location: {path}')
        if not key.endswith('-'):
            system_root = os.environ.get('SystemRoot')
            if not system_root:
                raise ValueError('SystemRoot missing while checking loaded VCRUNTIME')
            trusted = (Path(sys.base_prefix).resolve(), (Path(system_root) / 'System32').resolve())
            if not any(path.is_relative_to(root) for root in trusted):
                raise ValueError(f'VCRUNTIME loaded from unexpected location: {path}')
            if not microsoft_signed(path):
                raise ValueError(f'loaded VCRUNTIME is not signed by Microsoft: {path}')
        data = path.read_bytes()
        versions = file_versions(data)
        if pe_header(data)[0] != 0x8664 or len(versions) != 1:
            raise ValueError(f'invalid loaded runtime: {path}')
        version = next(iter(versions))
        if version[:len(minimum)] < minimum:
            raise ValueError(f'loaded runtime {path} is older than linker {minimum}: {version}')
        reports.append({'path': str(path), 'version': version})
    if not {'msvcp140-', 'vcomp140-', 'vcruntime140', 'vcruntime140_1'}.issubset(seen):
        raise ValueError(f'expected loaded runtimes absent: {seen}')
    return reports


def main() -> None:
    if sys.platform != 'win32':
        raise RuntimeError('loaded-module inspection requires Windows')
    import numpy as np
    import robustcov as rc
    import robustcov._robustcov_cpp as native
    model = rc.FastMCD(n_init=5, random_state=0).fit(np.random.default_rng(42).normal(size=(80, 3)))
    assert model.covariance_.shape == (3, 3)
    package = Path(rc.__file__).resolve().parent
    _, major, minor = pe_header(Path(native.__file__).read_bytes())
    raw_toolset = os.environ.get('ROBUSTCOV_VS_TOOLSET', '')
    try:
        minimum = tuple(int(part) for part in raw_toolset.split('.'))
    except ValueError as exc:
        raise ValueError('missing or invalid configured MSVC toolset') from exc
    if len(minimum) != 3 or minimum[:2] != (major, minor):
        raise ValueError(f'configured MSVC toolset {raw_toolset!r} does not match linker')
    print(json.dumps({'native': native.__file__, 'linker': [major, minor], 'toolset': minimum,
                      'loaded_runtimes': validate(loaded_modules(), package, minimum)}, indent=2))


if __name__ == '__main__':
    main()
