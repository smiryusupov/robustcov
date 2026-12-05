#!/usr/bin/env python3
"""Fail if an installed wheel loads old or unexpected Windows runtimes."""
from __future__ import annotations
import base64
import ctypes
import hashlib
import importlib.metadata
from ctypes import wintypes
import json
import os
from pathlib import Path
import sys

from audit_windows_runtime import file_versions, pe_header, pe_imports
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


def verify_recorded_file(distribution, relative: str, expected_path: Path) -> str:
    """Check an installed file against the wheel's recorded SHA256 and size."""
    files = distribution.files
    if files is None:
        raise ValueError('installed distribution has no RECORD file inventory')
    matches = [entry for entry in files if entry.as_posix().lower() == relative.lower()]
    if len(matches) != 1:
        raise ValueError(f'expected exactly one RECORD entry: {relative}')
    entry = matches[0]
    actual_path = Path(distribution.locate_file(entry)).resolve()
    if actual_path != expected_path.resolve():
        raise ValueError(f'RECORD entry resolves to unexpected location: {actual_path}')
    record_hash = entry.hash
    if record_hash is None or record_hash.mode != 'sha256' or entry.size is None:
        raise ValueError(f'missing SHA256 or size in RECORD: {relative}')
    data = actual_path.read_bytes()
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).decode('ascii').rstrip('=')
    if encoded != record_hash.value or len(data) != entry.size:
        raise ValueError(f'installed RECORD hash or size mismatch: {relative}')
    return digest.hex()


def expected_private_runtimes(native: Path, package: Path, distribution) -> dict[str, dict]:
    """Derive exact required private names from the verified extension imports."""
    native = native.resolve()
    package = package.resolve()
    if native.parent != package:
        raise ValueError(f'native extension in unexpected location: {native}')
    verify_recorded_file(distribution, 'robustcov/' + native.name, native)
    imports = pe_imports(native.read_bytes())
    private_dir = (package.parent / 'robustcov.libs').resolve()
    result = {}
    for stem in ('msvcp140-', 'vcomp140-'):
        matches = [name for name in imports if name.lower().startswith(stem) and name.lower().endswith('.dll')]
        if len(matches) != 1:
            raise ValueError(f'expected exactly one imported private {stem} runtime: {matches}')
        name = matches[0]
        if '/' in name or chr(92) in name or name in ('.', '..'):
            raise ValueError(f'invalid private runtime import name: {name}')
        path = (private_dir / name).resolve()
        if path.parent != private_dir:
            raise ValueError(f'private runtime resolves outside expected directory: {path}')
        digest = verify_recorded_file(distribution, 'robustcov.libs/' + name, path)
        result[name.lower()] = {'path': path, 'sha256': digest}
    return result


def validate(paths: list[Path], package: Path, minimum: tuple[int, ...], expected: dict[str, dict]) -> dict:
    """Validate exact RobustCov imports and shared VCRUNTIME; record other private DLLs."""
    reports = []
    third_party = []
    shared = {'vcruntime140.dll', 'vcruntime140_1.dll'}
    required = set(expected) | shared
    seen = set()
    for path in paths:
        path = path.resolve()
        name = path.name.lower()
        if name not in required:
            if name.startswith(('msvcp140-', 'vcomp140-')) and name.endswith('.dll'):
                third_party.append({'path': str(path), 'name': name})
            continue
        if name in seen:
            raise ValueError(f'multiple loaded modules for {name}')
        seen.add(name)
        if name in expected:
            record = expected[name]
            if path != record['path']:
                raise ValueError(f'app-local runtime loaded from unexpected location: {path}')
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != record['sha256']:
                raise ValueError(f'loaded runtime hash mismatch: {path}')
        else:
            system_root = os.environ.get('SystemRoot')
            if not system_root:
                raise ValueError('SystemRoot missing while checking loaded VCRUNTIME')
            trusted = (Path(sys.base_prefix).resolve(), (Path(system_root) / 'System32').resolve())
            if not any(path.is_relative_to(root) for root in trusted):
                raise ValueError(f'VCRUNTIME loaded from unexpected location: {path}')
            data = path.read_bytes()
        if not microsoft_signed(path):
            raise ValueError(f'loaded runtime is not signed by Microsoft: {path}')
        versions = file_versions(data)
        if pe_header(data)[0] != 0x8664 or len(versions) != 1:
            raise ValueError(f'invalid loaded runtime: {path}')
        version = next(iter(versions))
        if version[:len(minimum)] < minimum:
            raise ValueError(f'loaded runtime {path} is older than linker {minimum}: {version}')
        reports.append({'path': str(path), 'version': version, 'sha256': hashlib.sha256(data).hexdigest()})
    missing = required - seen
    if missing:
        raise ValueError(f'expected loaded runtimes absent: {sorted(missing)}')
    return {'required_runtimes': reports, 'other_private_runtimes': third_party}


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
    expected = expected_private_runtimes(Path(native.__file__), package,
                                         importlib.metadata.distribution('robustcov'))
    print(json.dumps({'native': native.__file__, 'linker': [major, minor], 'toolset': minimum,
                      'loaded_runtimes': validate(loaded_modules(), package, minimum, expected)}, indent=2))


if __name__ == '__main__':
    main()
