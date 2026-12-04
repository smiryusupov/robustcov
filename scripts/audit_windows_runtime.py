#!/usr/bin/env python3
"""Inspect the PE linker and app-local runtime versions of a Windows wheel.

This is a diagnostic only, not a substitute for trusted provenance, full
runtime compatibility checks, or tests on Windows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import zipfile


def pe_header(data: bytes) -> tuple[int, int, int]:
    if len(data) < 64 or data[:2] != b'MZ':
        raise ValueError('not a PE file')
    offset = struct.unpack_from('<I', data, 0x3c)[0]
    if offset + 26 > len(data) or data[offset:offset + 4] != b'PE\0\0':
        raise ValueError('invalid PE header')
    machine = struct.unpack_from('<H', data, offset + 4)[0]
    return machine, data[offset + 24 + 2], data[offset + 24 + 3]


def file_versions(data: bytes) -> set[tuple[int, int, int, int]]:
    # VS_FIXEDFILEINFO signature and structure version. Multiple distinct
    # candidates fail closed; this intentionally does not claim authenticity.
    result = set()
    marker = b'\xbd\x04\xef\xfe\x00\x00\x01\x00'
    pos = 0
    while (pos := data.find(marker, pos)) >= 0:
        if pos + 16 <= len(data):
            high, low = struct.unpack_from('<II', data, pos + 8)
            result.add((high >> 16, high & 0xffff, low >> 16, low & 0xffff))
        pos += len(marker)
    return result


def inspect(wheel: Path) -> dict:
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        modules = [n for n in names if n.startswith('robustcov/_robustcov_cpp.') and n.endswith('.pyd')]
        if len(modules) != 1:
            raise ValueError('expected one native extension')
        machine, major, minor = pe_header(archive.read(modules[0]))
        if machine != 0x8664:
            raise ValueError('native extension is not AMD64')
        runtimes = {}
        for stem in ('msvcp140-', 'vcomp140-'):
            matches = [n for n in names if n.startswith('robustcov.libs/' + stem) and n.lower().endswith('.dll')]
            if len(matches) != 1:
                raise ValueError(f'expected one bundled {stem} DLL')
            data = archive.read(matches[0])
            if pe_header(data)[0] != 0x8664:
                raise ValueError(f'{matches[0]} is not AMD64')
            versions = file_versions(data)
            if len(versions) != 1:
                raise ValueError(f'{matches[0]} lacks an unambiguous file version')
            version = versions.pop()
            runtimes[stem[:-1]] = {'path': matches[0], 'version': version, 'sha256': hashlib.sha256(data).hexdigest()}
        return {'wheel': wheel.name, 'linker': (major, minor), 'runtimes': runtimes,
                'msvcp_minor_at_least_linker': tuple(runtimes['msvcp140']['version'][:2]) >= (major, minor)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wheels', nargs='+', type=Path)
    args = parser.parse_args()
    failed = False
    for wheel in args.wheels:
        try:
            result = inspect(wheel)
            print(json.dumps(result, sort_keys=True))
            failed |= not result['msvcp_minor_at_least_linker']
        except (ValueError, OSError, zipfile.BadZipFile) as exc:
            print(json.dumps({'wheel': str(wheel), 'error': str(exc)}))
            failed = True
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
