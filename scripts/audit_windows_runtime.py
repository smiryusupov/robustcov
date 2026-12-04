#!/usr/bin/env python3
"""Inspect the PE linker and app-local runtime versions of a Windows wheel.

This is a diagnostic only, not a substitute for trusted provenance, full
runtime compatibility checks, or tests on Windows.
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import re
import hashlib
import json
from pathlib import Path
import struct
import zipfile


def pe_header(data: bytes) -> tuple[int, int, int]:
    if len(data) < 64 or data[:2] != b'MZ':
        raise ValueError('not a PE file')
    offset = struct.unpack_from('<I', data, 0x3c)[0]
    if offset + 28 > len(data) or data[offset:offset + 4] != b'PE\0\0':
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
                'msvcp_minor_at_least_linker': tuple(runtimes['msvcp140']['version'][:2]) >= (major, minor),
                'vcomp_minor_at_least_linker': tuple(runtimes['vcomp140']['version'][:2]) >= (major, minor)}


def pe_imports(data: bytes) -> list[str]:
    """List regular PE32+ imports; reject malformed tables rather than guess."""
    try:
        offset = struct.unpack_from('<I', data, 0x3c)[0]
        if pe_header(data)[0] != 0x8664:
            raise ValueError('not AMD64')
        sections = struct.unpack_from('<H', data, offset + 6)[0]
        opt_size = struct.unpack_from('<H', data, offset + 20)[0]
        opt = offset + 24
        if struct.unpack_from('<H', data, opt)[0] != 0x20b or opt_size < 128:
            raise ValueError('not PE32+')
        import_rva, import_size = struct.unpack_from('<II', data, opt + 120)
        section_start = opt + opt_size
        if sections > 96 or section_start + sections * 40 > len(data):
            raise ValueError('invalid section table')
        def file_offset(rva: int) -> int:
            for i in range(sections):
                start = section_start + i * 40
                virtual_size, virtual_address, raw_size, raw_offset = struct.unpack_from('<IIII', data, start + 8)
                if virtual_address <= rva < virtual_address + min(max(virtual_size, raw_size), raw_size):
                    result = raw_offset + rva - virtual_address
                    if result < len(data):
                        return result
            raise ValueError(f'PE RVA outside file: {rva}')
        if not import_rva:
            return []
        if import_size < 20:
            raise ValueError('invalid PE import directory')
        pos = file_offset(import_rva)
        result = []
        for _ in range(min(import_size // 20, 4096)):
            if pos + 20 > len(data):
                raise ValueError('truncated PE imports')
            descriptor = struct.unpack_from('<IIIII', data, pos)
            if not any(descriptor):
                return result
            name_start = file_offset(descriptor[3])
            end = data.find(b'\0', name_start, min(name_start + 512, len(data)))
            if end < 0:
                raise ValueError('unterminated PE import name')
            result.append(data[name_start:end].decode('ascii'))
            pos += 20
        raise ValueError('unterminated PE import table')
    except (IndexError, struct.error, UnicodeError) as exc:
        raise ValueError('malformed PE import table') from exc


def wheel_imports(wheel: Path) -> dict[str, list[str]]:
    with zipfile.ZipFile(wheel) as archive:
        targets = [name for name in archive.namelist() if name.endswith(('.pyd', '.dll'))]
        return {name: pe_imports(archive.read(name)) for name in targets}


def verify_imports(imports: dict[str, list[str]]) -> None:
    """Reject non-system dependencies that were not packaged in the wheel."""
    bundled = {name.rsplit('/', 1)[-1].lower() for name in imports}
    for binary, dependencies in imports.items():
        for dependency in dependencies:
            name = dependency.lower()
            if (name in bundled or name in {'kernel32.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'ucrtbase.dll'}
                    or re.fullmatch(r'python31[234]\.dll', name)
                    or name.startswith(('api-ms-win-', 'ext-ms-win-'))):
                continue
            raise ValueError(f'unexpected dependency {dependency} in {binary}')


def verify_linkage(imports: dict[str, list[str]]) -> None:
    extensions = [name for name in imports if name.startswith('robustcov/_robustcov_cpp.') and name.endswith('.pyd')]
    if len(extensions) != 1:
        raise ValueError('missing or ambiguous native extension import table')
    dependencies = {item.lower() for item in imports[extensions[0]]}
    for stem in ('msvcp140-', 'vcomp140-'):
        bundled = [name.rsplit('/', 1)[-1].lower() for name in imports if name.startswith('robustcov.libs/' + stem)]
        if len(bundled) != 1 or bundled[0] not in dependencies:
            raise ValueError(f'extension does not import the verified bundled {stem} runtime')
    if not {'vcruntime140.dll', 'vcruntime140_1.dll'}.issubset(dependencies):
        raise ValueError('extension does not import both expected VCRUNTIME components')


def verify_integrity(wheel: Path) -> list[str]:
    """Check RECORD and tags of a repaired wheel without executing it."""
    match = re.fullmatch(r'robustcov-[^-]+-(cp31[234])-(cp31[234])-win_amd64\.whl', wheel.name)
    if not match or match[1] != match[2]:
        raise ValueError(f'unexpected wheel filename or ABI: {wheel.name}')
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or archive.testzip() is not None:
            raise ValueError('duplicate or corrupt wheel member')
        records = [name for name in names if name.endswith('.dist-info/RECORD')]
        metadata = [name for name in names if name.endswith('.dist-info/WHEEL')]
        if len(records) != 1 or len(metadata) != 1:
            raise ValueError('missing or duplicate wheel metadata')
        rows = list(csv.reader(io.StringIO(archive.read(records[0]).decode('utf-8'))))
        if any(len(row) != 3 for row in rows) or len({row[0] for row in rows}) != len(rows):
            raise ValueError('invalid RECORD entries')
        if {row[0] for row in rows} != {name for name in names if not name.endswith('/')}:
            raise ValueError('RECORD members differ from archive')
        for name, digest, size in rows:
            if name == records[0]:
                if digest or size:
                    raise ValueError('RECORD must not hash itself')
                continue
            if not digest.startswith('sha256='):
                raise ValueError(f'missing SHA256 for {name}')
            payload = archive.read(name)
            actual = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode('ascii').rstrip('=')
            if digest[7:] != actual or size != str(len(payload)):
                raise ValueError(f'RECORD mismatch: {name}')
        tags = [line[5:].strip() for line in archive.read(metadata[0]).decode('utf-8').splitlines() if line.startswith('Tag: ')]
        if tags != [f'{match[1]}-{match[2]}-win_amd64']:
            raise ValueError(f'wheel tags do not match filename: {tags}')
        return tags


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wheels', nargs='+', type=Path)
    args = parser.parse_args()
    failed = False
    for wheel in args.wheels:
        try:
            result = inspect(wheel)
            result['tags'] = verify_integrity(wheel)
            result['imports'] = wheel_imports(wheel)
            verify_imports(result['imports'])
            verify_linkage(result['imports'])
            print(json.dumps(result, sort_keys=True))
            failed |= not (result['msvcp_minor_at_least_linker'] and result['vcomp_minor_at_least_linker'])
        except (ValueError, OSError, zipfile.BadZipFile) as exc:
            print(json.dumps({'wheel': str(wheel), 'error': str(exc)}))
            failed = True
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
