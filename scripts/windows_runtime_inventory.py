#!/usr/bin/env python3
"""Read-only Windows toolchain and official CPython NuGet compatibility inventory.

This diagnostic does not select a compiler, alter runtimes, or build wheels.
The CPython archive hashes pin the NuGet packages inspected for RP002-R3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

from audit_windows_runtime import file_versions, pe_header

PACKAGES = {
    '3.12.0': '38f783419f760b82970122fec1481e9d5b99776dc5c1c176dc78098cb2a949ae',
    '3.12.10': '0eb85c2dfccccf1b17352de4c397f69194035b7d37149eacc16f1147d93de3b8',
    '3.13.0': 'fdfd7f1a6d1bf28dc46e3f940282f79dc9d5dcf8c3be4bbeff42c0990e0828ea',
    '3.13.17': 'dce409744b088f94c6e37ba41f8100c384c27e029e843237364c602d30d475e5',
    '3.14.0': '620fb3527428fb354f093b0b8b634dfb8e3023115df68608fba7e91db69b4f4d',
    '3.14.10': 'f54ba67c9951c3d773ea47d2bb095150c037c399f0423a968bcda22809241784',
}
RUNTIMES = ('vcruntime140.dll', 'vcruntime140_1.dll')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def package_report(path: Path, version: str, expected_hash: str) -> dict:
    actual = sha256(path)
    if actual != expected_hash:
        raise ValueError(f'CPython {version} package SHA256 mismatch: {actual}')
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f'corrupt CPython {version} package')
        names = archive.namelist()
        report = {}
        for dll in RUNTIMES:
            matches = [n for n in names if n.lower() == 'tools/' + dll]
            if len(matches) != 1:
                raise ValueError(f'CPython {version} missing or ambiguous {dll}')
            data = archive.read(matches[0])
            versions = file_versions(data)
            if pe_header(data)[0] != 0x8664 or len(versions) != 1:
                raise ValueError(f'CPython {version} {dll} has invalid architecture or version')
            report[dll] = {'version': next(iter(versions)), 'sha256': hashlib.sha256(data).hexdigest()}
        short = ''.join(version.split('.')[:2])
        required = ('tools/include/Python.h', f'tools/libs/python{short}.lib')
        if not all(name in names for name in required):
            raise ValueError(f'CPython {version} missing headers or import library')
    return {'version': version, 'package_sha256': actual, 'runtimes': report,
            'headers': required[0], 'import_library': required[1]}


def fetch(cache: Path, version: str, allow_download: bool) -> Path:
    path = cache / f'python.{version}.nupkg'
    if not path.exists():
        if not allow_download:
            raise FileNotFoundError(f'package not in cache: {path}')
        url = f'https://api.nuget.org/v3-flatcontainer/python/{version}/python.{version}.nupkg'
        with urllib.request.urlopen(url, timeout=120) as source, path.open('wb') as target:
            while chunk := source.read(1024 * 1024):
                target.write(chunk)
    return path


def toolset_inventory(instances: list[Path]) -> list[dict]:
    result = []
    for instance in instances:
        base = instance / 'VC/Tools/MSVC'
        if not base.is_dir():
            continue
        for item in sorted(base.iterdir()):
            try:
                version = tuple(int(part) for part in item.name.split('.'))
            except ValueError:
                continue
            binary = item / 'bin/Hostx64/x64'
            compiler, linker = binary / 'cl.exe', binary / 'link.exe'
            if not compiler.is_file() or not linker.is_file():
                continue
            files = {}
            for executable in (compiler, linker):
                data = executable.read_bytes()
                versions = sorted(file_versions(data))
                files[executable.name] = {'path': str(executable), 'sha256': hashlib.sha256(data).hexdigest(),
                                          'machine': pe_header(data)[0], 'file_versions': versions}
            result.append({'instance': str(instance), 'toolset': version, 'files': files,
                           'redist_tree_exists': (instance / 'VC/Redist/MSVC' / item.name).is_dir()})
    return result


def redistributable_inventory(instances: list[Path]) -> list[dict]:
    from repair_windows_wheel import microsoft_signed, RuntimeRejection, SignatureInfrastructureError
    result = []
    for instance in instances:
        base = instance / 'VC/Redist/MSVC'
        if not base.is_dir():
            continue
        for dll in sorted(base.glob('*/x64/Microsoft.VC*/*.dll')):
            if dll.name.lower() not in ('msvcp140.dll', 'vcomp140.dll', *RUNTIMES):
                continue
            data = dll.read_bytes()
            try:
                signed = microsoft_signed(dll)
                signature = 'valid Microsoft signature' if signed else 'invalid signature'
            except (RuntimeRejection, SignatureInfrastructureError) as exc:
                signature = f'{type(exc).__name__}: {exc}'
            result.append({'path': str(dll), 'sha256': hashlib.sha256(data).hexdigest(),
                           'machine': pe_header(data)[0], 'file_versions': sorted(file_versions(data)),
                           'signature': signature})
    return result


def compatible_by_version(toolset: tuple[int, ...], report: dict) -> bool:
    return all(tuple(report['runtimes'][name]['version'][:len(toolset)]) >= toolset for name in RUNTIMES)


def safe_extract_headers(archive: zipfile.ZipFile, destination: Path, version: str) -> None:
    short = ''.join(version.split('.')[:2])
    lib = f'tools/libs/python{short}.lib'
    for info in archive.infolist():
        name = info.filename
        if not (name.startswith('tools/include/') or name == lib) or name.endswith('/'):
            continue
        parts = PurePosixPath(name).parts
        if '..' in parts or not parts or parts[0] != 'tools':
            raise ValueError(f'unsafe package path: {name}')
        target = destination.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(info))


def windows_link_probe(instance: Path, toolset: tuple[int, ...], package: Path, version: str, temp: Path) -> dict:
    """Compile/link a tiny C++17/OpenMP/Python-C-API DLL; do not run it."""
    compiler = instance / 'VC/Tools/MSVC' / '.'.join(map(str, toolset)) / 'bin/Hostx64/x64/cl.exe'
    vcvars = instance / 'VC/Auxiliary/Build/vcvarsall.bat'
    if not vcvars.is_file():
        return {'status': 'unavailable', 'reason': f'vcvarsall missing: {vcvars}'}
    with tempfile.TemporaryDirectory(dir=temp) as tmp:
        directory = Path(tmp)
        with zipfile.ZipFile(package) as archive:
            safe_extract_headers(archive, directory, version)
        source = directory / 'probe.cpp'
        source.write_text('#include <Python.h>\n#include <optional>\nstatic PyModuleDef m={PyModuleDef_HEAD_INIT,"_rcprobe",nullptr,-1,nullptr};\nextern "C" __declspec(dllexport) PyObject* PyInit__rcprobe(){std::optional<int> x=1; int n=0;\n#pragma omp parallel reduction(+:n)\n { n+=*x; } return PyModule_Create(&m);}\n')
        short = ''.join(version.split('.')[:2])
        cmd = (f'call "{vcvars}" x64 -vcvars_ver={".".join(map(str, toolset))} >nul && '
               f'where link && \"{compiler}\" /Bv /nologo /std:c++17 /EHsc /openmp /LD '
               f'/I"{directory / "tools/include"}" "{source}" '
               f'"{directory / "tools/libs" / ("python" + short + ".lib")}" '
               f'/Fe:"{directory / "probe.pyd"}"')
        proc = subprocess.run(['cmd.exe', '/d', '/s', '/c', cmd], cwd=directory,
                              capture_output=True, text=True, errors='replace', timeout=120)
        output = proc.stdout + proc.stderr
        expected_linker = str(compiler.parent / 'link.exe').lower().replace('/', '\\')
        lines = [line.strip().lower().replace('/', '\\') for line in proc.stdout.splitlines() if line.strip()]
        linker_match = bool(lines) and lines[0] == expected_linker
        return {'status': 'linked' if proc.returncode == 0 and linker_match else 'failed',
                'compiler_invoked': str(compiler), 'linker_path_observed': linker_match, 'exit_code': proc.returncode,
                'output': output[-12000:]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path(tempfile.gettempdir()) / 'robustcov-cpython-nuget')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--probe-link', action='store_true', help='Windows only: compile small non-estimator probes')
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    reports = []
    paths = {}
    for version, digest in PACKAGES.items():
        path = fetch(args.cache, version, args.download)
        paths[version] = path
        reports.append(package_report(path, version, digest))
    data = {'cpython_packages': reports, 'toolsets': [], 'redistributables': [], 'link_probes': [],
            'limitations': ['NuGet package inspection is static; package runtime DLLs are not live loaded-module observations.',
                            'Version comparison is a necessary screen, not proof of compiler/import-library support.',
                            'Link probes do not establish Microsoft support, pybind11/NumPy compatibility, or clean-consumer behavior.']}
    if sys.platform == 'win32':
        from repair_windows_wheel import registered_instances
        instances = registered_instances()
        data['toolsets'] = toolset_inventory(instances)
        data['redistributables'] = redistributable_inventory(instances)
        data['compatible_by_version'] = [{'toolset': t['toolset'], 'cpython': r['version'],
                                          'compatible': compatible_by_version(tuple(t['toolset']), r)}
                                         for t in data['toolsets'] for r in reports]
        if args.probe_link:
            for t in data['toolsets']:
                toolset = tuple(t['toolset'])
                for report in reports:
                    result = windows_link_probe(Path(t['instance']), toolset, paths[report['version']],
                                                report['version'], args.cache)
                    data['link_probes'].append({'toolset': toolset, 'cpython': report['version'],
                                                'runtime_version_screen': compatible_by_version(toolset, report),
                                                **result})
    elif args.probe_link:
        raise ValueError('link probes require Windows')
    args.out.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(data, indent=2))


if __name__ == '__main__':
    main()
