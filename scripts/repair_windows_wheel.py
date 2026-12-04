#!/usr/bin/env python3
"""Repair Windows wheels using signed DLLs from a registered VS redist tree.

This wrapper is invoked by cibuildwheel inside its Windows build environment.
It never treats PATH as a trusted runtime source. Any missing or ambiguous
provenance, architecture or version information is a hard failure.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from audit_windows_runtime import file_versions, pe_header, inspect, verify_integrity, wheel_imports, verify_imports, verify_linkage

DLLS = {'msvcp140.dll': 'CRT', 'vcruntime140.dll': 'CRT',
        'vcruntime140_1.dll': 'CRT', 'vcomp140.dll': 'OpenMP'}


def version_and_hash(path: Path, minimum: tuple[int, ...]) -> dict:
    data = path.read_bytes()
    if pe_header(data)[0] != 0x8664:
        raise ValueError(f'not an AMD64 DLL: {path}')
    versions = file_versions(data)
    if len(versions) != 1:
        raise ValueError(f'missing or ambiguous version: {path}')
    version = next(iter(versions))
    if version[:len(minimum)] < minimum:
        raise ValueError(f'runtime {path} version {version} older than linker {minimum}')
    return {'path': str(path), 'version': version, 'sha256': hashlib.sha256(data).hexdigest()}


def registered_instances() -> list[Path]:
    program_files = os.environ.get('ProgramFiles(x86)')
    if not program_files:
        raise ValueError('ProgramFiles(x86) is missing')
    vswhere = Path(program_files) / 'Microsoft Visual Studio/Installer/vswhere.exe'
    if not vswhere.is_file():
        raise ValueError('Visual Studio Installer vswhere.exe is missing')
    raw = subprocess.check_output([str(vswhere), '-all', '-products', '*', '-requires',
                                   'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
                                   '-format', 'json', '-utf8'], text=True)
    instances = json.loads(raw)
    return [Path(x['installationPath']).resolve() for x in instances if x.get('isComplete') and x.get('isLaunchable')]


def microsoft_signed(path: Path) -> bool:
    command = ("$s=Get-AuthenticodeSignature -LiteralPath $env:ROBUSTCOV_VERIFY_DLL; "
               "if ($s.Status -ne 'Valid' -or $null -eq $s.SignerCertificate -or "
               "$s.SignerCertificate.Subject -notmatch 'O=Microsoft Corporation') { exit 1 }")
    env = dict(os.environ, ROBUSTCOV_VERIFY_DLL=str(path))
    powershell = Path(os.environ['SystemRoot']) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
    return subprocess.run([str(powershell), '-NoLogo', '-NoProfile', '-NonInteractive',
                           '-Command', command], env=env, check=False).returncode == 0


def discover(instances: list[Path], minimum: tuple[int, ...], signature=microsoft_signed) -> dict:
    """Find one complete official x64 redistributable set, newest first.

    VS Installer registration, exact redist subtree, Authenticode, PE machine,
    version and file hashes are checked independently. Directories with partial
    or invalid files are never mixed with another installation.
    """
    candidates = []
    for instance in instances:
        base = (instance / 'VC/Redist/MSVC').resolve()
        if not base.is_relative_to(instance.resolve()) or not base.is_dir():
            continue
        for redist in base.iterdir():
            if not redist.is_dir():
                continue
            try:
                redist_version = tuple(int(x) for x in redist.name.split('.'))
            except ValueError:
                continue
            x64 = redist / 'x64'
            crt_dirs = sorted(x64.glob('Microsoft.VC*.CRT'))
            omp_dirs = sorted(x64.glob('Microsoft.VC*.OpenMP'))
            for crt in crt_dirs:
                for omp in omp_dirs:
                    paths = {name: (crt if kind == 'CRT' else omp) / name for name, kind in DLLS.items()}
                    try:
                        if any(not p.is_file() or not p.resolve().is_relative_to(base) for p in paths.values()):
                            continue
                        records = {name: version_and_hash(path.resolve(), minimum) for name, path in paths.items()}
                        if any(not signature(path.resolve()) for path in paths.values()):
                            continue
                    except (OSError, ValueError):
                        continue
                    candidates.append((redist_version, str(instance), str(crt), str(omp), records))
    if not candidates:
        raise ValueError(f'no complete signed Microsoft x64 redistributable set compatible with linker {minimum}')
    _, instance, crt, omp, records = max(candidates, key=lambda x: (x[0], x[1], x[2], x[3]))
    return {'instance': instance, 'crt': crt, 'openmp': omp, 'dlls': records}


def linker_from_wheel(wheel: Path) -> tuple[int, int]:
    with zipfile.ZipFile(wheel) as archive:
        names = [n for n in archive.namelist() if n.startswith('robustcov/_robustcov_cpp.') and n.endswith('.pyd')]
        if len(names) != 1:
            raise ValueError('expected exactly one native extension')
        machine, major, minor = pe_header(archive.read(names[0]))
        if machine != 0x8664:
            raise ValueError('extension is not AMD64')
        return major, minor


def repair(wheel: Path, dest: Path) -> dict:
    if sys.platform != 'win32':
        raise ValueError('Windows wheel repair must run on Windows')
    minimum = linker_from_wheel(wheel)
    instances = registered_instances()
    configured = os.environ.get('ROBUSTCOV_VS_INSTANCE')
    toolset = os.environ.get('ROBUSTCOV_VS_TOOLSET')
    if not configured or not toolset:
        raise ValueError('configured Visual Studio instance/toolset are missing')
    instance = Path(configured).resolve()
    if instance not in instances:
        raise ValueError('configured Visual Studio instance is not registered')
    try:
        toolset_version = tuple(int(part) for part in toolset.split('.'))
        if len(toolset_version) != 3:
            raise ValueError('toolset must contain three version components')
    except ValueError as exc:
        raise ValueError('invalid configured MSVC toolset') from exc
    if toolset_version[:2] != minimum:
        raise ValueError(f'wheel linker {minimum} does not match configured toolset {toolset}')
    selected = discover([instance], toolset_version)
    selected['toolset'] = toolset
    # The redist directories are the only non-system DLL search paths exposed
    # to delvewheel. Python itself is invoked by absolute path.
    system = Path(os.environ['SystemRoot']) / 'System32'
    env = dict(os.environ, PATH=os.pathsep.join((selected['crt'], selected['openmp'], str(system))))
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'delvewheel', 'repair', '--add-path',
                    os.pathsep.join((selected['crt'], selected['openmp'])), '-v', '-w', str(dest), str(wheel)],
                   env=env, check=True)
    repaired = dest / wheel.name
    if not repaired.is_file():
        raise ValueError(f'repaired wheel missing: {repaired}')
    report = inspect(repaired)
    report['tags'] = verify_integrity(repaired)
    report['imports'] = wheel_imports(repaired)
    verify_imports(report['imports'])
    verify_linkage(report['imports'])
    if not (report['msvcp_minor_at_least_linker'] and report['vcomp_minor_at_least_linker']):
        raise ValueError('repaired wheel failed runtime version audit')
    for name in ('msvcp140', 'vcomp140'):
        if report['runtimes'][name]['sha256'] != selected['dlls'][name + '.dll']['sha256']:
            raise ValueError(f'repaired {name} differs from selected signed DLL')
    result = {'linker': minimum, 'selection': selected, 'wheel': report}
    print(json.dumps(result, indent=2), flush=True)
    return result


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit('usage: repair_windows_wheel.py WHEEL DESTINATION')
    repair(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
