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
import re
from pathlib import Path
import subprocess
import sys
import zipfile

from audit_windows_runtime import file_versions, pe_header, inspect, verify_integrity, wheel_imports, verify_imports, verify_linkage

DLLS = {'msvcp140.dll': 'CRT', 'vcruntime140.dll': 'CRT',
        'vcruntime140_1.dll': 'CRT', 'vcomp140.dll': 'OpenMP'}


class SignatureInfrastructureError(RuntimeError):
    """The Windows signature-checking infrastructure could not run safely."""


class RuntimeRejection(ValueError):
    """A runtime candidate failed an explicit validation requirement."""


class InvalidSignature(RuntimeRejection):
    """Authenticode returned a status other than Valid."""


class UnexpectedSigner(RuntimeRejection):
    """The signing certificate is not issued to the expected publisher."""


def version_and_hash(path: Path, minimum: tuple[int, ...]) -> dict:
    data = path.read_bytes()
    if pe_header(data)[0] != 0x8664:
        raise RuntimeRejection(f'incorrect architecture: not an AMD64 DLL: {path}')
    versions = file_versions(data)
    if len(versions) != 1:
        raise RuntimeRejection(f'missing or ambiguous version: {path}')
    version = next(iter(versions))
    if version[:len(minimum)] < minimum:
        raise RuntimeRejection(f'incompatible runtime version: {path} version {version} older than toolset {minimum}')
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


def system_powershell() -> Path:
    root = os.environ.get('SystemRoot')
    if not root:
        raise SignatureInfrastructureError('signature-verification infrastructure failure: SystemRoot is missing')
    executable = Path(root) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
    if not executable.is_file():
        raise SignatureInfrastructureError(f'signature-verification infrastructure failure: system PowerShell missing: {executable}')
    return executable


def microsoft_signed(path: Path) -> bool:
    """Verify through the system Windows PowerShell security module, fail closed."""
    powershell = system_powershell()
    command = (
        "$ErrorActionPreference='Stop'; "
        "$modulePath=Join-Path $PSHOME 'Modules\\Microsoft.PowerShell.Security\\Microsoft.PowerShell.Security.psd1'; "
        "Import-Module -Name $modulePath -Force -ErrorAction Stop; "
        "$null=Get-Command -Name Get-AuthenticodeSignature -Module Microsoft.PowerShell.Security -ErrorAction Stop; "
        "$s=Get-AuthenticodeSignature -LiteralPath $env:ROBUSTCOV_VERIFY_DLL -ErrorAction Stop; "
        "$subject=if ($null -eq $s.SignerCertificate) { '' } else { $s.SignerCertificate.Subject }; "
        "@{Status=[string]$s.Status; Subject=[string]$subject; ModulePath=[string]$modulePath} | ConvertTo-Json -Compress"
    )
    # Windows environment names are case-insensitive. Remove every casing so
    # Windows PowerShell constructs its own default PSModulePath on startup.
    env = {key: value for key, value in os.environ.items() if key.upper() != 'PSMODULEPATH'}
    env['ROBUSTCOV_VERIFY_DLL'] = str(path)
    try:
        completed = subprocess.run([str(powershell), '-NoLogo', '-NoProfile', '-NonInteractive',
                                    '-Command', command], env=env, check=False,
                                   capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SignatureInfrastructureError(f'signature-verification infrastructure failure for {path}: {exc}') from exc
    if completed.returncode != 0:
        details = (completed.stderr or completed.stdout).strip()
        raise SignatureInfrastructureError(
            f'signature-verification infrastructure failure for {path}: '
            f'PowerShell exited {completed.returncode}: {details}')
    try:
        result = json.loads(completed.stdout)
        status, subject, module = result['Status'], result['Subject'], result['ModulePath']
        if not all(isinstance(value, str) for value in (status, subject, module)) or not module:
            raise ValueError('missing module or invalid fields')
    except (ValueError, KeyError, TypeError) as exc:
        raise SignatureInfrastructureError(
            f'signature-verification infrastructure failure for {path}: invalid PowerShell response: {completed.stdout!r}') from exc
    if status == 'UnknownError':
        raise SignatureInfrastructureError(f'signature-verification infrastructure failure for {path}: Authenticode status {status}')
    if status != 'Valid':
        raise InvalidSignature(f'invalid signature: {path}: Authenticode status {status}')
    if not re.search(r'(?:^|,\s*)O=Microsoft Corporation(?:\s*,|\s*$)', subject, flags=re.IGNORECASE):
        raise UnexpectedSigner(f'unexpected signer: {path}: {subject!r}')
    return True


def signature_preflight() -> None:
    """Verify the system executable and Security module before compilation."""
    powershell = system_powershell()
    try:
        if not microsoft_signed(powershell):
            raise InvalidSignature(f'invalid signature: {powershell}')
    except RuntimeRejection as exc:
        raise SignatureInfrastructureError(
            f'signature-verification infrastructure failure: system PowerShell verification failed: {exc}') from exc
    module = powershell.parent / 'Modules/Microsoft.PowerShell.Security/Microsoft.PowerShell.Security.psd1'
    print(f'Authenticode preflight passed: system PowerShell {powershell}; security module {module}', flush=True)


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
            print(f'runtime discovery rejected: missing or untrusted redistributable directory: {base}', flush=True)
            continue
        for redist in sorted(base.iterdir()):
            if not redist.is_dir():
                continue
            try:
                redist_version = tuple(int(x) for x in redist.name.split('.'))
            except ValueError:
                print(f'runtime discovery rejected: invalid redistributable directory version: {redist}', flush=True)
                continue
            if redist_version[:2] != minimum[:2]:
                print(f'runtime discovery skipped: {redist} does not match toolset family {minimum[:2]}', flush=True)
                continue
            x64 = redist / 'x64'
            crt_dirs = sorted(x64.glob('Microsoft.VC*.CRT'))
            omp_dirs = sorted(x64.glob('Microsoft.VC*.OpenMP'))
            if not crt_dirs or not omp_dirs:
                print(f'runtime discovery rejected: missing CRT or OpenMP directory under {x64}', flush=True)
            for crt in crt_dirs:
                for omp in omp_dirs:
                    paths = {name: (crt if kind == 'CRT' else omp) / name for name, kind in DLLS.items()}
                    records = {}
                    rejected = False
                    for name, path in paths.items():
                        print(f'runtime candidate: {path}', flush=True)
                        if not path.is_file():
                            print(f'runtime candidate rejected: missing runtime file: {path}', flush=True)
                            rejected = True
                            continue
                        resolved = path.resolve()
                        if not resolved.is_relative_to(base):
                            print(f'runtime candidate rejected: unexpected provenance: {path} resolves to {resolved}', flush=True)
                            rejected = True
                            continue
                        try:
                            record = version_and_hash(resolved, minimum)
                            print(f'runtime candidate version and hash: {json.dumps(record)}', flush=True)
                            if not signature(resolved):
                                raise InvalidSignature(f'invalid signature: {resolved}')
                            records[name] = record
                        except (RuntimeRejection, OSError, ValueError) as exc:
                            print(f'runtime candidate rejected: {exc}', flush=True)
                            rejected = True
                    if not rejected:
                        candidates.append((redist_version, str(instance), str(crt), str(omp), records))
    if not candidates:
        raise ValueError(f'no complete compatible Microsoft x64 redistributable set for toolset {minimum}; see candidate rejection reasons above')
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
    if sys.argv[1:] == ['--preflight']:
        signature_preflight()
        return 0
    if len(sys.argv) != 3:
        raise SystemExit('usage: repair_windows_wheel.py WHEEL DESTINATION')
    repair(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
