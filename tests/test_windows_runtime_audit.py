"""Focused tests for the conservative Windows wheel diagnostic."""
import importlib.util
from pathlib import Path
import struct
import zipfile

import pytest

spec = importlib.util.spec_from_file_location('runtime_audit', Path(__file__).parents[1] / 'scripts/audit_windows_runtime.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def pe(linker=(14, 52), runtime=None):
    data = bytearray(256)
    data[:2] = b'MZ'
    struct.pack_into('<I', data, 0x3c, 64)
    data[64:68] = b'PE\0\0'
    struct.pack_into('<H', data, 68, 0x8664)
    data[90:92] = bytes(linker)
    if runtime:
        a, b, c, d = runtime
        struct.pack_into('<4I', data, 128, 0xfeef04bd, 0x10000, a << 16 | b, c << 16 | d)
    return data


@pytest.mark.parametrize(('version', 'expected'), [((14, 40, 33810, 0), False), ((14, 52, 1, 0), True), ((14, 53, 1, 0), True)])
def test_flags_older_msvcp(tmp_path, version, expected):
    wheel = tmp_path / 'test.whl'
    with zipfile.ZipFile(wheel, 'w') as archive:
        archive.writestr('robustcov/_robustcov_cpp.cp314-win_amd64.pyd', pe())
        archive.writestr('robustcov.libs/msvcp140-abc.dll', pe(runtime=version))
        archive.writestr('robustcov.libs/vcomp140-def.dll', pe(runtime=(14, 51, 1, 0)))
    result = audit.inspect(wheel)
    assert result['msvcp_minor_at_least_linker'] is expected


def test_rejects_bad_pe():
    with pytest.raises(ValueError):
        audit.pe_header(b'bad')


def load_script(name, monkeypatch):
    import sys
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / 'scripts'))
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / 'scripts' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def redist_tree(root, version=(14, 52, 1, 0)):
    redist = root / 'VC/Redist/MSVC/14.52.1/x64'
    crt = redist / 'Microsoft.VC145.CRT'
    omp = redist / 'Microsoft.VC145.OpenMP'
    crt.mkdir(parents=True)
    omp.mkdir()
    for name in ('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll'):
        (crt / name).write_bytes(pe(runtime=version))
    (omp / 'vcomp140.dll').write_bytes(pe(runtime=version))
    return crt, omp


def test_discover_official_complete_tree(tmp_path, monkeypatch):
    module = load_script('repair_windows_wheel', monkeypatch)
    crt, omp = redist_tree(tmp_path)
    result = module.discover([tmp_path], (14, 52), signature=lambda path: True)
    assert Path(result['crt']) == crt
    assert Path(result['openmp']) == omp
    assert set(result['dlls']) == set(module.DLLS)


@pytest.mark.parametrize('defect', ['old', 'missing', 'arch', 'signature', 'outside'])
def test_discovery_fails_closed(tmp_path, monkeypatch, capsys, defect):
    module = load_script('repair_windows_wheel', monkeypatch)
    crt, omp = redist_tree(tmp_path)
    target = crt / 'msvcp140.dll'
    signature = lambda path: True
    if defect == 'old':
        target.write_bytes(pe(runtime=(14, 40, 1, 0)))
    elif defect == 'missing':
        target.unlink()
    elif defect == 'arch':
        data = pe(runtime=(14, 52, 1, 0))
        struct.pack_into('<H', data, 68, 0x14c)
        target.write_bytes(data)
    elif defect == 'signature':
        signature = lambda path: False
    elif defect == 'outside':
        other = tmp_path / 'outside.dll'
        other.write_bytes(pe(runtime=(14, 52, 1, 0)))
        original_resolve = Path.resolve
        def resolve_outside(path, *args, **kwargs):
            if path == target:
                return original_resolve(other, *args, **kwargs)
            return original_resolve(path, *args, **kwargs)
        monkeypatch.setattr(Path, 'resolve', resolve_outside)
    with pytest.raises(ValueError, match='no complete compatible Microsoft'):
        module.discover([tmp_path], (14, 52), signature=signature)
    expected = {'old': 'incompatible runtime version', 'missing': 'missing runtime file',
                'arch': 'incorrect architecture', 'signature': 'invalid signature',
                'outside': 'unexpected provenance'}
    assert expected[defect] in capsys.readouterr().out


def test_repair_failure_propagates(tmp_path, monkeypatch):
    import subprocess
    module = load_script('repair_windows_wheel', monkeypatch)
    monkeypatch.setattr(module.sys, 'platform', 'win32')
    monkeypatch.setenv('SystemRoot', str(tmp_path))
    monkeypatch.setenv('ROBUSTCOV_VS_INSTANCE', str(tmp_path))
    monkeypatch.setenv('ROBUSTCOV_VS_TOOLSET', '14.52.1')
    monkeypatch.setattr(module, 'linker_from_wheel', lambda wheel: (14, 52))
    monkeypatch.setattr(module, 'registered_instances', lambda: [tmp_path])
    monkeypatch.setattr(module, 'discover', lambda instances, minimum: {'crt': str(tmp_path), 'openmp': str(tmp_path)})
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0])
    monkeypatch.setattr(module.subprocess, 'run', fail)
    with pytest.raises(subprocess.CalledProcessError):
        module.repair(tmp_path / 'in.whl', tmp_path / 'out')


def test_loaded_runtime_rejects_unexpected_location(tmp_path, monkeypatch):
    module = load_script('windows_loaded_runtime', monkeypatch)
    other = tmp_path / 'other' / 'msvcp140-abc.dll'
    other.parent.mkdir()
    other.write_bytes(pe(runtime=(14, 52, 1, 0)))
    expected = {other.name: {'path': (tmp_path / 'site/robustcov.libs' / other.name).resolve(), 'sha256': 'irrelevant'}}
    with pytest.raises(ValueError, match='unexpected location'):
        module.validate([other], tmp_path / 'site' / 'robustcov', (14, 52), expected)


def test_select_toolchain_from_registered_layout(tmp_path, monkeypatch):
    module = load_script('configure_windows_toolchain', monkeypatch)
    root = tmp_path / 'VC/Tools/MSVC'
    old = root / '14.29.30133/bin/Hostx64/x64'
    newer = root / '14.52.37025/bin/Hostx64/x64'
    for binary in (old, newer):
        binary.mkdir(parents=True)
        (binary / 'cl.exe').touch()
        (binary / 'link.exe').touch()
    version, compiler, linker = module.choose(tmp_path)
    assert version == '14.29.30133' and compiler == old / 'cl.exe' and linker == old / 'link.exe'
    (old / 'link.exe').unlink()
    with pytest.raises(ValueError, match='MSVC 14.29 x64 compiler/linker missing'):
        module.choose(tmp_path)


def test_toolset_mismatch_rejected_before_repair(tmp_path, monkeypatch):
    module = load_script('repair_windows_wheel', monkeypatch)
    monkeypatch.setattr(module.sys, 'platform', 'win32')
    monkeypatch.setenv('ROBUSTCOV_VS_INSTANCE', str(tmp_path))
    monkeypatch.setenv('ROBUSTCOV_VS_TOOLSET', '14.40.1')
    monkeypatch.setattr(module, 'registered_instances', lambda: [tmp_path])
    monkeypatch.setattr(module, 'linker_from_wheel', lambda path: (14, 52))
    with pytest.raises(ValueError, match='does not match configured toolset'):
        module.repair(tmp_path / 'in.whl', tmp_path / 'out')


def test_record_and_tag_validation(tmp_path):
    import base64
    import hashlib
    import csv
    import io
    wheel = tmp_path / 'robustcov-0.3.0rc1-cp314-cp314-win_amd64.whl'
    metadata = b'Wheel-Version: 1.0\nTag: cp314-cp314-win_amd64\n'
    record_name = 'robustcov-0.3.0rc1.dist-info/RECORD'
    info_name = 'robustcov-0.3.0rc1.dist-info/WHEEL'
    digest = base64.urlsafe_b64encode(hashlib.sha256(metadata).digest()).decode().rstrip('=')
    records = io.StringIO(newline='')
    writer = csv.writer(records)
    writer.writerow([info_name, 'sha256=' + digest, str(len(metadata))])
    writer.writerow([record_name, '', ''])
    with zipfile.ZipFile(wheel, 'w') as archive:
        archive.writestr(info_name, metadata)
        archive.writestr(record_name, records.getvalue())
    assert audit.verify_integrity(wheel) == ['cp314-cp314-win_amd64']
    with zipfile.ZipFile(wheel, 'w') as archive:
        archive.writestr(info_name, metadata + b'tampered')
        archive.writestr(record_name, records.getvalue())
    with pytest.raises(ValueError, match='RECORD mismatch'):
        audit.verify_integrity(wheel)


def test_rejects_unexpected_transitive_import():
    audit.verify_imports({'robustcov/a.pyd': ['python314.dll', 'KERNEL32.dll', 'msvcp140-abc.dll'],
                          'robustcov.libs/msvcp140-abc.dll': ['VCRUNTIME140.dll']})
    with pytest.raises(ValueError, match='unexpected dependency'):
        audit.verify_imports({'robustcov/a.pyd': ['from_java.dll']})


def test_rejects_runtime_with_older_build_number(tmp_path, monkeypatch):
    module = load_script('repair_windows_wheel', monkeypatch)
    redist_tree(tmp_path, version=(14, 52, 100, 0))
    with pytest.raises(ValueError, match='no complete compatible Microsoft'):
        module.discover([tmp_path], (14, 52, 200), signature=lambda path: True)


def test_extension_must_reference_bundled_runtimes():
    imports = {'robustcov/_robustcov_cpp.cp314-win_amd64.pyd': ['msvcp140-abc.dll', 'vcomp140-xyz.dll', 'vcruntime140.dll', 'vcruntime140_1.dll'],
               'robustcov.libs/msvcp140-abc.dll': [], 'robustcov.libs/vcomp140-xyz.dll': []}
    audit.verify_linkage(imports)
    imports['robustcov/_robustcov_cpp.cp314-win_amd64.pyd'].remove('vcomp140-xyz.dll')
    with pytest.raises(ValueError, match='does not import the verified bundled'):
        audit.verify_linkage(imports)


def test_loaded_vcruntime_provenance_and_version(tmp_path, monkeypatch):
    module = load_script('windows_loaded_runtime', monkeypatch)
    site = tmp_path / 'site'
    libs = site / 'robustcov.libs'
    libs.mkdir(parents=True)
    python_home = tmp_path / 'python'
    python_home.mkdir()
    monkeypatch.setattr(module.sys, 'base_prefix', str(python_home))
    monkeypatch.setenv('SystemRoot', str(tmp_path / 'windows'))
    monkeypatch.setattr(module, 'microsoft_signed', lambda path: True)
    paths = [libs / 'msvcp140-abc.dll', libs / 'vcomp140-def.dll',
             python_home / 'vcruntime140.dll', python_home / 'vcruntime140_1.dll']
    for path in paths:
        path.write_bytes(pe(runtime=(14, 52, 200, 0)))
    import hashlib
    expected = {path.name: {'path': path.resolve(), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()} for path in paths[:2]}
    assert len(module.validate(paths, site / 'robustcov', (14, 52, 100), expected)['required_runtimes']) == 4
    paths[-1].write_bytes(pe(runtime=(14, 40, 100, 0)))
    with pytest.raises(ValueError, match='older than linker'):
        module.validate(paths, site / 'robustcov', (14, 52, 100), expected)
    paths[-1].write_bytes(pe(runtime=(14, 52, 200, 0)))
    monkeypatch.setattr(module, 'microsoft_signed', lambda path: False)
    with pytest.raises(ValueError, match='not signed by Microsoft'):
        module.validate(paths, site / 'robustcov', (14, 52, 100), expected)


def test_signature_subprocess_environment_isolated(tmp_path, monkeypatch):
    from types import SimpleNamespace
    module = load_script('repair_windows_wheel', monkeypatch)
    exe = tmp_path / 'powershell.exe'
    monkeypatch.setattr(module, 'system_powershell', lambda: exe)
    monkeypatch.setenv('PSModulePath', 'incompatible-pwsh7-modules')
    monkeypatch.setenv('psmodulepath', 'also-incompatible')
    captured = {}
    def run(args, **kwargs):
        captured['args'] = args
        captured.update(kwargs)
        return SimpleNamespace(returncode=0, stdout='{"Status":"Valid","Subject":"CN=Microsoft, O=Microsoft Corporation, C=US","ModulePath":"system-manifest"}', stderr='')
    monkeypatch.setattr(module.subprocess, 'run', run)
    assert module.microsoft_signed(tmp_path / 'msvcp140.dll')
    assert not any(key.upper() == 'PSMODULEPATH' for key in captured['env'])
    assert captured['env']['ROBUSTCOV_VERIFY_DLL'] == str(tmp_path / 'msvcp140.dll')
    assert captured['args'][0] == str(exe)
    assert '-NoProfile' in captured['args'] and '-NonInteractive' in captured['args']
    command = captured['args'][-1]
    assert 'Import-Module' in command and 'Microsoft.PowerShell.Security.psd1' in command
    assert "$ErrorActionPreference='Stop'" in command and '-ErrorAction Stop' in command
    assert captured['timeout'] == 30


@pytest.mark.parametrize(('stdout', 'error'), [
    ('{"Status":"NotSigned","Subject":"","ModulePath":"system"}', 'InvalidSignature'),
    ('{"Status":"Valid","Subject":"CN=Impostor, O=Other, C=US","ModulePath":"system"}', 'UnexpectedSigner'),
    ('not-json', 'SignatureInfrastructureError'),
    ('{"Status":"UnknownError","Subject":"","ModulePath":"system"}', 'SignatureInfrastructureError'),
])
def test_signature_failures_are_distinct(tmp_path, monkeypatch, stdout, error):
    from types import SimpleNamespace
    module = load_script('repair_windows_wheel', monkeypatch)
    monkeypatch.setattr(module, 'system_powershell', lambda: tmp_path / 'powershell.exe')
    monkeypatch.setattr(module.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=stdout, stderr=''))
    with pytest.raises(getattr(module, error)):
        module.microsoft_signed(tmp_path / 'runtime.dll')


def test_module_loading_error_is_infrastructure_failure(tmp_path, monkeypatch):
    from types import SimpleNamespace
    module = load_script('repair_windows_wheel', monkeypatch)
    redist_tree(tmp_path)
    monkeypatch.setattr(module, 'system_powershell', lambda: tmp_path / 'powershell.exe')
    monkeypatch.setattr(module.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout='', stderr='Import-Module failed'))
    with pytest.raises(module.SignatureInfrastructureError, match='Import-Module failed'):
        module.discover([tmp_path], (14, 52), signature=module.microsoft_signed)


def test_missing_system_powershell_is_infrastructure_failure(tmp_path, monkeypatch):
    module = load_script('repair_windows_wheel', monkeypatch)
    monkeypatch.setenv('SystemRoot', str(tmp_path))
    with pytest.raises(module.SignatureInfrastructureError, match='system PowerShell missing'):
        module.signature_preflight()


def test_preflight_executes_authenticode_check(tmp_path, monkeypatch, capsys):
    module = load_script('repair_windows_wheel', monkeypatch)
    exe = tmp_path / 'powershell.exe'
    monkeypatch.setattr(module, 'system_powershell', lambda: exe)
    checked = []
    monkeypatch.setattr(module, 'microsoft_signed', lambda path: checked.append(path) or True)
    module.signature_preflight()
    assert checked == [exe]
    assert 'Authenticode preflight passed' in capsys.readouterr().out


def test_preflight_rejects_unsigned_executable(tmp_path, monkeypatch):
    module = load_script('repair_windows_wheel', monkeypatch)
    exe = tmp_path / 'powershell.exe'
    monkeypatch.setattr(module, 'system_powershell', lambda: exe)
    monkeypatch.setattr(module, 'microsoft_signed', lambda path: False)
    with pytest.raises(module.SignatureInfrastructureError, match='system PowerShell verification failed'):
        module.signature_preflight()


def test_cpython_package_inventory_and_hash_pinning(tmp_path, monkeypatch):
    import hashlib
    module = load_script('windows_runtime_inventory', monkeypatch)
    package = tmp_path / 'python.3.12.0.nupkg'
    with zipfile.ZipFile(package, 'w') as archive:
        archive.writestr('tools/vcruntime140.dll', pe(runtime=(14, 34, 31938, 0)))
        archive.writestr('tools/vcruntime140_1.dll', pe(runtime=(14, 34, 31938, 0)))
        archive.writestr('tools/include/Python.h', 'header')
        archive.writestr('tools/libs/python312.lib', 'import library')
    digest = hashlib.sha256(package.read_bytes()).hexdigest()
    result = module.package_report(package, '3.12.0', digest)
    assert result['runtimes']['vcruntime140.dll']['version'] == (14, 34, 31938, 0)
    assert module.compatible_by_version((14, 34, 31933), result)
    assert not module.compatible_by_version((14, 40, 1), result)
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        module.package_report(package, '3.12.0', '0' * 64)


def test_cpython_inventory_requires_both_runtime_dlls(tmp_path, monkeypatch):
    import hashlib
    module = load_script('windows_runtime_inventory', monkeypatch)
    package = tmp_path / 'python.3.12.0.nupkg'
    with zipfile.ZipFile(package, 'w') as archive:
        archive.writestr('tools/vcruntime140.dll', pe(runtime=(14, 34, 31938, 0)))
    with pytest.raises(ValueError, match='missing or ambiguous vcruntime140_1.dll'):
        module.package_report(package, '3.12.0', hashlib.sha256(package.read_bytes()).hexdigest())


def test_inventory_requires_real_compiler_and_linker(tmp_path, monkeypatch):
    module = load_script('windows_runtime_inventory', monkeypatch)
    binary = tmp_path / 'VC/Tools/MSVC/14.34.31933/bin/Hostx64/x64'
    binary.mkdir(parents=True)
    (binary / 'cl.exe').write_bytes(pe(runtime=(19, 34, 31933, 0)))
    assert module.toolset_inventory([tmp_path]) == []
    (binary / 'link.exe').write_bytes(pe(runtime=(14, 34, 31933, 0)))
    inventory = module.toolset_inventory([tmp_path])
    assert len(inventory) == 1 and inventory[0]['toolset'] == (14, 34, 31933)
    assert not inventory[0]['redist_tree_exists']


def test_link_probe_does_not_accept_compiler_fallback(tmp_path, monkeypatch):
    from types import SimpleNamespace
    module = load_script('windows_runtime_inventory', monkeypatch)
    instance = tmp_path / 'vs'
    vcvars = instance / 'VC/Auxiliary/Build/vcvarsall.bat'
    vcvars.parent.mkdir(parents=True)
    vcvars.write_text('fake')
    package = tmp_path / 'python.3.12.0.nupkg'
    with zipfile.ZipFile(package, 'w') as archive:
        archive.writestr('tools/include/Python.h', 'header')
        archive.writestr('tools/libs/python312.lib', 'library')
    seen = []
    def run(args, **kwargs):
        command = args[-1]
        assert '/std:c++17' in command and '/openmp' in command and 'python312.lib' in command
        assert '{ n+=*x; }' in (Path(kwargs['cwd']) / 'probe.cpp').read_text()
        seen.append(command)
        return SimpleNamespace(returncode=0, stdout='C:\\unrelated\\cl.exe\n', stderr='')
    monkeypatch.setattr(module.subprocess, 'run', run)
    result = module.windows_link_probe(instance, (14, 34, 31933), package, '3.12.0', tmp_path)
    assert result['status'] == 'failed' and not result['linker_path_observed'] and seen


def test_uses_matching_redistributable_instead_of_newer(tmp_path, monkeypatch):
    module = load_script('repair_windows_wheel', monkeypatch)
    redist_tree(tmp_path, version=(14, 52, 1, 0))
    base = tmp_path / 'VC/Redist/MSVC/14.29.30133/x64'
    crt = base / 'Microsoft.VC142.CRT'
    omp = base / 'Microsoft.VC142.OpenMP'
    crt.mkdir(parents=True)
    omp.mkdir()
    for name in ('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll'):
        (crt / name).write_bytes(pe(runtime=(14, 29, 30157, 0)))
    (omp / 'vcomp140.dll').write_bytes(pe(runtime=(14, 29, 30157, 0)))
    result = module.discover([tmp_path], (14, 29, 30133), signature=lambda path: True)
    assert Path(result['crt']) == crt and Path(result['openmp']) == omp
    assert result['dlls']['msvcp140.dll']['version'] == (14, 29, 30157, 0)


def test_no_newer_redistributable_fallback(tmp_path, monkeypatch):
    module = load_script('repair_windows_wheel', monkeypatch)
    redist_tree(tmp_path, version=(14, 52, 1, 0))
    with pytest.raises(ValueError, match='no complete compatible Microsoft'):
        module.discover([tmp_path], (14, 29, 30133), signature=lambda path: True)


def test_toolchain_sets_explicit_v142(tmp_path, monkeypatch):
    module = load_script('configure_windows_toolchain', monkeypatch)
    binary = tmp_path / 'VC/Tools/MSVC/14.29.30133/bin/Hostx64/x64'
    binary.mkdir(parents=True)
    (binary / 'cl.exe').touch()
    (binary / 'link.exe').touch()
    env_file = tmp_path / 'github-env'
    monkeypatch.setattr(module.sys, 'platform', 'win32')
    monkeypatch.setattr(module, 'registered_instances', lambda: [tmp_path])
    monkeypatch.setenv('GITHUB_ENV', str(env_file))
    module.main()
    data = env_file.read_text()
    assert 'CMAKE_GENERATOR_TOOLSET=v142,version=14.29.30133' in data
    assert 'ROBUSTCOV_VS_TOOLSET=14.29.30133' in data


def loaded_runtime_fixture(tmp_path, monkeypatch):
    import hashlib
    module = load_script('windows_loaded_runtime', monkeypatch)
    site = tmp_path / 'site'
    package = site / 'robustcov'
    package.mkdir(parents=True)
    private = site / 'robustcov.libs'
    private.mkdir()
    python_home = tmp_path / 'python'
    python_home.mkdir()
    monkeypatch.setattr(module.sys, 'base_prefix', str(python_home))
    monkeypatch.setenv('SystemRoot', str(tmp_path / 'windows'))
    monkeypatch.setattr(module, 'microsoft_signed', lambda path: True)
    own = [private / 'msvcp140-robust.dll', private / 'vcomp140-robust.dll']
    shared = [python_home / 'vcruntime140.dll', python_home / 'vcruntime140_1.dll']
    for path in own + shared:
        path.write_bytes(pe(runtime=(14, 29, 30157, 0)))
    expected = {path.name: {'path': path.resolve(), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()} for path in own}
    return module, site, package, own, shared, expected


def test_exact_private_imports_allow_unrelated_third_party_runtimes(tmp_path, monkeypatch):
    module, site, package, own, shared, expected = loaded_runtime_fixture(tmp_path, monkeypatch)
    numpy = site / 'numpy.libs/msvcp140-numpy.dll'
    scipy = site / 'scipy.libs/vcomp140-scipy.dll'
    numpy.parent.mkdir()
    scipy.parent.mkdir()
    numpy.write_bytes(pe(runtime=(14, 42, 1, 0)))
    scipy.write_bytes(pe(runtime=(14, 52, 1, 0)))
    result = module.validate([numpy, own[0], scipy, *shared, own[1]], package, (14, 29, 30133), expected)
    assert {Path(item['path']).name for item in result['required_runtimes']} == {p.name for p in own + shared}
    assert {Path(item['path']).name for item in result['other_private_runtimes']} == {numpy.name, scipy.name}


def test_missing_private_runtime_fails(tmp_path, monkeypatch):
    module, site, package, own, shared, expected = loaded_runtime_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='expected loaded runtimes absent'):
        module.validate([own[0], *shared], package, (14, 29, 30133), expected)


def test_exact_import_name_from_wrong_location_fails(tmp_path, monkeypatch):
    module, site, package, own, shared, expected = loaded_runtime_fixture(tmp_path, monkeypatch)
    other = site / 'numpy.libs' / own[0].name
    other.parent.mkdir()
    other.write_bytes(own[0].read_bytes())
    with pytest.raises(ValueError, match='unexpected location'):
        module.validate([other, own[1], *shared], package, (14, 29, 30133), expected)


def test_loaded_private_hash_mismatch_fails(tmp_path, monkeypatch):
    module, site, package, own, shared, expected = loaded_runtime_fixture(tmp_path, monkeypatch)
    own[0].write_bytes(pe(runtime=(14, 29, 30158, 0)))
    with pytest.raises(ValueError, match='loaded runtime hash mismatch'):
        module.validate([*own, *shared], package, (14, 29, 30133), expected)


def test_loaded_private_version_and_architecture_fail(tmp_path, monkeypatch):
    import hashlib
    module, site, package, own, shared, expected = loaded_runtime_fixture(tmp_path, monkeypatch)
    own[0].write_bytes(pe(runtime=(14, 28, 1, 0)))
    expected[own[0].name]['sha256'] = hashlib.sha256(own[0].read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='older than linker'):
        module.validate([*own, *shared], package, (14, 29, 30133), expected)
    data = pe(runtime=(14, 29, 30157, 0))
    struct.pack_into('<H', data, 68, 0x14c)
    own[0].write_bytes(data)
    expected[own[0].name]['sha256'] = hashlib.sha256(data).hexdigest()
    with pytest.raises(ValueError, match='invalid loaded runtime'):
        module.validate([*own, *shared], package, (14, 29, 30133), expected)


def test_expected_imports_and_installed_record_are_checked(tmp_path, monkeypatch):
    import base64
    import hashlib
    from types import SimpleNamespace
    module, site, package, own, shared, _ = loaded_runtime_fixture(tmp_path, monkeypatch)
    native = package / '_robustcov_cpp.cp312-win_amd64.pyd'
    native.write_bytes(pe())
    class Entry:
        def __init__(self, path):
            self.name = path.relative_to(site).as_posix()
            self.size = path.stat().st_size
            value = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).decode().rstrip('=')
            self.hash = SimpleNamespace(mode='sha256', value=value)
        def as_posix(self):
            return self.name
    entries = [Entry(path) for path in [native, *own]]
    dist = SimpleNamespace(files=entries, locate_file=lambda entry: site / entry.as_posix())
    monkeypatch.setattr(module, 'pe_imports', lambda data: [p.name for p in own] + ['VCRUNTIME140.dll'])
    expected = module.expected_private_runtimes(native, package, dist)
    assert set(expected) == {p.name for p in own}
    own[0].write_bytes(pe(runtime=(14, 29, 30158, 0)))
    with pytest.raises(ValueError, match='RECORD hash or size mismatch'):
        module.expected_private_runtimes(native, package, dist)
