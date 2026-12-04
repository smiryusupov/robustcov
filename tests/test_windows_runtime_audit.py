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
