#!/usr/bin/env python3
"""Pin CMake to a registered VS instance and its default x64 MSVC toolset."""
from pathlib import Path
import os
import re
import sys
from repair_windows_wheel import registered_instances


def choose(instance: Path) -> tuple[str, Path, Path]:
    default = instance / 'VC/Auxiliary/Build/Microsoft.VCToolsVersion.default.txt'
    toolset = default.read_text(encoding='utf-8-sig').strip()
    if not re.fullmatch(r'14\.\d+\.\d+', toolset):
        raise ValueError(f'invalid default MSVC toolset: {toolset!r}')
    binary = instance / 'VC/Tools/MSVC' / toolset / 'bin/Hostx64/x64'
    compiler, linker = binary / 'cl.exe', binary / 'link.exe'
    if not compiler.is_file() or not linker.is_file():
        raise ValueError(f'default MSVC compiler/linker missing under {binary}')
    return toolset, compiler, linker


def main() -> None:
    if sys.platform != 'win32':
        raise RuntimeError('MSVC discovery requires Windows')
    instances = registered_instances()
    if not instances:
        raise RuntimeError('no complete registered Visual Studio instance with x64 C++ tools')
    instance = instances[0]
    toolset, compiler, linker = choose(instance)
    print(f'Selected VS instance: {instance}\nSelected MSVC toolset: {toolset}\nCompiler: {compiler}\nLinker: {linker}')
    env_path = os.environ.get('GITHUB_ENV')
    if not env_path:
        raise RuntimeError('GITHUB_ENV is missing')
    with open(env_path, 'a', encoding='utf-8') as env:
        for name, value in (('CMAKE_GENERATOR_INSTANCE', str(instance)),
                            ('CMAKE_GENERATOR_TOOLSET', 'version=' + toolset),
                            ('ROBUSTCOV_VS_INSTANCE', str(instance)),
                            ('ROBUSTCOV_VS_TOOLSET', toolset)):
            if '\n' in value or '\r' in value:
                raise ValueError('newline in toolchain environment')
            env.write(f'{name}={value}\n')


if __name__ == '__main__':
    main()
