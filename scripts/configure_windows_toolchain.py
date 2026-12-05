#!/usr/bin/env python3
"""Pin CMake to the registered MSVC v142 x64 toolset used for release CI."""
from pathlib import Path
import os
import re
import sys
from repair_windows_wheel import registered_instances


# MSVC 14.29 is present in the measured windows-latest runner and is older
# than the CPython runtimes used by the current 3.12-3.14 release CI.
# Availability and import-library compatibility must still be checked in CI.
def choose(instance: Path) -> tuple[str, Path, Path]:
    root = instance / 'VC/Tools/MSVC'
    candidates = []
    if root.is_dir():
        for directory in root.iterdir():
            if not directory.is_dir() or not re.fullmatch(r'14\.29\.\d+', directory.name):
                continue
            version = tuple(int(part) for part in directory.name.split('.'))
            binary = directory / 'bin/Hostx64/x64'
            compiler, linker = binary / 'cl.exe', binary / 'link.exe'
            if compiler.is_file() and linker.is_file():
                candidates.append((version, directory.name, compiler, linker))
    if not candidates:
        raise ValueError(f'MSVC 14.29 x64 compiler/linker missing under {root}')
    _, toolset, compiler, linker = max(candidates, key=lambda item: item[0])
    return toolset, compiler, linker


def main() -> None:
    if sys.platform != 'win32':
        raise RuntimeError('MSVC discovery requires Windows')
    instances = registered_instances()
    if not instances:
        raise RuntimeError('no complete registered Visual Studio instance with x64 C++ tools')
    selected = None
    for instance in instances:
        try:
            selected = (instance, *choose(instance))
            break
        except ValueError as exc:
            print(f'Skipping Visual Studio instance: {exc}', flush=True)
    if selected is None:
        raise RuntimeError('no registered Visual Studio instance contains the required MSVC 14.29 x64 toolset')
    instance, toolset, compiler, linker = selected
    print(f'Selected VS instance: {instance}\nSelected MSVC toolset: {toolset}\nCompiler: {compiler}\nLinker: {linker}')
    env_path = os.environ.get('GITHUB_ENV')
    if not env_path:
        raise RuntimeError('GITHUB_ENV is missing')
    with open(env_path, 'a', encoding='utf-8') as env:
        for name, value in (('CMAKE_GENERATOR_INSTANCE', str(instance)),
                            ('CMAKE_GENERATOR_TOOLSET', 'v142,version=' + toolset),
                            ('ROBUSTCOV_VS_INSTANCE', str(instance)),
                            ('ROBUSTCOV_VS_TOOLSET', toolset)):
            if '\n' in value or '\r' in value:
                raise ValueError('newline in toolchain environment')
            env.write(f'{name}={value}\n')


if __name__ == '__main__':
    main()
