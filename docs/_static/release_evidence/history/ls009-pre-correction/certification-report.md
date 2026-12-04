# LS009 distribution and release-candidate certification

**Decision: REVISION REQUIRED.** The sdist builds, installs and runs, and the installed numerical/integration regressions pass when the Git checkout's `.gitignore` is supplied as a test fixture. However, the unmodified source distribution ships a release-check script and tests that require `.gitignore` while omitting that file and explicitly disallowing it in its own archive allowlist. Consequently, its own two source-readiness regression tests fail from the extracted sdist on Python 3.12, 3.13 and 3.14. This is a reproducible source-distribution completeness/testability blocker for the requested final certification. It is not a demonstrated runtime, security, FastMCD or SPD defect.

No source correction was authorized or made. The observed installed consumer behavior is otherwise sound in the tested Linux environments. Platform-release-wheel certification and public release remain separate pending activities.

## Certified revision and environment

The clean authorized worktree was `certification/ls009` at exact commit:

```text
4d79cb4277261d83f75b52f5c225247a77baf8e0
```

This is the PR #13 merge with parents `615b8188305e2ef2067199f976b51e9e22ed0523` and `6d46586d6db7334473a9b5491566e4b4ed97b008`. The user reports all 17 GitHub checks passed on PRs #12 and #13; this review did not independently obtain the remote CI artifacts or run records. Do not equate that report with certification of a specific downloadable release wheel.

Created a shared-object clone `/tmp/robustcov-ls009-git` and detached clean checkout `/tmp/robustcov-ls009-src`. Builds used the repository's `scikit-build-core` configuration with `python -m build --no-isolation`; build dependencies were present in an isolated Python environment. No editable install was used for consumer tests.

Host: Linux x86_64, glibc 2.43, GCC 15.2, CPython 3.12.13 / 3.13.18 / 3.14.4. Separate clean consumer venvs were created at `/tmp/robustcov-ls009-consumer312`, `...313`, `...314`, plus `/tmp/robustcov-ls009-sdist314` for source installation and core-only behavior. Complete `pip freeze` inventories accompany this report. Actual optional dependencies and CPU Torch wheels were installed in the first three venvs. No dependency modules were mocked.

## Reproducible blocker: sdist and source-check contract disagree

The archive's explicit include list in `pyproject.toml` omits `.gitignore`. Its bundled `scripts/release_check.py` has two mutually inconsistent expectations:

1. `source_checks` lists `.gitignore` among required source files (line 274).
2. `sdist_checks` permits a fixed set of top-level archive children that **does not include `.gitignore`** (lines 598–635).

An exact reproduction with the delivered sdist:

```bash
mkdir /tmp/rc-sdist-repro
tar -xzf robustcov-0.3.0rc1.tar.gz -C /tmp/rc-sdist-repro
cd /tmp/rc-sdist-repro/robustcov-0.3.0rc1
python -S scripts/release_check.py --root "$PWD"
# FAIL: source: required files: missing=['.gitignore']
```

The archive checker passes the archive as currently built, and a normal checkout passes the source check. However, the sdist ships both the source checker and `tests/test_release_readiness.py`, so a consumer or downstream packager cannot run its shipped source-mode readiness tests unmodified. Both test identities fail solely for this omission:

```text
test_release_check_source_mode
test_release_check_runs_without_site_packages
```

The initial complete installed-wheel suite in each extracted-sdist harness therefore returned **1,055 passed, 2 failed, 0 skipped**. This was not an import-shadowing failure: the harness's `robustcov` directory was a symlink to the installed wheel package, and source scripts/tests came from the verified sdist. The failure was independently reproduced by invoking the source check directly.

To isolate library behavior, the exact `.gitignore` from commit `4d79cb4` was copied **only into each temporary test harness**. Its SHA256 is `16ca2065b12f7ee53efb94151eb0b36bf6286570fbf83e4c6da7fd87c92df8d1`. All tests were rerun unmodified, with a pytest guard asserting at session start and finish that RobustCov modules resolve within the installed venv. Each suite then passed 1,057/1,057. Supplying this fixture demonstrates the wheel behavior but does not make the distributed sdist self-contained for its own bundled checks.

**Narrow corrective requirement:** reconcile the source-check and archive contracts. One straightforward option is to include the exact tracked `.gitignore` in the sdist's explicit include list and add only that specific file to the archive's top-level allowlist; add a regression that builds/extracts the sdist and runs both source-check variants and the bundled release-readiness tests without extra files. Preserve all existing cache/secret exclusions and CI checks. If maintainers instead intentionally scope source checks to Git checkouts, make that contract explicit and provide equivalent non-weakening, executable sdist validation. Source changes may require fresh source-pinned release evidence under existing policy. No correction was made in LS009.

## Artifact integrity

| Artifact, relative to `artifacts/` | Bytes | SHA256 |
|---|---:|---|
| `robustcov-0.3.0rc1.tar.gz` | 13,458,725 | `5f7e3d7602318c3bcccfc3913534fd6a9f76758d7457a97d46d7f10af1f0d029` |
| `robustcov-0.3.0rc1-cp314-cp314-linux_x86_64.whl` | 405,284 | `008a2a898c2698e91d4735c09920a753be70529a2214c29f4277b429833495d9` |
| `from-sdist/robustcov-0.3.0rc1-cp314-cp314-linux_x86_64.whl` | 405,284 | `5b9f26ac5348c5d3794ccab39dc62602dca7dadd5ce68414672e88f8f1143a3e` |
| `py312/robustcov-0.3.0rc1-cp312-cp312-linux_x86_64.whl` | 404,908 | `1b4abc954c98b5f6e9d1e10c49aacdd1dac889ff17305dd652743b41a6eaf836` |
| `py313/robustcov-0.3.0rc1-cp313-cp313-linux_x86_64.whl` | 405,020 | `b8b36883f813aec3aceba3a041ba88fed8508383e8787bd7fd01b6719c42ae8d` |

The 3.14 wheel was built once directly from the repository snapshot and once from the generated sdist. Their ZIP archive hashes differ, but **every member name and decompressed byte is identical**. The 3.12 and 3.13 wheels were built from the same sdist. All four wheels' RECORD entries, member sizes and SHA256 hashes were independently verified.

The sdist has 854 regular files including generated `PKG-INFO`. Every other member was compared to the tracked Git revision: **zero untracked members and zero byte mismatches**. The five tracked files excluded from the sdist are `.gitignore` and four `paper/` files. The exclusion of paper/manuscript material preserves the user's restriction; the `.gitignore` exclusion causes the blocker above. Required build sources, including `src/openmp_compat.h`, version metadata, license/NOTICE, citation, tests and scripts are present.

The wheel contains 62 members, the compiled ABI-specific native extension, runtime package and metadata, plus `LICENSE` and `NOTICE` under `.dist-info/licenses`. Version is `0.3.0rc1`, `Requires-Python` is `>=3.12`, the SPDX license expression is `Apache-2.0`, and declared NumPy/SciPy and optional extras were inspected. `scripts/check_release_version.py --expected 0.3.0rc1` passes across project/runtime/citation declarations. `twine check` passes the sdist and direct 3.14 wheel; the repository archive checker passes them as designed.

Path inspection found no paper tree, VCS directory, virtual environment, bytecode, cached build output or compiled extension in the sdist; no paper/tests/docs/source or cache tree in the wheel. A heuristic scan for private-key headers, common GitHub/AWS credential formats and key-file names found none. This is not a proof that every possible secret is absent. Evidence logs include paths describing historical environments; they were intentionally packaged as tracked evidence and were not altered.

## Clean consumer installation and real integrations

| Consumer | Installation | Real optional stack | Result |
|---|---|---|---|
| CPython 3.12.13 | Wheel built from sdist | sklearn 1.9.1, SHAP 0.54.1, LIME 0.2.0.1, Torch 2.15.0+cpu, GPyTorch 1.15.2 | Installed smoke and full fixture-supplemented suite pass |
| CPython 3.13.18 | Wheel built from sdist | sklearn 1.9.1, SHAP 0.50.0, LIME 0.2.0.1, Torch 2.15.0+cpu, GPyTorch 1.15.2 | Same |
| CPython 3.14.4 | Direct wheel | sklearn 1.9.1, SHAP 0.54.1, LIME 0.2.0.1, Torch 2.15.0+cpu, GPyTorch 1.15.2 | Same |
| CPython 3.14.4 core-only | Direct `pip install --no-build-isolation --no-deps` of generated sdist, after installing core/build dependencies | None | Native/core smoke passes; informative missing-dependency behavior verified |

All imports in the consumer smoke resolve to their own venv `site-packages`, including the compiled extension. All have version `0.3.0rc1`, OpenMP-capable native execution, 127 root exports and six experimental exports matching the installed manifest. The official `scripts/installed_package_smoke.py --expect-native yes --expected-version 0.3.0rc1 --forbid-root /tmp/robustcov-ls009-src` passes in all four environments.

Additional independent consumer checks exercised native FastMCD, SPD power/geodesics and invalid dimensions, a canonical RobustScatterPCA sklearn pipeline, real SHAP local accuracy, real LIME regression explanation, and a real GPyTorch RBF covariance. The core-only environment verifies `ImportError` guidance for actual missing SHAP/LIME/Torch/GPyTorch, with core and native functionality still usable. `pip check` reports **No broken requirements found** in all four environments.

This validates tested CPU combinations, not an exhaustive dependency-version matrix. No GPU or TorchScript claim is made.

## Installed-distribution regression results

Each test harness was extracted from the built sdist and contains its repository tests/resources. Its `robustcov` source directory was replaced with a symlink to the relevant consumer venv's **installed wheel package**. In the second run, a pytest plugin checked all loaded RobustCov module paths resolve under the intended venv package at session start and finish. The tests themselves were not changed or deselected.

| Python | Unmodified extracted-sdist harness | Exact `.gitignore` fixture added to harness | Skips |
|---|---:|---:|---:|
| 3.12 | 1,055 passed, **2 failed** | **1,057 passed, 0 failed** | 0 in both |
| 3.13 | 1,055 passed, **2 failed** | **1,057 passed, 0 failed** | 0 in both |
| 3.14 | 1,055 passed, **2 failed** | **1,057 passed, 0 failed** | 0 in both |

Each suite emitted six expected deprecation warnings for the three legacy estimator aliases and sklearn cloning. Real Torch 2.15 separately emits a JIT `FutureWarning` on import: unsupported/may-break wording for Python 3.14 and deprecation wording on 3.12/3.13. These warnings were not suppressed. There were no optional-integration skips in the full venvs.

The installed CP314 wheel also reproduced **147 exact FastMCD result fields** against the accepted LS004 engineering fixtures, and the **228/228** extreme-scale geodesic grid passed with maximum relative error `9.00390872971002e-14`. Independent non-diagonal/high-precision, reversal, endpoint and unrepresentable-output checks passed. The registered FastMCD performance campaign was not repeated.

## Release evidence, documentation and platform coverage

- The unchanged generator's no-site-packages check verifies the current source digest `85fd48fe9b335b53b8f5f93309d9af1949f825f565b6a6711ca0ae4dea0081b5` and **all nine** active artifact hashes. Its manifest pins implementation commit `e3a0c58f9d261786f824e7bd4540971d36681b74`.
- Independently checked **43 verification artifact hashes** and **364 pre-existing historical static files** against the accepted prior revision; the LS006 manifest archive is byte-identical. No historical evidence was overwritten.
- Ordinary source readiness checks pass in the Git checkout: **29/29** both with normal Python and `python -S`. The stronger `--release-candidate` gate passes **35/35**, including external snapshot ancestry/provenance checks. Source plus sdist/wheel artifact checks pass **50/50** in the Git checkout.
- Strict Sphinx `python -m sphinx -E -a -W --keep-going -b html docs docs/_build/html` exits 0 with no Sphinx warning/error; the upstream Torch JIT warning described above remains visible.
- Package version, citation declarations, install guidance, supported Python classifiers, changelog and deprecation policy were reviewed. No package version was changed.

The local native wheels are tagged `linux_x86_64`, not manylinux wheels. `auditwheel show` reports host-built dependencies including `libgomp`, `libstdc++` and glibc symbols, constraining the 3.14 wheel to a `manylinux_2_39_x86_64` compatibility level if repaired/tagged. This review did **not** repair or certify that wheel for portable distribution. The repository's release workflow configures cibuildwheel builds for CPython 3.12–3.14 on Linux x86_64, Windows AMD64, and macOS x86_64/arm64; configuration and previous reported CI success are not proof that the actual release workflow produced, repaired and independently verified all intended artifacts for this commit. No Windows/macOS binaries or GPU execution were available locally.

Publication prerequisites remain: resolve the sdist/source-check inconsistency; rerun distribution certification and the configured platform-wheel workflow with actual artifact inspection and smoke tests; complete the documented minimum-dependency and release documentation gates as appropriate; arrange the documented TestPyPI rehearsal, version availability and trusted-publisher environment protections; obtain required release approval; retain checksums/attestations. These are prerequisites for future authorized publication, not actions performed here. The exact need to change the prerelease serial depends on whether that version has already been published; registry state was not checked.

## Actual commands and logs

The build commands were:

```bash
git clone --shared --no-checkout /home/shohruh/Documents/Github/robustcov /tmp/robustcov-ls009-git
git -C /tmp/robustcov-ls009-git worktree add --detach /tmp/robustcov-ls009-src 4d79cb4277261d83f75b52f5c225247a77baf8e0
python -m build --no-isolation --sdist --outdir <artifacts> /tmp/robustcov-ls009-src
python -m build --no-isolation --wheel --outdir <artifacts> /tmp/robustcov-ls009-src
python -m build --no-isolation --wheel --outdir <artifacts/from-sdist> <artifacts/robustcov-0.3.0rc1.tar.gz>
```

The same `--wheel` build from the sdist was executed with the 3.12 and 3.13 consumer venvs. Native wheels were installed using `pip install --no-deps` after explicit dependency installation. A clean core-only 3.14 environment installed the generated sdist using `pip install --no-build-isolation --no-deps` after installing its build and core dependencies. CPU Torch was installed from `https://download.pytorch.org/whl/cpu`; other packages were resolved from the configured package index. Exact versions are in the four environment inventories.

```bash
python -m twine check <sdist> <direct-wheel>
python scripts/release_check.py <sdist> <direct-wheel>
python -S scripts/release_check.py --release-candidate
python -S scripts/generate_release_evidence.py --check
python scripts/check_release_version.py --expected 0.3.0rc1
python -m auditwheel show <direct-wheel>
python scripts/installed_package_smoke.py --expect-native yes --expected-version 0.3.0rc1 --forbid-root /tmp/robustcov-ls009-src
python -m pip check
```

All full suites used `OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2`, their own `MPLCONFIGDIR`, temporary pytest directory and JUnit output. The fixture-supplemented form was:

```bash
PYTHONPATH=/tmp/robustcov-ls009-guard:/tmp/robustcov-ls009-harness314/robustcov-0.3.0rc1 \
 LS009_EXPECTED_SITE=/tmp/robustcov-ls009-consumer314/lib/python3.14/site-packages/robustcov \
 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 \
 MPLCONFIGDIR=/tmp/robustcov-ls009-mpl314 \
 /tmp/robustcov-ls009-consumer314/bin/python -m pytest -p installed_guard \
 /tmp/robustcov-ls009-harness314/robustcov-0.3.0rc1/tests -q \
 --basetemp=/tmp/robustcov-ls009-test-fixture314 \
 --junitxml=outputs/ls009/installed-suite-fixture314.xml
```

Equivalent commands were run for 3.12 and 3.13. The first run omitted the guard and exact `.gitignore` harness fixture; its results are retained. The guard checks in-process loaded-module real paths; repository tests intentionally launch isolated subprocesses for native-free and stale-extension behavior, so the guard does not interfere with those intentional test subprocesses. Scripts, JUnit files, complete terminal logs, artifact inspections and hashes are delivered in the LS009 output directory.

## Preserved state

No original source, branch, worktree, historical evidence, book/manuscript or scientific baseline was changed. All original branch refs compare equal before/after. The authorized checkout remains clean at `4d79cb4`. The original main checkout's uncommitted paper diff is byte-identical, SHA256:

```text
38bea1177d05546e550efe04d943aff0cbd1f9ccb0a08178a2b9903ed4f2b3f3
```

No tag, commit, push, merge, package-index publication or public release was performed. Book Work Package C remains deferred.

**Decision: REVISION REQUIRED** for the reproducible sdist/source-check inconsistency described above. Installed runtime, numerical and optional-integration results do not indicate an algorithm regression; the platform-wheel matrix remains unverified rather than failed.
