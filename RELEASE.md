# Release checklist

RobustCov publishes CPython wheels for Python 3.12, 3.13, and 3.14 on Linux,
Windows, and macOS. Release distributions are built once, checked, and then
published through short-lived OpenID Connect credentials.

## Windows release validation scope

For the 0.3.0 release, Windows x64 validation targets the GitHub Actions
`windows-latest` runner and its release-CI CPython 3.12, 3.13, and 3.14
interpreters. The candidate build uses the installed MSVC 14.29 v142 toolset
and matching signed Microsoft redistributables. CI checks the actual toolset,
wheel contents, and loaded runtime versions. A successful Windows-only run and
combined stable distribution run are required before claiming that scope has
been validated; historical CPython patch releases and other Windows environments
are not certified by these runs. The compiler/import-library combination must
be reviewed against Microsoft's documented linking restrictions.

## Stable release evidence

The 0.3.0 version declarations change the authenticated source-tree digest.
Fresh evidence is generated under `docs/_static/release_evidence/stable-0.3.0/`
from the committed version-promotion source. The prior 0.3.0rc1 manifest is
preserved at `docs/_static/release_evidence/history/release_evidence-0.3.0rc1.json`;
its referenced artifacts and historical certification records remain unchanged.
Fresh quick-profile measurements describe this generation run and do not replace
the registered FastMCD performance result or imply a new performance guarantee.

## One-time publishing setup

Configure two Trusted Publishers for `.github/workflows/wheels.yml`:

1. **TestPyPI**
   - owner/repository: `smiryusupov/robustcov`
   - workflow: `wheels.yml`
   - environment: `testpypi`
2. **PyPI**
   - owner/repository: `smiryusupov/robustcov`
   - workflow: `wheels.yml`
   - environment: `pypi`

Create matching GitHub environments. Protect `pypi` with a required reviewer
and restrict it to release tags. A manual approval is optional for `testpypi`.
Do not store PyPI API tokens in repository secrets.

Import the repository on Read the Docs; it uses `.readthedocs.yaml`.

## Prepare the release commit

The release version is declared in four places and checked automatically:

```bash
python scripts/check_release_version.py --expected 0.3.0
```

Before generating public benchmark snapshots, commit the implementation so the
snapshot publisher can record a clean source commit.

Regenerate the focused numerical snapshot from that implementation commit before
editing the manuscript or copying quantitative claims:

```bash
SOURCE_REVISION="$(git rev-parse HEAD)"
SNAPSHOT=next-candidate  # choose a new directory for each evidence run
mkdir -p docs/_static/release_evidence/history
# Archive the active manifest under a unique name before replacing it.
cp docs/_static/release_evidence.json \
  "docs/_static/release_evidence/history/${SNAPSHOT}-previous.json"
python scripts/generate_release_evidence.py \
  --source-revision "$SOURCE_REVISION" \
  --benchmark-dir "docs/_static/release_evidence/${SNAPSHOT}/benchmarks" \
  --example-dir "docs/_static/release_evidence/${SNAPSHOT}/examples"
python scripts/generate_release_evidence.py --check
```

The command refreshes the quick covariance accuracy/speed tables, FastMCD
statistical validation, and contaminated-Iris explanation evidence.  It writes
a source-tree digest, environment, commands, key results, and artifact hashes
to `docs/_static/release_evidence.json`.  Review the generated diffs before
committing them; timing values are local engineering evidence, not portable
constants. Use a new snapshot directory and archive name; do not overwrite
previous manifests or artifacts. Archived manifests retain their original source
revision, digest, environment and results. The active manifest describes only
freshly generated artifacts for the current numerical source digest.

LS005 uses the accepted implementation commit
`9de5d17b15d0d77e4320a6961e57463f51d0dc22` and the `ls005` snapshot directory.
Its metadata-only correction leaves the numerical source digest unchanged.
The original manifest is archived byte-for-byte as
`docs/_static/release_evidence/history/release_evidence-2026-11-20.json`;
`docs/_static/release_evidence/ls005/verification.json` records acceptance
provenance and newly executed checks. The quick release snapshot is separate
from the registered LS001 performance campaign and does not revalidate its
historical 1.292× result. Optional explanation integrations absent from the
verification environment must remain recorded as unavailable, not passing.

LS006 pins its native portability and documentation implementation to
`a328727039cfced2ee37ad0ca911ffaeb3f36216` before generating the `ls006`
snapshot. The LS005 manifest is archived exactly as
`docs/_static/release_evidence/history/release_evidence-ls005.json`; all LS005
artifacts and verification records remain unchanged. The LS006 verification
record distinguishes Linux OpenMP/SIMD, threading-only and serial builds from
genuine MSVC verification, which remains pending Windows CI. No registered
FastMCD performance campaign is repeated.

At the start of LS007, the repository owner reports that LS001–LS006 passed
all 17 GitHub checks and merged through PR #12 at
`615b8188305e2ef2067199f976b51e9e22ed0523`. Earlier archived records that say
Windows verification was pending describe their original recording time;
those historical artifacts are not rewritten. LS007 records newly executed
local checks separately from the reported historical CI acceptance.

LS007 pins its geometry-validation and optional-integration correction to
`e3a0c58f9d261786f824e7bd4540971d36681b74` before generating the `ls007`
snapshot. The prior active manifest is archived exactly as
`docs/_static/release_evidence/history/release_evidence-ls006.json` and all
referenced historical artifacts remain unchanged. The LS007 record includes
an export-by-export API audit, real SHAP/LIME/Torch/GPyTorch compatibility
checks, and genuine missing-dependency behavior. Its compatibility matrix is
specific to the tested Python/package versions; optional redesign proposals
are separate from implemented numerical validation fixes.

LS009-R1 pins the source-distribution completeness correction to
`7efd4ea1e00c28272d0467383986035768f5b16d` and generates new `ls009r1`
evidence. The previous manifest is archived exactly as
`docs/_static/release_evidence/history/release_evidence-ls007.json`. The
original LS009 failure report, unmodified failing test logs and JUnit results
are retained under `docs/_static/release_evidence/history/ls009-pre-correction/`;
they describe the prior source distribution, not the corrected artifact.

Regenerate, review, and publish the case studies one at a time. Publishing a
snapshot changes tracked documentation files, so commit FD002 before publishing
FD004; the publisher intentionally refuses to create reviewed evidence from a
dirty working tree.

```bash
python examples_external/cmapss_dro_pca_monitoring.py \
  --download --subset FD002 --outdir results/external/cmapss_fd002
python scripts/publish_external_snapshot.py publish cmapss_fd002 \
  --results results/external/cmapss_fd002 \
  --command "python examples_external/cmapss_dro_pca_monitoring.py --download --subset FD002 --outdir results/external/cmapss_fd002" \
  --replace
git add docs/_static/external_results docs/_generated docs/external_results
git commit -m "Publish reviewed C-MAPSS FD002 snapshot"

python examples_external/cmapss_dro_pca_monitoring.py \
  --subset FD004 --outdir results/external/cmapss_fd004
python scripts/publish_external_snapshot.py publish cmapss_fd004 \
  --results results/external/cmapss_fd004 \
  --command "python examples_external/cmapss_dro_pca_monitoring.py --subset FD004 --outdir results/external/cmapss_fd004" \
  --replace
git add docs/_static/external_results docs/_generated docs/external_results
git commit -m "Publish reviewed C-MAPSS FD004 snapshot"
```

## Local release checks

Start from a clean checkout and isolated environment:

```bash
python -m pip install -U pip
python -m pip install -e ".[dev,docs,examples]"
python scripts/check_release_version.py --expected 0.3.0
python scripts/release_check.py --release-candidate
python -m compileall -q robustcov tests examples benchmarks docs scripts
```

Run the grouped test suites independently:

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 \
  python -m pytest -q -m "unit or integration or native" --durations=20
python -m pytest -q -m statistical --durations=20
python -m pytest -q -m benchmark --durations=20
python -m pytest -q -m packaging --durations=20
```

Build the documentation strictly:

```bash
rm -rf docs/_build
python -m sphinx -j 4 -E -a -W --keep-going \
  -b html docs docs/_build/html
```

Test the oldest supported dependencies in a separate environment:

```bash
python -m pip install -U pip scikit-build-core pybind11 pytest
python -m pip install --only-binary=:all: -r requirements/minimum.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m pytest -q
```

## Build and inspect local artifacts

Do not distribute a ZIP of the working checkout. It can contain `.git`, local
virtual environments, caches, compiled extensions, and stale build output. A
release artifact must come from the build backend; a temporary source snapshot
for code review should come from `git archive`, not from a file-manager ZIP.

Before building, verify the tracked tree and preview ignored local state:

```bash
git status --short
git clean -ndX
```

The preview is informational; do not run `git clean -fdX` unless every listed
path is disposable.

```bash
rm -rf build dist native-free-wheel release-metadata
python -m build
python -m twine check dist/*
python scripts/release_check.py dist/*
python scripts/package_smoke_test.py --expect-native yes dist/*

python -m build --wheel \
  -Ccmake.define.ROBUSTCOV_BUILD_NATIVE=OFF \
  --outdir native-free-wheel
python scripts/release_check.py native-free-wheel/*.whl
python scripts/package_smoke_test.py \
  --expect-native no native-free-wheel/*.whl

python scripts/write_artifact_checksums.py \
  dist/* native-free-wheel/*.whl \
  --output release-metadata/SHA256SUMS
```

## TestPyPI rehearsal

From GitHub Actions, run **release distributions** manually and select
`publish_target=testpypi`.

The workflow:

1. builds the same sdist and platform wheels used by production;
2. runs the release-candidate evidence and archive checks;
3. publishes through the `testpypi` Trusted Publisher;
4. waits for index visibility;
5. installs the package outside the checkout; and
6. runs covariance, PCA, PCP, conformal-calibration, and native smoke tests.

TestPyPI does not permit a previously uploaded distribution filename to be
reused. If a stable-version rehearsal must be repeated after upload, stop and
obtain a separate release decision; do not silently change the version.

## Production tag and publish

After the TestPyPI rehearsal succeeds and all required CI jobs are green:

```bash
python scripts/check_release_version.py --tag v0.3.0
git tag -a v0.3.0 -m "robustcov 0.3.0"
git push origin v0.3.0
```

The tag-triggered workflow verifies that the tag matches the package version,
rebuilds and checks the distributions, and publishes through the protected
`pypi` environment. Trusted Publishing generates package attestations by
default.

Download and retain the `release-metadata` workflow artifact containing
`SHA256SUMS`.

## Conda-forge

After the PyPI release is live:

```bash
conda create -n grayskull -c conda-forge grayskull conda-build
conda activate grayskull
grayskull pypi robustcov
```

Compare the generated recipe with `conda/recipe/meta.yaml`, replace the source
SHA-256, and submit it to `conda-forge/staged-recipes`.
