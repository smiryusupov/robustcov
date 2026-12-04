# Independent combined-stack review — LS004

**Decision: ACCEPTED.** The combined implementation at `9de5d17b15d0d77e4320a6961e57463f51d0dc22` is approved as the authoritative production consolidation baseline. It preserves both independently accepted implementations and introduces no numerical, search-contract or compatibility regression in the checks executed here. This decision does not authorize a public release or resolve the two pre-existing release-readiness failures.

## 1. Verified commits, ancestry and source preservation

| Role | Exact commit |
|---|---|
| Original RC1 baseline | `67c2a3a0c86d9eadb965ddd2dad627d7d2570ce8` |
| Accepted FastMCD / merge parent 1 | `8a83cf2442fb511c483a02cf587ba647be717561` |
| Accepted SPD / merge parent 2 | `caaf27b2aef74c547d3b43c19f00a9053b19bbb4` |
| Combined merge / `consolidation/ls001-accepted` HEAD | `9de5d17b15d0d77e4320a6961e57463f51d0dc22` |

The merge has exactly the two parents listed, in that order. Both are ancestors of the combined commit; their common ancestor is the admitted RC1 baseline. The original accepted checkout was clean and already at the stated combined commit when inspected.

I compared Git mode/type/blob entries for the **entire tracked tree**, not just the diff summary. The combined tree's 739 entries are exactly the baseline plus the disjoint accepted parent changes. There are no extra merge-resolution changes, additions or omissions.

| Preserved file | Byte-identical to |
|---|---|
| `src/robustcov_cpp.cpp` | Accepted FastMCD parent |
| `tests/test_rc_mcd.py` | Accepted FastMCD parent |
| `robustcov/geometry.py` | Accepted SPD parent |
| `docs/geometry.rst` | Accepted SPD parent |
| `tests/test_geometry.py` | Accepted SPD parent |
| `tests/test_geometry_range.py` | Accepted SPD parent |

These are the only six files changed from RC1: 752 insertions, 74 deletions. The FastMCD parent contributes two files and the SPD parent four; there are no overlapping paths. `git diff --check 67c2a3a 9de5d17b` passed. Machine-readable evidence is in `tree-union.json`, with the verification script and full combined diff alongside it.

## 2. Isolated build and native identity

All build/test mutations were confined to temporary clones/worktrees and this review's output directory. Created:

- Administrative clone: `/tmp/robustcov-ls004-git`.
- Detached combined checkout: `/tmp/robustcov-ls004`.
- Detached FastMCD parent checkout: `/tmp/robustcov-ls004-fastmcd`.
- Detached SPD parent checkout: `/tmp/robustcov-ls004-spd`.
- Fresh venv, without inherited system site packages: `/tmp/robustcov-ls004-venv`.

Built a native wheel independently from **each exact commit** using the same environment. Installed the combined wheel and imported its extension from:

```text
/tmp/robustcov-ls004-venv/lib/python3.14/site-packages/robustcov/_robustcov_cpp.cpython-314-x86_64-linux-gnu.so
```

The loaded file's hash matches the freshly built combined wheel's extension. Native API is 2 and OpenMP is enabled. The combined extension is **byte-for-byte identical** to the freshly built accepted FastMCD parent's extension:

```text
SHA256: 86667484071b07fee4151742e36c9f7ec8faa2ac6c6024b756208bb3cd3e2580
Size:   348560 bytes
```

The SPD parent correctly contains the earlier untiled native implementation, with a different binary hash. Equality above concerns native extension bytes, not complete wheel bytes, which differ because the Python/test source histories differ. This independently reproduces native identity under this build environment; it is not a comparison with an unavailable historical author-built binary.

For source-importing regression subprocesses, each checkout received **its own freshly built extension** extracted from its wheel. These are ignored generated binaries; no tracked source files were edited. Each full suite used an explicit per-checkout `PYTHONPATH`, so the parent suites exercised their own Python implementation and native binary, rather than accidentally importing the combined installation. All three temporary checkouts remained Git-clean.

Environment:

| Component | Executed version |
|---|---|
| Python | CPython 3.14.4, GCC 15.2.0 build |
| Platform | Linux x86_64, kernel 7.0.0-44-generic, glibc 2.43 |
| C++ compiler | Ubuntu GCC 15.2.0 |
| CMake | 4.2.3 |
| NumPy / SciPy | 2.5.5 / 1.18.1 |
| pytest | 9.2.0 |
| pybind11 / scikit-build-core | 3.1.0 / 1.1.2 |
| scikit-learn / Matplotlib / pandas | 1.9.1 / 3.11.2 / 3.1.2 |
| mpmath | 1.4.1 |

Full-suite settings were `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=2`, with separate writable Matplotlib cache and pytest temporary directories. The full environment is saved in `environment.txt`.

## 3. Complete repository regression results and parent comparison

No modules or slow markers were excluded. All three complete suites were independently executed in this review:

| Exact implementation | Passed | Failed | Skipped | Time |
|---|---:|---:|---:|---:|
| Combined `9de5d17b` | **1,008** | **2** | **3** | 29.64 s |
| Accepted FastMCD `8a83cf2` | 665 | 2 | 3 | 30.05 s |
| Accepted SPD `caaf27b2` | 1,003 | 2 | 3 | 30.09 s |

The suites ran concurrently, so times are execution records, not performance comparisons. There was no repeat of the FastMCD performance campaign.

I parsed all three JUnit files by exact test classname and parameterized test name. The combined suite's **1,013 individual outcomes equal the exact union of both parent suites' outcomes**, with no conflicting parent outcome, new failure, missing test or changed outcome. Equality means test status, not identical traceback text: source paths and evidence digests naturally differ by checkout. This directly verifies the reported union claim in this environment.

Selected combined-suite coverage, all passing:

- `test_rc_mcd.py`: **19**, including all five route/partial-tile cases.
- `test_native_kernels.py`: **8**.
- `test_geometry.py`: **67**.
- `test_geometry_range.py`: **282**; combined geometry total **349**.
- `test_feature_geometry.py`: **7**.
- `test_precision_geometry_monitoring_hardening.py`: **10**.

### Every failure and skip classified

| Test | Classification and evidence |
|---|---|
| `test_release_readiness::test_release_check_source_mode` | Pre-existing release-metadata/evidence failure; also fails in both parents. Reports absent `## Unreleased` heading and historical release-evidence digest mismatch. Not a numerical or merge regression. |
| `test_release_readiness::test_release_check_runs_without_site_packages` | Same pre-existing checks through the `python -S` path; also fails in both parents. |
| `test_explain_integrations::test_shap_adapter_uses_robust_covariance_for_linear_explanations` | Optional integration skip: SHAP not installed. Same skip in both parents. |
| `test_explain_integrations::test_lime_adapter_generates_a_local_explanation` | Optional integration skip: LIME not installed. Same skip in both parents. |
| `test_kernel_metrics::test_gpytorch_kernel_adapter_forward` | Optional integration skip at missing Torch import; Torch/GPyTorch path not exercised. Same skip in both parents. |

Each suite also emitted six expected deprecation warnings for legacy public estimator aliases during clone/parameter checks. There were no collection errors or unexpected test errors.

For the combined source, release-evidence checking reports:

```text
expected: 94c7992902ab9ec28725d149520a3aa02efd5b42a4843a346c567ca3201a112e
actual:   d6e18a4d189a630366de62642e1a220437e3ae15b5307f34841fa950af4d4b7b
```

These historical evidence files were not regenerated to force the checks to pass. The previous LS003 review also reproduced the same two failing test identities on the admitted RC1 baseline; this review freshly reproduced them in both accepted parents. They remain outstanding release-readiness work, not blockers to adopting this validated consolidation baseline.

## 4. FastMCD routing, numerical equivalence and search contract

Source review confirmed the accepted dispatch condition remains `exact && n >= 2048 && p >= 16`. It constructs feature-major input once per fit; each candidate owns a reused 128-row tile workspace, including the final partial tile. The non-tiled route remains for smaller or ineligible inputs. These are the exact accepted source bytes, including unchanged search/candidate policy around the distance computation.

The 19 MCD tests verify default/improved/full-h-only/legacy search behavior, effective elemental/full start budgets, retained candidates and initial steps, cloning/native dispatch, support sizing, Pison calibration, native masks, covariance/precision/distance consistency and invalid sample sizes. The five preserved routing tests cover `(n,p)=(2047,16),(2048,16),(2049,16),(2053,17),(2053,15)`: below/at/above threshold, a partial tile and an ineligible feature count. They passed, including repeated-fit support/objective preservation and independent NumPy covariance/distance checks.

Additional independent correctness comparison used those five workloads plus `(80,4)` and `(257,8)`, with seed 42 and a small fixed engineering budget (`n_init=4`, `extra_full_starts=3`, `n_best=2`, `max_iter=50`, `initial_c_steps=2`, seed 7). Executed each of seven workloads under one and two OpenMP threads in each of:

1. Combined binary.
2. Accepted FastMCD parent binary.
3. Accepted SPD parent binary, which provides the original untiled C++ implementation.

At **each fixed thread count**, every one of the 147 returned result fields across seven workloads matched exactly between combined and each parent: **588 exact field comparisons** across four comparisons. This includes raw/final supports, objectives, locations, covariance/precision, distances and search/result metadata. Thus both the accepted binary behavior and the original untiled numerical/search behavior were preserved on the tested routing workloads.

An initial exploratory assertion demanded bitwise equality **across thread counts** and failed on tiny final floating-point differences. This is not a combined-stack defect: all three implementations exhibit the exact same 30 non-bitwise-identical floating fields. Maximum absolute difference was `7.815970093361102e-14`; maximum `abs(diff)/max(1,abs(reference))` was `6.056097443252157e-15`. Every field passed rtol/atol `1e-12`, and support/search outputs remained exact. The corrected comparison distinguishes same-thread implementation equivalence from parallel reduction-order effects. The initial assertion log is retained as `initial-cross-thread-bitwise.stderr`.

## 5. SPD correctness and compatibility

The accepted SPD implementation is preserved byte-for-byte; no new mathematical path was introduced by the merge. Its log-weight congruence reconstruction, external input validation, finite-scalar checks, representability rejection and endpoint/constant shortcuts remain intact. Source inspection found no clipping, eigenvalue replacement, regularization or projection.

Repeated independent checks against the combined source and installed package:

| Check | Result |
|---|---|
| Original extreme-scale geodesic grid | **228/228 passed**; maximum relative error `9.00390872971002e-14` |
| `G(1e200 I,1e100 I,4)` | representable `1e-200 I` |
| `G(1e-200 I,1e-100 I,4)` | representable `1e200 I` |
| `G(2I,2I,1e308)` | exactly `2I` |
| Ordinary matrix-power oracle comparisons | **420 passed** |
| Ordinary exp/log, reversed geodesic and distance-symmetry sets | **60 sets passed** |
| Baseline valid-input comparisons across eight geometry functions | **240 passed**, rtol/atol `1e-12` |
| Independent invalid matrix/scalar rejections | **64 passed** |
| Combined versus accepted-SPD valid-input outputs | **240 exact comparisons passed** |
| Non-diagonal geodesic cases with 90-digit independent Cholesky oracle | **108 passed**, plus their 108 reversed-endpoint evaluations |
| Maximum non-diagonal relative Frobenius error | `1.880470680006485e-13` |
| Maximum reversed-endpoint relative error | `1.446460857757237e-13` |
| Genuinely unrepresentable spherical/non-diagonal outputs | **12 appropriate ValueError rejections** |
| Exact endpoint/constant checks, including `±1e308` | **12 passed** |

The original grid is unchanged: decimal endpoint exponents `[-308,-200,-100,0,100,200,308]`, parameters `[-3,-1,0,.25,.5,1,2,4]`, retaining expected output exponents in `[-300,300]`.

The non-diagonal oracle independently uses mpmath Cholesky whitening, 90-digit symmetric eigendecomposition and congruence reconstruction; it does not call RobustCov powers or geodesics. Dimensions 2, 3 and 5, ordinary/extreme endpoint scales, interpolation, extrapolation and reversal were exercised. The inherited previous defects—representable inverse overflow, silent singular power underflow and zero-dimensional boolean trace targets—also behaved as corrected.

The independent invalid-input script emits a warning when deliberately constructing `np.eye(2)*np.inf`; that warning is from test-data construction, not a successful SPD result. No checked valid SPD operation was accepted with a nonfinite or singular output.

## 6. Assessment of development claims

| Reported claim | Independent finding |
|---|---|
| 1,009 passed, two known failures, two optional skips | This environment produced **1,008 passed, the same two failures, three optional skips**. Total collected cases is 1,013. The extra missing-Torch skip is compatible with the count difference; the author's exact environment/per-test log was not supplied. |
| Exact union of parent test outcomes | **Verified directly**, through fresh complete runs of both parents and combined, compared by every test ID/status. |
| All six changed files preserved | **Verified**, plus equality of the entire expected merged Git tree. |
| 228/228 geodesic grid | **Verified**, with recorded maximum relative error. |
| 87/87 exact valid-input geometry comparisons | The specific author's 87-case harness was not supplied/executed. Independently obtained **240 exact combined-versus-SPD-parent comparisons**, plus 240 tolerance-based RC1 comparisons. These are distinct checks, not a claim to have reproduced the author's exact fixtures. |
| 90/90 executable book fixtures | **Not independently verified**: the exact fixtures/harness were not supplied in the review inputs. No book compatibility harness was run and no commands targeted the book repository. |
| Combined native binary identical to accepted FastMCD | **Verified for fresh independent builds** in this environment, including SHA256 and size. Historical author-built binary identity was not separately checked. |

## 7. Commands actually executed

The delivered scripts and logs retain detailed inputs/results. Essential commands are reproduced below; output redirection is omitted in some lines for readability. No integration commands were executed.

```bash
git -C /home/shohruh/Documents/Github/_worktrees/robustcov-ls001-accepted status --porcelain
git -C /home/shohruh/Documents/Github/_worktrees/robustcov-ls001-accepted rev-parse HEAD
git -C /home/shohruh/Documents/Github/_worktrees/robustcov-ls001-accepted \
 show -s --format='%H%n%P%n%s' 9de5d17b15d0d77e4320a6961e57463f51d0dc22

git clone --shared --no-checkout /home/shohruh/Documents/Github/robustcov /tmp/robustcov-ls004-git
git -C /tmp/robustcov-ls004-git worktree add --detach /tmp/robustcov-ls004 9de5d17b15d0d77e4320a6961e57463f51d0dc22
git -C /tmp/robustcov-ls004-git worktree add --detach /tmp/robustcov-ls004-fastmcd 8a83cf2442fb511c483a02cf587ba647be717561
git -C /tmp/robustcov-ls004-git worktree add --detach /tmp/robustcov-ls004-spd caaf27b2aef74c547d3b43c19f00a9053b19bbb4
python3 -m venv /tmp/robustcov-ls004-venv
/tmp/robustcov-ls004-venv/bin/python -m pip install numpy scipy pytest pybind11 scikit-build-core matplotlib scikit-learn pandas build mpmath

/tmp/robustcov-ls004-venv/bin/python -m pip wheel --no-build-isolation --no-deps /tmp/robustcov-ls004 --wheel-dir /tmp/robustcov-ls004-wheels/combined
/tmp/robustcov-ls004-venv/bin/python -m pip wheel --no-build-isolation --no-deps /tmp/robustcov-ls004-fastmcd --wheel-dir /tmp/robustcov-ls004-wheels/fastmcd
/tmp/robustcov-ls004-venv/bin/python -m pip wheel --no-build-isolation --no-deps /tmp/robustcov-ls004-spd --wheel-dir /tmp/robustcov-ls004-wheels/spd
/tmp/robustcov-ls004-venv/bin/python -m pip install --no-deps /tmp/robustcov-ls004-wheels/combined/robustcov-0.3.0rc1-cp314-cp314-linux_x86_64.whl
```

A Python `zipfile` step extracted each wheel's `robustcov/_robustcov_cpp*.so` into its corresponding temporary checkout and hashed both wheel and extension bytes; `binary-identity.json` records its results. The loaded installed extension was separately hashed and checked against the combined wheel.

Full-suite commands (each had separate `MPLCONFIGDIR` and `--basetemp` paths as shown):

```bash
PYTHONPATH=/tmp/robustcov-ls004 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 \
 MPLCONFIGDIR=/tmp/robustcov-ls004-mpl-combined \
 /tmp/robustcov-ls004-venv/bin/python -m pytest /tmp/robustcov-ls004/tests -q \
 --basetemp=/tmp/robustcov-ls004-tests-combined --junitxml=outputs/ls004/suite-combined.xml

PYTHONPATH=/tmp/robustcov-ls004-fastmcd OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 \
 MPLCONFIGDIR=/tmp/robustcov-ls004-mpl-fastmcd \
 /tmp/robustcov-ls004-venv/bin/python -m pytest /tmp/robustcov-ls004-fastmcd/tests -q \
 --basetemp=/tmp/robustcov-ls004-tests-fastmcd --junitxml=outputs/ls004/suite-fastmcd.xml

PYTHONPATH=/tmp/robustcov-ls004-spd OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 \
 MPLCONFIGDIR=/tmp/robustcov-ls004-mpl-spd \
 /tmp/robustcov-ls004-venv/bin/python -m pytest /tmp/robustcov-ls004-spd/tests -q \
 --basetemp=/tmp/robustcov-ls004-tests-spd --junitxml=outputs/ls004/suite-spd.xml
```

Independent verification:

```bash
python3 outputs/ls004/verify_tree_union.py
/tmp/robustcov-ls004-venv/bin/python outputs/ls004/compare_suite_outcomes.py
git -C /tmp/robustcov-ls004 show 67c2a3a:robustcov/geometry.py > /tmp/robustcov-ls004-baseline-geometry.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/robustcov-ls004-mpl-checks \
 /tmp/robustcov-ls004-venv/bin/python outputs/ls004/independent_spd_review.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/robustcov-ls004-mpl-checks \
 /tmp/robustcov-ls004-venv/bin/python outputs/ls004/extended_checks.py
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/robustcov-ls004-mpl-checks \
 /tmp/robustcov-ls004-venv/bin/python outputs/ls004/exact_geometry_comparison.py
OPENBLAS_NUM_THREADS=1 /tmp/robustcov-ls004-venv/bin/python outputs/ls004/compare_fastmcd.py
OPENBLAS_NUM_THREADS=1 /tmp/robustcov-ls004-venv/bin/python outputs/ls004/compare_fastmcd_results.py
```

The initial `compare_fastmcd.py` invocation ran all six workload workers and then hit the overly strict cross-thread assertion described above. `compare_fastmcd_results.py` was subsequently executed successfully against those same saved archives, without rerunning workloads. The delivered orchestration script has been corrected to call that comparison logic after the workers; its correction changes review tooling only, not library code.

## 8. Protection of historical state and remaining limitations

All original branch refs were snapshotted before and after the review and compared byte-for-byte: unchanged. The production consolidation checkout and original RC1 checkout remained clean. The main worktree remained at `d1613d7fcdfd3a06b885bbfb3496c13423242747`, with the same uncommitted `paper/paper.bib`, `paper/paper.md` and `paper/release_readiness_audit.md` changes. Its binary paper diff hash was identical before and after:

```text
38bea1177d05546e550efe04d943aff0cbd1f9ccb0a08178a2b9903ed4f2b3f3
```

No original source, historical branch, manuscript, release evidence or scientific baseline was changed. No additional merge, commit, push or release was performed. No optimization was introduced.

The accepted SPD numerical-factorizability limits remain: these tests do not establish accurate evaluation for arbitrary extremely ill-conditioned matrices. LS003's previously documented intermediate-congruence conditioning limitation remains unchanged by source identity; that extreme-conditioning example was not repeated in this review. The separately registered mismatched-dimension `log_euclidean_distance` gap also remains; the independent script still observes the historical broadcast behavior. Neither is a newly introduced combination defect.

Validation is limited to this Linux/Python 3.14 numerical/compiler environment and the executed workloads. Optional integrations and the author's specific executable-book fixtures remain unverified. The registered 1.292× FastMCD speedup remains prior independently accepted evidence, not a new measurement here.

**Final disposition: ACCEPTED as the authoritative production consolidation baseline at the exact combined commit above.** No corrective source change is required by this combined-stack review. Keep the two known release-readiness failures and optional-integration limitations explicit in subsequent release work.
