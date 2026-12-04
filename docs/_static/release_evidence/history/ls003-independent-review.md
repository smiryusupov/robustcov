# Independent LS003 SPD technical review

**Decision: ACCEPTED.** Authorize integration of `caaf27b2aef74c547d3b43c19f00a9053b19bbb4` with the accepted FastMCD branch, followed by combined-stack validation. This is acceptance of the corrective SPD branch, not release authorization. No integration was performed during this review.

The eight previously failing scalar geodesic cases now pass. Both reported representable extrapolations and the constant geodesic at `t=1e308` pass against the freshly built installed package. The logarithmic reconstruction is mathematically correct. No clipping, silent regularization or projection was introduced. No blocking regression was found within the documented numerical-factorizability contract.

## 1. Exact commits and ancestry

| Role | Verified full commit |
|---|---|
| Admitted RC1 / `release/0.3.0rc1` | `67c2a3a0c86d9eadb965ddd2dad627d7d2570ce8` |
| Accepted FastMCD / `review/ls001-distance` / `consolidation/ls001-accepted` | `8a83cf2442fb511c483a02cf587ba647be717561` |
| Initial SPD / `review/ls001-spd` | `f41d307bea5eca5916677744c96aacc6c3abdfa5` |
| Previous SPD / `review/ls002-spd` | `2a17e5d85c75dbe2363336cabb9b9d38c233b02f` |
| Corrective SPD / `review/ls003-spd` | `caaf27b2aef74c547d3b43c19f00a9053b19bbb4` |

Verified SPD ancestry:

```text
67c2a3a → 01431fc716e85fe2c6db76e0b1aae6b4047e01ee
        → f41d307 → 2a17e5d → caaf27b2
```

LS003's sole parent is the exact LS002 commit. The FastMCD branch independently descends from the admitted baseline through `92a0c512d198b8298d5ada3664725d55a9a85b03` to `8a83cf2`. The SPD branch does not contain those commits. A normal history-preserving merge is appropriate; replacing the consolidation tree with the SPD tree is not.

The supplied original checkout remained on the admitted baseline. LS003 was reviewed by commit identity, not by assuming that checkout's HEAD was the new branch.

Inspected `git show`, parent logs, the complete LS002-to-LS003 diff, baseline-to-SPD scope, existing mathematical contracts, the revised code and its tests. LS003 changes only:

- `robustcov/geometry.py`: 90 changed lines (new reconstruction helper and routing).
- `tests/test_geometry_range.py`: 50 added lines, expanding to 240 new parameterized cases.

Total corrective diff: 119 insertions, 21 deletions. The complete baseline-to-LS003 change touches only geometry code, geometry documentation and two geometry test modules. `src/` and `tests/test_rc_mcd.py` are byte-identical to baseline on this branch. `git diff --check 67c2a3a caaf27b2` passed.

## 2. Source and mathematical assessment

### Logarithmic spectral scaling and congruence reconstruction

At `geometry.py:330–367`, write `A=sa*A0`, `B=sb*B0`, and diagonalize

```text
C = A0^(-1/2) B0 A0^(-1/2) = U diag(lambda_i) Uᵀ.
W = A0^(1/2) U.
G_t(A,B) = W diag(exp(log(sa) + t*(log(sb/sa)+log(lambda_i)))) Wᵀ.
```

This is the affine-invariant geodesic formula, including extrapolation. Each column of `W` is divided by its maximum absolute entry `d_i`; the added `2*log(d_i)` exactly compensates for that change of basis. The resulting basis is generally not orthogonal, but the code correctly reconstructs a **congruence**, not an orthogonal eigendecomposition. A common maximum-log shift keeps relative weights bounded before the final elementwise logarithmic scaling.

This removes the LS002 requirement that either `C**t` or a separate endpoint scale factor fit into float64 before cancellation. It retains the scalar endpoint scale in the logarithmic weights through the final reconstruction.

Interpolation computes `(1-t)*log(sa)+t*log(sb)+t*log(lambda_i)`; extrapolation combines the shape logarithm with the endpoint log ratio before multiplication by `t`. These expressions are algebraically equivalent, with different cancellation behavior. The `log1p((sb-sa)/sa)` refinement is appropriate for close positive endpoint scales.

At `:382–391`, input matrices, dimensions and finite real `t` are validated before endpoint/constant shortcuts. Exact equal validated endpoints return the constant geodesic without amplifying eigensolver roundoff by a huge exponent. Both endpoints now bypass unnecessary spectral reconstruction.

At `:393–413`, ordinary-scale arithmetic remains in use where suitable. Extrapolations whose intermediate log weights exceed the conservative `log(1e150)` screen use the scaled route. Finite/SPD reconstruction failures also fall back to it. The threshold is an implementation routing criterion, not a mathematical domain restriction.

### Domain and output behavior

The revised helper explicitly rejects nonfinite log weights, lost positive relative weights, nonfinite reconstructed entries and numerically non-SPD outputs. It does not replace eigenvalues or perturb input matrices. Symmetric averaging of already validated/internal symmetric quantities remains the existing roundoff treatment. Source inspection found no clipping, ridge, silent regularization or projection.

The previous finite scalar validation and extreme-scale power/exponential protections remain intact. Ordinary SPD compatibility checks and the repository's existing invalid-domain tests passed.

## 3. Independent numerical results

| Executed check | Actual result |
|---|---|
| Original 228-case scalar grid | **228/228 passed**; maximum relative error `9.00390872971002e-14` |
| `G(1e200 I,1e100 I,4)` | `1e-200 I`, within tolerance |
| `G(1e-200 I,1e-100 I,4)` | `1e200 I`, within tolerance |
| Prior two failing pytest regressions, against installed package | **2 passed** |
| `G(2I,2I,1e308)` | exactly `2I` |
| Constant and endpoint checks, spherical/non-diagonal, including `±1e308` | **12 passed**, exact equality |
| Non-diagonal cases against 90-digit independent Cholesky reference | **108 passed**, plus all 108 reversed-endpoint evaluations |
| Maximum relative Frobenius error in those cases | `1.880470680006485e-13` |
| Maximum reversed-endpoint relative error | `1.446460857757237e-13` |
| Genuinely unrepresentable spherical/non-diagonal outputs | **12 appropriate ValueError rejections** |
| Previous ordinary matrix-power oracle checks | **420 passed** |
| Previous ordinary exp/log, geodesic reversal and distance symmetry sets | **60 sets passed** |
| Previous valid-input baseline comparisons, eight geometry functions | **240 passed**, rtol/atol `1e-12` |
| Previous independent invalid matrix/scalar checks | **64 appropriate rejections** |

The scalar grid was repeated unchanged: endpoint decimal exponents `[-308,-200,-100,0,100,200,308]`, parameters `[-3,-1,0,.25,.5,1,2,4]`, retaining expected output exponents in `[-300,300]`.

The non-diagonal reference used mpmath at 90 decimal digits: Cholesky whitening `L^(-1) B0 L^(-T)`, symmetric high-precision eigenanalysis, and reconstruction with `L*U`. It does not call RobustCov powers or geodesics. Random endpoints had dimensions 2, 3 and 5, with three matrix pairs per dimension. Twelve parameter/scale combinations per pair covered ordinary interpolation/extrapolation, endpoint exponents ±100/±200, and interpolation between `1e-308` and `1e307`. Relative reference-error assertions used `2e-11`; observed errors were much smaller. Returned matrices also passed Cholesky checks.

The previous independent checks were rerun by adapting only the revised-source path in the saved prior script. The script's one warning comes from deliberately constructing an invalid input as `np.eye(2)*np.inf`, not from a successful SPD operation. Installed-package geometry was separately verified byte-identical to the reviewed source (SHA256 `c9a64275574c26fdcf8a49c756ecb874a4f5c17f9e68c0f8a1646111de4bf6f5`).

## 4. Build and complete regression suite

Created a new shared-object clone at `/tmp/robustcov-ls003-git`, with detached worktrees `/tmp/robustcov-ls003` at LS003 and `/tmp/robustcov-ls003-baseline` at the admitted baseline. Original repository worktree administration was not changed.

Created a fresh venv without inherited system site packages at `/tmp/robustcov-ls003-venv`. Principal versions: CPython 3.14.4, NumPy 2.5.5, SciPy 1.18.1, pytest 9.2.0, pybind11 3.1.0, scikit-build-core 1.1.2, Matplotlib 3.11.2, scikit-learn 1.9.1, pandas 3.1.2 and mpmath 1.4.1. The full environment is saved alongside this report.

The exact-commit wheel built and installed successfully. The compiled extension imported from the new venv. Wheel SHA256 reported by pip: `f8eb56980c4eb8448eb747cef0e056e5393474d8df489c53630ff8c0e3407721`.

**Final complete suite: 1,003 passed, 2 failed, 3 skipped, 6 deprecation warnings, in 39.67 seconds.** No test modules or slow markers were excluded.

The two failures are:

1. `test_release_readiness.py::test_release_check_source_mode`
2. `test_release_readiness.py::test_release_check_runs_without_site_packages`

Both report the missing `## Unreleased` changelog heading and release-evidence source-tree digest mismatch. I independently reproduced **both tests failing on the exact admitted baseline** in the separate baseline worktree. The baseline and revised trees naturally have different actual digests; the asserted historical digest was not regenerated. These are pre-existing release-readiness issues, not numerical regressions caused by LS003. They remain real release blockers outside this corrective acceptance.

The three skips require absent optional integrations: SHAP, LIME, and Torch/GPyTorch. The two-module geometry suite independently passed **349/349**. Selecting the four newly added parameterized functions passed **240/240**, with 42 older range cases deselected.

An initial full run produced **1,002 passed, 3 failed, 3 skipped**. Its extra failure was the benchmark CLI contract test: the subprocess imports the source package via the repository's conftest/PYTHONPATH, where the wheel's compiled extension was absent. Its CSV explicitly reported native-extension unavailability. I copied the exact installed compiled extension into the **temporary source checkout only** as a generated build artifact and reran the entire suite. That failure disappeared. No tracked source was edited, and the temporary checkout's Git status remained clean. This was ordinary regression coverage, not a repeat of the FastMCD performance campaign.

## 5. Actual commands and reproducibility

Commands were executed from the review workspace unless a `git -C` path or absolute script path specifies otherwise. Logs and scripts are delivered with this report.

```bash
git -C /home/shohruh/Documents/Github/_worktrees/robustcov-0.3.0rc1 status --porcelain
git -C /home/shohruh/Documents/Github/_worktrees/robustcov-0.3.0rc1 rev-parse HEAD review/ls003-spd
git -C /home/shohruh/Documents/Github/_worktrees/robustcov-0.3.0rc1 show --stat caaf27b2
git -C /home/shohruh/Documents/Github/_worktrees/robustcov-0.3.0rc1 diff 2a17e5d caaf27b2 --
git -C /home/shohruh/Documents/Github/_worktrees/robustcov-0.3.0rc1 log --format='%H %P %s' 67c2a3a..caaf27b2

git clone --shared --no-checkout /home/shohruh/Documents/Github/robustcov /tmp/robustcov-ls003-git
git -C /tmp/robustcov-ls003-git worktree add --detach /tmp/robustcov-ls003 caaf27b2aef74c547d3b43c19f00a9053b19bbb4
python3 -m venv /tmp/robustcov-ls003-venv
/tmp/robustcov-ls003-venv/bin/python -m pip install numpy scipy pytest pybind11 scikit-build-core matplotlib scikit-learn pandas build mpmath
/tmp/robustcov-ls003-venv/bin/python -m pip install --no-build-isolation --no-deps /tmp/robustcov-ls003

/tmp/robustcov-ls003-venv/bin/python outputs/ls003/independent_spd_review.py
OPENBLAS_NUM_THREADS=1 /tmp/robustcov-ls003-venv/bin/python outputs/ls003/extended_checks.py
```

Exact build-artifact preparation for the final full-suite run:

```python
import shutil
from pathlib import Path
import robustcov._robustcov_cpp as cpp
src = Path(cpp.__file__)
shutil.copy2(src, Path('/tmp/robustcov-ls003/robustcov') / src.name)
```

Executed regression commands:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/robustcov-ls003-mpl \
 /tmp/robustcov-ls003-venv/bin/python -m pytest /tmp/robustcov-ls003/tests -q \
 --junitxml=outputs/ls003/full-suite-with-source-native.xml

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/robustcov-ls003-mpl \
 /tmp/robustcov-ls003-venv/bin/python -m pytest \
 /tmp/robustcov-ls003/tests/test_geometry.py \
 /tmp/robustcov-ls003/tests/test_geometry_range.py -q

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/robustcov-ls003-mpl \
 /tmp/robustcov-ls003-venv/bin/python -m pytest \
 /tmp/robustcov-ls003/tests/test_geometry_range.py \
 -k 'extrapolation_grid or scaled_noncommuting or constant_endpoint or genuinely_unrepresentable_final_scale' -q

OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/robustcov-ls003-mpl \
 /tmp/robustcov-ls003-venv/bin/python -m pytest outputs/ls003/test_prior_regressions.py -q

git -C /tmp/robustcov-ls003-git worktree add --detach /tmp/robustcov-ls003-baseline 67c2a3a0c86d9eadb965ddd2dad627d7d2570ce8
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/robustcov-ls003-mpl \
 /tmp/robustcov-ls003-venv/bin/python -m pytest \
 /tmp/robustcov-ls003-baseline/tests/test_release_readiness.py::test_release_check_source_mode \
 /tmp/robustcov-ls003-baseline/tests/test_release_readiness.py::test_release_check_runs_without_site_packages -q
```

The prior independent script also reads `/tmp/robustcov-spd-baseline-geometry.py`, extracted from the admitted baseline during the previous review. Its contents can be recreated with `git -C /tmp/robustcov-ls003 show 67c2a3a:robustcov/geometry.py > /tmp/robustcov-spd-baseline-geometry.py`.

## 6. Remaining limitations and unverified claims

There is no new blocking defect in the LS003 scale correction. This does **not** establish completeness for every finite mathematical SPD problem. The documented numerical-factorizability/spectral-resolution limits remain relevant.

A verified pre-existing limitation: for `A=diag(1e-85,1e85)` and `B=diag(1e85,1e-85)`, the midpoint is mathematically `I`, but LS003 raises because its whitened congruence has condition number approximately `1e340`, which fails unit-scale numerical factorization. LS002 also rejects this example. This is a shape-conditioning limitation, distinct from the fixed well-conditioned endpoint-scale failures, and is recorded rather than treated as evidence of universal float64 representability support. See `numerical-limit.txt` for the actual results. General accuracy for such extreme conditioning was not part of this acceptance.

The separately registered mismatched-dimension `log_euclidean_distance` validation gap remains unchanged and is not reopened here.

Only one Python/NumPy/SciPy/platform combination was executed. Optional SHAP/LIME/Torch integrations were skipped. This review did not execute a merged FastMCD+SPD stack; that is the required next validation after integration. The FastMCD speed campaign was not repeated.

The author's 228-case grid result, approximately `9e-14` maximum grid error, 240 new tests and 349 geometry tests were independently reproduced. The reported full-suite count was not reproduced exactly: this environment produced 1,003 passes and three optional skips, versus the reported 1,004 and two skips. The two release failures were independently verified as pre-existing. The author's specific **87 exact valid-input comparisons** and **90 executable book compatibility cases** remain unverified historical claims: their exact harnesses were not supplied or executed. My separately documented 240 tolerance-based baseline comparisons are not presented as those exact checks. The book repository was not accessed or modified by the tests.

## 7. Repository and scientific-state protection

No original source/worktree/branch was changed. No merge, commit, push or release was performed. Original RC1 and accepted worktrees were clean on final status inspection, and their refs remained at `67c2a3a` and `8a83cf2`. All review refs retained their verified identities.

The main checkout remained at `d1613d7fcdfd3a06b885bbfb3496c13423242747` with the same three uncommitted paper files: `paper/paper.bib`, `paper/paper.md`, and `paper/release_readiness_audit.md`. Before and after this review, `git diff --binary -- paper | sha256sum` was exactly:

```text
38bea1177d05546e550efe04d943aff0cbd1f9ccb0a08178a2b9903ed4f2b3f3
```

Historical evidence digests, manuscript baselines and scientific artifacts were not regenerated or overwritten. The accepted FastMCD implementation remains protected at its original ref; its historical 1.292× result remains prior accepted evidence rather than a new measurement in this report.

## 8. Authorized integration recommendation — not executed

**ACCEPTED for integration and combined-stack validation.** Use a normal merge, preserving both independent ancestries. To keep the current accepted checkout untouched until validation, the following are recommended commands for the repository owner, not actions performed by this review:

```bash
repo=/home/shohruh/Documents/Github/robustcov
git -C "$repo" worktree add -b consolidation/ls003-combined \
 /tmp/robustcov-ls003-combined 8a83cf2442fb511c483a02cf587ba647be717561
git -C /tmp/robustcov-ls003-combined merge --no-ff \
 caaf27b2aef74c547d3b43c19f00a9053b19bbb4 \
 -m "Integrate independently accepted SPD correction with accepted FastMCD"
```

Build that exact combined commit in a fresh environment and run the complete suite with source-subprocess native availability as above, plus the independent scripts pointed at the combined source. In particular retain the accepted FastMCD tiled-route boundary/partial-tile tests and verify both source and tests match the accepted FastMCD version. Treat the two historical release failures explicitly; do not overwrite historical evidence to conceal them. After combined-stack validation succeeds within that recorded baseline, and only while the accepted branch remains at the reviewed tip, advance it with:

```bash
git -C /home/shohruh/Documents/Github/_worktrees/robustcov-ls001-accepted \
 merge --ff-only consolidation/ls003-combined
```

No release or repeat performance campaign is authorized by this corrective acceptance.
