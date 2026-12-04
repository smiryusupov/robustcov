# Independent technical review: revised RobustCov SPD correction

**Decision: REVISION REQUIRED.** The listed inverse, power-underflow and boolean-target reproductions are corrected, and ordinary compatibility checks pass. Representable geodesic extrapolations still fail because intermediate spectral powers overflow or underflow. Do not integrate this revision yet.

## Exact source inspected

| Role | Verified commit |
|---|---|
| Admitted baseline, release/0.3.0rc1 | `67c2a3a0c86d9eadb965ddd2dad627d7d2570ce8` |
| Accepted FastMCD, review/ls001-distance and consolidation/ls001-accepted | `8a83cf2442fb511c483a02cf587ba647be717561` |
| Initial SPD, review/ls001-spd | `f41d307bea5eca5916677744c96aacc6c3abdfa5` |
| Revised SPD, review/ls002-spd | `2a17e5d85c75dbe2363336cabb9b9d38c233b02f` |
| Initial domain correction in SPD ancestry | `01431fc716e85fe2c6db76e0b1aae6b4047e01ee` |
| FastMCD implementation in accepted ancestry | `92a0c512d198b8298d5ada3664725d55a9a85b03` |

Inspected the complete baseline-to-SPD geometry/documentation diff, the initial-to-revised SPD diff, added tests, branch ancestry, and the accepted-to-SPD C++/FastMCD-test diff. The common ancestor of accepted and revised SPD branches is the admitted baseline. The corrective commit itself changes only `robustcov/geometry.py` and `tests/test_geometry_range.py` (306 additions, 41 deletions).

The apparent FastMCD removals in a direct accepted-tip-to-SPD-tip comparison reflect divergent ancestry, not edits by the SPD commits. A future normal merge should preserve both independent lines of work; replacing the consolidation tree with the SPD tree would discard accepted work. No integration was performed. The historical 1.292× speedup and exact-search acceptance were supplied by the user; they were not independently rebenchmarked here and are not reopened.

## Verified source findings

1. `geometry.py:28–37` handles symmetric averaging overflow entry by entry. It retains ordinary arithmetic and avoids erasing subnormal entries through unconditional half-before-add arithmetic.
2. `:80–108` validates real, finite, zero-dimensional numeric scalar parameters, rejecting booleans including zero-dimensional boolean/object arrays. `spd_power` and geodesic `t` invoke it before computation. Integral real trace targets remain supported.
3. `:179–246` checks finite reconstructed outputs and numerical positive definiteness. Underflowed zero spectral weights are rejected. Logarithmic spectral scaling permits finite matrix entries even when a spectral weight exceeds float64 maximum. Scaled eigenanalysis supports logs/roots of finite SPD matrices whose largest eigenvalue exceeds float64 maximum.
4. `:256–266` gives exponential outputs the same finite/SPD checks. Symmetric indefinite exponential inputs remain valid; SPD is required of the output, not the input.
5. `:285–309,330–365` separates endpoint scale from shape when their maximum-entry scales differ by more than `1e150`. The algebra is correct: `G_t(sa*A0,sb*B0) = sa^(1-t) sb^t G_t(A0,B0)`; affine distance similarly adds the log scale ratio to logarithmic generalized eigenvalues. Internal congruences are symmetrized after validating external operands.
6. No eigenvalue clipping, regularization, ridge addition or projection of invalid matrices was found. Unit-scale Cholesky and resolvable positive eigenvalues are numerical domain requirements. These do not promise accurate calculations for arbitrarily ill-conditioned SPD matrices.

## Remaining blocking defect — P2

**Geodesic range handling depends on the representability of an intermediate matrix rather than the final result.** At `geometry.py:361–364`, the ordinary-ratio branch evaluates `spd_power(C,t)` before multiplying by the endpoint root. The scale-ratio threshold does not cover representable extrapolations that need cancellation of large logarithmic scales.

Reproductions against the freshly built and installed revision:

```python
I = np.eye(2)
spd_geodesic(1e200*I, 1e100*I, 4.)
# raises ValueError: SPD power result is not numerically representable as SPD
# correct result: 1e-200*I

spd_geodesic(1e-200*I, 1e-100*I, 4.)
# raises ValueError: SPD power result is not numerically representable
# correct result: 1e200*I
```

For scalar endpoints, `G_t(aI,bI) = exp((1-t)*log(a)+t*log(b))*I`. In the first example, `C=1e-100*I`, so `C**4` underflows; its final congruence would be representable. In the second, the intermediate power overflows. Both endpoints and both final results are well-conditioned SPD matrices. These are avoidable range failures, not ill-conditioning or invalid input. Extrapolation is supported by the finite-real-parameter contract and explicitly exercised in the new tests; those tests currently cover only unrepresentable extrapolations.

An independent grid used endpoint decimal exponents `[-308,-200,-100,0,100,200,308]` and `t=[-3,-1,0,.25,.5,1,2,4]`, retaining only expected result exponents in `[-300,300]`. Of 228 cases, eight raised incorrectly. All eight were extrapolations; no retained interpolation or endpoint case failed. Failures are recorded in the accompanying log. This is a remaining incompleteness in the revised range correction; it is not evidence that the earlier implementation handled these cases correctly.

Required correction: carry the scalar/log scale through the powered congruence and final reconstruction without requiring an unscaled intermediate power to be representable. Add tests for representable extrapolations in both directions and for endpoint reversal, while retaining rejection of genuinely nonrepresentable final outputs. Do not clip or regularize.

Additional observed edge case: `spd_geodesic(2*I,2*I,1e308)` raises despite the geodesic being constantly `2*I`; tiny computed deviations from identity are amplified by the exponent. This is further finite-parameter robustness evidence, not the primary acceptance blocker.

## Tests actually executed

The existing checkout was read only. A shared-object clone was made at `/tmp/robustcov-spd-review-git`; a detached worktree at the exact revised commit was created at `/tmp/robustcov-spd-review`. This isolates even worktree administration from the original repository. A separate virtual environment `/tmp/robustcov-spd-venv` used CPython 3.14.4, NumPy 2.5.5, SciPy 1.18.1, pytest 9.2.0, pybind11 3.1.0 and scikit-build-core 1.1.2. It inherited system site packages; numerical/test/build dependencies were installed into the temporary environment.

Built and installed using:

```bash
/tmp/robustcov-spd-venv/bin/python -m pip install --no-build-isolation --no-deps /tmp/robustcov-spd-review
```

The wheel built successfully, and importing `robustcov._robustcov_cpp` resolved to the new environment's compiled extension. Tests ran from outside the source checkout, against the installed package; the independent source script separately loaded the revised geometry file directly.

Final repository test run, with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2`:

```bash
/tmp/robustcov-spd-venv/bin/python -m pytest \
 /tmp/robustcov-spd-review/tests/test_geometry.py \
 /tmp/robustcov-spd-review/tests/test_geometry_range.py \
 /tmp/robustcov-spd-review/tests/test_monitoring.py \
 /tmp/robustcov-spd-review/tests/test_precision_geometry_monitoring_hardening.py \
 /tmp/robustcov-spd-review/tests/test_feature_geometry.py \
 /tmp/robustcov-spd-review/tests/test_rc_mcd.py \
 /tmp/robustcov-spd-review/tests/test_native_kernels.py \
 /tmp/robustcov-spd-review/tests/test_public_api_contract.py -q
```

**176 passed, 1 skipped, 0 failed (0.72 s).** The skip was `test_monitoring.py:255`, requiring absent Matplotlib. An earlier six-module run passed 157 with the same skip. The initial seven-module attempt stopped during collection because scikit-learn was missing; after installing it, the final run above completed. The entire repository suite, other Python/NumPy versions and other platforms were not tested.

Independent checks:

| Check | Result |
|---|---|
| `spd_power(1e-308*I,-1)` | finite `1e308*I` |
| `spd_power(1e-200*I,2)` | appropriate representability ValueError |
| `trace_normalize(I,np.array(True))` | appropriate ValueError |
| Extreme exp/root/log and scale-ratio tests supplied by revision | passed in repository suite |
| 420 ordinary spectral power comparisons (60 SPD matrices, dimensions 2/3/7, powers -2/-1/-.5/0/.5/1/2) | passed |
| 60 ordinary exp/log round trips, reversed geodesics and distance symmetry sets | passed |
| 240 valid-input comparisons with baseline geometry (eight functions, 30 SPD matrix pairs) | passed at rtol/atol `1e-12` |
| 64 independent invalid matrix/scalar rejection checks | passed |
| 228 scalar geodesic cases with representable expected results | 220 passed; 8 incorrect exceptions |
| Two new pytest regressions against installed package | **2 failed**, reproducing blocking defect |

`git diff --check 67c2a3a 2a17e5d` passed. The temporary source worktree remained clean after building.

## Other observation and scope limits

`log_euclidean_distance(np.eye(1),np.eye(2))` returns `0.0` by broadcasting mismatched logarithm shapes. Verified in both baseline and revised source. This is a pre-existing validation gap, not introduced by the corrective commit, and is separate from the geodesic range blocker.

The original accepted checkout was clean on initial/final status inspection. The main RobustCov checkout still reports uncommitted changes in `paper/paper.bib`, `paper/paper.md`, and `paper/release_readiness_audit.md`; no write operation targeted that checkout. No original branches/worktrees or book files were modified, and no commits, merges, pushes or releases were performed.

## Integration recommendation

**REVISION REQUIRED.** No acceptance integration commands are recommended at this stage. After correction, independently rerun the representable-extrapolation regressions and existing range/compatibility suite before accepting. A future integration must preserve the accepted FastMCD branch history and implementation.
