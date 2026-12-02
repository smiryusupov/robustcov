Choosing an estimator
=====================

Start from the financial quantity or ML endpoint, not an estimator ranking.
A fitted shape is not necessarily a covariance with an identified scale.
Estimate location and scale from training observations only; validate on later
returns or a held-out client sample. No single method wins in every regime.

.. list-table:: Finance and ML decision guide
   :header-rows: 1
   :widths: 26 34 40

   * - Situation
     - Candidate
     - Validation and caveats
   * - Bad whole-date prints or training records
     - FastMCD (hybrid), DetS/DetMM; OGK as a fast alternative
     - Calibrate distances independently; heavy-tailed credit features can mask injected bad rows. Filtering may remove informative extremes.
   * - Genuine heavy tails and crash days
     - TylerShape (shape), StudentTScatter (including df=3, alpha=0.1), RegularizedTyler for short windows; StudentTMaximumLikelihood for exact t likelihood
     - Validate realized portfolio risk, not just shape. Spatial median is Euclidean, not fully affine-equivariant. Crisis-regime variance persists. The t covariance is undefined for df <= 2.
   * - Bad cells or missing features
     - DDC for observed cell errors; CellMCD/CellRCov for scatter; column-median reference baseline
     - Conditional Gaussian EM (external labelled reference) can be better for missing-cell RMSE. DDC reconstruction can lower default AUC even on clean data; verify the downstream classifier. MNAR is not identified by imputation alone.
   * - Wide feature panel, short return window
     - MRCD, RegularizedTyler, StudentTScatter shrinkage; clean-data linear shrinkage reference
     - Validate realized GMV risk and conditional risk separately. Positive definiteness alone is insufficient. Sparse graph estimators are adapted methods.
   * - Spurious factors or anomaly monitor
     - Robust scatter eigenvectors, CellPCA, PrincipalComponentPursuit for sparse gross additive damage
     - Preserve factor and residual variance estimates as well as loadings. Validate held-out false alarms and anomaly sizes. PCP assumes low rank plus sparse errors; dense heavy tails differ.

Migration from the book snapshot
--------------------------------

The native angular solver skips exact zero-radius observations; with spatial
median centring, tied rows at the centre may contribute no directions.
Check effective directional coverage and convergence; finite output is no
existence guarantee.

Historical mean-centred Tyler is selected explicitly with ``center_method="mean"``.
For historical FastMCD search and calibration use ``search="legacy", reweight_calibration="asymptotic"``; for the
patched hybrid use ``search="improved", reweight_calibration=None`` (automatic
Pison calibration where eligible, asymptotic otherwise). Explicit ``n_jobs=1``
controls native threads; BLAS limits must also be set separately. The book's
original outputs use their recorded historical installs; do not silently refit.

Stable public classes
---------------------

Only canonical estimator interfaces exercised in the completed Chapters 5--9
or R2 studies are stable. The provenance registry supplies the canonical names;
for example, MRCD is canonical even though its Python implementation class has
a longer name. PCP is an alias of PrincipalComponentPursuit and is provisional.
Nested fits are included only when the book actually invokes them. All other
non-experimental exports, including aliases, utility and result classes and
future-chapter workflows, are provisional. Existing experimental interfaces
remain experimental. OGK and DDC are literature adaptations; external R parity
remains outstanding.

.. list-table:: Stable estimator evidence
   :header-rows: 1
   :widths: 38 62

   * - Canonical class
     - Completed chapter / R2 study
   * - ``CellMCD``
     - Ch5, Ch7
   * - ``CellPCA``
     - Ch7, Ch8 (nested in CellRCov), Ch9; C9
   * - ``CellRCov``
     - Ch7, Ch8
   * - ``DDC``
     - Ch7; C7
   * - ``DetMM``
     - Ch5, Ch6, Ch7
   * - ``DetS``
     - Ch5 (also DetMM initialization)
   * - ``FastMCD``
     - Ch5, Ch6, Ch7, Ch9; C5, F9, C9 (including score-space MCD)
   * - ``MRCD``
     - Ch8, Ch9; F8, F9
   * - ``OGK``
     - Ch5
   * - ``PrincipalComponentPursuit``
     - Ch9 (called through PCP alias)
   * - ``RegularizedCauchy``
     - Ch8 (nested scatter in RobustGraphicalLasso)
   * - ``RegularizedTyler``
     - Ch6, Ch8; F8
   * - ``RobustGraphicalLasso``
     - Ch8
   * - ``SGLASSO``
     - Ch8 (called through SpatialSignGraphicalLasso alias)
   * - ``StudentTMaximumLikelihood``
     - Ch6 (exact-t addenda)
   * - ``StudentTScatter``
     - Ch5, Ch6, Ch8; F6, F8
   * - ``TylerShape``
     - Ch5, Ch6, Ch9; F6

R2 study labels: F6 (crisis risk), F8 (short-window risk), F9 (factor risk),
C5 (bad credit records), C7 (credit feature repair), C9 (PCA monitoring).
Labelled external references and internal numerical kernels do not establish
stable public class contracts. The full machine-readable classification is
``robustcov/_public_api.json``.
