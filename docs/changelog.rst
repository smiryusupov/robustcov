Changelog
=========

0.3.0
-----

* Retains the accepted FastMCD exact-search optimization and SPD numerical
  corrections, with no change to the accepted statistical search contract.
* Preserves public stability tiers and compatibility aliases, and fixes the
  geometry dimension check and optional GPyTorch kernel broadcasting.
* Corrects source-distribution completeness and Windows runtime provenance.
  Windows validation is scoped to the release CI ``windows-latest`` x64
  runner and its CPython 3.12--3.14 interpreters.

0.3.0rc1 (release candidate)
----------------------------

Behaviour changes
~~~~~~~~~~~~~~~~~

* TylerShape and RegularizedTyler default to spatial-median centring. Restore
  mean centring with ``center_method="mean"`` on either estimator.
* FastMCD defaults to hybrid search with automatic Pison finite-sample
  correction where eligible. Restore previous search and calibration with
  ``search="legacy", reweight_calibration="asymptotic"``.

Added and fixed
~~~~~~~~~~~~~~~

* Public StudentTMaximumLikelihood, OGK and DDC classes.
* Stable tier: only the 17 canonical estimator interfaces exercised in
  Chapters 5--9 and R2; see :doc:`choosing_estimator`. Aliases and future
  workflows remain provisional; experimental classifications are unchanged.
* FastMCD raises an insufficient-rows diagnostic for n <= p.
* Release metadata and tests agree on 0.3.0rc1.

For full history, see the repository ``CHANGELOG.md``. At the time of this
release candidate, upstream release-evidence assets, external parity review,
and CI wheel validation remained outstanding.
