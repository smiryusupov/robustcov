Changelog
=========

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

For full history, see the repository ``CHANGELOG.md``. This candidate still
requires upstream release-evidence assets, external parity review and CI wheel
validation before publication.
