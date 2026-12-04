// Copyright 2026 RobustCov contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

// OpenMP threading predates the SIMD construct, introduced in OpenMP 4.0.
// In particular, MSVC /openmp advertises 200203 and supports threading but
// requires experimental flags for omp simd. Keep that mode on ordinary loops.
// Use the compiler feature date so supported GCC/Clang modes retain SIMD.
#if defined(_OPENMP) && _OPENMP >= 201307 && !defined(ROBUSTCOV_DISABLE_OPENMP_SIMD)
#define ROBUSTCOV_HAS_OPENMP_SIMD 1
#else
#define ROBUSTCOV_HAS_OPENMP_SIMD 0
#endif
