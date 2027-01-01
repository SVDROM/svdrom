# Changelog

## [1.0.1](https://github.com/SVDROM/svdrom/compare/v1.0.0...v1.0.1) (2027-01-01)


### Bug Fixes

* **dmd:** guard against zero time chunk size in _rechunk_along_columns ([cc61051](https://github.com/SVDROM/svdrom/commit/cc61051b02ec867bc143839ac9c25da68e8b68fa))
* **dmd:** guard against zero time chunk size in _rechunk_along_columns ([1fe3a59](https://github.com/SVDROM/svdrom/commit/1fe3a599fe8d5cdf52e0eea092cd71774c70b3e6))
* **svd:** reject complex input for randomized SVD and limit complex POD test to supported backends ([c8f4177](https://github.com/SVDROM/svdrom/commit/c8f417734ee2bfd51dbf289eee9a71ac567bfd4e))

## [1.0.0](https://github.com/SVDROM/svdrom/releases/tag/v1.0.0) (2026-09-05)

First stable release, with truncated SVD, proper orthogonal decomposition (POD),
optimized dynamic mode decomposition (DMD) with optional bagging, array
preprocessing, and utilities for weather and climate data.
