# Changelog

## [1.1.0](https://github.com/SVDROM/svdrom/compare/v1.0.0...v1.1.0) (2026-12-31)


### Features

* **pod:** add a covariance backend and use the Hermitian transpose to project onto complex modes ([#103](https://github.com/SVDROM/svdrom/pull/103))

### Performance

* Keep large DMD forecasts, SVD projections, and scaling lazy ([#133](https://github.com/SVDROM/svdrom/pull/133))

### Packaging

* Vendor PyDMD's BOPDMD to remove direct Git URL dependencies ([#88](https://github.com/SVDROM/svdrom/pull/88))
* **Breaking:** legacy OptDMD models must be refitted ([#88](https://github.com/SVDROM/svdrom/pull/88))

### Documentation

* Document how to load multiple netCDF files ([#82](https://github.com/SVDROM/svdrom/pull/82))

### Bug Fixes

* **dmd:** guard against zero time chunk size in `_rechunk_along_columns` ([#107](https://github.com/SVDROM/svdrom/pull/107))
* **svd:** reject complex input for randomized SVD ([#103](https://github.com/SVDROM/svdrom/pull/103))

## [1.0.0](https://github.com/SVDROM/svdrom/releases/tag/v1.0.0) (2026-09-05)

First stable release, with truncated SVD, proper orthogonal decomposition (POD),
optimized dynamic mode decomposition (DMD) with optional bagging, array
preprocessing, and utilities for weather and climate data.
