from __future__ import annotations

import dask
import dask.array as da
import numpy as np
import xarray as xr
from dask.utils import format_bytes

from svdrom._backend import get_xp, to_device, to_host
from svdrom.logger import setup_logger
from svdrom.preprocessing import StandardScaler
from svdrom.svd import TruncatedSVD

logger = setup_logger("POD", "pod.log")


class POD(TruncatedSVD):
    """Proper Orthogonal Decomposition (POD) of a spatio-temporal field.

    POD decomposes a spatio-temporal snapshot matrix X (space x time)
    into a set of orthonormal spatial modes, an energy (eigenvalue)
    associated with each mode, and time coefficients describing how
    each mode evolves in time:

        X'(x, t) ~= sum_j phi_j(x) * a_j(t)

    where X' is the (optionally mean-removed) fluctuating field, phi_j
    are the POD spatial modes, and a_j are the corresponding time
    coefficients. Internally this is computed via a truncated SVD or a
    spatial covariance eigendecomposition of X' (scaled by
    1/sqrt(n_snapshots) so that modal energy does not depend on the
    number of snapshots).

    Parameters
    ----------
    n_modes: int
        Number of POD modes to compute. Must be less than
        min(n_spatial_points, n_snapshots).
    svd_algorithm: str, {'tsqr', 'randomized', 'covariance'}, (default 'tsqr')
        SVD algorithm used as the backend. ``covariance`` decomposes the
        spatial covariance matrix as an alternative to TSQR for arrays with
        many more snapshots than spatial points. See `TruncatedSVD` for
        details on the other two algorithms. ``tsqr`` and ``covariance``
        support complex data; ``randomized`` does not and raises TypeError
        for complex input.
    compute_modes: bool, (default True)
        Whether to eagerly compute the POD spatial modes. If False,
        `modes` is returned as a lazy Dask collection until
        `compute_modes()` is called.
    compute_time_coeffs: bool, (default True)
        Whether to eagerly compute the POD time coefficients. If
        False, `time_coeffs` is returned as a lazy Dask collection
        until `compute_time_coeffs()` is called.
    compute_energy_ratio: bool, (default False)
        Whether to eagerly compute the ratio of total energy
        explained by each mode. If False, `explained_energy_ratio`
        is returned as a lazy Dask collection until
        `compute_energy_ratio()` is called.
    rechunk: bool, (default False)
        If using the 'randomized' algorithm, whether to rechunk the
        input array to ensure a single chunk along the smallest
        dimension. See `TruncatedSVD` for more details.
    remove_mean: bool, (default True)
        Whether to remove the temporal mean from the input array
        before computing the POD modes. The mean is stored and
        added back automatically in `reconstruct()`, and subtracted
        automatically in `transform()`.
    time_dimension: str, (default 'time')
        Name of the dimension in the input array that represents
        time. The input array is transposed automatically if this
        dimension is not already along the columns.

    Attributes
    ----------
    modes: xr.DataArray or None
        POD spatial modes, shape (n_spatial_points, n_modes).
    time_coeffs: xr.DataArray or None
        Time coefficients, shape (n_modes, n_snapshots).
    energy: np.ndarray or None
        Energy (variance) explained by each POD mode.
    explained_energy_ratio: np.ndarray or da.Array or None
        Ratio of total energy explained by each POD mode, i.e.
        `s_i**2 / ||F||_F**2` with `F` the preprocessed snapshot matrix.
    """

    def __init__(
        self,
        n_modes: int,
        svd_algorithm: str = "tsqr",
        compute_modes: bool = True,
        compute_time_coeffs: bool = True,
        compute_energy_ratio: bool = False,
        rechunk: bool = False,
        remove_mean: bool = True,
        time_dimension: str = "time",
    ):
        super().__init__(
            n_components=n_modes,
            algorithm=svd_algorithm,
            compute_u=compute_modes,
            compute_v=compute_time_coeffs,
            compute_var_ratio=compute_energy_ratio,
            rechunk=rechunk,
        )

        self._time_coeffs: xr.DataArray | None = None
        self._remove_mean: bool = remove_mean
        self._time_dim: str = time_dimension
        self._mean: xr.DataArray | None = None
        self._scale_factor: float | None = None

    @property
    def modes(self) -> xr.DataArray | None:
        """POD (spatial) modes (read-only)."""
        return self._u

    @property
    def time_coeffs(self) -> xr.DataArray | None:
        """Time coefficients (read-only)."""
        return self._time_coeffs

    @property
    def energy(self) -> np.ndarray | None:
        """Energy (variance) explained by each POD mode (read-only)."""
        if self._s is not None:
            return self._s**2
        return None

    @property
    def explained_energy_ratio(self) -> np.ndarray | da.Array | None:
        """Ratio of total energy explained by each POD mode (read-only).

        Defined as ``s_i**2 / ||F||_F**2``, where ``F`` is the preprocessed
        snapshot matrix. The ratios of the retained modes sum to less than
        one whenever fewer modes than the rank of ``F`` are computed.
        """
        return self._explained_var_ratio

    def _compute_explained_var_ratio(
        self,
        X_da: da.Array,
        _u: da.Array,
        s: da.Array,
    ) -> da.Array:
        """Build the lazy graph for the modal energy fractions,
        ``s_i**2 / ||F||_F**2``.

        This replaces the scikit-learn style variance ratio of
        `TruncatedSVD`, which subtracts a mean along the first axis. For POD
        that axis is space, so the spatial mean would be removed from the
        reported fractions, which is not part of the POD energy definition
        and can even invert the ranking of the modes.
        """
        total_energy = (da.absolute(X_da) ** 2).sum()
        return s**2 / total_energy

    def _preprocess_array(self, X: xr.DataArray) -> xr.DataArray:
        """Transpose the array if the user-specified time dimension
        is not along the columns. Remove the temporal average if
        requested by the user. Also scale by the square root of the number
        of snapshots, so that modal energy is independent of the number
        of snapshots.
        """
        if X.dims.index(self._time_dim) != 1:
            X = X.T
        if self._remove_mean:
            scaler = StandardScaler()
            scaled = scaler._scale(X, dim=self._time_dim)
            assert isinstance(scaled, xr.DataArray), "Expected DataArray after scaling."
            X = scaled
            self._mean = scaler._mean
        else:
            X = to_device(X)
        n_snapshots = X.sizes[self._time_dim]
        self._scale_factor = n_snapshots**0.5
        return X / self._scale_factor

    def _fit_covariance(self, X: xr.DataArray) -> None:
        """Fit spatial modes from a small covariance matrix computed by blocks."""
        self._check_array(X)
        values = X.data
        xp = get_xp()
        accumulation_dtype = np.result_type(values.dtype, np.float64)
        precise_values = values.astype(accumulation_dtype)
        covariance = (precise_values @ precise_values.conj().T).compute()
        eigenvalues, eigenvectors = xp.linalg.eigh(covariance)
        order = xp.argsort(eigenvalues)[::-1][: self._n_components]
        eigenvalues = xp.maximum(eigenvalues[order], 0)
        modes = to_host(eigenvectors[:, order])
        singular_values = to_host(xp.sqrt(eigenvalues))

        total_energy = float(xp.trace(covariance).real)
        if total_energy <= 0:
            msg = "POD covariance has zero total energy."
            raise ValueError(msg)

        safe_values = np.where(singular_values > 0, singular_values, np.inf)
        modes_lazy = da.from_array(modes)
        output_dtype = np.result_type(values.dtype, np.float32)
        temporal_vectors = (
            (to_device(modes_lazy).conj().T @ precise_values)
            / to_device(safe_values[:, None], lazy=True)
        ).astype(output_dtype)

        mode_values = modes if self._compute_u else modes_lazy
        self._u = self._singular_vectors_to_dataarray(mode_values, X, kind="u")
        self._s = singular_values
        self._v = self._singular_vectors_to_dataarray(
            to_host(temporal_vectors), X, kind="v"
        )
        ratios = to_host(eigenvalues / total_energy)
        self._explained_var_ratio = (
            ratios if self._compute_var_ratio else da.from_array(ratios)
        )

    def fit(
        self,
        X: xr.DataArray,
        **kwargs,
    ) -> POD:
        """Fit the POD model to the input array.

        Parameters
        ----------
        X: xr.DataArray, shape (n_spatial_points, n_snapshots)
            The input array to fit the POD model on. The array must
            be Dask-backed.
        **kwargs:
            Additional keyword arguments to pass to the randomized
            SVD algorithm used as a backend for the POD computation.
            See dask.array.linalg.svd_compressed for more details.
            CuPy defaults to ``compute=True`` to limit peak GPU memory during
            randomized SVD. Reduced intermediates are computed during fitting.
            For deferred outputs, the compression basis is cached in host memory.
            An explicit ``compute=False`` disables staging.
            The covariance algorithm accepts no additional arguments.
        """
        if self._time_dim not in X.dims:
            msg = (
                f"Specified time dimension '{self._time_dim}' "
                "is not a dimension of the input array."
            )
            raise ValueError(msg)

        n_snapshots = X.sizes[self._time_dim]
        space_dim = next(d for d in X.dims if d != self._time_dim)
        n_spatial_points = X.sizes[space_dim]
        max_components = min(n_spatial_points, n_snapshots)
        if self._n_components >= max_components:
            msg = (
                "n_modes must be less than min(n_spatial_points, "
                f"n_snapshots). Got n_modes: {self.n_components}, "
                f"n_spatial_points: {n_spatial_points}, n_snapshots: {n_snapshots}."
            )
            logger.error(msg)
            raise ValueError(msg)

        if self._algorithm == "covariance":
            if kwargs:
                msg = "Covariance POD does not accept SVD keyword arguments."
                raise TypeError(msg)
            xp = get_xp()
            if xp is not np:
                dtype = np.result_type(X.dtype, np.float64)
                covariance_bytes = n_spatial_points**2 * dtype.itemsize
                _, device_capacity = xp.cuda.runtime.memGetInfo()
                if covariance_bytes > device_capacity:
                    msg = (
                        f"The spatial covariance matrix alone requires "
                        f"{format_bytes(covariance_bytes)}, exceeding GPU capacity "
                        f"({format_bytes(device_capacity)}). Use randomized POD."
                    )
                    raise MemoryError(msg)

        X = self._preprocess_array(X)
        if self._algorithm == "covariance":
            self._fit_covariance(X)
        else:
            super().fit(X, **kwargs)
        assert isinstance(self._s, np.ndarray)
        assert isinstance(self._v, xr.DataArray)
        coefficients = self._s.reshape(-1, 1) * self._v.data
        if self._algorithm == "covariance":
            # Cast before evaluation: float64 singular values otherwise
            # promote the entire temporal coefficient array back to float64.
            output_dtype = np.result_type(X.dtype, np.float32)
            coefficients = coefficients.astype(output_dtype)
            if self._compute_v:
                temporal_vectors, coefficients = dask.compute(
                    self._v.data, coefficients
                )
                self._v = self._v.copy(data=temporal_vectors)
        self._time_coeffs = xr.DataArray(
            coefficients,
            dims=self._v.dims,
            coords=self._v.coords,
            attrs=self._v.attrs,
        )
        return self

    def compute_modes(self) -> None:
        """Compute the POD spatial modes if they are
        still a lazy Dask collection.
        """
        msg = "Computing POD spatial modes..."
        logger.info(msg)
        super().compute_u()
        msg = "Done."
        logger.info(msg)

    def compute_energy_ratio(self) -> None:
        """Compute the ratio of captured total energy if it is
        still a lazy Dask collection.
        """
        msg = "Computing the energy ratio..."
        logger.info(msg)
        super().compute_var_ratio()
        msg = "Done."
        logger.info(msg)

    def compute_time_coeffs(self) -> None:
        """Compute the POD time coefficients if they are still a
        lazy Dask collection.
        """
        self._check_is_fitted(["_time_coeffs"])
        assert self._time_coeffs is not None
        msg = "Computing the POD time coefficients..."
        logger.info(msg)
        self._time_coeffs = self._time_coeffs.compute()
        msg = "Done."
        logger.info(msg)

    def extended_pod(
        self,
        C: xr.DataArray,
        remove_mean: bool = True,
        compute: bool = True,
    ) -> xr.DataArray:
        """Compute the extended POD modes as proposed by Boree (2003).

        Extended POD finds the correlation between the pre-computed POD
        modes (e.g. from velocity fields) and another quantity measured
        simultaneously in time, such as temperature or pressure.

        The extended POD modes are given by:

            chi_j = (1 / (lambda_j * N)) * sum_i(a_ij * c_i')

        where N is the number of snapshots, lambda_j is the energy of
        the j-th POD mode, a_ij = phi_j . X'(t_i) are the (unscaled)
        time coefficients of the j-th POD mode (i.e. the projection of
        the fluctuating snapshot of the primary field X onto mode phi_j),
        and c_i' is the fluctuating part of the simultaneously measured
        quantity C.

        Unlike the POD spatial modes, the extended POD modes are not
        unit-norm. Their norm quantifies the spatial energy in C' that
        is linearly correlated with mode j, and can be used to define a
        scalar correlation coefficient (Boree, 2003).
        Selected zero-energy modes return zero extended modes.

        Note: the stored `time_coeffs` attribute equals a_ij / sqrt(N),
        so the formula as implemented becomes:

            chi_j = (1 / (lambda_j * sqrt(N))) * sum_i(a_ij_stored * c_i')

        Parameters
        ----------
        C : xr.DataArray
            The simultaneously measured spatio-temporal field. Must have
            the same time dimension (with matching size) as the array on
            which POD was fitted, but may have a different spatial
            dimension (different number of spatial points). Must be
            Dask-backed.
        remove_mean : bool, default True
            Whether to remove the temporal mean from C before computing
            the extended POD modes. Set to False if C is already a
            fluctuating quantity.
        compute : bool, default True
            If True, eagerly compute and return a NumPy-backed DataArray.
            If False, return a lazy Dask-backed DataArray.

        Returns
        -------
        xr.DataArray
            The extended POD modes with shape (n_space_C, n_modes),
            returned in the same format as the POD spatial modes.
        """
        self._check_is_fitted(["_time_coeffs", "_s", "_scale_factor"])
        assert self._time_coeffs is not None
        assert self._s is not None
        assert self._scale_factor is not None

        if self._time_dim not in C.dims:
            msg = (
                f"Specified time dimension '{self._time_dim}' "
                "is not a dimension of the input array."
            )
            raise ValueError(msg)

        if C.dims.index(self._time_dim) != 1:
            C = C.T

        n_snapshots = C.sizes[self._time_dim]
        expected_n_snapshots = self._time_coeffs.sizes[self._time_dim]
        if n_snapshots != expected_n_snapshots:
            msg = (
                f"Number of snapshots in input array ({n_snapshots}) does not "
                f"match the number used during fit ({expected_n_snapshots})."
            )
            raise ValueError(msg)

        # Check that the time coordinates match (simultaneous measurement)
        if self._time_dim in C.coords and self._time_dim in self._time_coeffs.coords:
            c_time_coords = C.coords[self._time_dim].values
            fit_time_coords = self._time_coeffs.coords[self._time_dim].values
            if not np.array_equal(c_time_coords, fit_time_coords):
                msg = (
                    "Time coordinates of the input array do not match "
                    "those of the training data. Extended POD requires "
                    "the fields to be measured simultaneously."
                )
                raise ValueError(msg)

        C = to_device(C, lazy=not compute)
        C_prime = C - C.mean(dim=self._time_dim) if remove_mean else C

        energy_denominator = self._s**2
        energy_denominator[energy_denominator == 0] = np.inf
        coefficients = self._time_coeffs
        if isinstance(C_prime.data, da.Array) and not isinstance(
            coefficients.data, da.Array
        ):
            coefficients = coefficients.chunk("auto")
        chi = (C_prime @ to_device(coefficients).T) / (
            self._scale_factor
            * to_device(energy_denominator, lazy=isinstance(C_prime.data, da.Array))
        )
        chi = to_host(chi)

        space_dim = next(d for d in C.dims if d != self._time_dim)
        chi = xr.DataArray(
            chi.data,
            dims=[space_dim, "components"],
            coords={
                space_dim: C.coords[space_dim],
                "components": np.arange(self._n_components),
            },
        )

        if compute:
            chi = chi.compute()

        return chi

    def transform(self, X: xr.DataArray, compute: bool = True) -> xr.DataArray:
        """Transform the input array by projecting onto the computed POD modes.

        The same preprocessing applied during fit() (mean removal and
        scaling) is automatically applied to the input array before
        projection. The input array is automatically transposed if
        needed to ensure the time dimension is along the columns.

        Parameters
        ----------
        X: xr.DataArray, shape (n_space, n_snapshots) or (n_snapshots, n_space)
            The array to be transformed. Must have the same spatial
            dimension (number of spatial points) as the original array
            on which POD was fitted. Do not remove the mean from the
            array before calling this method, as the mean of the training
            data will be subtracted automatically.
        compute: bool, default True
            If True, eagerly compute and return a NumPy-backed DataArray.
            If False, return a lazy Dask-backed DataArray without triggering
            computation.

        Returns
        -------
        xr.DataArray: The temporal coefficients resulting from projecting
        the input array onto the pre-computed POD modes. Shape is
        (n_modes, n_snapshots).
        """
        self._check_is_fitted(["_u"])
        assert self._u is not None  # needed for mypy checks

        X = to_device(X, lazy=not compute)
        # Apply same preprocessing as during fit()
        if X.dims.index(self._time_dim) != 1:
            X = X.T
        if self._remove_mean:
            self._check_is_fitted(["_mean"])
            assert self._mean is not None  # needed for mypy checks
            X = X - to_device(self._mean, lazy=isinstance(X.data, da.Array))
        assert self._scale_factor is not None
        X = X / self._scale_factor

        # Project onto POD modes (proper POD projection)
        # Use the Hermitian transpose so complex projections match fit().
        modes = self._u
        if (not compute or isinstance(X.data, da.Array)) and not isinstance(
            modes.data, da.Array
        ):
            modes = modes.chunk("auto")
        result = to_host(to_device(modes).conj().T @ X)
        return result.compute() if compute else result

    def reconstruct(
        self,
        snapshot: slice | int | str | None = None,
        snapshot_dim: str | None = None,
        memory_limit_bytes: float = 1e9,
    ) -> xr.DataArray:
        """Reconstruct one, many, or all snapshots from the truncated POD
        decomposition.

        The reconstruction is delegated to `TruncatedSVD.reconstruct` and
        the POD preprocessing is then undone: the result is rescaled by
        the square root of the number of snapshots and, when `remove_mean`
        was True, the stored temporal mean is added back.

        Parameters
        ----------
        snapshot: slice | int | str | None, (default None)
            - ``None``: reconstructs the entire dataset on which the POD
              was fitted.
            - ``int``: reconstructs a single snapshot by positional index.
            - ``str``: reconstructs all snapshots whose coordinate label
              matches.
            - ``slice``: reconstructs a range along ``snapshot_dim``. Slices
              with integer (or ``None``) bounds are treated as positional
              index slices; slices with string bounds are treated as
              coordinate-label slices.
        snapshot_dim: str | None, (default None)
            The dimension along which snapshots are indexed. If ``None``,
            the model's ``time_dimension`` is used.
        memory_limit_bytes: float, (default 1e9)
            The memory threshold that decides whether to compute the
            reconstruction eagerly with NumPy or lazily with Dask. See
            `TruncatedSVD.reconstruct` for details.

        Returns
        -------
        xr.DataArray: The reconstructed data. NumPy-backed or Dask-backed
            depending on ``memory_limit_bytes``.
        """
        if snapshot_dim is None:
            snapshot_dim = self._time_dim
        result = super().reconstruct(snapshot, snapshot_dim, memory_limit_bytes)
        # undo pre-processing
        assert self._scale_factor is not None
        result = result * self._scale_factor
        if self._remove_mean:
            assert self._mean is not None
            result = result + self._mean
        return result
