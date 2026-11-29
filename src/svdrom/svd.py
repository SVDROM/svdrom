from __future__ import annotations

import dask
import dask.array as da
import numpy as np
import xarray as xr
from dask.array.utils import svd_flip
from dask.base import wait
from dask.utils import parse_bytes

import svdrom.config as config
from svdrom._backend import to_device, to_host
from svdrom.logger import setup_logger
from svdrom.svdrom_base import DecompositionModel

logger = setup_logger("SVD", "svd.log")


def _staged_svd_with_host_basis(
    values: da.Array,
    rank: int,
    *,
    iterator: str = "power",
    n_power_iter: int = 0,
    n_oversamples: int = 10,
    seed: object = None,
    coerce_signs: bool = True,
) -> tuple[da.Array, da.Array, da.Array]:
    """Build deferred factors using Dask's compression basis cached on the host."""
    basis = da.linalg.compression_matrix(
        values,
        rank,
        iterator=iterator,
        n_power_iter=n_power_iter,
        n_oversamples=n_oversamples,
        seed=seed,
        compute=True,
    )
    # Store the reduced basis chunk by chunk before building the factor graphs.
    # Their later GPU computations can upload these host chunks again as needed.
    host_basis = to_host(basis).persist()
    wait(host_basis)
    device_basis = to_device(host_basis)
    v, s, small_u_t = da.linalg.svd((device_basis @ values).T, coerce_signs=False)
    u = device_basis.T @ small_u_t[:rank].T
    v = v[:, :rank].T
    if coerce_signs:
        u, v = svd_flip(u, v)
    return u, s[:rank], v


class TruncatedSVD(DecompositionModel):
    def __init__(
        self,
        n_components: int,
        algorithm: str = "tsqr",
        compute_u: bool = True,
        compute_v: bool = True,
        compute_var_ratio: bool = False,
        rechunk: bool = False,
    ):
        """Linear dimensionality reduction using truncated
        Singular Value Decomposition (SVD).

        This class follows heavily the design of
        `dask_ml.decomposition.TruncatedSVD`, but it has been
        modified to work with Dask-backed Xarray DataArrays.

        Parameters
        ----------
        n_components: int
            Number of SVD components to keep. Must be less than the
            maximum theoretical rank of the input array, i.e.
            min(n_samples, n_features).
        algorithm: str, {'tsqr', 'randomized'}, (default 'tsqr')
            SVD algorithm to use. 'tsqr' only supports chunking
            along one dimension (i.e. the array should be tall-and-skinny
            or short-and-fat), while 'randomized' supports chunking
            in both dimensions. 'tsqr' is more precise, but it is slower
            and struggles to operate on very large arrays. 'randomized' is
            less precise but is much faster and can more easily operate on
            very large arrays. 'tsqr' supports complex data; 'randomized'
            does not and raises TypeError for complex input. See the Notes
            section for more.
        compute_u: bool, (default True)
            Whether to eagerly compute the left singular vectors, `u`. If
            set to False, the computational graph for `u` is built but not
            computed and `u` is returned as a lazy Dask collection.
        compute_v: bool, (default True)
            Whether to eagerly compute the right singular vectors, `v`. If
            set to False, the computational graph for `v` is built but not
            computed and `v` is returned as a lazy Dask collection.
        compute_var_ratio: bool, (default False)
            Whether to eagerly compute the ratio of explained variance by
            each SVD component. If False, the computational graph is built
            but not computed and is returned as a lazy Dask collection.
        rechunk: bool, (default False)
            If using the 'randomized' algorithm, whether to rechunk the input
            array to ensure a single chunk along the smallest dimension.
            Rechunking will always be performed when using the 'tsqr' algorithm
            if the input array requires it, regardless of this parameter.

        Attributes
        ----------
        u: xr.DataArray, shape (n_samples, n_components)
            The left singular vectors. If `compute_u=True`,
            the xarray object is numpy-backed, otherwise it's
            dask-backed.
        s: np.ndarray, shape (n_components,)
            The singular vectors.
        v: xr.DataArray, shape (n_components, n_features)
            The right singular vectors. If `compute_v=True`,
            the xarray object is numpy-backed, otherwise it's
            dask-backed.
        explained_var_ratio: np.ndarray | da.Array, shape (n_components,)
            The ratio of explained variance by each SVD component.
            If `compute_var_ratio=True` returned as a numpy array,
            otherwise returned as a dask array.
        n_components: int
            The number of SVD components requested.
        algorithm: str
            The SVD algorithm requested.

        Notes
        -----
        The 'tsqr' algorithm is implemented via Dask's `dask.array.linalg.svd`
        function. The 'randomized' algorithm is implemented via Dask's
        `dask.array.linalg.svd_compressed` function.
        """
        super().__init__(n_components=n_components)  # Inherit from baseclass

        self._algorithm = algorithm
        self._compute_u = compute_u
        self._compute_v = compute_v
        self._compute_var_ratio = compute_var_ratio
        self._rechunk = rechunk
        self._u: xr.DataArray | None = None
        self._s: np.ndarray | None = None
        self._v: xr.DataArray | None = None
        self._explained_var_ratio: np.ndarray | da.Array | None = None

    @property
    def n_components(self) -> int:
        """Number of SVD components (read-only)."""
        return self._n_components

    @property
    def s(self):
        """Singular values (read-only)."""
        return self._s

    @property
    def u(self):
        """Left singular vectors (read-only)."""
        return self._u

    @property
    def v(self):
        """Right singular vectors (read-only)."""
        return self._v

    @property
    def explained_var_ratio(self):
        """Ratio of explained variance (read-only)."""
        return self._explained_var_ratio

    @property
    def algorithm(self):
        """SVD algorithm to use (read-only)."""
        return self._algorithm

    def _rechunk_array(self, X: da.Array) -> da.Array:
        """Rechunks the input array to ensure optimal chunk sizes
        for SVD computation based on array shape. Dask's `svd()` algorithm
        can only handle chunking in one direction, whereas the `svd_compressed()`
        algorithm can handle chunking in both directions.
        """
        nb = X.numblocks
        msg = (
            "Will rechunk the array before fitting the SVD. "
            "This will add some overhead."
        )
        nr, nc = X.shape
        if nr > nc and nb[1] > 1:
            msg = "The input array is considered tall-and-skinny. " + msg
            logger.info(msg)
            return X.rechunk({0: "auto", 1: -1})  # -1 means "all in one chunk"
        if nr < nc and nb[0] > 1:
            msg = "The input array is considered short-and-fat. " + msg
            logger.info(msg)
            return X.rechunk({0: -1, 1: "auto"})
        if nr == nc and not (nb[0] == 1 or nb[1] == 1):
            msg = "The input array is square. " + msg
            logger.info(msg)
            return X.rechunk({0: "auto", 1: -1})
        return X

    def _check_array(self, X: xr.DataArray):
        """Checks if the input array is valid for SVD computation."""
        if self._algorithm == "randomized" and X.dtype.kind == "c":
            msg = (
                "Randomized SVD does not support complex data. "
                "Use 'tsqr' instead, or 'covariance' for POD."
            )
            raise TypeError(msg)
        if X.ndim != 2:
            msg = (
                "The input array must be 2-dimensional. "
                f"Got a {X.ndim}-dimensional array."
            )
            logger.error(msg)
            raise ValueError(msg)
        max_rank = min(X.shape[0], X.shape[1])
        if self._n_components >= max_rank:
            msg = (
                "n_components must be less than the maximum theoretical rank "
                "of the input array, min(n_samples, n_features). "
                f"Got n_components: {self.n_components}, n_samples: {X.shape[0]}, "
                f"n_features: {X.shape[1]}."
            )
            logger.error(msg)
            raise ValueError(msg)
        if not isinstance(X.data, da.Array):
            msg = (
                f"The {self.__class__.__name__} class only supports Dask-backed "
                f"Xarray DataArrays. Got {type(X.data)} instead."
            )
            logger.error(msg)
            raise TypeError(msg)

    def _singular_vectors_to_dataarray(
        self, singular_vectors: np.ndarray, X: xr.DataArray, kind: str
    ) -> xr.DataArray:
        """Transform the singular vectors into a Xarray DataArray following
        the dimensions and coordinates of the DataArray on which SVD was
        performed.

        Parameters
        ----------
        singular_vectors: np.ndarray
            The singular vectors to transform into a DataArray.
        X: xr.DataArray
            The DataArray on which SVD was performed.
        kind: str, {'u', 'v'}
            Whether the input singular vectors are the left (`'u'`) or
            right (`'v'`) singular vectors. This is passed explicitly by
            the caller, which already knows, rather than being inferred
            from the shape of the input array.
        """
        old_dims = list(X.dims)
        if kind == "u":
            # this corresponds to `u`: replace second dimension (e.g. 'time')
            new_dims = [old_dims[0], "components"]
            coords = {k: v for k, v in X.coords.items() if k != old_dims[1]}
            coords["components"] = np.arange(singular_vectors.shape[1])
            name = "svd_u"
            attrs = None
        elif kind == "v":
            # this corresponds to `v`: replace first dimension (e.g. 'samples')
            new_dims = ["components", old_dims[1]]
            coords = {old_dims[1]: X.coords[old_dims[1]]}
            coords["components"] = np.arange(singular_vectors.shape[0])
            name = "svd_v"
            attrs = (
                {
                    config.get("hankel_time_mapping_attr"): X.attrs[
                        config.get("hankel_time_mapping_attr")
                    ]
                }
                if config.get("hankel_time_mapping_attr") in X.attrs
                else None
            )
        else:
            msg = f"Invalid value for 'kind': {kind!r}. Must be either 'u' or 'v'."
            logger.error(msg)
            raise ValueError(msg)
        return xr.DataArray(
            singular_vectors,
            dims=new_dims,
            coords=coords,
            name=name,
            attrs=attrs,
        )

    def _compute_explained_var_ratio(
        self,
        X_da: da.Array,
        u: da.Array,
        s: da.Array,
    ) -> da.Array:
        """Build the lazy graph for the ratio of explained variance by each
        component, following scikit-learn's `(n_samples, n_features)`
        convention: the variance of each transformed component over the
        samples, divided by the total variance of the features.

        Subclasses that use a different orientation or a different notion of
        explained variance can override this method. The returned collection
        is evaluated together with the other SVD results in `fit`.

        Parameters
        ----------
        X_da: da.Array, shape (n_samples, n_features)
            The (possibly rechunked) array the SVD was computed on.
        u: da.Array, shape (n_samples, n_components)
            The truncated left singular vectors.
        s: da.Array, shape (n_components,)
            The truncated singular values.
        """
        X_da_transformed = u * s
        explained_var = X_da_transformed.var(axis=0)
        full_var = X_da.var(axis=0).sum()
        return explained_var / full_var

    def fit(
        self,
        X: xr.DataArray,
        **kwargs,
    ) -> TruncatedSVD:
        """Fit the SVD model to the input array.

        Parameters
        ----------
        X: (xarray.DataArray), shape (n_samples, n_features)
            The input array to fit the SVD model on.
        **kwargs:
            Additional keyword arguments to pass to the
            randomized SVD algorithm. See
            `dask.array.linalg.svd_compressed` for more details.
            On CuPy, ``compute=True`` by default stages the randomized SVD to
            reduce peak device memory during fitting. It computes reduced
            intermediates eagerly. If any output is deferred, the compression
            basis is stored in host memory and uploaded by chunk on demand.
            The final outputs still follow the constructor's compute flags.
            Pass ``compute=False`` to use a single Dask graph when it fits.
        """
        if self._algorithm not in ["tsqr", "randomized"]:
            msg = (
                f"Unsupported algorithm: {self._algorithm}. "
                "Supported algorithms are 'tsqr' and 'randomized'."
            )
            logger.error(msg)
            raise ValueError(msg)

        self._check_array(X)
        X_da = to_device(X.data)

        if self._algorithm == "tsqr":
            msg = "Will use TSQR algorithm."
            logger.info(msg)
            X_da = self._rechunk_array(X_da)
            u, s, v = da.linalg.svd(X_da)  # employs tsqr internally
            u = u[:, : self._n_components]
            s = s[: self._n_components]
            v = v[: self._n_components]
        else:
            msg = "Will use randomized algorithm."
            logger.info(msg)
            X_da = self._rechunk_array(X_da) if self._rechunk else X_da
            gpu = config.get("array_backend") == "cupy"
            deferred = not (
                self._compute_u and self._compute_v and self._compute_var_ratio
            )
            if gpu and kwargs.setdefault("compute", True) and deferred:
                kwargs.pop("compute")
                u, s, v = _staged_svd_with_host_basis(
                    X_da, self._n_components, **kwargs
                )
            else:
                u, s, v = da.linalg.svd_compressed(X_da, self._n_components, **kwargs)

        explained_var_ratio = self._compute_explained_var_ratio(X_da, u, s)

        # Download each final block before Dask gathers it, including deferred
        # results. Internal decomposition tasks continue to execute on the GPU.
        u, s, v = to_host(u), to_host(s), to_host(v)
        explained_var_ratio = to_host(explained_var_ratio)

        results = []
        results.append(s)

        if self._compute_u:
            results.append(u)
        if self._compute_v:
            results.append(v)
        if self._compute_var_ratio:
            results.append(explained_var_ratio)

        # compute all Dask collections at once
        msg = "Computing SVD results..."
        logger.info(msg)
        computed = dask.compute(*results)
        msg = "Done."
        logger.info(msg)

        s = computed[0]
        idx = 1
        if self._compute_u:
            u = computed[idx]
            idx += 1
        if self._compute_v:
            v = computed[idx]
            idx += 1
        if self._compute_var_ratio:
            explained_var_ratio = computed[idx]
        self._u = self._singular_vectors_to_dataarray(u, X, kind="u")
        self._s = s
        self._v = self._singular_vectors_to_dataarray(v, X, kind="v")
        self._explained_var_ratio = explained_var_ratio

        return self

    def compute_u(self) -> None:
        """Compute left singular vectors if they are
        still a lazy Dask collection.
        """
        self._check_is_fitted(["_u"])
        assert self._u is not None  # needed for mypy check
        msg = "Computing left singular vectors..."
        logger.info(msg)
        self._u = self._u.compute()
        msg = "Done."
        logger.info(msg)

    def compute_v(self) -> None:
        """Compute right singular vectors if they are
        still a lazy Dask collection.
        """
        self._check_is_fitted(["_v"])
        assert self._v is not None  # needed for mypy check
        msg = "Computing right singular vectors..."
        logger.info(msg)
        self._v = self._v.compute()
        msg = "Done."
        logger.info(msg)

    def compute_var_ratio(self) -> None:
        """Compute the ratio of explained variance if it is
        still a lazy Dask collection.
        """
        self._check_is_fitted(["_explained_var_ratio"])
        msg = "Computing explained variance ratio..."
        logger.info(msg)
        if isinstance(self._explained_var_ratio, da.Array):
            self._explained_var_ratio = self._explained_var_ratio.compute()
        msg = "Done."
        logger.info(msg)

    def transform(self, X: xr.DataArray) -> xr.DataArray:
        """Transform the input array using the computed right singular vectors.

        Parameters
        ----------
        X: (xarray.DataArray), shape (n_samples, n_features)
            the array to be transformed, which must have the same
            number of features as the original array on which SVD was fitted.

        Returns
        -------
        xarray.DataArray: the transformed array.
        """

        if not isinstance(self._v, xr.DataArray):
            msg = (
                "Computed right singular vectors are "
                "required in order to call transform()."
            )
            logger.error(msg)
            raise ValueError(msg)
        X_da = to_device(X.data)
        try:
            msg = "Computing transformation..."
            logger.info(msg)
            vectors = to_device(self._v.data, lazy=isinstance(X_da, da.Array))
            X_da_transformed = X_da.dot(vectors.T)
            X_da_transformed = to_host(X_da_transformed).compute()
            msg = "Done."
            logger.info(msg)
        except ValueError as e:
            msg = (
                "Cannot transform the input array with the computed right "
                "singular vectors. Ensure that the input array has the same "
                "number of features as the original array on which SVD was fitted."
            )
            logger.exception(msg)
            raise ValueError(msg) from e
        return self._singular_vectors_to_dataarray(X_da_transformed, X, kind="u")

    @staticmethod
    def _is_index_slice(s: slice) -> bool:
        """Classify a slice as index-based (integer bounds) or label-based
        (string bounds). ``None`` bounds are compatible with either.
        """
        start, stop = s.start, s.stop
        # ``None`` bounds count as int-compatible, so ``slice(None, None)``
        # is classified as index-based and resolved via ``isel`` (a no-op
        # that selects everything), matching the ``snapshot=None`` path.
        start_int = start is None or isinstance(start, int)
        stop_int = stop is None or isinstance(stop, int)
        if start_int and stop_int:
            return True
        start_str = start is None or isinstance(start, str)
        stop_str = stop is None or isinstance(stop, str)
        if start_str and stop_str:
            return False
        msg = "Slice bounds must be all int (or None) or all str (or None)."
        logger.error(msg)
        raise TypeError(msg)

    def _select_snapshot(
        self,
        array: xr.DataArray,
        snapshot: object,
        snapshot_dim: str,
    ) -> xr.DataArray:
        """Subset ``array`` along ``snapshot_dim`` based on the type of
        ``snapshot``. ``None`` returns ``array`` unchanged; integers and
        integer-bounded slices use positional indexing (``isel``); strings
        and string-bounded slices use label indexing (``sel``).
        """
        if snapshot is None:
            return array
        try:
            if isinstance(snapshot, slice):
                if self._is_index_slice(snapshot):
                    return array.isel({snapshot_dim: snapshot})
                return array.sel({snapshot_dim: snapshot})
            if isinstance(snapshot, int):
                return array.isel({snapshot_dim: snapshot})
            if isinstance(snapshot, str):
                return array.sel({snapshot_dim: snapshot})
        except IndexError as e:
            msg = (
                f"Snapshot index {snapshot} is out of bounds along "
                f"dimension '{snapshot_dim}'."
            )
            logger.exception(msg)
            raise IndexError(msg) from e
        except KeyError as e:
            msg = (
                f"Snapshot label {snapshot!r} not found along "
                f"dimension '{snapshot_dim}'."
            )
            logger.exception(msg)
            raise KeyError(msg) from e
        msg = "'snapshot' must be a slice, int, str, or None."
        logger.error(msg)
        raise TypeError(msg)

    def reconstruct(
        self,
        snapshot: slice | int | str | None = None,
        snapshot_dim: str = "time",
        memory_limit_bytes: float = 1e9,
    ) -> xr.DataArray:
        """Reconstruct one, many, or all snapshots from the truncated
        SVD decomposition.

        Computes the rank-`k` approximation `U @ diag(S) @ V` restricted
        to the selection along `snapshot_dim`.

        Parameters
        ----------
        snapshot: slice | int | str | None, (default None)
            - ``None``: reconstructs the entire dataset on which the SVD
              was fitted.
            - ``int``: reconstructs a single snapshot by positional index.
            - ``str``: reconstructs all snapshots whose coordinate label
              matches.
            - ``slice``: reconstructs a range along ``snapshot_dim``. Slices
              with integer (or ``None``) bounds are treated as positional
              index slices; slices with string bounds are treated as
              coordinate-label slices.
        snapshot_dim: str, (default 'time')
            The dimension along which snapshots are indexed. Must be a
            dimension of either ``u`` or ``v``.
        memory_limit_bytes: float, (default 1e9)
            The memory threshold that decides whether to compute the
            reconstruction eagerly with NumPy or lazily with Dask. The
            reconstruction size is estimated from the factor shapes without
            materialising the product. If the estimate is below
            ``memory_limit_bytes``, the result is computed and returned as a
            NumPy-backed ``xr.DataArray``. If it is above
            ``memory_limit_bytes``, the result is returned as a lazy,
            Dask-backed ``xr.DataArray``: the factors are wrapped into Dask
            and the product is chunked along ``snapshot_dim`` (with every
            other dimension kept whole) so that the reconstruction stays out
            of memory even when ``u``/``v`` are small and NumPy-backed. The
            per-chunk size targets Dask's configured ``array.chunk-size``.
            The default is 1e9 (1 GB). A single-snapshot selection (an
            ``int`` index or a single-matching ``str`` label) is always
            computed eagerly and returned NumPy-backed, regardless of this
            threshold, since it drops ``snapshot_dim`` and leaves no axis to
            chunk along.

        Returns
        -------
        xr.DataArray: The reconstructed data. NumPy-backed or Dask-backed
            depending on ``memory_limit_bytes``.

        Examples
        --------
        # Reconstruct the first snapshot by positional index
        >>> tsvd.reconstruct(0)

        # Reconstruct all snapshots with label '2017-01-01'
        >>> tsvd.reconstruct("2017-01-01")

        # Reconstruct a range of snapshots by label
        >>> tsvd.reconstruct(slice("2017-01-01", "2017-01-31"))

        # Reconstruct the entire training dataset
        >>> tsvd.reconstruct()
        """
        self._check_is_fitted(["_u", "_v", "_s"])
        assert self._u is not None  # needed for mypy check
        assert self._v is not None
        assert self._s is not None

        in_v = snapshot_dim in self._v.dims
        in_u = snapshot_dim in self._u.dims
        if not in_v and not in_u:
            msg = f"Snapshot dimension '{snapshot_dim}' does not exist."
            logger.error(msg)
            raise ValueError(msg)

        # Wrap singular values as a DataArray so broadcasting aligns by
        # the named 'components' dim (raw numpy would align by position).
        s_da = xr.DataArray(self._s, dims=("components",))

        selector = self._v if in_v else self._u
        subset = self._select_snapshot(selector, snapshot, snapshot_dim)

        # Assemble the two matmul operands. The reconstruction contracts
        # the small 'components' dim, so the product can be far larger than
        # either operand (e.g. only a few modes spread over a large
        # spatial-by-snapshot grid).
        if in_v:
            left, right = self._u, s_da * subset
        else:
            left, right = subset * s_da, self._v

        logger.info("Computing the SVD reconstruction...")
        try:
            # Estimate the product size from operand metadata alone, without
            # materialising it, to decide between an eager NumPy result and a
            # lazy Dask one (mirroring OptDMD.reconstruct).
            estimated_size = self._estimate_matmul_size(left, right)
            msg = f"Estimated reconstruction size is {estimated_size / 1e3:.3f} KB."
            logger.info(msg)

            # A scalar selection (an int index or a single-matching str
            # label) drops 'snapshot_dim' from both operands, leaving no
            # snapshot axis to chunk along. A single snapshot is always small
            # enough to reconstruct eagerly, so fall back to NumPy in that case.
            snapshot_dropped = snapshot_dim not in left.dims and (
                snapshot_dim not in right.dims
            )

            if estimated_size > memory_limit_bytes and not snapshot_dropped:
                # Build the (potentially multi-GB) product as a lazy, chunked
                # Dask array. This bounds memory even when u/v are small and
                # NumPy-backed, since the operands are wrapped into Dask and
                # the matmul is chunked along the snapshot dimension.
                logger.info("Will use Dask to compute the reconstruction.")
                left, right = self._chunk_operands_for_matmul(
                    left, right, snapshot_dim, estimated_size
                )
                reconstruction = left @ right
            else:
                # Under the limit: compute eagerly and return NumPy-backed,
                # even if u/v happened to be Dask-backed.
                logger.info("Will not use Dask to compute the reconstruction.")
                reconstruction = left @ right
                if isinstance(reconstruction.data, da.Array):
                    reconstruction = reconstruction.compute()
        except Exception as e:
            msg = "Error computing the SVD reconstruction."
            logger.exception(msg)
            raise RuntimeError(msg) from e
        logger.info("Done.")

        return reconstruction

    @staticmethod
    def _estimate_matmul_size(left: xr.DataArray, right: xr.DataArray) -> int:
        """Estimate the byte size of ``left @ right`` from operand metadata,
        without materialising the product. ``xr.dot`` contracts the shared
        (here, 'components') dimension; the output spans the remaining
        dimensions of both operands.
        """
        shared = set(left.dims) & set(right.dims)
        n_elements = 1
        for operand in (left, right):
            for dim, size in operand.sizes.items():
                if dim not in shared:
                    n_elements *= size
        itemsize = np.result_type(left.dtype, right.dtype).itemsize
        return n_elements * itemsize

    def _chunk_operands_for_matmul(
        self,
        left: xr.DataArray,
        right: xr.DataArray,
        snapshot_dim: str,
        estimated_size: int,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Convert the matmul operands to Dask-backed arrays chunked so the
        product stays lazy and bounded in memory. Following OptDMD, the
        reconstruction is chunked along ``snapshot_dim`` (the column-like
        axis) while every other output dimension, and the contracted
        'components' dimension, are kept whole. The snapshot chunk size
        targets Dask's configured ``array.chunk-size``.
        """
        n_snapshots = (
            left.sizes[snapshot_dim]
            if snapshot_dim in left.sizes
            else right.sizes[snapshot_dim]
        )
        bytes_per_snapshot = max(estimated_size // n_snapshots, 1)
        target_chunk_bytes = parse_bytes(dask.config.get("array.chunk-size"))
        snapshot_chunk = max(round(target_chunk_bytes / bytes_per_snapshot), 1)

        def chunk(operand: xr.DataArray) -> xr.DataArray:
            chunks = {
                dim: (snapshot_chunk if dim == snapshot_dim else -1)
                for dim in operand.dims
            }
            return operand.chunk(chunks)

        return chunk(left), chunk(right)
