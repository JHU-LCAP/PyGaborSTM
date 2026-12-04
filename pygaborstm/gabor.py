"""
Gabor Filterbank and RSF Extraction

Implements 2D Gabor filters for spectro-temporal modulation analysis,
following Bellur & Elhilali (2017).

Pipeline:
    1. Cached: 2D Gabor kernels tuned to (rate, scale) pairs, plus their FFTs
    2. Hot path: FFT input spectrogram → broadcast multiply → batch IFFT
       → magnitude → frame integration

Memory-adaptive: at high resolutions the kernel FFT cache can exceed GPU
memory. When it would, falls back to streaming mode (kernels are rebuilt
and FFT'd per chunk inside the compute loop). Slower per call but works on
any GPU, including lower-memory devices like the Jetson Orin Nano.
"""

import warnings

import numpy as np

from .backend import (
    get_dtypes,
    resolve_device,
    to_numpy,
)
from .config import Config
from .constants import RESOLUTION_MULTIPLIERS
from .structs import RSF, Spectrogram

PARAM_OPTIONS = {
    "sigma_t": np.array(
        [1 / 1.4, 1 / 1.6, 1 / 1.8, 1 / 2.0, 1 / 2.2, 1 / 2.4, 1 / 2.6]
    ),
    "sigma_f": np.array(
        [1 / 1.4, 1 / 1.6, 1 / 1.8, 1 / 2.0, 1 / 2.2, 1 / 2.4, 1 / 2.6]
    ),
    "theta": np.radians(np.array([-4.5, -3.0, -1.5, 0.0, 1.5, 3.0, 4.5])),
    "alpha": np.array([0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]),
}
"""Per-kernel Gabor parameter options for adaptive (GA) tuning.

Each entry is a discrete grid of candidate values. A genetic algorithm
or other tuner emits a 4-column integer array indexing into these
grids, which :meth:`GaborFilterbank.compute` decodes per kernel.
"""

DEFAULT_PARAM_IDX = 3
"""Index into each :data:`PARAM_OPTIONS` grid that selects the canonical
(untuned) Gabor parameters used by the default cached path."""


class GaborFilterbank:
    """2D Gabor filterbank for spectro-temporal modulation analysis.

    Each filter is tuned to a ``(rate, scale)`` pair, where ``rate`` is
    the temporal modulation in Hz and ``scale`` is the spectral
    modulation in cycles/octave.

    Dispatch is memory-adaptive. If the full kernel-FFT cache fits in
    the available memory budget (see :data:`_CACHE_MEMORY_BUDGET`), the
    cached batched path is used. Otherwise the filterbank emits a
    :class:`ResourceWarning` and falls back to a streaming path that
    rebuilds and FFTs kernels per chunk — slower per call, but works at
    arbitrary resolution and on low-memory devices.

    Parameters
    ----------
    config : Config, optional
        Configuration object. If ``None``, uses defaults.

    Attributes
    ----------
    rates : np.ndarray
        Temporal modulation rates in Hz, length ``n_rates``.
    scales : np.ndarray
        Spectral modulation scales in cycles/octave, length ``n_scales``.
    use_gpu : bool
        Whether GPU acceleration is active.

    Raises
    ------
    ValueError
        If ``config.resolution`` is not one of the keys in
        :data:`RESOLUTION_MULTIPLIERS`.

    Warns
    -----
    ResourceWarning
        At construction time if the chosen resolution produces more
        than :data:`_KERNEL_COUNT_WARN_THRESHOLD` kernels (compute time
        scales linearly with the kernel count regardless of memory
        mode).
    """

    RESOLUTION_MULTIPLIERS = RESOLUTION_MULTIPLIERS

    # Above this kernel count, warn at construction time: compute work scales
    # linearly with n_kernels regardless of GPU memory or streaming mode.
    _KERNEL_COUNT_WARN_THRESHOLD = 5000

    # Fraction of available GPU memory we're willing to dedicate to the
    # kernel FFT cache. Below this, build the cache; above it, stream.
    _CACHE_MEMORY_BUDGET = 0.7

    def __init__(self, config: Config | None = None):
        cfg = config or Config()
        cfg.validate()

        self.sample_rate = cfg.sample_rate
        self.n_filters = cfg.n_filters
        self.rsf_frame_size_ms = cfg.rsf_frame_size_ms
        self.rsf_frame_shift_ms = cfg.rsf_frame_shift_ms
        self.device = resolve_device(cfg.use_gpu)
        self.use_gpu = self.device.on_gpu
        self.float_dtype, self.complex_dtype = get_dtypes()

        self.frmlen_ms = cfg.frmlen_ms
        self.bandwidth_oct = cfg.octaves
        self.time_per_frame = self.frmlen_ms / 1000.0

        self.rates, self.scales = self._get_rates_scales(cfg)
        self._n_rates = len(self.rates)
        self._n_scales = len(self.scales)
        self._n_kernels = self._n_rates * self._n_scales

        if self._n_kernels > self._KERNEL_COUNT_WARN_THRESHOLD:
            warnings.warn(
                f"Resolution '{cfg.resolution}' produces {self._n_kernels} "
                f"kernels ({self._n_rates} rates × {self._n_scales} scales). "
                f"Compute scales linearly with this regardless of available "
                f"memory — expect significantly longer per-file processing. "
                f"Lower resolution if interactive performance matters.",
                ResourceWarning,
                stacklevel=2,
            )

        # Lazy cache state (rebuilt on input shape change)
        self._cached_shape = None
        self._T = None
        self._F = None
        self._dt = None
        self._df = None
        self._pad_shape = None
        self._crop_t = None
        self._crop_f = None
        self._frame_indices = None
        self._n_frames = None
        self._batch_size = None
        self._kernel_ffts = None  # cached when it fits; None → streaming path

    @property
    def xp(self):
        """Active array module. Derived from :attr:`device`, never stored."""
        return self.device.xp

    def _frames_per(self, duration_ms: float) -> int:
        """How many whole spectrogram frames fit in ``duration_ms``.

        Exact multiples must not truncate. A single division avoids the
        worst of it, but binary floating point still puts e.g. 33 / 1.1 at
        29.999999999999996, so snap quotients within noise of an integer.
        """
        frames = duration_ms / self.frmlen_ms
        nearest = round(frames)
        if abs(frames - nearest) <= 1e-9 * max(1.0, abs(frames)):
            return int(nearest)
        return int(frames)

    @property
    def effective_frame_shift_ms(self) -> float:
        """Actual RSF hop in ms, after quantisation to whole frames.

        The hop can only advance in whole spectrogram frames, so a
        requested ``rsf_frame_shift_ms`` is rounded down to whole frames,
        and one below ``frmlen_ms`` is rounded up to a single frame. With
        the defaults, a requested 10 ms becomes 8 ms.
        """
        shift = getattr(self, "_frame_shift", None)
        if shift is None:
            shift = max(1, self._frames_per(self.rsf_frame_shift_ms))
        return shift * self.frmlen_ms

    def frame_times(self, n_frames: int) -> np.ndarray:
        """Frame start times in seconds, using the effective hop."""
        return np.arange(n_frames) * (self.effective_frame_shift_ms / 1000.0)

    #: Attributes built from the active array module. They are device-resident
    #: under CuPy, so they are dropped on pickle and rebuilt by
    #: _ensure_shape_cache, which reruns whenever _cached_shape is None.
    _DEVICE_CACHE_ATTRS = ("_T", "_F", "_frame_indices", "_kernel_ffts")

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        for key in self._DEVICE_CACHE_ATTRS:
            state[key] = None
        state["_cached_shape"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.device = resolve_device(self.use_gpu)
        self.use_gpu = self.device.on_gpu

    # ----- rates/scales (config-dependent, computed at init) ------------------

    def _get_rates_scales(self, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
        # copy, not asarray: the kernels are built once and cached, so
        # aliasing the caller's arrays lets a later in-place edit relabel the
        # output without changing what was actually computed.
        cfg_rates = np.array(cfg.rates, dtype=np.float64, copy=True)
        cfg_scales = np.array(cfg.scales, dtype=np.float64, copy=True)

        if cfg.resolution not in self.RESOLUTION_MULTIPLIERS:
            raise ValueError(
                f"Invalid resolution '{cfg.resolution}'. "
                f"Choose from {list(self.RESOLUTION_MULTIPLIERS.keys())}"
            )

        multiplier = self.RESOLUTION_MULTIPLIERS[cfg.resolution]
        if multiplier == 1:
            return cfg_rates, cfg_scales

        pos_rates = cfg_rates[cfg_rates > 0]
        rate_min, rate_max = pos_rates.min(), pos_rates.max()
        scale_min, scale_max = cfg_scales.min(), cfg_scales.max()

        n_rates_pos = len(pos_rates) * multiplier
        n_scales = len(cfg_scales) * multiplier

        rates_pos = np.logspace(
            np.log2(rate_min), np.log2(rate_max), n_rates_pos, base=2
        )
        rates = np.concatenate([-rates_pos[::-1], rates_pos])
        scales = np.logspace(np.log2(scale_min), np.log2(scale_max), n_scales, base=2)
        return rates, scales

    # ----- lazy cache (rebuilt on input shape change) -------------------------

    def _ensure_shape_cache(self, n_time: int, n_freq: int) -> None:
        """Rebuild shape-dependent caches if input dimensions changed."""
        if (n_time, n_freq) == self._cached_shape:
            return

        xp = self.xp

        # Meshgrid
        octaves_per_bin = self.bandwidth_oct / n_freq
        t_grid = (
            xp.arange(n_time, dtype=self.float_dtype) - n_time / 2
        ) * self.time_per_frame
        f_grid = (
            xp.arange(n_freq, dtype=self.float_dtype) - n_freq / 2
        ) * octaves_per_bin
        self._T, self._F = xp.meshgrid(t_grid, f_grid, indexing="ij")
        # Grid cell area. The kernel is a unit-area Gaussian in continuous
        # (s, octave) units, so its sum over the grid is 1 / (dt * df)
        # unless the amplitude carries the cell area.
        self._dt = self.time_per_frame
        self._df = octaves_per_bin

        # FFT padding
        self._pad_shape = (
            self.device.next_fast_len(2 * n_time - 1),
            self.device.next_fast_len(2 * n_freq - 1),
        )
        self._crop_t = (n_time - 1) // 2
        self._crop_f = (n_freq - 1) // 2

        # Frame integration. The hop is quantised to whole spectrogram frames,
        # so the effective shift can exceed the requested one.
        window_size = self._frames_per(self.rsf_frame_size_ms)
        frame_shift = max(1, self._frames_per(self.rsf_frame_shift_ms))
        n_frames = max(1, (n_time - window_size) // frame_shift + 1)
        if n_frames == 1:
            window_size = n_time

        self._frame_shift = frame_shift
        self._n_frames = n_frames
        starts = xp.arange(n_frames) * frame_shift
        offsets = xp.arange(window_size)
        self._frame_indices = xp.clip(starts[:, None] + offsets[None, :], 0, n_time - 1)

        # Batch size
        bytes_per_complex = np.dtype(self.complex_dtype).itemsize
        mem_per_filter = 3 * self._pad_shape[0] * self._pad_shape[1] * bytes_per_complex
        available = self.device.available_memory()
        self._batch_size = min(
            self._n_kernels, max(1, int(available * 0.5 / mem_per_filter))
        )

        # Invalidate kernel cache (shape changed)
        self._kernel_ffts = None
        self._cached_shape = (n_time, n_freq)

    def _ensure_kernel_cache(self, decoded_params: np.ndarray) -> None:
        """Build and cache kernel FFTs if they fit in memory.

        If the full cache would exceed the memory budget, emits a
        ResourceWarning and leaves self._kernel_ffts as None — the signal
        to compute_device that the streaming path should be used instead.
        """
        if self._kernel_ffts is not None:
            return

        xp = self.xp
        K = self._n_kernels

        # Pre-allocation check: would the cache fit?
        bytes_per_fft = (
            self._pad_shape[0]
            * self._pad_shape[1]
            * np.dtype(self.complex_dtype).itemsize
        )
        cache_bytes = K * bytes_per_fft
        available = self.device.available_memory()

        if cache_bytes > available * self._CACHE_MEMORY_BUDGET:
            warnings.warn(
                f"Kernel FFT cache would need {cache_bytes / 1e9:.2f} GB; "
                f"only {available / 1e9:.2f} GB available. Falling back to "
                f"streaming mode — kernels rebuilt each compute() call. "
                f"This works on any GPU but is slower than the cached path.",
                ResourceWarning,
                stacklevel=2,
            )
            return  # _kernel_ffts stays None → streaming dispatch

        # Cache fits. Build it in chunks so peak construction memory stays
        # bounded (the old all-at-once fft2 would itself OOM at high N
        # even when the final cache had room).
        self._kernel_ffts = xp.empty(
            (K, *self._pad_shape),
            dtype=self.complex_dtype,
        )
        for start in range(0, K, self._batch_size):
            end = min(start + self._batch_size, K)
            kernels_chunk = self._build_kernels_range(decoded_params, start, end)
            self._kernel_ffts[start:end] = xp.fft.fft2(
                kernels_chunk,
                s=self._pad_shape,
                axes=(-2, -1),
            ).astype(self.complex_dtype)
            del kernels_chunk
            self.device.synchronize()

    # ----- kernel construction -----------------------------------------------

    def _create_gabor_filter(
        self,
        omega: float,
        Omega: float,
        T,
        F,
        sigma_t_mult: float = 0.5,
        sigma_f_mult: float = 0.5,
        theta: float = 0.0,
        alpha: float = 1.0,
    ):
        """
        Create a 2D Gabor filter.

        F(ω, Ω, t, f) = α/(2πσ_t σ_f) * exp(-0.5(t₁²/σ_t² + f₁²/σ_f²)) * exp(2πj(ωt + Ωf))

        The envelope has unit area in (s, octave) units, so each sample is
        scaled by the grid cell area dt * df: the discrete envelope then
        sums to α, the gain at (ω, Ω) is α, and the output is in
        spectrogram units regardless of frame hop or channel density.

        That holds for an envelope that lies inside the grid. One the grid
        truncates sums to the Gaussian mass that fits: with the default
        5.3 octave range the 0.25 cycles/octave kernels (σ_f = 2 octaves)
        sum to 0.81 α, and the 2 Hz kernels (σ_t = 0.25 s) lose a third of
        their mass on a 0.5 s input and 5 % on a 1 s input. The rest of the
        default bank is within 1 % of α on inputs of a second or more.
        """
        xp = self.xp
        if self._dt is None:
            raise RuntimeError(
                "_ensure_shape_cache(n_time, n_freq) must run before kernels "
                "are built; the kernel amplitude carries the grid spacing."
            )

        omega_abs = max(abs(omega), 0.5)
        sigma_t = sigma_t_mult / omega_abs
        sigma_f = sigma_f_mult / Omega

        t1 = T * xp.cos(theta) + F * xp.sin(theta)
        f1 = -T * xp.sin(theta) + F * xp.cos(theta)

        amplitude = alpha * self._dt * self._df / (2 * xp.pi * sigma_t * sigma_f)
        gaussian = amplitude * xp.exp(-0.5 * (t1**2 / sigma_t**2 + f1**2 / sigma_f**2))
        carrier = xp.exp(2j * xp.pi * (omega * T + Omega * F))

        return (gaussian * carrier).astype(self.complex_dtype)

    def _build_kernels_range(self, decoded_params, start: int, end: int):
        """Build kernels [start:end) in flat (rate, scale) ordering.

        Used by both the cached build (loops over the full range in chunks)
        and the streaming compute (builds one chunk per outer iteration).
        """
        xp = self.xp
        kernels = []
        for k_idx in range(start, end):
            i = k_idx // self._n_scales
            j = k_idx % self._n_scales
            omega = self.rates[i]
            Omega = self.scales[j]
            sigma_t_mult, sigma_f_mult, theta, alpha = decoded_params[k_idx]
            kernel = self._create_gabor_filter(
                omega,
                Omega,
                self._T,
                self._F,
                sigma_t_mult,
                sigma_f_mult,
                theta,
                alpha,
            )
            kernels.append(kernel)
        return xp.stack(kernels)

    # ----- hot path ----------------------------------------------------------

    def _apply_filters_batched(self, spec_fft, kernel_ffts):
        """
        Apply all filters using batched tensor operations with a pre-built
        kernel FFT cache.

        Args:
            spec_fft: FFT of input spectrogram [pad_time x pad_freq]
            kernel_ffts: Pre-FFT'd Gabor kernels [n_kernels x pad_time x pad_freq]

        Returns:
            RSF data [n_frames x n_rates x n_scales x n_freq]
        """
        xp = self.xp
        n_time = self._cached_shape[0]
        n_freq = self._cached_shape[1]
        ct, cf = self._crop_t, self._crop_f
        K = self._n_kernels

        rsf_flat = xp.zeros((K, self._n_frames, n_freq), dtype=self.float_dtype)

        for start in range(0, K, self._batch_size):
            end = min(start + self._batch_size, K)

            filtered_fft = kernel_ffts[start:end] * spec_fft[None, :, :]
            filtered_full = xp.fft.ifft2(filtered_fft, s=self._pad_shape, axes=(-2, -1))
            filtered = xp.abs(filtered_full[:, ct : ct + n_time, cf : cf + n_freq])
            rsf_flat[start:end] = filtered[:, self._frame_indices, :].mean(axis=2)

            self.device.synchronize()

        rsf_data = rsf_flat.reshape(
            self._n_rates, self._n_scales, self._n_frames, n_freq
        )
        return rsf_data.transpose(2, 0, 1, 3)

    def _apply_filters_streaming(self, spec_fft, decoded_params):
        """
        Apply filters by building kernels inline per-chunk (no full cache).

        Same structure as _apply_filters_batched, but each iteration
        constructs and FFTs its own slice of the kernel bank instead of
        indexing a prebuilt cache. Peak memory is one chunk's worth of
        kernels regardless of n_kernels, so this path works at any
        resolution given enough patience.

        Args:
            spec_fft: FFT of input spectrogram [pad_time x pad_freq]
            decoded_params: Per-kernel parameter array [n_kernels x 4]

        Returns:
            RSF data [n_frames x n_rates x n_scales x n_freq]
        """
        xp = self.xp
        n_time = self._cached_shape[0]
        n_freq = self._cached_shape[1]
        ct, cf = self._crop_t, self._crop_f
        K = self._n_kernels

        rsf_flat = xp.zeros((K, self._n_frames, n_freq), dtype=self.float_dtype)

        for start in range(0, K, self._batch_size):
            end = min(start + self._batch_size, K)

            # Build + FFT this chunk's kernels (the difference vs cached path)
            kernels_chunk = self._build_kernels_range(decoded_params, start, end)
            kernel_ffts_chunk = xp.fft.fft2(
                kernels_chunk,
                s=self._pad_shape,
                axes=(-2, -1),
            ).astype(self.complex_dtype)
            del kernels_chunk

            # Same convolution + integration as the cached path
            filtered_fft = kernel_ffts_chunk * spec_fft[None, :, :]
            del kernel_ffts_chunk
            filtered_full = xp.fft.ifft2(filtered_fft, s=self._pad_shape, axes=(-2, -1))
            del filtered_fft
            filtered = xp.abs(filtered_full[:, ct : ct + n_time, cf : cf + n_freq])
            del filtered_full
            rsf_flat[start:end] = filtered[:, self._frame_indices, :].mean(axis=2)
            del filtered

            self.device.synchronize()

        rsf_data = rsf_flat.reshape(
            self._n_rates, self._n_scales, self._n_frames, n_freq
        )
        return rsf_data.transpose(2, 0, 1, 3)

    # ----- param helpers -----------------------------------------------------

    def _get_default_params(self) -> np.ndarray:
        return np.full((self._n_kernels, 4), DEFAULT_PARAM_IDX, dtype=np.int32)

    def _decode_params(self, indices: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [
                PARAM_OPTIONS["sigma_t"][indices[:, 0]],
                PARAM_OPTIONS["sigma_f"][indices[:, 1]],
                PARAM_OPTIONS["theta"][indices[:, 2]],
                PARAM_OPTIONS["alpha"][indices[:, 3]],
            ]
        )

    # ----- public API --------------------------------------------------------

    def compute_device(self, spec_device, params: np.ndarray | None = None):
        """Process a device-resident spectrogram and return RSF on device.

        Hot path. Memory-adaptive dispatch:

        - Default mode (``params is None``): try to cache kernel FFTs.
          If they fit, use the batched cached path. If not, fall back
          to streaming.
        - GA mode (``params`` given): always stream. Kernels change per
          call, so caching has no benefit, and this avoids GA's own
          OOM risk at high resolution.

        Parameters
        ----------
        spec_device : np.ndarray or cupy.ndarray
            Spectrogram of shape ``(n_time, n_freq)`` already on the
            active backend.
        params : np.ndarray, optional
            Per-kernel parameter indices of shape ``(n_kernels, 4)``,
            decoded via :data:`PARAM_OPTIONS`. If omitted, the default
            (untuned) Gabor parameters are used.

        Returns
        -------
        np.ndarray or cupy.ndarray
            RSF tensor of shape ``(n_frames, n_rates, n_scales, n_freq)``
            on the active backend.
        """
        xp = self.xp
        n_time, n_freq = spec_device.shape

        self._ensure_shape_cache(n_time, n_freq)
        spec_fft = xp.fft.fft2(spec_device, s=self._pad_shape)

        if params is None:
            decoded = self._decode_params(self._get_default_params())
            self._ensure_kernel_cache(decoded)
            if self._kernel_ffts is not None:
                return self._apply_filters_batched(spec_fft, self._kernel_ffts)
            return self._apply_filters_streaming(spec_fft, decoded)

        # GA mode: always stream
        decoded = self._decode_params(params)
        return self._apply_filters_streaming(spec_fft, decoded)

    def compute(
        self,
        spectrogram: Spectrogram,
        params: np.ndarray | None = None,
    ) -> RSF:
        """Compute the RSF representation from a spectrogram, returning a host dataclass.

        Wraps :meth:`compute_device` with the necessary input transfer
        and a host copy of the result.

        Parameters
        ----------
        spectrogram : Spectrogram or np.ndarray
            Auditory spectrogram. If a raw 2D array is passed, it is
            assumed to be in ``(n_freq, n_time)`` orientation and the
            frequency axis is filled with placeholder integer indices.
        params : np.ndarray, optional
            Per-kernel parameter indices of shape ``(n_kernels, 4)``.
            See :meth:`compute_device`.

        Returns
        -------
        RSF
            Host-side RSF with ``data`` shape
            ``(n_frames, n_rates, n_scales, n_freq)`` and time, rate,
            scale, and frequency axes.
        """
        xp = self.xp

        if isinstance(spectrogram, Spectrogram):
            spec_device = xp.asarray(spectrogram.data.T, dtype=self.float_dtype)
            freqs = spectrogram.freqs
        else:
            spec_device = xp.asarray(spectrogram.T, dtype=self.float_dtype)
            freqs = np.arange(spec_device.shape[1])

        device_out = self.compute_device(spec_device, params)
        rsf_data = to_numpy(device_out)

        return RSF(
            data=rsf_data,
            times=self.frame_times(rsf_data.shape[0]),
            rates=self.rates,
            scales=self.scales,
            freqs=freqs,
        )
