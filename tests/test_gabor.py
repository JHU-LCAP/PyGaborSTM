import math

import numpy as np
import pytest

import pygaborstm as stm
from pygaborstm.gabor import DEFAULT_PARAM_IDX, GaborFilterbank
from pygaborstm.structs import RSF, Spectrogram


class TestGaborFilterbank:
    def test_default_rates(self):
        model = GaborFilterbank()
        assert len(model.rates) == 10  # 5 positive + 5 negative
        assert model.rates[0] < 0
        assert model.rates[-1] > 0

    def test_default_scales(self):
        model = GaborFilterbank()
        assert len(model.scales) == 6
        assert model.scales[0] < model.scales[-1]

    def test_resolution_presets_grow_kernel_count(self):
        low = GaborFilterbank(stm.Config(resolution="low"))
        high = GaborFilterbank(stm.Config(resolution="high"))
        assert len(low.rates) < len(high.rates)
        assert len(low.scales) < len(high.scales)

    def test_invalid_resolution_raises(self):
        with pytest.raises(ValueError, match="Invalid resolution"):
            GaborFilterbank(stm.Config(resolution="ultra_mega"))

    def test_high_kernel_count_warns_at_construction(self):
        """Above _KERNEL_COUNT_WARN_THRESHOLD (5000), the cost is independent of
        memory mode, so we warn before the user spends a long time finding out."""
        with pytest.warns(ResourceWarning, match="produces .* kernels"):
            GaborFilterbank(stm.Config(resolution="max"))


class TestRSFComputation:
    def test_output_type(self, spectrogram_from_tone):
        model = GaborFilterbank()
        result = model.compute(spectrogram_from_tone)
        assert isinstance(result, RSF)

    def test_output_shape(self, spectrogram_from_tone):
        model = GaborFilterbank()
        result = model.compute(spectrogram_from_tone)
        assert result.n_rates == 10
        assert result.n_scales == 6
        assert result.n_freqs == 128
        assert result.n_frames > 0

    def test_no_nans(self, spectrogram_from_tone):
        model = GaborFilterbank()
        result = model.compute(spectrogram_from_tone)
        assert not np.any(np.isnan(result.data))

    def test_non_negative(self, spectrogram_from_tone):
        """Magnitude response should be non-negative."""
        model = GaborFilterbank()
        result = model.compute(spectrogram_from_tone)
        assert np.all(result.data >= 0)

    def test_rates_axis(self, spectrogram_from_tone):
        model = GaborFilterbank()
        result = model.compute(spectrogram_from_tone)
        assert len(result.rates) == result.n_rates
        np.testing.assert_array_equal(result.rates, model.rates)

    def test_scales_axis(self, spectrogram_from_tone):
        model = GaborFilterbank()
        result = model.compute(spectrogram_from_tone)
        assert len(result.scales) == result.n_scales
        np.testing.assert_array_equal(result.scales, model.scales)

    def test_accepts_raw_spectrogram_array(self, spectrogram_from_tone):
        """compute() accepts either a Spectrogram dataclass or a raw 2D array."""
        model = GaborFilterbank()
        from_struct = model.compute(spectrogram_from_tone)
        from_array = model.compute(spectrogram_from_tone.data)
        np.testing.assert_array_equal(from_struct.data, from_array.data)


class TestCachedVsStreaming:
    """Cached and streaming paths must produce equivalent results.

    The cached path pre-FFTs all Gabor kernels into a single tensor; the
    streaming path rebuilds each chunk inline. Same math, different memory
    profile.
    """

    def test_cached_path_used_by_default(self, spectrogram_from_tone):
        model = GaborFilterbank()
        model.compute(spectrogram_from_tone)
        assert model._kernel_ffts is not None  # cache was populated

    def test_streaming_path_taken_when_budget_exceeded(self, spectrogram_from_tone):
        """Setting the cache budget to 0 forces the streaming fallback."""
        model = GaborFilterbank()
        model._CACHE_MEMORY_BUDGET = 0  # instance-level override of class attr
        with pytest.warns(ResourceWarning, match="streaming mode"):
            model.compute(spectrogram_from_tone)
        assert model._kernel_ffts is None  # cache skipped

    def test_streaming_matches_cached(self, spectrogram_from_tone):
        cached = GaborFilterbank()
        streaming = GaborFilterbank()
        streaming._CACHE_MEMORY_BUDGET = 0

        rsf_cached = cached.compute(spectrogram_from_tone)
        with pytest.warns(ResourceWarning):
            rsf_streaming = streaming.compute(spectrogram_from_tone)

        np.testing.assert_allclose(
            rsf_cached.data,
            rsf_streaming.data,
            rtol=1e-5,
            atol=1e-7,
        )

    def test_ga_params_take_streaming_path(self, spectrogram_from_tone):
        """When per-kernel params are supplied (GA tuning), caching has no
        benefit since kernels change per call — must use streaming."""
        model = GaborFilterbank()
        params = np.full((model._n_kernels, 4), DEFAULT_PARAM_IDX, dtype=np.int32)
        model.compute(spectrogram_from_tone, params=params)
        assert model._kernel_ffts is None  # cache never populated

    def test_ga_default_params_match_cached_path(self, spectrogram_from_tone):
        """Passing the default param indices through GA mode should match
        the cached default-params run."""
        cached = GaborFilterbank()
        ga = GaborFilterbank()
        default_params = np.full(
            (cached._n_kernels, 4),
            DEFAULT_PARAM_IDX,
            dtype=np.int32,
        )

        rsf_cached = cached.compute(spectrogram_from_tone)
        rsf_ga = ga.compute(spectrogram_from_tone, params=default_params)
        np.testing.assert_allclose(
            rsf_cached.data,
            rsf_ga.data,
            rtol=1e-5,
            atol=1e-7,
        )


class TestShapeCacheReuse:
    """Shape-dependent caches (meshgrid, FFT pad, frame indices) get rebuilt
    only when the input shape changes."""

    def test_cache_built_on_first_call(self, spectrogram_from_tone):
        model = GaborFilterbank()
        assert model._cached_shape is None
        model.compute(spectrogram_from_tone)
        n_freq, n_time = spectrogram_from_tone.data.shape
        assert model._cached_shape == (n_time, n_freq)

    def test_cache_reused_for_same_shape(self, spectrogram_from_tone):
        model = GaborFilterbank()
        model.compute(spectrogram_from_tone)
        meshgrid_t_first = model._T
        kernel_ffts_first = model._kernel_ffts

        model.compute(spectrogram_from_tone)
        assert model._T is meshgrid_t_first
        assert model._kernel_ffts is kernel_ffts_first


class TestParameterIsolation:
    def test_mutating_config_arrays_does_not_relabel_cached_output(self, audio_tone):
        # The kernels are built once and cached. Aliasing the caller's arrays
        # let a later in-place edit change the reported rates without changing
        # what was actually computed.
        cfg = stm.Config(rates=np.array([-2.0, 2.0]), scales=np.array([1.0, 2.0]))
        model = stm.PyGaborSTM(cfg)
        before = model.compute(audio_tone)

        cfg.rates[:] = [-8.0, 8.0]
        after = model.compute(audio_tone)

        np.testing.assert_array_equal(model._gabor_model.rates, [-2.0, 2.0])
        np.testing.assert_array_equal(after.rates, before.rates)


class TestFrameQuantisation:
    @pytest.mark.parametrize(
        "frmlen_ms, shift_ms",
        [(1.1, 33), (12.0, 36), (10.0, 290), (7.0, 21), (0.3, 3)],
    )
    def test_exact_multiples_are_not_truncated(self, frmlen_ms, shift_ms):
        # 33 / 1.1 is 29.999999999999996 in binary, so a bare int() loses a
        # frame and the reported hop comes out short.
        model = stm.PyGaborSTM(
            stm.Config(frmlen_ms=frmlen_ms, rsf_frame_shift_ms=shift_ms)
        )
        assert model._gabor_model.effective_frame_shift_ms == pytest.approx(shift_ms)


def _ripple_spectrogram(
    rate, scale, frmlen_ms, n_freq, amplitude=1.0, octaves=5.3, duration_s=2.0
):
    """One cosine ripple on an ``(n_freq, n_time)`` grid.

    The ripple is given in physical units (Hz, cycles/octave), so the same
    stimulus can be sampled at any hop or channel density.
    """
    dt = frmlen_ms / 1000.0
    times = np.arange(round(duration_s / dt)) * dt
    octs = np.arange(n_freq) * (octaves / n_freq)
    phase = 2 * np.pi * (rate * times[None, :] + scale * octs[:, None])
    return Spectrogram(
        data=amplitude * np.cos(phase),
        times=times,
        freqs=np.arange(n_freq),
        sr=16000,
    )


def _matched_peak(rsf, rate, scale):
    """Largest response of the kernel tuned to ``(rate, scale)``."""
    i = np.flatnonzero(rsf.rates == rate)[0]
    j = np.flatnonzero(rsf.scales == scale)[0]
    return rsf.data[:, i, j, :].max()


class TestKernelNormalisation:
    """The kernel amplitude carries the grid cell area dt * df.

    Without it the discrete kernel summed to about 1 / (dt * df), so halving
    the hop or doubling the channel count doubled every RSF value, and the
    defaults gave magnitudes about 3000x the spectrogram units.
    """

    RATE, SCALE = 4.0, 1.0

    def test_hop_independent(self):
        peaks = {}
        for frmlen_ms in (16.0, 8.0):
            model = GaborFilterbank(stm.Config(frmlen_ms=frmlen_ms))
            spec = _ripple_spectrogram(self.RATE, self.SCALE, frmlen_ms, n_freq=128)
            peaks[frmlen_ms] = _matched_peak(model.compute(spec), self.RATE, self.SCALE)
        # Unnormalised, 8 ms gave exactly twice the 16 ms value.
        assert peaks[8.0] == pytest.approx(peaks[16.0], rel=0.03)

    def test_hop_independent_end_to_end(self, sr):
        # Through the spectrogram stage as well, whose resampler changes with
        # the hop. Measured ratio 1.0015 at the matched rate.
        t = np.arange(2 * sr) / sr
        audio = (1 + 0.8 * np.sin(2 * np.pi * 4 * t)) * np.sin(2 * np.pi * 1000 * t)
        peaks = {}
        for frmlen_ms in (16.0, 8.0):
            rsf = stm.PyGaborSTM(stm.Config(frmlen_ms=frmlen_ms)).compute(audio)
            peaks[frmlen_ms] = rsf.data[:, np.flatnonzero(rsf.rates == 4.0)[0]].max()
        assert peaks[8.0] == pytest.approx(peaks[16.0], rel=0.03)

    def test_channel_density_independent(self):
        peaks = {}
        for n_freq in (128, 256):
            model = GaborFilterbank(stm.Config(n_filters=n_freq))
            spec = _ripple_spectrogram(self.RATE, self.SCALE, 8.0, n_freq=n_freq)
            peaks[n_freq] = _matched_peak(model.compute(spec), self.RATE, self.SCALE)
        # Unnormalised, 256 channels gave exactly twice the 128-channel value.
        assert peaks[256] == pytest.approx(peaks[128], rel=0.03)

    @pytest.mark.parametrize("alpha", [1.0, 1.3])
    def test_envelope_sums_to_alpha(self, alpha):
        # Equivalently, the kernel's gain at its own (rate, scale) is alpha.
        model = GaborFilterbank()
        model._ensure_shape_cache(250, 128)
        kernel = model._create_gabor_filter(8.0, 2.0, model._T, model._F, alpha=alpha)
        assert np.abs(kernel).sum() == pytest.approx(alpha, rel=1e-3)

    @pytest.mark.parametrize("rate, scale", [(4.0, 1.0), (-8.0, 2.0), (32.0, 4.0)])
    @pytest.mark.parametrize("amplitude", [1.0, 0.3])
    def test_matched_ripple_gain_is_half_the_amplitude(self, rate, scale, amplitude):
        """|RSF| = alpha * A / 2 for a real cosine ripple of amplitude A.

        A cos(2π(ωt + Ωf)) = (A/2)(e^{+jφ} + e^{-jφ}). The complex kernel
        tuned to (ω, Ω) passes the first term with gain alpha (its envelope
        sums to alpha) and rejects the second: for the untruncated kernel,
        with sigma half a period on each axis, the envelope's transform at
        (2ω, 2Ω) is exp(-2π²) per axis relative to its peak, exp(-4π²) in
        all. Nothing else rescales: the
        spectrogram reaches the Gabor stage as is, and the frame integration
        averages a magnitude that is constant away from the edges. Measured
        0.5000 * A at alpha = 1 for every hop and channel count tried. A
        complex exponential input would give alpha * A.
        """
        model = GaborFilterbank()
        spec = _ripple_spectrogram(rate, scale, 8.0, n_freq=128, amplitude=amplitude)
        peak = _matched_peak(model.compute(spec), rate, scale)
        assert peak == pytest.approx(0.5 * amplitude, rel=0.10)

    def test_default_bank_sums_to_alpha_on_a_long_input(self):
        # 3 s at 8 ms. Every default kernel is within 1 % of alpha except
        # the 0.25 c/o column, whose 2 octave sigma overhangs the 5.3 octave
        # axis; that column keeps the Gaussian mass inside the axis.
        model = GaborFilterbank()
        model._ensure_shape_cache(375, 128)
        decoded = model._decode_params(model._get_default_params())
        sums = np.empty((len(model.rates), len(model.scales)))
        for k, (sigma_t, sigma_f, theta, alpha) in enumerate(decoded):
            i, j = divmod(k, len(model.scales))
            kernel = model._create_gabor_filter(
                model.rates[i],
                model.scales[j],
                model._T,
                model._F,
                sigma_t,
                sigma_f,
                theta,
                alpha,
            )
            sums[i, j] = np.abs(kernel).sum() / alpha
        truncated = model.scales == 0.25
        np.testing.assert_allclose(sums[:, ~truncated], 1.0, rtol=0.01)
        inside = math.erf((model.bandwidth_oct / 2) / (2.0 * math.sqrt(2)))
        np.testing.assert_allclose(sums[:, truncated], inside, rtol=0.01)

    def test_truncated_kernel_gain_is_its_envelope_mass(self):
        model = GaborFilterbank()
        spec = _ripple_spectrogram(8.0, 0.25, 8.0, n_freq=128, duration_s=3.0)
        peak = _matched_peak(model.compute(spec), 8.0, 0.25)
        inside = math.erf((model.bandwidth_oct / 2) / (2.0 * math.sqrt(2)))
        assert peak == pytest.approx(0.5 * inside, rel=0.03)

    def test_short_input_truncates_low_rates(self):
        # 62 frames at 8 ms is 0.5 s; the 2 Hz envelope has sigma 0.25 s.
        model = GaborFilterbank()
        model._ensure_shape_cache(62, 128)
        kernel = model._create_gabor_filter(2.0, 1.0, model._T, model._F)
        half_span = 62 / 2 * 0.008
        inside = math.erf(half_span / (0.25 * math.sqrt(2)))
        assert np.abs(kernel).sum() == pytest.approx(inside, rel=0.02)

    def test_kernel_builder_needs_the_shape_cache(self):
        model = GaborFilterbank()
        T, F = np.meshgrid(np.arange(4) * 0.008, np.arange(4) * 0.04, indexing="ij")
        with pytest.raises(RuntimeError, match="_ensure_shape_cache"):
            model._create_gabor_filter(4.0, 1.0, T, F)
