"""Plotting helpers. Requires the `viz` extra."""

import numpy as np
import pytest

import pygaborstm as stm

pytest.importorskip("matplotlib", reason="needs pygaborstm[viz]")

from pygaborstm import plot as plot_module

pytestmark = pytest.mark.usefixtures("close_figures")


class TestPlotSpectrogram:
    def test_accepts_dataclass(self, spectrogram_from_tone):
        ax = stm.plot.plt_spectrogram(spectrogram_from_tone)
        assert ax is not None

    def test_accepts_raw_array(self, spectrogram_from_tone):
        ax = stm.plot.plt_spectrogram(spectrogram_from_tone.data)
        assert ax is not None

    def test_draws_onto_supplied_axes(self, spectrogram_from_tone):
        import matplotlib.pyplot as plt

        _, ax = plt.subplots()
        assert stm.plot.plt_spectrogram(spectrogram_from_tone, ax=ax) is ax


class TestPlotRSF:
    def test_accepts_dataclass(self, rsf_from_tone):
        assert stm.plot.plt_rsf(rsf_from_tone) is not None

    def test_folded(self, rsf_from_tone):
        assert stm.plot.plt_rsf(rsf_from_tone, fold=True) is not None

    def test_raw_array_needs_axes(self, rsf_from_tone):
        with pytest.raises(ValueError, match="rates and scales must be provided"):
            stm.plot.plt_rsf(rsf_from_tone.data)

    def test_raw_array_with_axes(self, rsf_from_tone):
        ax = stm.plot.plt_rsf(
            rsf_from_tone.data, rates=rsf_from_tone.rates, scales=rsf_from_tone.scales
        )
        assert ax is not None

    def test_all_zero_rsf(self, rsf_from_tone):
        blank = stm.structs.RSF(
            np.zeros_like(rsf_from_tone.data),
            rsf_from_tone.times,
            rsf_from_tone.rates,
            rsf_from_tone.scales,
            rsf_from_tone.freqs,
        )
        assert stm.plot.plt_rsf(blank) is not None


class TestShowGuard:
    # plt.show() on a file-only backend does nothing but emit a warning.
    # Notebooks must keep displaying, so the guard has to let them through.
    @pytest.mark.parametrize(
        "backend, expected",
        [
            ("Agg", False),
            ("pdf", False),
            ("TkAgg", True),
            ("module://ipympl.backend_nbagg", True),
        ],
    )
    def test_only_shows_on_a_backend_that_can_display(self, backend, expected):
        from unittest.mock import patch

        from pygaborstm import plot as plot_module

        with (
            patch.object(plot_module.plt, "show") as show,
            patch.object(plot_module.plt, "get_backend", return_value=backend),
        ):
            plot_module._show()

        assert show.called is expected


class TestGrids:
    def test_spectrogram_grid(self, spectrogram_from_tone):
        stm.plot.plt_spectrogram_grid(
            [{"spectrogram": spectrogram_from_tone, "title": "a"}]
        )

    def test_rsf_grid(self, rsf_from_tone):
        stm.plot.plt_rsf_grid([{"rsf": rsf_from_tone, "title": "a"}])

    def test_empty_grids_are_noops(self):
        stm.plot.plt_spectrogram_grid([])
        stm.plot.plt_rsf_grid([])

    @pytest.mark.parametrize(
        "fn, key",
        [
            (lambda d: stm.plot.plt_spectrogram_grid(d), "spectrogram"),
            (lambda d: stm.plot.plt_rsf_grid(d), "rsf"),
        ],
    )
    def test_missing_key_names_the_entry(self, fn, key):
        with pytest.raises(
            KeyError, match=f"grid entry 0 is missing the required '{key}'"
        ):
            fn([{"title": "no payload"}])


class TestRSFTicks:
    # The labels follow the grid that was drawn, one per octave at its own
    # column. The old code labelled a fixed set, so a grid that went below
    # 2 Hz showed a run of unlabelled columns in the middle.
    def _blank(self, rates, scales):
        data = np.zeros((3, len(rates), len(scales), 4), dtype=np.float32)
        return stm.structs.RSF(
            data, np.arange(3) * 0.008, rates, scales, np.linspace(180, 7000, 4)
        )

    @staticmethod
    def _labels(ticklabels):
        return [t.get_text() for t in ticklabels]

    def test_default_grid_labels_every_rate_and_scale(self, rsf_from_tone):
        ax = stm.plot.plt_rsf(rsf_from_tone)
        assert self._labels(ax.get_xticklabels()) == [
            "-32",
            "-16",
            "-8",
            "-4",
            "-2",
            "2",
            "4",
            "8",
            "16",
            "32",
        ]
        assert list(ax.get_xticks()) == list(range(10))
        assert self._labels(ax.get_yticklabels()) == ["0.25", "0.5", "1", "2", "4", "8"]
        assert list(ax.get_yticks()) == list(range(6))

    def test_quarter_octave_grid_labels_each_octave_at_its_column(self):
        pos = 2.0 ** np.arange(-2, 5.1, 0.25)
        rates = np.concatenate((-pos[::-1], pos))
        scales = 2.0 ** np.arange(-2, 3.1, 0.25)
        ax = stm.plot.plt_rsf(self._blank(rates, scales))
        assert self._labels(ax.get_xticklabels()) == [
            "-32",
            "-16",
            "-8",
            "-4",
            "-2",
            "-1",
            "-0.5",
            "-0.25",
            "0.25",
            "0.5",
            "1",
            "2",
            "4",
            "8",
            "16",
            "32",
        ]
        assert list(ax.get_xticks()) == [
            0,
            4,
            8,
            12,
            16,
            20,
            24,
            28,
            29,
            33,
            37,
            41,
            45,
            49,
            53,
            57,
        ]
        assert self._labels(ax.get_yticklabels()) == ["0.25", "0.5", "1", "2", "4", "8"]
        assert list(ax.get_yticks()) == [0, 4, 8, 12, 16, 20]

    def test_innermost_pair_is_splayed_off_the_midline(self):
        pos = 2.0 ** np.arange(-2, 5.1, 0.25)
        rates = np.concatenate((-pos[::-1], pos))
        ax = stm.plot.plt_rsf(self._blank(rates, 2.0 ** np.arange(-2, 4)))
        labels = ax.get_xticklabels()
        assert [t.get_text() for t in labels[7:9]] == ["-0.25", "0.25"]
        assert labels[7].get_horizontalalignment() == "right"
        assert labels[8].get_horizontalalignment() == "left"
        assert labels[0].get_horizontalalignment() == "center"

    def test_grid_without_powers_of_two_labels_every_column(self):
        rates = np.array([-12.0, -6.0, -3.0, 3.0, 6.0, 12.0])
        scales = np.array([0.3, 0.6, 1.2])
        ax = stm.plot.plt_rsf(self._blank(rates, scales))
        assert self._labels(ax.get_xticklabels()) == ["-12", "-6", "-3", "3", "6", "12"]
        assert self._labels(ax.get_yticklabels()) == ["0.3", "0.6", "1.2"]

    def test_anchor_labels_on_an_interpolated_grid_sit_by_log_position(self):
        # Ten anchor rates passed for a 20-column grid: still accepted, placed
        # across the drawn width with the negatives on the left half.
        data = np.zeros((2, 20, 6, 4), dtype=np.float32)
        ax = stm.plot.plt_rsf(
            data,
            rates=stm.constants.STANDARD_RATES,
            scales=stm.constants.STANDARD_SCALES,
        )
        ticks = list(ax.get_xticks())
        assert len(ticks) == 10
        assert ticks == sorted(ticks)
        assert ticks[0] == 0 and ticks[-1] == 19
        assert ticks[4] == 9 and ticks[5] == 10


class TestShowSwitch:
    @pytest.fixture
    def shown(self, monkeypatch):
        calls = []
        monkeypatch.setattr(plot_module, "_show", lambda: calls.append(True))
        return calls

    def test_rsf(self, rsf_from_tone, shown):
        stm.plot.plt_rsf(rsf_from_tone, show=False)
        assert shown == []
        stm.plot.plt_rsf(rsf_from_tone)
        assert shown == [True]

    def test_spectrogram(self, spectrogram_from_tone, shown):
        stm.plot.plt_spectrogram(spectrogram_from_tone, show=False)
        assert shown == []
        stm.plot.plt_spectrogram(spectrogram_from_tone)
        assert shown == [True]

    def test_grids(self, spectrogram_from_tone, rsf_from_tone, shown):
        stm.plot.plt_spectrogram_grid(
            [{"spectrogram": spectrogram_from_tone}], show=False
        )
        stm.plot.plt_rsf_grid([{"rsf": rsf_from_tone}], show=False)
        assert shown == []
        stm.plot.plt_spectrogram_grid([{"spectrogram": spectrogram_from_tone}])
        stm.plot.plt_rsf_grid([{"rsf": rsf_from_tone}])
        assert shown == [True, True]

    def test_unshown_figure_can_be_saved(self, rsf_from_tone, tmp_path):
        ax = stm.plot.plt_rsf(rsf_from_tone, show=False)
        out = tmp_path / "rsf.png"
        ax.figure.savefig(out)
        assert len(ax.figure.axes) >= 1
        assert out.stat().st_size > 10_000
