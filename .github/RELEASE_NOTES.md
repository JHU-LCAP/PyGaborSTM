<!--
The summary for the NEXT release. Rewrite it when you bump the version in
pyproject.toml; the release workflow puts it at the top of the release page
and collapses the generated PR and commit lists underneath.

Describe what the release does for someone installing it. The generated
lists already cover what changed mechanically, so this should not repeat
them.

If this file is empty or only comments, the release falls back to the
generated notes alone.
-->

0.1.2 changes the default frame hop and the scale of the RSF values.

- The spectrogram hop `frmlen_ms` defaults to 8 ms instead of 16. At 16 ms the top 32 Hz rate channel sat above the 31.25 Hz modulation Nyquist limit and mirrored onto its negative counterpart; at 8 ms the limit is 62.5 Hz. The RSF hop still advances in whole frames, so the default 10 ms request now gives 8 ms and outputs have twice as many frames as before.
- Gabor kernels are scaled by the grid cell area, so the RSF is in spectrogram units with unit gain at each kernel's own rate and scale, independent of hop and channel count. Values from 0.1.1 and earlier are larger by 1 / (dt × df) for the configuration that produced them, 1509 at the old defaults, and pickled models pick up the new scale when they rebuild their kernels. Thresholds and saved features need rescaling. Kernels wider than the spectrogram are truncated: the 0.25 cycles/octave kernels have a gain of 0.81 on the default 5.3 octave axis.
