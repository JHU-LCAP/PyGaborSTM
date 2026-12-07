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

0.1.3 makes results easier to keep and plots easier to save.

- `RSF` and `Spectrogram` have `save` and `load`, which write the data and its axes to one `.npz` file and read it back, from GPU arrays too. The file records the pygaborstm version that wrote it.
- Every plot helper takes `show=False`, so the figure is still open to pass to `savefig`. On the inline backend of notebooks and Spyder, showing a figure also closes it, which made a `savefig` after `plt_rsf` write an empty image.
- `plt_rsf` labels the rate and scale grid it is given, one tick per octave at that octave's own column, instead of a fixed set from 2 to 32 Hz. A grid that extends below 2 Hz no longer shows a run of unlabelled columns in the middle.
