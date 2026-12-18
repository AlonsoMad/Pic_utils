# Changelog

All notable changes to this project are documented here. The format follows
Keep a Changelog; versions follow SemVer.

## [0.1.0] — 2026-11-14

First release. Pic Utils is a local, offline desktop laboratory for
experimental image art: parametric pipelines of small Python **blocks** run
as seeded batches (Lab mode), and accepted results are composed on a layered
canvas and exported (Canvas mode).

### Added

- **Lab mode**: sources, a pipeline editor with undo, per-parameter controls
  generated from block annotations (sliders, choices, colors, seeds, mask
  bindings, sweep/vary), a debounced preview pane, run controls with
  cancel, and a results grid with lazy thumbnails, curation, trash/restore,
  and compare. Projects save/load with relink and shipped presets.
- **Canvas mode**: layered composition with move/scale/rotate/flip, z-order,
  opacity, six blend modes, masks, groups, crop/resize, undo/redo, save and
  reopen (`.pucanvas` + content-addressed `.assets` folder), and full
  resolution export to PNG/JPEG/TIFF with sRGB ICC.
- **Blocks**: decorator API (`@block`) with `IntRange`, `FloatRange`,
  `Choice`, `Color`, `Seed`, and mask-binding annotations; built-in blocks
  (`channel_permute`, `permutation_grid`, `conditional_overlay`,
  `double_exposure`, `overlay`, `brightness_mask`, `channel_mask`,
  `color_range_mask`, `segment`); hot reload of the user blocks folder
  without restart, with per-file last-good recovery.
- **Runner**: supervised worker pool with per-experiment timeout, crash
  recovery, memory-budget worker clamping, shared-memory sources, atomic
  result writes, and stable error codes (`block.raised`,
  `block.invalid_output`, `block.timeout`, `worker.crashed`).
- **Packaging**: `uv`-managed project, `pic-utils` / `python -m pic_utils`
  entry points, English/Spanish UI with restart-free language switching.
- **CI quality gate**: tests run with coverage in CI and the build fails
  below 90% coverage or on any failing test; deploys are blocked until the
  whole matrix is green.

### Changed (intentional behavior changes from the legacy `pic_utils.py`)

These are deliberate fixes, not regressions; they are called out per the
modernization plan:

- Canonical channel order is **RGB everywhere internally**; BGR conversion
  happens only at the OpenCV I/O boundary. The legacy module silently
  corrupted color when a cv2-loaded (BGR) image was passed to
  `overlay_images` / `conditional_overlay`.
- All randomness is **seeded** (`np.random.default_rng(seed)`);
  `segment_and_color(apply_modular_effect=True)` ignored its `random_state`
  in the legacy module.
- Library code no longer calls `plt.show()`; visualization is the app's job.
- Canonical dtype is `uint8` at API boundaries, `float32` in `[0,1]` inside
  math-heavy ops.
- Fixed legacy crash paths: `double_exposure` broadcast error on mismatched
  image sizes, and modulo-by-zero when a randomly chosen module was 0.
- Sources accept BMP and WebP as documented; previously only PNG/JPEG/TIFF
  loaded, so a BMP source failed the preview pane and was skipped by runs.
- The results grid wires the §9.4 shortcuts: `Enter` opens the selected
  result in the full-resolution viewer and `Space` toggles the A/B compare;
  both existed as widgets and spec'd gestures but were never connected.
- Per-superpixel mean and per-cluster copies are vectorized; peak memory of
  the segmentation path no longer scales as N × H×W×3.
- The legacy single-file module was replaced by the `src/pic_utils/` package;
  no compatibility shim is kept.
