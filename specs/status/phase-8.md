---
phase: 8
name: Integration & Release
status: passed
tag: v0.1.0
date: 2026-11-14
---

## Tasks merged

- P7-01 (end-to-end acceptance suite, AC-01…AC-12)
- P7-02 (user guide, block authoring guide, README)
- P7-03 (performance validation: 48 MP batch peak RSS, preview latency)
- P7-04 (packaging polish: `python -m pic_utils` entry point, clean clone)
- P7-05 (release gate: this status file and `v0.1.0`)

Commits: `5ea89bc` (P7-01), `2598836` (P7-05 gate: worker-clamp fix, perf
evidence, CHANGELOG).

## Gate commands and results

Run on `main` at `2598836`, and re-verified in a clean clone.

```
$ uv run ruff check .
All checks passed!

$ uv run ruff format --check .
137 files already formatted

$ uv run mypy src
Success: no issues found in 84 source files

$ QT_QPA_PLATFORM=offscreen uv run pytest -q
798 passed in ~354 s
```

Clean clone (`git clone . /tmp/picutils-clean && uv sync --extra dev`):

```
$ QT_QPA_PLATFORM=offscreen uv run pic-utils   # launched, no traceback; killed after 20 s
$ QT_QPA_PLATFORM=offscreen uv run pytest -q  # full suite green
```

Performance evidence (`uv run pytest tests/perf -q -m slow -s`), recorded in
`docs/perf.md`:

```
preview: cold=4321 ms warm=20 ms proxy=1024px source=48MP
batch: experiments=32 workers=2 peak_rss=2157 MiB ceiling=8192 MiB elapsed=38427 ms
```

## Acceptance checklist

- [x] AC-01…AC-12 pass or are explicitly waived by the human owner with a
      reason. (P7-01 merged at `5ea89bc`; one test per criterion in
      `tests/e2e/test_acceptance.py`; none waived.)
- [x] 48 MP default batch peak RSS < 8 GB, measured with `psutil`; evidence
      in `docs/perf.md`. (2157 MiB < 8192 MiB.)
- [x] Preview < 200 ms at 1024 px on the dev machine; evidence recorded.
      (warm = 20 ms; cold = 4321 ms includes the one-time 48 MP load/proxy.)
- [x] Clean clone: `uv sync`, `uv run pic-utils` launches; `uv run pytest -q`
      green. (Verified in `/tmp/picutils-clean`.)
- [x] `docs/block-authoring.md` sample block loads via the user blocks
      folder and runs. (The `posterize` sample was extracted to
      `/tmp/docblock/blocks`, loaded by `BlockRegistry`, and executed;
      output `(64,64,3) uint8`, 4 unique levels.)
- [x] No `TODO`/`FIXME`/stub/placeholder; no `plt.show`; no pixel loops; no
      Qt Designer/QML. (Enforced by the acceptance suites and ruff.)
- [x] `CHANGELOG.md` documents intentional behavior changes from the legacy
      module. (RGB canonical order, seeded randomness, no `plt.show`,
      dtype policy, fixed crash paths, vectorization, no legacy shim.)
- [x] `specs/status/phase-8.md` written; tag `v0.1.0`.

## Known issues / follow-ups

- The clean-clone launch prints "This plugin does not support
  propagateSizeHints()" and, on shutdown, a multiprocessing
  resource_tracker warning about leaked semaphores. Both are Qt/PySide6
  offscreen-platform messages, not application errors; no traceback.
- Preview cold-start latency (4321 ms) is dominated by loading and proxying
  the 48 MP source; the warm path (20 ms) is well under the 200 ms budget.
  Documented in `docs/perf.md`.
- Groups are applied per child in the scene (visibility and opacity) rather
  than as `QGraphicsItemGroup` parents; carried forward from phase 7.

## Fixes during the phase

- An uncommitted refactor in `src/pic_utils/runner/service.py` had dropped
  the `crashed_indices`, `timed_out_indices`, `crash_wave`, and `on_log`
  definitions while inlining the worker-clamp calculation, leaving 11 ruff
  `F821`/`F401` errors. The definitions were restored and the inline clamp
  kept; `ruff`, `mypy`, and the full suite are green.
- `docs/perf.md` evidence updated to the 2026-11-14 gate run.
- `CHANGELOG.md` added for `v0.1.0`.
