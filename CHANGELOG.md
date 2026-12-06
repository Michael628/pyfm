# Changelog

pyfm and [HadronsMILC](https://github.com/milc-qcd/HadronsMILC) share
MAJOR.MINOR: pyfm `X.Y.*` emits XML for HadronsMILC `X.Y.*`. Each repository
bumps PATCH independently. The MINOR is bumped when the set of emitted module
types or their option keys (`pyfm/tasks/hadrons/modules.py`) changes.

`pyfm.version.HADRONS_MILC_COMPAT` records the targeted MAJOR.MINOR and is
written into every Hadrons input file as `<grid><provenance>`. After a run,
`pyfm audit version <log>` checks it against the binary's version banner.

## Release process

1. Merge `develop` into `main` with `git merge --no-ff develop`, run on `main`,
   so that `main` stays the first parent. Never fast-forward `main`.
2. On `main`, commit the release-only changes: `version` in `pyproject.toml`,
   `HADRONS_MILC_COMPAT` in `pyfm/version.py` when the MINOR changes, and this
   file's section for the release.
3. Tag that commit `vX.Y.Z` (annotated). Release tags must be on
   `git log --first-parent main`. To check:
   `git rev-list --first-parent main | grep -q "$(git rev-list -n1 vX.Y.Z)"`.
4. Merge `main` back into `develop`.

`v0.1.0` (`1c561dd`) is the only exception to the first-parent rule. It was
tagged retroactively on a commit reached through `develop`.

## [Unreleased]

### Configuration
- `hadrons_lma_new` program-level split phasing: new task-level keys
  `subgrid_phases` (a count), `subgrid_phase_size` and
  `subgrid_last_phase_size` (counted in sources — a ref counts its entry's
  `noise`; both positive multiples of `subgrid_ranks`, the last defaulting
  to the resident size, and mutually exclusive with the count). The
  per-entry `subgrid_phases` key is gone: entries carrying it are rejected
  with a pointer at the program level, and entries must agree on
  `split_mpi_layout` and `subgrid_ranks`. Phasing pools every split
  entry's run refs in entry order and back-packs phases from the end —
  the short phase first (48 sources at 8/16 is [8, 8, 8, 8, 16]; a pool
  that fits the last phase is that phase alone). Placement within a phase
  is greedy by weight (noise × rungs, ties to the lowest subgrid index),
  replacing `t0 % subgrid_ranks`.
- **Breaks v0.4.0 YAML:** a `hadrons_lma_new` file that sets
  `subgrid_phases` on a `high_modes` entry now fails validation. Set it
  (or `subgrid_phase_size`) once on `tasks.hadrons_lma_new` instead.
  Phases now pool every entry's sources, so the count no longer
  multiplies per entry.
- `MUtilities::GammaMapElement` modules may carry the module-level
  `subgrid`/`splitPhase` tags (siblings of `<options>`, emitted only when
  set). No option key changes; Hadrons parses these tags for every module,
  as it has since HadronsMILC 0.4.0.

### Added
- MIT `LICENSE` file (the license `pyproject.toml` already declared).
- New task `hadrons_lma_tiered`: the TIERED channel of `hadrons_lma_new`,
  with the same config tree. Every `high_modes` entry that is not
  build-only must run `solve_cross_terms: tiered`. Its task-level boolean
  `subgrid_gather` (split-grid only) moves each phase's qualifying ranLL
  maps (operators other than the contract gamma), with their LL and LH
  contractions, to just after the phase's last tagged step, untagged. It
  relies on the phase-exit gather in the pinned Hadrons (`bf1c6bb`).
  Split programs also check at build time that every world-grid read of a
  tagged output targets a `GammaMapElement`. With `subgrid_gather` false
  the emission matches `hadrons_lma_new`.

### Changed
- Split-grid emission fixes (the split-emission issue's faults 1 and 2):
  bridges on tagged maps carry their map's `subgrid`/`splitPhase` — an
  untagged bridge ran on every rank and failed `envGet` on the subcomms
  that skipped the producer; the untagged `corr_ranLL_*` contractions
  join each phase's hoist (before the split range unphased) instead of
  serializing the subgrids inside it; cross contractions
  (`solve_cross_terms` all/tiered) re-anchor just after the first
  diagonal contraction reading their ama input (its producer under
  tiered) — always, split or not; order changes no result.
- `lma_new`'s cross-entry phase offset is removed: pooled phasing emits
  each phase once across all entries (two entries with a phase-count
  knob previously reused phase indices).
- The split-mode golden fixture is re-captured (bridges tagged,
  `corr_ranLL` hoisted, greedy placement). Non-split DIAGONAL programs
  without cross terms are byte-identical.

### Build
- Frontier (`systems/frontier/`): `rocm/7.0.2` (was 6.3.1) and
  `cray-hdf5/1.14.3.9` (was 1.12.2.11). `env.sh` prepends
  `${ROCM_PATH}/lib` to `LD_LIBRARY_PATH` so hipcc-built binaries,
  including configure's conftest, find `libamdhip64.so.7`. Grid configure
  adds `LIBS="-lrocsolver"`.

## [0.4.0] - 2026-10-27

Pairs with HadronsMILC `v0.4.0` (`d1131d7`), which pins Grid `8b53f2c` and Hadrons `69d0771` (both tagged `hadronsmilc/v0.4.0`).

### Interface
- Requires HadronsMILC 0.4. `MFermion::StagGaugeProp` and
  `MContraction::StagMeson` gain an optional `splitPhase` option, emitted only
  in phased split-grid schedules and parsed by the pinned Hadrons (split-phase
  module tagging).
- New `highmode_v2` key `subgrid_phases` (task `hadrons_lma_new`): partitions
  the split-grid source refs into N phases, each emitted as its own block of
  hoisted world-grid producers followed by the sorted tagged modules, so every
  phase's producers exist at Hadrons' per-phase pre-scatter. Chunks are sized
  in multiples of `subgrid_ranks` where possible and keep draw order for bias
  interleaving. Requires `split_mpi_layout` and `subgrid_ranks`; all
  `high_modes` entries must agree on N (entry i's phase k is emitted as
  `i*N + k`). `hadrons_lmi` rejects the key. Emission is byte-identical when
  it is unset.

### Fixed
- Split-grid `highmode_v2` runs hoist every world-grid producer of a
  tagged-consumer input (per-source noise, meson-field guess producers and the
  `GammaMapElement` bridges on them) ahead of the sorted quark/contraction
  block, so all of them exist at Hadrons' pre-scatter pass and no world
  collective is needed mid-phase. Non-split emission is unchanged.
- `<grid><provenance>` `pyfmVersion` is read from the checkout's
  `pyproject.toml` before the installed dist metadata, so an editable develop
  install no longer reports the previous release's version.

### Build
- Aurora (`systems/aurora/configure-params.sh`): Grid configure drops
  `-fsycl-device-lib=all` from `LDFLAGS` and `-fno-exceptions` from `CXXFLAGS`.

### CLI
- `nanny submit -i/--input` now accepts multiple input files (repeat the flag,
  e.g. `-i a.xml -i b.xml`); all files are joined space-separated into the
  `INPUTLIST` environment variable, matching the format `make_inputs` already
  sets for nanny-loop submissions. A single `-i FILE` still works as before.

## [0.3.0] - 2026-10-10

Pairs with HadronsMILC `v0.3.0` (`4a19a15`), which pins Grid `d67dd20` (tagged
`hadronsmilc/v0.3.0`) and Hadrons `3a09801` (unchanged since
`hadronsmilc/v0.2.0`; Hadrons shipped no v0.3.0 tag).

### Interface
- Requires HadronsMILC 0.3. New module types emitted: `MFermion::SpinTaste`,
  `MUtilities::EigenPackCBPairs`, `MUtilities::GammaMapElement`,
  `MIO::LoadMesonField`, `MFermion::StagLMAMesonFieldProp`,
  `MFermion::StagGaugePropLegacy` and `MContraction::StagMesonLegacy`.
- New task `hadrons_sib_mf`: SIB meson fields with three-point contraction
  support (connected HVP `V.S.V`), `split_noise` mode and full-volume noise
  batch addressing.
- New task `hadrons_lma_new`: SpinTaste-map-driven `meson_v2`/`highmode_v2`
  LMA flow with file-driven low modes (`low_mode_method=load`) and
  `build_lh_cache` cache synthesis (including a `cache_only` pathway with
  `skip_high_modes`).
- `bias_config` is replaced by a multi-entry `high_modes` list; `high_modes`
  operations must be nested under `operations:`.
- `cross_terms` is split into `mass_cross_terms` and `solve_cross_terms`,
  with a `chain_cg_solves` toggle for independent high-mode CG solves.

### Fixed
- Sink suffix for multi-highmode entries no longer collapses distinct
  high-mode entries.
- Default high-modes label and CB-pair prefixing no longer collide on module
  names; loader mass substitution uses the prefix-removed value in
  `highmode_v2`.
- Cross-mass labels are emitted in canonical raw-key order; solve-cross
  semantics hardened after the cross-terms split.

## [0.2.0]

Pairs with HadronsMILC `v0.2.0` (`d6503a6`), which pins Grid `7f82b1ee` and
Hadrons `3a098015` (both tagged `hadronsmilc/v0.2.0`).

### Interface
- Requires HadronsMILC 0.2. New module types emitted: `MGauge::HISQSmear`,
  `MIO::LoadMilc`, `MIO::SaveIldg`.
- `MAction::ImprovedStaggeredMILC` emits only `mass`, `gaugefat` and
  `gaugelong`. The removed `c1`/`tad`/`twist` parameters are no longer written.
- Split-grid runs emit `<parameters><split><mpiSplit>` and per-module
  `<subgrid>`. These are parsed by the pinned Hadrons (`feature/split-grid-integration`).
- Never released: `MAction::HighlyImprovedStaggeredMILC` (pyfm
  `20dbe52`..`918a129`), which paired only with transient HadronsMILC develop commits.

### Added
- `pyfm.__version__` and the `pyfm.version` module (`HADRONS_MILC_COMPAT`,
  `git_sha`, `build_provenance`, `parse_run_log`).
- `<grid><provenance>` in every Hadrons input file, with leaves `pyfmVersion`,
  `pyfmSha` (`git describe --always --dirty`, or `unknown`), `hadronsMilcCompat`
  and `generated` (UTC). Binaries that predate HadronsMILC's version checks
  ignore it.
- `pyfm --version`.
- `pyfm audit version LOG`, which reports the HadronsMILC/Grid/Hadrons version
  lines and the provenance from a run log. It exits 1 on a MAJOR.MINOR mismatch
  and reports `unknown` for binaries without a version banner.
- `bias_config` on LMI tasks (`tasks.bias` YAML block): `nbias` seeded random
  wall sources as a second high-mode configuration. Uses existing module types
  only; output is unchanged when `bias` is unset.
- `pyfm export convert --average`.
- `pyfm task aggregate --generate-manifest`, which writes manifest sidecars
  from existing processed files without re-aggregating.

### Changed
- Data I/O refactor: the chunked HDF5 loader uses a fork-pinned process pool,
  and HDF5 files are opened with `locking=False` for concurrent loads.
- Requires `h5py>=3.5` (was `>=2.10.0`).

### Behavior
- HadronsMILC 0.2 clamps the `MSolver::StagMixedPrecisionCG` inner tolerance to
  `max(residual, 1e-7)`. pyfm's default `residual` of `1e-8`
  (`pyfm/tasks/hadrons/types.py`) is below that floor, so default runs are affected.

### Removed
- `setup.py` and `requirements.txt`. `pyproject.toml` is the only metadata
  source, and `Requires-Python` is now `>=3.12` (setup.py had leaked `>=3.11`).

### Known issues
- `em_field()` emits `MGauge::StochEm`, which neither pinned Hadrons registers.
  It has no callers.

## [0.1.0]

`1c561dd`, retroactive baseline. Pairs with HadronsMILC `v0.1.0` (`40877b8`),
which pins Grid `149dbd82` and Hadrons `9371ba59`. It has no runtime version
metadata, and `pyproject.toml` declared `0.1.0`.
