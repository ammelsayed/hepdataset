# Changelog

All notable changes to hepdataset are recorded here.

The format follows Keep a Changelog and the project follows Semantic
Versioning. The version line restarts at 0.1.0, so numbers below 3.0.0 are the
current line and every number from 3.0.0 up belongs to the previous one. The
two ranges are not comparable and the old releases on PyPI are yanked rather
than continued.

## [Unreleased]

## [0.1.1] - 2026-12-08

Second release of the restarted line. It adds the version flag that 0.1.0 was
missing.

### Added

- `hepds --version`, which prints the version of the installed distribution and
  is read from the package metadata rather than a constant in the source tree.

## [0.1.0] - 2026-12-08

First release of the restarted line. It carries the restructure of the source
tree and the command line that replaced the individual scripts.

### Added

- `hepds` command line with `make`, `check`, `check_samples`, `check_features`,
  `check_objectsel`, `check_eventsel`, `samples_reader` and `merge_samples`.
- The four loop stages as subcommands, `pyroot.delphes.basic1` through
  `pyroot.delphes.adaptive`.
- Combined run card, so a whole dataset comes from `hepds make config_hepds.yml`,
  with the four cards still accepted positionally.
- `format` entry in the samples card. Together with `--backend` it selects the
  loop, so `delphes` with `pyroot` reads through the adaptive stage.
- Card driven event selection, with the exclusive 0L, 1L, 2OSL, 2SSL and 3L
  channels as the default card.
- `--backend`, `--output-dir`, `--working-luminosity`, `--loop-method` and the
  background and progress options on `make`.
- Integration cards for the fifteen Monte Carlo samples of study1 under
  `tests/integration/study1`.
- Documentation site built by Read the Docs, from Markdown sources.

### Changed

- The source tree is organised around loop frameworks and input formats, so the
  loops live under `loops/pyroot/delphes`, `loops/root/delphes` and
  `loops/uproot`, and Delphes is one input format rather than the assumption.
- `branches.yml` became `readout_features.yml`, read by the branches reader.
- The entry point is `hepds`, with `hepdataset` kept as an alias.
- The output directory defaults to `HepDataset`.
- Cross sections are stored in femtobarns while the cards stay in picobarns, and
  the sample table now prints the same units as the files.

### Removed

- `core/` and `defaults/`, each package keeps its own default card.
- The `onepiece` prototypes, moved out of the tree.

### Fixed

- The loop arguments were missing from the registry, so every stage failed at
  start.
- The event-selection card was never read, the channels were hard coded.
- The adaptive stage did not unpack the branch card path.
- The metadata writer was called but never defined.