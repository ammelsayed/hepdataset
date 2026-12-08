# Command line

The entry point is `hepds`. Its first argument is a subcommand:

```text
hepds make
hepds check
hepds check_samples
hepds check_features
hepds check_objectsel
hepds check_eventsel
hepds samples_reader
hepds merge_samples
hepds pyroot.delphes.basic1
hepds pyroot.delphes.basic2
hepds pyroot.delphes.basic3
hepds pyroot.delphes.adaptive
```

When the first argument is not one of them it is passed to `make`, so
`hepds config_hepds.yml` and `hepds make config_hepds.yml` are the same command.

`hepds --version` prints the version of the installed package and reads nothing
else, so it works before any card exists. `hepds --help` lists the subcommands
grouped by purpose.

## Configuration cards

A run is described by four YAML cards. Only the first and the last two are
needed today, since the object selection is not implemented yet.

### samples card

Each entry names one process, the files it lives in and the structure of those
files:

```yaml
Signal:

  ggH_4e:
    fiducial_cross_section: 0.0001048          # [pb]
    fiducial_cross_section_err_high: 0.0
    fiducial_cross_section_err_low: 0.0
    flat_k_factor: 1.0
    differential_k_factors: null
    inclusive_cross_section: null
    format: delphes
    files:
      - examples/study1/ggH_4e_LO/Events/test1/tag_1_delphes_events.root
```

`format` declares the structure of the `.root` file and only `delphes` is
understood at the moment. Together with `--backend` it selects the loop, so
`format: delphes` with `--backend pyroot` is read by
`hepdataset.loops.pyroot.delphes.adaptive`. A missing `format` prints a warning
and falls back to `delphes`, an unknown value is an error.

Cross sections are in picobarns. The output stores femtobarns, so the numbers in
the files are a factor of a thousand larger.

Relative paths inside a card are resolved against the directory that holds the
card, not against the working directory.

### readout-features card

The card lists the objects to build, how many of each, and which quantities are
read for them:

```yaml
objects:

  Lepton:
    count: 4
    representations: ["Lepton"]
    kinematics: ["ElectronTag", "MuonTag", "Pt", "Eta", "Phi", "M", "Energy", "Charge", "IsolationVar"]
```

`count` fixes how many slots of that object are written to the output, so the
branch layout of the resulting files is fixed by the card rather than by the
content of the events. Passing `Nmax` to an object additionally writes the
invariant mass of every combination of that many slots, which is how
`M_Lepton0_Lepton1_Lepton2_Lepton3` appears in a four-lepton dataset. The
optional MT2 block needs every object type it mentions to be listed both under
`objects` and in the combination set, otherwise the card is rejected.

### event-selection card

The card holds named channels, each with named regions and a requirement:

```yaml
Channels:

  4L:

    Regions:

      4e:
        requirement: (nEle == 4) & (QL == 0)

      4mu:
        requirement: (nMu == 4) & (QL == 0)

      2e2mu:
        requirement: (nEle == 2) & (nMu == 2) & (QL == 0)
```

Requirements are Python expressions over the object multiplicities and the
charges, `nL`, `nEle`, `nMu`, `QL`, and the per-object counts `nEle1` to `nEle5`
and `nMu1` to `nMu5`. The jet counters `nJ`, `nBJ`, `nCJ` and `nTauJ` exist but
are always zero for now. Regions are written to separate output directories, so
one event belongs to one region; overlapping regions do not duplicate events
into several datasets.

### object-selection card

Accepted and ignored. `hepds check_objectsel` exits with a message saying so, and
`hepds make` prints a note and proceeds with the default object selection.

## Running a dataset

The combined card names every other card and the run settings:

```yaml
backend: pyroot

samples: samples.yml
readout_features: readout_features.yml
object_selection: null            # not implemented yet
event_selection: event_selection.yml

output:
  directory: HepDataset
  luminosity: 400.0               # fb^-1
```

```bash
hepds make config_hepds.yml
```

The separate cards can be given positionally instead, in the order samples,
object selection, event selection, readout features. Because the object
selection is not read yet, the three-card form is the one to use:

```bash
hepds make samples.yml event_selection.yml readout_features.yml
```

The same cards can be named explicitly with `--samples`, `--object-selection`,
`--event-selection` and `--readout-features`.

### Options of `make`

`--backend {root,pyroot,uproot}` chooses the framework that reads the files. The
default is `pyroot`, and it is currently the only one with loops implemented;
`root` and `uproot` exit with a message.

`--output-dir` overrides the output directory, `HepDataset` by default, and
`--working-luminosity` the integrated luminosity in inverse femtobarns, 400 by
default.

`--loop-method` forces a single stage, for instance `pyroot.delphes.basic3`, and
ignores both the backend and the declared format of the samples.

`--parallel` with `--max-workers` and `--n-chunks` is experimental and falls back
to a serial run, because the ROOT objects built by a worker cannot be returned
across the process boundary.

`--merge-proc-samples` merges the files of the same process with `hadd` after the
run, `--show-progress` prints the event count, and `-b` with `--log-file` sends a
long run to the background with the output recorded in `hepds.log`.

## Checking the cards

Every card can be validated on its own, without reading any event:

```bash
hepds check_samples samples.yml
hepds check_features readout_features.yml
hepds check_eventsel event_selection.yml
hepds check config_hepds.yml
```

`check` takes the combined card and summarises all four cards, reporting the
object selection as skipped. Each command prints the parsed content and exits
with a non-zero status when the card is rejected. `check_samples` also reports
the number of events found in each file and the total cross section of the
sample set.

## Loop stages

The four stages expose the pipeline in the order the data flows through it, and
are meant for development rather than production:

- `basic1` opens the files and counts the events, without reading any branch.
- `basic2` reads the branches and prints the objects of a few events, without
  applying a selection.
- `basic3` applies the object and event selection and writes the output.
- `adaptive` is what `make` calls: it runs the stages in the order the cards
  require and writes the metadata and the run log.

## Output layout

A run writes one directory per selected channel and region, with one file per
sample:

```text
HepDataset/
  4L/4e/ggH_4e_sample0.root
  4L/4mu/ggH_4mu_sample0.root
  EventSelection/ggH_4e_sample0.root
  ObjectSelection/ggH_4e/lepton_multiplicity.png
```

The channel directories hold the dataset, one tree per sample, with the
kinematic branches of the selected objects. `EventSelection` keeps the cutflow of
every sample. `ObjectSelection` keeps the control plots of the object selection,
one directory per sample.

Each file carries the cross section, the number of generated events and the
luminosity in its metadata, so the dataset is normalised without going back to
the samples card.