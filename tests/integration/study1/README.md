The cards in this folder drive the loop tests on the study1 four-lepton samples, so that basic1, basic2, basic3 and adaptive are exercised on a real Delphes dataset before the restructured `src` tree is merged. Only the simulated samples are listed, because the ATLAS Open Data exactly-4-lepton skim of study1 is read over XRootD, carries no generator weight and lies outside what these tests can reproduce.

## Notes:

- `config_hepds.yml` names the other cards, so one command produces the dataset: `hepds make config_hepds.yml`.
- `samples.yml` holds the three ggH signal processes and the twelve ggZZ, qqZZ, ttZ and VVZ backgrounds, with the cross sections and the file paths of `examples/study1/validation.py`.
- Every sample in `samples.yml` carries `format: delphes`, which with the pyroot backend selects the loop `hepdataset.loops.pyroot.delphes.adaptive`.
- `readout_features.yml` is narrowed to a four-lepton final state, keeping four leptons, two fat-jets, four jets and MET, and it raises `Nmax` to 4 so that the four-lepton mass is booked as a combination branch.
- `event_selection.yml` defines one 4L channel with the 4e, 4mu and 2e2mu regions, which are the two opposite-sign same-flavour pairs of the study1 final state.
- Object selection keeps the default card of `src/object_selection`, and `hepds check_objectsel` reports that the card is not supported yet.
- File paths inside `samples.yml` are relative to the repository root.
- The cards are checked without touching the samples through `hepds check_samples samples.yml`, `hepds check_features readout_features.yml` and `hepds check_eventsel event_selection.yml`.
- The tests need a local Delphes installation and the sample files under `examples/`, therefore they cannot run in CI and are meant for local use.