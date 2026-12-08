# Installation

## Requirements

`hepdataset` runs on Python 3.8 or newer. The Python dependencies are installed
automatically, they are `numpy`, `scipy`, `pandas`, `tabulate`, `PyYAML`,
`tqdm`, `numba`, `mt2` and `uproot`.

The Delphes loops need more than that, since they read the events through
PyROOT and use the Delphes library directly:

- ROOT built with PyROOT enabled
- Delphes 3.5.1 or newer

Nothing else is required to read the cards, list the samples or check a
configuration.

## Installing the package

From a clone of the repository:

```bash
git clone https://github.com/ammelsayed/hepdataset.git
cd hepdataset
python -m pip install -e .
```

When ROOT comes from a local build or from a virtual environment that already
holds it, resolve nothing and only put the sources on the path:

```bash
python -m pip install -e . --no-deps --no-build-isolation
```

Either way two entry points appear, `hepds` and the older `hepdataset`. They are
the same command.

## Environment for the loops

The loops load the Delphes shared library at run time, so both ROOT and Delphes
have to be visible to the interpreter before `hepds make` is called.

```bash
source ~/root/bin/thisroot.sh
export DELPHES_HOME=/home/$USER/softwares/Delphes-3.5.1
export LD_LIBRARY_PATH=$DELPHES_HOME:$LD_LIBRARY_PATH
```

Keeping these three lines in the shell profile is the simplest arrangement. They
are not needed for `hepds check_samples` and the other check commands.

## Verifying the installation

```bash
hepds --help
```

The command prints the subcommands grouped as production, helpers and loop
stages. If it reports that `hepds` is unknown, the installation directory is not
on the `PATH`.

To confirm that the loops can see Delphes, run one stage on a single file:

```bash
hepds pyroot.delphes.basic1 <samples.yml>
```

`basic1` only counts the events and prints the branches, so a failure here means
ROOT or Delphes is not found rather than a problem with the cards.