# hepdataset

Software for building machine-learning ready datasets from particle physics
events.

`hepdataset` reads a list of samples, applies an object and an event selection,
computes the readout features of the surviving objects and writes one ROOT file
per sample, with the cross section and the number of generated events attached
so the files can later be normalised to an integrated luminosity.

Everything is driven from the command line through `hepds`.

```{toctree}
:maxdepth: 2
:caption: Contents

install
cli
python_api
```

## Where to start

- {doc}`install` covers the prerequisites, the installation of the package and
  the environment the Delphes loops need.
- {doc}`cli` documents the `hepds` subcommands, the configuration cards and the
  layout of the output directory.
- {doc}`python_api` is a placeholder for the Python interface, which is not
  documented yet.