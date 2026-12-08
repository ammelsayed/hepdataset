# HepDataset

A software to convert event ROOT files into columnuar datasets ready for analysis and machine learning training and validation.

## CLI

Create your dataset with

```bash
hepds make <config_hepds.yml>
```
or, if you have sperate config files, use (in correct order)
```bash
hepds make <samples.yml>  <object_selection.yml>  <event_selection.yml>  <readout_features.yml>
```
The object-selection card is accepted and ignored until object selection is implemented.

Print the installed version with

```bash
hepds --version
```

The avalibale backends are:
```bash
--backend={root, pyroot, uproot}
```
where pyroot and uproot are Python based and root uses the original C++ ROOT framework. Only pyroot has loops so far, root and uproot stop with status 2 and a one-line reason.

Check the different config files with:

```bash
hepds check_samples <samples.yml>
hepds check_features <readout_features.yml>
hepds check_objectsel <object_selection.yml> (currently not supported)
hepds check_eventsel <event_selection.yml>
```

To check all four at once with the `config_hepds.yml` file, just use:
```bash
hepds check <config_hepds.yml>
```

### Plotting (Currently not supported)

For the plotting, two different backends are supported as well.
The pyroot backend and the matplotlib backend (with scienceplots if available, otherwise none)
The default uses pyroot, however if the software detected that you do not have ROOT installed it will fall back to matplotlib+scinceplots styles.
if the system detected that you do not have scienceplots and the required latex packages installed it will fall back to default matplotlib styles.