"""Configuration cards and how a run is described.

A run is driven either by one combined card, ``config_hepds.yml``, that names
the individual cards, or by passing those cards separately on the command
line.  This module owns the combined form: it reads the card, resolves every
path against the directory holding the card, and returns a plain value object.

The individual cards keep their own readers (``samples_reader``,
``branches_reader`` for the readout features, ``event_selection``,
``object_selection``); this module only decides which file is which.
"""

import os
from pathlib import Path
from typing import Optional

import yaml


BACKENDS = ("root", "pyroot", "uproot")
DEFAULT_BACKEND = "pyroot"
DEFAULT_OUTPUT_DIR = "HepDataset"
DEFAULT_LUMINOSITY = 400.0

# keys that make a YAML file a combined card rather than a samples card
CARD_KEYS = ("samples", "readout_features", "event_selection", "object_selection")


class CardError(ValueError):
    """Raised when a configuration card is malformed."""


class RunConfig:
    """Resolved description of one run."""

    def __init__(
        self,
        samples,
        readout_features=None,
        event_selection=None,
        object_selection=None,
        output_dir=None,
        luminosity=DEFAULT_LUMINOSITY,
        backend=DEFAULT_BACKEND,
        source=None,
    ):
        self.samples = Path(samples).resolve()
        self.readout_features = None if readout_features is None else Path(readout_features).resolve()
        self.event_selection = None if event_selection is None else Path(event_selection).resolve()
        self.object_selection = None if object_selection is None else Path(object_selection).resolve()
        self.output_dir = Path(output_dir).resolve() if output_dir else None
        self.luminosity = float(luminosity)
        self.backend = str(backend).lower()
        self.source = None if source is None else Path(source).resolve()

    def __repr__(self):
        return (
            "RunConfig(samples=%r, readout_features=%r, event_selection=%r, "
            "object_selection=%r, output_dir=%r, luminosity=%r, backend=%r)"
            % (
                str(self.samples),
                None if self.readout_features is None else str(self.readout_features),
                None if self.event_selection is None else str(self.event_selection),
                None if self.object_selection is None else str(self.object_selection),
                None if self.output_dir is None else str(self.output_dir),
                self.luminosity,
                self.backend,
            )
        )


def _read_yaml(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError("Configuration card does not exist: %s" % path)
    if not path.is_file():
        raise IsADirectoryError("Configuration card is not a regular file: %s" % path)
    with open(path, "r") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        raise CardError("Configuration card is empty: %s" % path)
    if not isinstance(data, dict):
        raise CardError("Configuration card must be a mapping at the top level: %s" % path)
    return data


def is_config_card(path):
    """True when ``path`` looks like a combined card rather than a samples card."""
    try:
        data = _read_yaml(path)
    except (OSError, yaml.YAMLError):
        return False
    return any(key in data for key in CARD_KEYS)


def _resolve(value, base):
    if value is None:
        return None
    text = str(value)
    if text.lower() in ("null", "none", "default", ""):
        return None
    path = Path(os.path.expanduser(text))
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def load_config_card(path):
    """Read a combined card and resolve every path it mentions."""
    path = Path(path).resolve()
    data = _read_yaml(path)
    base = path.parent

    if "samples" not in data:
        raise CardError("Combined card %s has no 'samples' entry" % path)
    samples = _resolve(data["samples"], base)
    if samples is None:
        raise CardError("Combined card %s has an empty 'samples' entry" % path)

    output = data.get("output") or {}
    if isinstance(output, str):
        output = {"directory": output}
    if not isinstance(output, dict):
        raise CardError("'output' in %s must be a mapping or a string" % path)

    output_dir = _resolve(output.get("directory", data.get("output_dir")), base)
    luminosity = output.get("luminosity", data.get("luminosity", DEFAULT_LUMINOSITY))
    backend = data.get("backend", DEFAULT_BACKEND)

    if str(backend).lower() not in BACKENDS:
        raise CardError(
            "Unknown backend %r in %s, expected one of %s"
            % (backend, path, ", ".join(BACKENDS))
        )

    return RunConfig(
        samples=samples,
        readout_features=_resolve(data.get("readout_features"), base),
        event_selection=_resolve(data.get("event_selection"), base),
        object_selection=_resolve(data.get("object_selection"), base),
        output_dir=output_dir,
        luminosity=luminosity,
        backend=backend,
        source=path,
    )


def describe(config):
    """One-line-per-item human summary of a resolved run."""
    def show(value, fallback):
        return fallback if value is None else str(value)

    lines = [
        "backend         : %s" % config.backend,
        "samples         : %s" % config.samples,
        "readout features: %s" % show(config.readout_features, "<packaged default>"),
        "event selection : %s" % show(config.event_selection, "<packaged default>"),
        "object selection: %s" % show(config.object_selection, "<not used>"),
        "output          : %s" % show(config.output_dir, DEFAULT_OUTPUT_DIR),
        "luminosity      : %s fb^-1" % config.luminosity,
    ]
    return "\n".join(lines)