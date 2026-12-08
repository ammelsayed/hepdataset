"""
Command line entry point of HepDataset.

Usage:
    hepds <SUBCOMMAND> [ARGS...]
    hepds --version

If the first token is not a known subcommand it is treated as an argument of
``make``, so ``hepds config_hepds.yml`` and ``hepds make config_hepds.yml`` are
the same command.
"""

import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version as package_version


SUBCOMMANDS = {
    # production commands
    "make":                    ("hepdataset.make_dataset",                  "main"),
    "check":                   ("hepdataset.checks",                        "check_all"),
    "check_samples":           ("hepdataset.checks",                        "check_samples"),
    "check_features":          ("hepdataset.checks",                        "check_features"),
    "check_objectsel":         ("hepdataset.checks",                        "check_objectsel"),
    "check_eventsel":          ("hepdataset.checks",                        "check_eventsel"),
    # helpers
    "samples_reader":          ("hepdataset.samples_reader",                "main"),
    "merge_samples":           ("hepdataset.utils.merge_samples",           "main"),
    # individual loop stages, kept for development and debugging
    "pyroot.delphes.basic1":   ("hepdataset.loops.pyroot.delphes.basic1",   "main"),
    "pyroot.delphes.basic2":   ("hepdataset.loops.pyroot.delphes.basic2",   "main"),
    "pyroot.delphes.basic3":   ("hepdataset.loops.pyroot.delphes.basic3",   "main"),
    "pyroot.delphes.adaptive": ("hepdataset.loops.pyroot.delphes.adaptive", "main"),
}

GROUPS = (
    ("production", ("make", "check", "check_samples", "check_features", "check_objectsel", "check_eventsel")),
    ("helpers", ("samples_reader", "merge_samples")),
    ("loop stages", (
        "pyroot.delphes.basic1",
        "pyroot.delphes.basic2",
        "pyroot.delphes.basic3",
        "pyroot.delphes.adaptive",
    )),
)


def _version():
    """Version of the installed distribution, as reported by --version."""
    try:
        return package_version("hepdataset")
    except PackageNotFoundError:
        return "unknown"


def _print_help():
    print(__doc__.strip())
    for title, names in GROUPS:
        print("\n%s:" % title)
        for name in names:
            print("  %s" % name)
    print("\nRun 'hepds <subcommand> --help' for the options of a subcommand.")
    print("Run 'hepds --version' for the installed version.")


def main():
    argv = sys.argv[1:]

    if not argv or argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    if argv[0] in ("--version", "-V"):
        print("hepds %s" % _version())
        return 0

    sub, rest = argv[0], argv[1:]

    # Unknown first token -> treat it as an argument to `make`
    if sub not in SUBCOMMANDS:
        sub, rest = "make", argv

    module_path, func_name = SUBCOMMANDS[sub]

    # Rewrite argv so argparse inside the subcommand sees a sensible prog name
    sys.argv = ["hepds %s" % sub] + rest

    module = import_module(module_path)
    return getattr(module, func_name)() or 0


if __name__ == "__main__":
    sys.exit(main())