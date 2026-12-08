"""Card checks exposed as ``hepds check_*``.

Every function here answers one question: can this card be used as it stands?
They share a shape -- parse the card, print what was understood, print what is
wrong, return 0 when the card is usable and 1 when it is not -- so that a run
can be scripted as

    hepds check_samples samples.yml && hepds check_features readout_features.yml

Only the ROOT-free parts are exercised here where possible; the loop itself is
never entered.
"""

import argparse
import sys
from pathlib import Path


def _path(value):
    return Path(value).expanduser().resolve()


def _header(title):
    print("=" * 78)
    print(title)
    print("=" * 78)


def check_samples(argv=None):
    """Check a samples card: files exist, formats are known, yields are countable."""
    from .samples_reader import SamplesReader, print_table

    parser = argparse.ArgumentParser(
        prog="hepds check_samples",
        description="Validate a samples card and summarise what it describes.",
    )
    parser.add_argument("samples_file", help="Samples YAML card.")
    parser.add_argument("--luminosity", type=float, default=400.0,
                        help="Luminosity in fb^-1 used for the weight column.")
    parser.add_argument("--no-table", action="store_true", help="Skip the per-process table.")
    args = parser.parse_args(argv)

    path = _path(args.samples_file)
    _header("Checking samples card: %s" % path)

    reader = SamplesReader(path)
    reader.auto_save = False  # a check must not leave a .out.json behind
    data = reader.read()

    n_processes = sum(len(procs) for procs in data.values())
    n_files = sum(
        len(info.get("files", []))
        for procs in data.values()
        for info in procs.values()
    )
    n_events = sum(
        int(info.get("nb_events") or 0)
        for procs in data.values()
        for info in procs.values()
    )
    formats = {}
    for procs in data.values():
        for info in procs.values():
            fmt = info.get("format", "?")
            formats[fmt] = formats.get(fmt, 0) + 1

    print()
    print("Categories      : %d (%s)" % (len(data), ", ".join(data)))
    print("Processes       : %d" % n_processes)
    print("ROOT files      : %d" % n_files)
    print("Events          : %d" % n_events)
    print("File structures : %s" % ", ".join("%s x%d" % (k, v) for k, v in sorted(formats.items())))

    if not args.no_table:
        print()
        print_table(data, "plain", args.luminosity)

    if n_processes == 0:
        print("\nNo usable process left in the card.")
        return 1
    print("\nSamples card is usable.")
    return 0


def check_features(argv=None):
    """Check a readout-features card (the branch card)."""
    from .branches_reader import BranchesHandler

    parser = argparse.ArgumentParser(
        prog="hepds check_features",
        description="Validate a readout-features card and list the branches it defines.",
    )
    parser.add_argument("readout_features_file", help="Readout-features YAML card.")
    parser.add_argument("--inspect", action="store_true", help="Print the parsed card first.")
    parser.add_argument("--branches", action="store_true", help="Print every branch name.")
    args = parser.parse_args(argv)

    path = _path(args.readout_features_file)
    _header("Checking readout-features card: %s" % path)

    if not path.exists():
        print("File does not exist: %s" % path)
        return 1

    handler = BranchesHandler(str(path))
    if args.inspect:
        handler.print_config()
    handler.print_validation()

    int_names = handler.get_int_branch_names()
    float_names = handler.get_float_branch_names()
    print()
    print("Objects          : %s" % ", ".join(handler.objects))
    print("Integer branches : %d" % len(int_names))
    print("Float branches   : %d" % len(float_names))
    print("Total branches   : %d" % (len(int_names) + len(float_names)))

    if args.branches:
        handler.print_summary()

    if not handler.is_valid():
        print("\nReadout-features card has errors.")
        return 1
    print("\nReadout-features card is usable.")
    return 0


def check_objectsel(argv=None):
    """Object selection is not implemented yet, so there is nothing to check."""
    parser = argparse.ArgumentParser(
        prog="hepds check_objectsel",
        description="Validate an object-selection card (not supported yet).",
    )
    parser.add_argument("object_selection_file", nargs="?", help="Object-selection YAML card.")
    parser.parse_args(argv)

    print("Object selection is not implemented yet, so there is no card to check.")
    print("The object definitions currently come from the readout-features card.")
    return 2


def check_all(argv=None):
    """Check every card named by a combined card in one pass."""
    parser = argparse.ArgumentParser(
        prog="hepds check",
        description="Check the samples, readout-features, event-selection and "
                    "object-selection cards named by a combined card.",
    )
    parser.add_argument("config_file", help="Combined card, for example config_hepds.yml.")
    parser.add_argument("--luminosity", type=float, default=None,
                        help="Luminosity in fb^-1 for the weight column (default: from the card).")
    args = parser.parse_args(argv)

    from .cards import describe, load_config_card

    try:
        config = load_config_card(args.config_file)
    except Exception as error:  # noqa: BLE001 - the card is the thing being checked
        print("The combined card cannot be used as it stands: %s" % error)
        return 1

    _header("Checking the cards named by: %s" % config.source)
    print(describe(config))

    outcomes = []

    def run(label, func, func_argv):
        print()
        try:
            code = func(func_argv)
        except SystemExit as error:  # argparse refused the arguments
            code = error.code if isinstance(error.code, int) else 1
        except Exception as error:  # noqa: BLE001 - one bad card must not hide the others
            print("%s could not be checked: %s" % (label, error))
            code = 1
        outcomes.append((label, code))
        return code

    samples_argv = [str(config.samples), "--no-table"]
    if args.luminosity is not None:
        samples_argv += ["--luminosity", str(args.luminosity)]
    run("samples", check_samples, samples_argv)

    if config.readout_features is not None:
        run("readout features", check_features, [str(config.readout_features)])
    else:
        outcomes.append(("readout features", None))
        print("\nNo readout-features card named, the packaged default is used.")

    if config.event_selection is not None:
        run("event selection", check_eventsel, [str(config.event_selection)])
    else:
        run("event selection", check_eventsel, [])

    if config.object_selection is None:
        outcomes.append(("object selection", None))
        print("\nNo object-selection card named.")
    else:
        outcomes.append(("object selection", None))
        print("\nObject selection is not implemented yet, the card is not used.")

    _header("Summary")
    for label, code in outcomes:
        if code is None:
            print("  %-18s skipped" % label)
        else:
            print("  %-18s %s" % (label, "ok" if code == 0 else "FAILED"))

    return 0 if all(code in (0, None) for _, code in outcomes) else 1


def check_eventsel(argv=None):
    """Check an event-selection card: it must parse, be exclusive and non-empty."""
    from .event_selection import EventSelector

    parser = argparse.ArgumentParser(
        prog="hepds check_eventsel",
        description="Validate an event-selection card and list its channels and regions.",
    )
    parser.add_argument("event_selection_file", nargs="?", default=None,
                        help="Event-selection YAML card. Omit to check the packaged default.")
    parser.add_argument("--n-lep-max", type=int, default=4,
                        help="Largest lepton multiplicity probed for region overlaps.")
    parser.add_argument("--n-fatjet-max", type=int, default=2,
                        help="Largest fat-jet multiplicity probed for region overlaps.")
    args = parser.parse_args(argv)

    _header("Checking event-selection card: %s"
            % ("<packaged default>" if args.event_selection_file is None else args.event_selection_file))

    try:
        selector = EventSelector(None if args.event_selection_file is None
                                 else str(_path(args.event_selection_file)))
    except Exception as error:  # noqa: BLE001 - the card is the thing being checked
        print("The card cannot be used as it stands: %s" % error)
        return 1

    print("Card            : %s" % (selector.config_path or "<built in>"))
    print("Channels        : %d" % len(selector.config_file))
    print()
    for channel, data in selector.config_file.items():
        print("  %s" % channel)
        for region, spec in data["Regions"].items():
            print("    %-12s %s" % (region, spec.get("requirement", "")))
    print()
    print("Analysis keys   : %d (%s)"
          % (len(selector.ac_keys), ", ".join(selector.ac_keys)))

    try:
        selector.CheckExclusivity(n_lep_max=args.n_lep_max, n_fj_max=args.n_fatjet_max)
    except Exception as error:  # noqa: BLE001
        print("\nRegions are not exclusive: %s" % error)
        return 1

    print("\nRegions are exclusive.")
    print("Event-selection card is usable.")
    return 0