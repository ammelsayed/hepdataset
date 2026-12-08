#!/usr/bin/env python3
"""Build a HepDataset from a samples card and the cards that describe how to read it.

A run is described either by one combined card

    hepds make config_hepds.yml

or by the individual cards

    hepds make samples.yml event_selection.yml readout_features.yml

The readout-features card decides which branches are written, the event-selection
card decides which events survive, and every sample declares the .root structure
it is stored in. That structure, together with ``--backend``, selects the loop
implementation under ``hepdataset.loops.<backend>.<structure>``.
"""

import os
import sys
import importlib

try:
    from importlib.resources import files as resource_files
except ImportError:  # pragma: no cover - only used on Python 3.8
    from importlib_resources import files as resource_files

from pathlib import Path


def resolve_category_name(category):
    cat = str(category).lower()
    return "bkg" if cat == "background" else "sig" if cat == "signal" else "Unknown"


def _load_loop(name):
    """Import a loop module by its dotted path under hepdataset.loops.

    Accepts the fully qualified form, ``pyroot.delphes.adaptive``, or a legacy
    bare stage name such as ``adaptive_delphes``.
    """
    name = str(name)
    if name.endswith(".py"):
        name = name[:-3]
    if "." not in name:
        stage = name[:-len("_delphes")] if name.endswith("_delphes") else name
        name = f"pyroot.delphes.{stage}"
    module = importlib.import_module(f".loops.{name}", package=__package__)
    return module.loop_tree


def resolve_loop_method(backend, root_format, override=None):
    """Return the dotted loop path for one backend and one .root structure.

    ``backend`` is the framework used to read the files, ``root_format`` is the
    structure stored in them. Together they name the package that holds the loop,
    so a Delphes file read through PyROOT gives ``pyroot.delphes.adaptive``.
    """
    if override:
        return str(override)

    if backend not in ("root", "pyroot", "uproot"):
        raise ValueError(
            f"Unknown backend '{backend}'. Expected one of: root, pyroot, uproot."
        )
    if backend != "pyroot":
        raise NotImplementedError(
            f"The '{backend}' backend is not implemented yet. Only the pyroot "
            f"loops exist (hepdataset.loops.pyroot.<structure>)."
        )
    return f"{backend}.{root_format}.adaptive"


def _packaged_card(package, name):
    return str(resource_files(package).joinpath(name))


def make_dataset(
    samples_file = None,
    readout_features_file = None,
    event_selection_config_file = None,
    object_selection_config_file = None,
    config_file = None,
    backend = None,
    output_dir = None,
    working_luminosity = None,
    loop_method = None,
    run_parallel = False,
    merge_proc_samples = False,
    max_workers = None,
    n_chunks = None,
    show_progress = False,
    ):
    """Read every ROOT file named in the samples card and write one tree per sample."""

    from .cards import (
        CardError,
        DEFAULT_BACKEND,
        DEFAULT_LUMINOSITY,
        DEFAULT_OUTPUT_DIR,
        RunConfig,
        describe,
        load_config_card,
    )
    from .samples_reader                        import SamplesReader
    from .branches_reader                       import BranchesHandler
    from .object_selection                      import ObjectSelector
    from .event_selection                       import EventSelector
    from .loops.pyroot.delphes.delphes_utilis   import load_delphes
    from .loops.pyroot.delphes.parallel_loop    import run_in_parallel, hadd_files
    from .loops.pyroot.delphes.loop_utilis      import apply_loop_defaults

    # ------------------------------------------------------------------ cards
    card = load_config_card(config_file) if config_file else None

    if card is not None:
        samples_file = samples_file or card.samples
        readout_features_file = readout_features_file or card.readout_features
        event_selection_config_file = event_selection_config_file or card.event_selection
        object_selection_config_file = object_selection_config_file or card.object_selection
        backend = backend or card.backend
        working_luminosity = card.luminosity if working_luminosity is None else working_luminosity
        if output_dir is None and card.output_dir is not None:
            output_dir = card.output_dir

    if samples_file is None:
        raise ValueError("No samples card given. Pass one positionally or name it in the config card.")

    backend = (backend or DEFAULT_BACKEND).lower()
    if backend not in ("root", "pyroot", "uproot"):
        raise ValueError(f"Unknown backend '{backend}'. Expected one of: root, pyroot, uproot.")
    if backend != "pyroot":
        raise NotImplementedError(
            f"The '{backend}' backend is not implemented yet. Only the pyroot loops exist."
        )

    if object_selection_config_file is not None:
        # The card is accepted so that the documented four-card command keeps its
        # shape, but nothing reads it yet: the object definitions still come from
        # the readout-features card.
        print(f"NOTE: object-selection cards are not implemented yet, ignoring {object_selection_config_file}")
        print("      The object definitions come from the readout-features card.")
        object_selection_config_file = None

    working_luminosity = DEFAULT_LUMINOSITY if working_luminosity is None else float(working_luminosity)
    output_dir = Path(output_dir if output_dir is not None else DEFAULT_OUTPUT_DIR).resolve()

    if readout_features_file is None:
        readout_features_file = _packaged_card("hepdataset.branches_reader", "default_card.yml")
        print(f"Using the packaged default readout-features card: {readout_features_file}")
    else:
        readout_features_file = str(Path(readout_features_file).resolve())
        print(f"Reading the readout-features card: {readout_features_file}")

    features = BranchesHandler(readout_features_file)
    features.print_validation()
    if not features.is_valid():
        raise CardError(f"The readout-features card has errors: {readout_features_file}")

    if event_selection_config_file is not None:
        event_selection_config_file = str(Path(event_selection_config_file).resolve())
        print(f"Reading the event-selection card: {event_selection_config_file}")
        checker = EventSelector(event_selection_config_file)
        checker.CheckExclusivity()
    else:
        print("Using the packaged default event-selection card.")

    print()
    print(describe(RunConfig(
        samples=samples_file,
        readout_features=readout_features_file,
        event_selection=event_selection_config_file,
        object_selection=object_selection_config_file,
        output_dir=output_dir,
        luminosity=working_luminosity,
        backend=backend,
        source=config_file,
    )))
    print()

    # ------------------------------------------------------------------ samples
    print("Reading the samples card ...")
    reader = SamplesReader(str(samples_file))
    reader.auto_save = False
    Data = reader.read()

    formats = sorted({
        info["format"]
        for processes in Data.values()
        for info in processes.values()
    })
    print(f"File structures in this card: {', '.join(formats) if formats else '<none>'}")

    # ------------------------------------------------------------- loop lookup
    # The loop depends on the (backend, structure) pair, so it is resolved per
    # structure rather than once for the whole run.
    loops = {}
    for fmt in formats:
        method = resolve_loop_method(backend, fmt, override=loop_method)
        print(f"Loop for '{fmt}' files: hepdataset.loops.{method}")
        loops[fmt] = _load_loop(method)

    if "delphes" in formats:
        load_delphes()

    if run_parallel:
        print("\nNOTE: the parallel event loop is experimental and not reliable yet")
        print("      (worker results cannot be shared between processes).")
        print("      Running serially instead.\n")
        run_parallel = False

    # ------------------------------------------------------------------- run
    for category, processes in Data.items():
        prefix = resolve_category_name(category)

        for proc_name, proc_meta in processes.items():
            proc_RootFiles      = proc_meta["files"]
            proc_NbRootFiles    = len(proc_RootFiles)
            proc_totalNbEvents  = proc_meta["nb_events"]
            proc_Format         = proc_meta["format"]
            # pb -> fb
            proc_CrossSection   = proc_meta["fiducial_cross_section"] * 1000

            if not proc_RootFiles or not proc_totalNbEvents:
                continue

            loop_tree = loops[proc_Format]

            proc_eventWeight = proc_CrossSection * working_luminosity / proc_totalNbEvents
            proc_treeName    = f"{prefix}_{proc_name}"

            print("-" * 80)
            print(f"Processing : {proc_name} ({prefix})")
            print(f" Structure                      : {proc_Format} via {backend}")
            print(f" Cross section                  : {proc_CrossSection} fb")
            print(f" Total number of .root files:   : {proc_NbRootFiles}")
            print(f" Total number of events         : {proc_totalNbEvents}")
            print(f" Average weight per event       : {proc_eventWeight} (at {working_luminosity} fb^-1)")
            print("-" * 80)

            proc_paths = {}
            all_objSel, all_evtSel = [], []
            for i, sampleRootFile in enumerate(proc_RootFiles):
                if i > 0: print("-"*80)
                print(f"Sample {i+1}/{proc_NbRootFiles}")
                print("-"*80)

                sample_fileName = f"{proc_treeName}_sample{i}.root"

                call_args = dict(
                    inputRootFile=str(sampleRootFile),
                    treeName=proc_treeName,               # <-- same tree name for every sample
                    eventWeight=proc_eventWeight,
                    output_dir=str(output_dir),
                    output_file_name=sample_fileName,
                    overwrite=True,
                    show_progress=show_progress,
                    branches_config_path = readout_features_file,
                    event_selection_config_path = event_selection_config_file,
                )
                if run_parallel:
                    result = run_in_parallel(
                        loop_tree,
                        max_workers=max_workers,
                        n_chunks=n_chunks,
                        merge_method=1,
                        **call_args
                    )
                else:
                    result = loop_tree(**apply_loop_defaults(call_args))

                all_objSel.append(result["ObjectSelector"])
                all_evtSel.append(result["EventSelector"])

                for key, path in result["root_paths"].items():
                    proc_paths.setdefault(key, []).append(path)

            # Merge per-sample files with hadd
            if merge_proc_samples:
                for key, paths in proc_paths.items():
                    if key is None:
                        ac, ac_r = "", ""
                    else:
                        ac, _, ac_r = key.rpartition("_")
                    target = output_dir / ac / ac_r / f"{proc_treeName}.root"
                    target.parent.mkdir(parents=True, exist_ok=True)

                    if hadd_files(str(target), paths, max_workers=max_workers):
                        for p in paths:
                            try:
                                os.remove(p)
                            except OSError:
                                pass

            # Merge the selectors across samples and print
            if all_objSel and all_evtSel:
                merged_objSel = ObjectSelector.Merge(all_objSel)
                merged_evtSel = EventSelector.Merge(all_evtSel)
                merged_objSel.PrintObjectSelectionSummary(lum=working_luminosity, event_weight=proc_eventWeight)
                merged_evtSel.PrintEventSelectionSummary(proc_treeName, event_weight=proc_eventWeight, lum=working_luminosity)
                obj_dir = output_dir / "ObjectSelection" / proc_treeName
                obj_dir.mkdir(parents=True, exist_ok=True)
                merged_objSel.DrawObjectSelectionHistograms(output_dir=str(obj_dir))

            print(f"Finished working on {proc_name}.\n")

    print(f"Dataset written to: {output_dir}")
    return output_dir


def run_in_background(log_file):
    import subprocess
    log_path = Path(log_file).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    filtered = [a for a in sys.argv[1:] if a not in ("-b", "--background")]
    # The -u flag means "unbuffered", so every print shows up in the log the moment it happens.
    if __package__:
        # We were imported as part of a package (the normal `hepds` CLI path),
        # so re-launch as a module: `python -u -m hepdataset.make_dataset ...`
        # This preserves __package__ in the child, so relative imports keep working.
        module_name = f"{__package__}.{Path(__file__).stem}"
        argv = [sys.executable, "-u", "-m", module_name] + filtered
    else:
        # Fallback: we were genuinely run as a bare script (e.g. `python make_dataset.py`),
        # so re-exec the file as-is.
        argv = [sys.executable, "-u", os.path.abspath(__file__)] + filtered

    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    print(f"Started PID {proc.pid}; logs -> {log_path}")
    print(f"If you wish to kill this process, use: kill -TERM -- -{proc.pid}")


def cards_from_positionals(cards):
    """Map the positional cards of ``hepds make`` onto named cards.

    One card is either the combined card or the samples card on its own. Two to
    four cards are read as samples, [object selection,] event selection,
    readout features, which is the order the cards are used in a run.
    """
    from .cards import is_config_card

    if not cards:
        return {}
    if len(cards) == 1:
        only = cards[0]
        if is_config_card(only):
            return {"config_file": only}
        return {"samples_file": only}
    if len(cards) == 2:
        samples, readout = cards
        return {"samples_file": samples, "readout_features_file": readout}
    if len(cards) == 3:
        samples, event_sel, readout = cards
        return {
            "samples_file": samples,
            "event_selection_config_file": event_sel,
            "readout_features_file": readout,
        }
    if len(cards) == 4:
        samples, object_sel, event_sel, readout = cards
        return {
            "samples_file": samples,
            "object_selection_config_file": object_sel,
            "event_selection_config_file": event_sel,
            "readout_features_file": readout,
        }
    raise SystemExit(
        "Too many cards. Use one combined card, or samples "
        "[object_selection] event_selection readout_features."
    )


def main():
    import argparse
    from datetime import datetime

    parser = argparse.ArgumentParser(
        prog="hepds make",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "cards", nargs="*", metavar="CARD",
        help=(
            "One combined card, or samples [object_selection] event_selection "
            "readout_features."
        ),
    )
    parser.add_argument("--config", dest="config_file", default=None,
                        help="Combined card that names every other card.")
    parser.add_argument("--samples", dest="samples_file", default=None, help="Samples card.")
    parser.add_argument("--readout-features", dest="readout_features_file", default=None,
                        help="Readout-features (branch) card.")
    parser.add_argument("--event-selection", dest="event_selection_config_file", default=None,
                        help="Event-selection card.")
    parser.add_argument("--object-selection", dest="object_selection_config_file", default=None,
                        help="Object-selection card (not supported yet).")
    parser.add_argument("--backend", choices=("root", "pyroot", "uproot"), default=None,
                        help="Framework used to read the .root files (default: pyroot).")
    parser.add_argument("--output-dir", default=None, help="Output directory (default: HepDataset).")
    parser.add_argument("--working-luminosity", type=float, default=None,
                        help="Integrated luminosity in fb^-1 (default: 400).")
    parser.add_argument("--loop-method", default=None,
                        help="Force one loop, e.g. pyroot.delphes.basic3, ignoring backend and structure.")
    parser.add_argument("--parallel", dest="run_parallel", action="store_true",
                        help="Experimental: split the event range across processes (currently run serially).")
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--n-chunks", type=int, default=None)
    parser.add_argument("--merge-proc-samples", action="store_true",
                        help="hadd the per-sample files of one process into one file.")
    parser.add_argument("--show-progress", action="store_true")
    parser.add_argument("-b", "--background", action="store_true", help="Run in background")
    parser.add_argument("--log-file", default="hepds.log",
                        help="Log file used in background mode (default: hepds.log).")
    args = parser.parse_args()

    if args.background:
        # Parent: spawn the detached child and exit. Nothing else is printed here —
        # the header belongs to the child, whose stdout is the log file.
        run_in_background(args.log_file)
        return 0

    kwargs = cards_from_positionals(args.cards)
    for key in (
        "config_file",
        "samples_file",
        "readout_features_file",
        "event_selection_config_file",
        "object_selection_config_file",
    ):
        value = getattr(args, key)
        if value is not None:
            kwargs[key] = value
    for key in (
        "backend",
        "output_dir",
        "working_luminosity",
        "loop_method",
        "run_parallel",
        "merge_proc_samples",
        "max_workers",
        "n_chunks",
        "show_progress",
    ):
        kwargs[key] = getattr(args, key)

    # Foreground run OR the detached child (whose argv no longer contains -b).
    started = datetime.now()
    print(f"=== Started at {started.isoformat(timespec='seconds')} ===", flush=True)
    print(f"Args: {vars(args)}", flush=True)

    try:
        make_dataset(**kwargs)
    except NotImplementedError as error:
        # A backend or card kind that the software does not have yet: this is a
        # known limitation, not a crash, so it gets one line and its own status.
        finished = datetime.now()
        print(f"=== Not available at {finished.isoformat(timespec='seconds')}: {error} ===", flush=True)
        return 2
    except BaseException:
        finished = datetime.now()
        print(f"=== CRASHED at {finished.isoformat(timespec='seconds')} "
              f"(after {finished - started}) ===", flush=True)
        raise
    else:
        finished = datetime.now()
        print(f"=== Finished at {finished.isoformat(timespec='seconds')} "
              f"(total {finished - started}) ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())