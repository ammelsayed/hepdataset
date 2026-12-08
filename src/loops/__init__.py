"""Loop backends.

Each backend lives under ``loops/<framework>/<format>/`` and exposes a
``loop_tree(**loop_args)`` entry point together with a ``main()`` CLI
wrapper, so that ``make_dataset`` can select one by its dotted path.
"""
