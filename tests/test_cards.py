"""Tests for the combined configuration card and the hepds card checks."""

import pytest

from hepdataset import cards, checks
from hepdataset.make_dataset import cards_from_positionals, resolve_loop_method
from conftest import REPO_DIR, TESTS_DIR


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


class TestIsConfigCard:
    @staticmethod
    def test_combined_card_is_recognised(tmp_path):
        path = _write(tmp_path, "config.yml", "samples: samples.yml\nbackend: pyroot\n")
        assert cards.is_config_card(path)

    @staticmethod
    def test_samples_card_is_not_a_combined_card(tmp_path):
        path = _write(tmp_path, "samples.yml", "Signal:\n  ggH:\n    files: []\n")
        assert not cards.is_config_card(path)

    @staticmethod
    def test_missing_file_is_not_a_combined_card(tmp_path):
        assert not cards.is_config_card(tmp_path / "absent.yml")


class TestLoadConfigCard:
    @staticmethod
    def test_paths_are_resolved_against_the_card(tmp_path):
        (tmp_path / "sub").mkdir()
        _write(tmp_path, "samples.yml", "Signal: {}\n")
        _write(tmp_path, "features.yml", "objects: {}\n")
        card = _write(
            tmp_path,
            "config.yml",
            "\n".join(
                [
                    "backend: pyroot",
                    "samples: samples.yml",
                    "readout_features: features.yml",
                    "event_selection: null",
                    "object_selection: null",
                    "output:",
                    "  directory: HepDataset",
                    "  luminosity: 137.0",
                ]
            ),
        )

        config = cards.load_config_card(card)
        assert config.samples == (tmp_path / "samples.yml").resolve()
        assert config.readout_features == (tmp_path / "features.yml").resolve()
        assert config.event_selection is None
        assert config.object_selection is None
        assert config.output_dir == (tmp_path / "HepDataset").resolve()
        assert config.luminosity == 137.0
        assert config.backend == "pyroot"

    @staticmethod
    def test_luminosity_defaults_to_400(tmp_path):
        _write(tmp_path, "samples.yml", "Signal: {}\n")
        card = _write(tmp_path, "config.yml", "samples: samples.yml\n")
        config = cards.load_config_card(card)
        assert config.luminosity == 400.0
        assert config.backend == "pyroot"
        assert config.output_dir is None

    @staticmethod
    def test_unknown_backend_is_rejected(tmp_path):
        _write(tmp_path, "samples.yml", "Signal: {}\n")
        card = _write(tmp_path, "config.yml", "samples: samples.yml\nbackend: cuda\n")
        with pytest.raises(cards.CardError):
            cards.load_config_card(card)

    @staticmethod
    def test_missing_samples_entry_is_rejected(tmp_path):
        card = _write(tmp_path, "config.yml", "backend: pyroot\nreadout_features: x.yml\n")
        with pytest.raises(cards.CardError):
            cards.load_config_card(card)

    @staticmethod
    def test_absent_card_raises(tmp_path):
        with pytest.raises(FileNotFoundError):
            cards.load_config_card(tmp_path / "absent.yml")

    @staticmethod
    def test_study1_card_names_every_card():
        config = cards.load_config_card(
            REPO_DIR / "tests" / "integration" / "study1" / "config_hepds.yml"
        )
        assert config.samples.name == "samples.yml"
        assert config.readout_features.name == "readout_features.yml"
        assert config.event_selection.name == "event_selection.yml"
        assert config.object_selection is None
        assert config.backend == "pyroot"


class TestCardsFromPositionals:
    @staticmethod
    def test_single_samples_card(tmp_path):
        samples = _write(tmp_path, "samples.yml", "Signal: {}\n")
        assert cards_from_positionals([str(samples)]) == {"samples_file": str(samples)}

    @staticmethod
    def test_single_combined_card(tmp_path):
        card = _write(tmp_path, "config.yml", "samples: samples.yml\n")
        assert cards_from_positionals([str(card)]) == {"config_file": str(card)}

    @staticmethod
    def test_three_cards_are_samples_event_readout():
        mapping = cards_from_positionals(["s.yml", "e.yml", "r.yml"])
        assert mapping == {
            "samples_file": "s.yml",
            "event_selection_config_file": "e.yml",
            "readout_features_file": "r.yml",
        }

    @staticmethod
    def test_four_cards_include_object_selection():
        mapping = cards_from_positionals(["s.yml", "o.yml", "e.yml", "r.yml"])
        assert mapping["object_selection_config_file"] == "o.yml"
        assert mapping["event_selection_config_file"] == "e.yml"

    @staticmethod
    def test_too_many_cards_is_an_error():
        with pytest.raises(SystemExit):
            cards_from_positionals(["a.yml", "b.yml", "c.yml", "d.yml", "e.yml"])


class TestResolveLoopMethod:
    @staticmethod
    def test_pyroot_delphes_selects_the_adaptive_loop():
        assert resolve_loop_method("pyroot", "delphes") == "pyroot.delphes.adaptive"

    @staticmethod
    def test_override_wins():
        assert resolve_loop_method("pyroot", "delphes", override="pyroot.delphes.basic2") == (
            "pyroot.delphes.basic2"
        )

    @staticmethod
    def test_other_backends_are_not_implemented():
        for backend in ("root", "uproot"):
            with pytest.raises(NotImplementedError):
                resolve_loop_method(backend, "delphes")

    @staticmethod
    def test_unknown_backend_is_rejected():
        with pytest.raises(ValueError):
            resolve_loop_method("cuda", "delphes")


class TestChecks:
    @staticmethod
    def test_check_features_accepts_the_packaged_card(capsys):
        card = REPO_DIR / "src" / "branches_reader" / "default_card.yml"
        assert checks.check_features([str(card)]) == 0
        assert "Readout-features card is usable" in capsys.readouterr().out

    @staticmethod
    def test_check_features_reports_a_missing_card(capsys):
        assert checks.check_features(["/does/not/exist.yml"]) == 1
        assert "does not exist" in capsys.readouterr().out

    @staticmethod
    def test_check_objectsel_is_not_supported(capsys):
        assert checks.check_objectsel(["object_selection.yml"]) == 2
        assert "not implemented yet" in capsys.readouterr().out

    @staticmethod
    def test_check_eventsel_accepts_an_exclusive_card(tmp_path, capsys):
        card = _write(
            tmp_path,
            "event_selection.yml",
            "\n".join(
                [
                    "Channels:",
                    "  1L:",
                    "    Regions:",
                    "      lep:",
                    '        requirement: "nL == 1"',
                ]
            ),
        )
        assert checks.check_eventsel([str(card)]) == 0
        assert "exclusive" in capsys.readouterr().out

    @staticmethod
    def test_check_eventsel_reports_overlapping_regions(tmp_path, capsys):
        card = _write(
            tmp_path,
            "event_selection.yml",
            "\n".join(
                [
                    "Channels:",
                    "  1L:",
                    "    Regions:",
                    "      a:",
                    '        requirement: "nL >= 1"',
                    "      b:",
                    '        requirement: "nL >= 2"',
                ]
            ),
        )
        assert checks.check_eventsel([str(card)]) == 1
        assert "cannot be used" in capsys.readouterr().out


def _combined_card(tmp_path):
    """A minimal combined card whose four cards are all usable."""
    sample_file = tmp_path / "sample.root"
    sample_file.write_text("")
    _write(
        tmp_path,
        "samples.yml",
        "\n".join(
            [
                "Signal:",
                "  sig:",
                "    format: delphes",
                "    fiducial_cross_section: 0.1",
                "    files:",
                '      - "%s"' % sample_file,
            ]
        ),
    )
    _write(
        tmp_path,
        "features.yml",
        "\n".join(
            [
                "objects:",
                "  Lepton:",
                "    count: 2",
                '    representations: ["Lepton"]',
                '    kinematics: ["Pt", "Eta", "Phi"]',
                "event-variables:",
                '  global_scalars: ["HT"]',
                "multi-objects:",
                "  Nmax: 2",
                '  combo_set: ["Lepton"]',
                "  include_same_represenations: True",
                '  basic_kinematics: ["Pt"]',
                "  2body_kinematics: [DeltaR]",
                "  include_mt2: False",
                '  mt2_object_types: ["Lepton"]',
            ]
        ),
    )
    _write(
        tmp_path,
        "event_selection.yml",
        "\n".join(
            [
                "Channels:",
                "  1L:",
                "    Regions:",
                "      lep:",
                '        requirement: "nL == 1"',
            ]
        ),
    )
    return _write(
        tmp_path,
        "config_hepds.yml",
        "\n".join(
            [
                "backend: pyroot",
                "samples: samples.yml",
                "readout_features: features.yml",
                "event_selection: event_selection.yml",
                "object_selection: null",
                "output:",
                "  directory: HepDataset",
                "  luminosity: 400.0",
            ]
        ),
    )


class TestCheckAll:
    @staticmethod
    def test_every_card_is_checked(tmp_path, capsys):
        card = _combined_card(tmp_path)
        assert checks.check_all([str(card)]) == 0
        out = capsys.readouterr().out
        assert "Summary" in out
        assert "samples            ok" in out
        assert "object selection   skipped" in out

    @staticmethod
    def test_missing_combined_card_fails(tmp_path, capsys):
        assert checks.check_all([str(tmp_path / "absent.yml")]) == 1
        assert "cannot be used" in capsys.readouterr().out