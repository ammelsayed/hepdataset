"""Tests for the CLI dispatcher: hepdataset.cli."""

import sys
import types

import pytest

from hepdataset import cli


class _FakeModule:
    def __init__(self, return_value):
        self._return_value = return_value
        self.calls = []

    def main(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self._return_value

    # the check_* subcommands dispatch to same-named functions in one module
    def __getattr__(self, name):
        if not name.startswith("check_"):
            raise AttributeError(name)

        def _call(*args, **kwargs):
            self.calls.append((args, kwargs))
            return self._return_value

        return _call


@pytest.fixture
def fake_module(monkeypatch):
    module = _FakeModule(41)
    seen = []

    def fake_import(name):
        seen.append(name)
        return module

    monkeypatch.setattr(cli, "import_module", fake_import)
    return module, seen


def test_no_args_prints_help(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["hepds"])
    assert cli.main() == 0
    out = capsys.readouterr().out
    assert "production" in out
    assert "check_samples" in out


def test_help_flag_prints_help(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["hepds", "--help"])
    assert cli.main() == 0
    out = capsys.readouterr().out
    assert "Available" not in out  # the grouped listing replaces the flat one
    assert "pyroot.delphes.adaptive" in out


def test_version_flag_prints_version(capsys, monkeypatch):
    monkeypatch.setattr(cli, "package_version", lambda name: "0.1.0")
    monkeypatch.setattr(sys, "argv", ["hepds", "--version"])
    assert cli.main() == 0
    assert capsys.readouterr().out.strip() == "hepds 0.1.0"


def test_version_flag_never_reaches_make(fake_module, capsys, monkeypatch):
    module, seen = fake_module
    monkeypatch.setattr(sys, "argv", ["hepds", "--version"])
    assert cli.main() == 0
    assert seen == []
    assert "hepds " in capsys.readouterr().out


def test_version_flag_without_installed_package(capsys, monkeypatch):
    def missing(name):
        raise cli.PackageNotFoundError(name)

    monkeypatch.setattr(cli, "package_version", missing)
    monkeypatch.setattr(sys, "argv", ["hepds", "--version"])
    assert cli.main() == 0
    assert capsys.readouterr().out.strip() == "hepds unknown"


def test_unknown_first_arg_routes_to_make(fake_module, monkeypatch):
    module, seen = fake_module
    monkeypatch.setattr(sys, "argv", ["hepds", "my_card.yml", "--output-dir", "out"])
    assert cli.main() == 41
    assert seen == ["hepdataset.make_dataset"]
    assert sys.argv == ["hepds make", "my_card.yml", "--output-dir", "out"]


def test_recognized_subcommand_dispatches(fake_module, monkeypatch):
    module, seen = fake_module
    monkeypatch.setattr(
        sys, "argv", ["hepds", "check_samples", "--no-table", "card.yml"]
    )
    assert cli.main() == 41
    assert seen == ["hepdataset.checks"]
    assert sys.argv == ["hepds check_samples", "--no-table", "card.yml"]


def test_check_subcommands_share_one_module(fake_module, monkeypatch):
    module, seen = fake_module
    for name in ("check_samples", "check_features", "check_eventsel", "check_objectsel"):
        monkeypatch.setattr(sys, "argv", ["hepds", name])
        assert cli.main() == 41
    assert seen == ["hepdataset.checks"] * 4


def test_none_return_treated_as_zero(fake_module, monkeypatch):
    module, seen = fake_module
    module._return_value = None
    monkeypatch.setattr(sys, "argv", ["hepds", "merge_samples", "output/"])
    assert cli.main() == 0


def test_zero_return_passes_through(fake_module, monkeypatch):
    module, seen = fake_module
    module._return_value = 0
    monkeypatch.setattr(sys, "argv", ["hepds", "pyroot.delphes.adaptive"])
    assert cli.main() == 0