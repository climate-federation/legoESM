"""Issue #2780: the CLI must not offer subcommands that can only raise.

``legoesm test`` and ``legoesm benchmark`` drove the retired legacy
cubed-sphere core and were left as stubs that always raised ValueError.
They are removed; argparse must now reject them as unknown commands.
"""

import re
import sys

import pytest

from legoesm import cli


@pytest.mark.parametrize("argv", [["test", "williamson"], ["benchmark"]])
def test_retired_subcommand_is_rejected_by_parser(monkeypatch, capsys, argv):
    monkeypatch.setattr(sys, "argv", ["legoesm", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert f"invalid choice: '{argv[0]}'" in capsys.readouterr().err


def test_help_does_not_list_retired_subcommands(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["legoesm", "--help"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    out = capsys.readouterr().out
    # First brace group = the subcommand choices (usage precedes the rest;
    # searching all output survives usage-line wrapping).
    m = re.search(r"\{([\w,-]+)\}", out)
    assert m, f"no subcommand choices in help output: {out!r}"
    choices = set(m.group(1).split(","))
    assert "run" in choices
    assert not choices & {"test", "benchmark"}
