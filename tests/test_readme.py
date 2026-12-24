from pathlib import Path

from tpeleak import summarize


def test_readme_tables_match_the_results(capsys):
    summarize.main()
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8").splitlines()
    rows = [line for line in capsys.readouterr().out.splitlines() if line.startswith("|")]
    assert len(rows) > 15
    assert [row for row in rows if row not in readme] == []
