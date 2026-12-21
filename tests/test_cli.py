import io

from baccarat_assistant.cli import DealerCLI, main


def test_demo_runs_and_logs(tmp_path, capsys):
    assert main(["--demo", "--log-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Demo finished" in out and "Bead Plate" in out
    assert "Low confidence" in out
    assert "withdrawn" in out
    assert (tmp_path / "demo-shoe.csv").exists()
    assert (tmp_path / "demo-shoe.jsonl").exists()


def test_interactive_commands(tmp_path):
    buf = io.StringIO()
    cli = DealerCLI(log_dir=tmp_path, out=buf)
    for line in ["AS", "5H", "7D", "3C", "roadmap", "stats", "history", "log", "bogus",
                 "override ZZ 2", "help", "newshoe"]:
        assert cli.handle(line) is True
    assert cli.handle("quit") is False
    text = buf.getvalue()
    assert "TIE" in text and "Error" in text and "Commands:" in text


def test_override_hash_hand_selector(tmp_path):
    buf = io.StringIO()
    cli = DealerCLI(log_dir=tmp_path, out=buf)
    for line in ["9", "2", "K", "3", "5", "override P1 8 #1   # comment"]:
        cli.handle(line)
    assert cli.machine.committed_hands[1].slots["P1"].code == "8"
    assert cli.machine.hand.slots["P1"].code == "5"
