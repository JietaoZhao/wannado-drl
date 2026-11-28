import json
from pathlib import Path

import numpy as np

from wannado.drl.cli import main
from wannado.drl.workspace.inventory_example import make_env


def test_inventory_controller_cli_creates_a_review_without_training(tmp_path, capsys):
    out = tmp_path / "decision"
    argv = ["accept", "--example", "inventory", "--episodes", "4", "--out", str(out), "--json"]
    assert main(argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["verdict"]["passed"]
    assert len(result["verdict"]["runs"]) == 3
    html = Path(result["files"]["html"])
    before = html.read_bytes()
    assert main(argv) == 2
    assert "new --out" in json.loads(capsys.readouterr().out)["error"]
    assert html.read_bytes() == before


def test_accept_input_error_preserves_user_output(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("TEST_ACCEPT_KEY", raising=False)
    dest = tmp_path / "unwritten"
    rc = main(["accept", "--example", "inventory", "--out", str(dest),
               "--signing-key-env", "TEST_ACCEPT_KEY", "--json"])
    assert rc == 2 and "TEST_ACCEPT_KEY" in json.loads(capsys.readouterr().out)["error"]
    assert not dest.exists()


def test_inventory_uses_matched_exogenous_demand_and_records_costs():
    small, large = make_env(), make_env()
    small.reset(seed=63)
    large.reset(seed=63)
    for day in range(28):
        low, _, _, _, _ = small.step(0)
        high, reward, terminal, truncated, info = large.step(5)
        np.testing.assert_equal(low[1], high[1])
        assert reward == sum(info["reward_terms"].values())
        assert all(0 <= value <= 1 for value in info["task_metrics"].values())
        assert terminal == (day == 27) and not truncated


def test_recipient_verifies_a_moved_package_and_refuses_a_changed_report(tmp_path, capsys, monkeypatch):
    keyvar = "LOCAL_RECEIVER_TEST_KEY"
    monkeypatch.setenv(keyvar, "fixture")
    assert main(["accept", "--example", "inventory", "--episodes", "2", "--out", str(tmp_path / "one"),
                 "--signing-key-env", keyvar]) == 0
    capsys.readouterr()
    moved = tmp_path / "received"
    (tmp_path / "one").rename(moved)
    check = ["review", str(moved), "--require-signature", "--signing-key-env", keyvar, "--json"]
    assert main(check) == 0
    assert json.loads(capsys.readouterr().out)["gate_passed"] is True
    assert main([*check, "--baseline", str(moved)]) == 0
    assert json.loads(capsys.readouterr().out)["comparable"]
    (moved / "review.html").write_text("revised without approval")
    assert main(check) == 1
    assert not json.loads(capsys.readouterr().out)["valid"]


def test_review_requires_a_key_when_authentication_is_requested(tmp_path, capsys):
    assert main(["review", str(tmp_path), "--require-signature", "--json"]) == 2
    assert "signing-key-env" in json.loads(capsys.readouterr().out)["error"]


def test_handoff_cli_requires_the_trusted_key_before_reading_assets(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("NO_HANDOFF_KEY", raising=False)
    args = ["handoff", "--review", str(tmp_path), "--policy", "missing.pt", "--replay", "missing.npz",
            "--out", str(tmp_path / "shadow"), "--signing-key-env", "NO_HANDOFF_KEY", "--json"]
    assert main(args) == 2
    assert "NO_HANDOFF_KEY" in json.loads(capsys.readouterr().out)["error"]
    assert not (tmp_path / "shadow").exists()
