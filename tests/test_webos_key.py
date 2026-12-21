"""The webOS key lives in .env and is found without anyone exporting it."""

from __future__ import annotations

import stat

import pytest

from sorinity.webos_key import KEY_ENV, read_key, save_key


@pytest.fixture(autouse=True)
def no_key_in_env(monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)


def test_no_env_file_means_no_key(tmp_path):
    assert read_key(tmp_path / ".env") is None


def test_reads_the_key_in_any_shell_spelling(tmp_path):
    env = tmp_path / ".env"
    for line in (f"{KEY_ENV}=abc", f"export {KEY_ENV}=abc", f'{KEY_ENV}="abc"', f"  {KEY_ENV} = 'abc'  "):
        env.write_text(f"# a comment\nOTHER=1\n{line}\n")
        assert read_key(env) == "abc", line


def test_the_shell_wins_over_the_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(f"{KEY_ENV}=from-file\n")
    monkeypatch.setenv(KEY_ENV, "from-shell")
    assert read_key(env) == "from-shell"


def test_an_empty_value_is_no_key(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"{KEY_ENV}=\n")
    assert read_key(env) is None


def test_save_creates_a_private_file_and_reads_back(tmp_path):
    env = tmp_path / ".env"
    assert save_key("k1", env) == env
    assert read_key(env) == "k1"
    assert stat.S_IMODE(env.stat().st_mode) == 0o600


def test_save_replaces_the_old_key_and_keeps_everything_else(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"# keep me\nOTHER=1\nexport {KEY_ENV}=old\n{KEY_ENV}=\n")
    env.chmod(0o644)
    save_key("new", env)
    lines = env.read_text().splitlines()
    assert lines == ["# keep me", "OTHER=1", f"{KEY_ENV}=new"]
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    assert not (tmp_path / ".env.tmp").exists()


def test_refuses_to_save_nothing(tmp_path):
    with pytest.raises(ValueError):
        save_key("", tmp_path / ".env")
    assert not (tmp_path / ".env").exists()
