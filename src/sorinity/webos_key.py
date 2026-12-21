"""The webOS pairing key, kept in the repo's gitignored ``.env`` so nobody handles it.

The TV issues the key once, when its on-screen pairing prompt is accepted, and
anyone holding it can control the TV without a prompt: it is a secret, so it
lives in ``.env`` (gitignored, mode 600), never in source. Everything that talks
to the TV reads it through :func:`read_key` -- the shell's
``SORINITY_WEBOS_KEY`` if set, otherwise ``.env`` at the repo root -- and a first
pairing stores the issued key with :func:`save_key`, so it is never printed,
copied or exported by hand.
"""

from __future__ import annotations

import os
from pathlib import Path

KEY_ENV = "SORINITY_WEBOS_KEY"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"   # src/sorinity/ -> repo root


def _parse(line: str) -> tuple[str, str] | None:
    """``NAME=value`` (optionally ``export``-ed and quoted) -> (NAME, value); else None."""
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    if line.startswith("export "):
        line = line[len("export "):].lstrip()
    name, sep, value = line.partition("=")
    if not sep:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1]
    return name.strip(), value


def read_key(env_file: Path = ENV_FILE) -> str | None:
    """The pairing key: the environment wins, then ``.env``; None if neither has one."""
    if os.environ.get(KEY_ENV):
        return os.environ[KEY_ENV]
    try:
        lines = Path(env_file).read_text().splitlines()
    except FileNotFoundError:
        return None
    for line in lines:
        parsed = _parse(line)
        if parsed and parsed[0] == KEY_ENV and parsed[1]:
            return parsed[1]
    return None


def save_key(key: str, env_file: Path = ENV_FILE) -> Path:
    """Store ``key`` in ``.env`` (replacing any earlier one, keeping other lines), mode 600."""
    if not key:
        raise ValueError("no key to save")
    path = Path(env_file)
    try:
        lines = path.read_text().splitlines()
    except FileNotFoundError:
        lines = []
    lines = [ln for ln in lines if (_parse(ln) or ("",))[0] != KEY_ENV]
    lines.append(f"{KEY_ENV}={key}")
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    os.chmod(tmp, 0o600)        # O_CREAT's mode does not apply to an existing tmp
    os.replace(tmp, path)
    return path
