#!/usr/bin/env python3
"""Check that we can reach the TV and control its mute — the end of the pipeline.

    scripts/webos_mute_probe.py 10.0.0.114

The pairing key is read from SORINITY_WEBOS_KEY or the repo's gitignored .env.
On the very first run there is none: accept the pairing prompt on the TV and the
key it issues is saved to .env (mode 600), never printed.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from aiowebostv import WebOsClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sorinity.webos_key import read_key, save_key  # noqa: E402


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("host", nargs="?", default=os.environ.get("SORINITY_WEBOS_HOST", "10.0.0.114"))
    parser.add_argument("--mute", action="store_true", help="mute instead of unmuting")
    args = parser.parse_args()

    key = read_key()
    client = WebOsClient(args.host, client_key=key)
    await client.connect()
    try:
        if not key:
            print(f"paired; key saved to {save_key(client.client_key)}")
        try:
            channel = await client.get_current_channel() or {}
            print(f"channel: {channel.get('channelNumber')} {channel.get('channelName')}")
        except Exception as exc:   # an HDMI input has no tuner channel; mute still works
            print(f"channel: none ({type(exc).__name__})")
        print(f"app:     {await client.get_current_app()}")
        print(f"muted:   {await client.get_muted()} -> setting {args.mute}")
        await client.set_mute(args.mute)
    finally:
        await client.disconnect()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
