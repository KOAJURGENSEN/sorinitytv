#!/usr/bin/env python3
"""Check that we can reach the TV and control its mute — the end of the pipeline.

    SORINITY_WEBOS_KEY=<key> scripts/webos_mute_probe.py 10.0.0.114

On the very first run omit the key and accept the pairing prompt on the TV; the
script prints the key it was issued. Put it in a gitignored .env rather than
back into this file.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

from aiowebostv import WebOsClient

KEY_ENV = "SORINITY_WEBOS_KEY"


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("host", nargs="?", default=os.environ.get("SORINITY_WEBOS_HOST", "10.0.0.114"))
    parser.add_argument("--mute", action="store_true", help="mute instead of unmuting")
    args = parser.parse_args()

    client = WebOsClient(args.host, client_key=os.environ.get(KEY_ENV))
    await client.connect()
    try:
        if not os.environ.get(KEY_ENV):
            print(f"paired — save this: export {KEY_ENV}={client.client_key}")
        channel = await client.get_current_channel() or {}
        print(f"channel: {channel.get('channelNumber')} {channel.get('channelName')}")
        print(f"app:     {await client.get_current_app()}")
        print(f"muted:   {await client.get_muted()} -> setting {args.mute}")
        await client.set_mute(args.mute)
    finally:
        await client.disconnect()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
