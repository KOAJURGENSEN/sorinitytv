"""Optional webOS watcher: channel and foreground-app labels, for free.

The TV is already reachable over the network, so polling it gives every segment a
channel label with no annotation work — and makes it visible when someone
switches to a streaming app, which would otherwise quietly poison the data.

Two rules this module must never break:

1. It is **not** in the audio path. A TV that is off, unreachable, or unpaired
   logs once and recording continues untouched.
2. Event timestamps are *observation* times, not change times: a change is only
   localized to within one poll interval. The field is named ``observed_utc`` so
   nobody mistakes it for the moment the channel actually changed. (webOS also
   offers subscriptions, which would give exact change times — a contained
   upgrade if channel-boundary precision ever matters.)
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from datetime import datetime, timezone
from typing import Any

from ..config import DEFAULT_CHANNEL_POLL_SECONDS

log = logging.getLogger(__name__)

CLIENT_KEY_ENV = "SORINITY_WEBOS_KEY"


class ChannelWatcher:
    """Polls a webOS TV in a background thread and queues state changes."""

    def __init__(
        self,
        host: str,
        *,
        client_key: str | None = None,
        poll_seconds: float = DEFAULT_CHANNEL_POLL_SECONDS,
        max_backoff: float = 120.0,
    ) -> None:
        self.host = host
        self.client_key = client_key or os.environ.get(CLIENT_KEY_ENV)
        self.poll_seconds = poll_seconds
        self.max_backoff = max_backoff

        self._events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_state: tuple | None = None
        self._warned = False

    def start(self) -> None:
        self._thread = threading.Thread(target=self._thread_main, name="webos-watcher", daemon=True)
        self._thread.start()
        log.info("webOS watcher started for %s (every %.0fs)", self.host, self.poll_seconds)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def drain(self) -> list[dict[str, Any]]:
        """Take the events observed since the last call."""
        with self._lock:
            events, self._events = self._events, []
        return events

    # --------------------------------------------------------------- internals

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run())
        except Exception as exc:  # pragma: no cover - never kill the recorder
            log.error("webOS watcher stopped: %s", exc)

    async def _run(self) -> None:
        from aiowebostv import WebOsClient

        backoff = 5.0
        while not self._stop.is_set():
            client = WebOsClient(self.host, client_key=self.client_key)
            try:
                await client.connect()
                self._warned = False
                backoff = 5.0
                log.info("webOS connected to %s", self.host)
                while not self._stop.is_set():
                    await self._poll(client)
                    await self._sleep(self.poll_seconds)
            except Exception as exc:
                if not self._warned:
                    log.warning(
                        "webOS unavailable (%s); channel labels will be missing until it returns. "
                        "Recording is unaffected.", exc,
                    )
                    self._warned = True
                await self._sleep(backoff)
                backoff = min(backoff * 2, self.max_backoff)
            finally:
                try:
                    await client.disconnect()
                except Exception:
                    pass

    async def _sleep(self, seconds: float) -> None:
        """Sleep in short slices so stop() is responsive."""
        deadline = asyncio.get_running_loop().time() + seconds
        while not self._stop.is_set():
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return
            await asyncio.sleep(min(0.5, remaining))

    async def _poll(self, client) -> None:
        channel = await client.get_current_channel() or {}
        app = await client.get_current_app()
        source = await client.get_input()

        state = (
            _field(channel, "channelNumber"),
            _field(channel, "channelName"),
            _field(source, "appId", "id", "label"),
            _app_id(app),
        )
        if state == self._last_state:
            return
        self._last_state = state

        event = {
            "observed_utc": datetime.now(timezone.utc).isoformat(),
            "channel_number": state[0],
            "channel_name": state[1],
            "input_source": state[2],
            "app_id": state[3],
        }
        with self._lock:
            self._events.append(event)
        log.info(
            "webOS state: channel %s (%s), input %s, app %s",
            state[0], state[1], state[2], state[3],
        )


def _field(payload: Any, *names: str) -> Any:
    if not isinstance(payload, dict):
        return payload if isinstance(payload, str) else None
    for name in names:
        if payload.get(name) is not None:
            return payload[name]
    return None


def _app_id(app: Any) -> Any:
    """``get_current_app`` has returned both a dict and a bare id across versions."""
    if isinstance(app, str):
        return app
    return _field(app, "appId", "id")
