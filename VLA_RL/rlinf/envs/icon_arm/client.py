# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Websocket client for the ICON xArm robot env server.

The robot side (``scripts/hardware/rl_env_server.py`` in the pi05_taco repo, or
``mock_server.py`` here) owns the arm; this is the request/response channel the env uses
to reach it. Frames are msgpack with numpy arrays (``openpi_client.msgpack_numpy``).

Every request carries an id that is unique to this process. If the connection drops while
a request is in flight, the client reconnects and re-sends the SAME request: the server
answers a repeated id from its cache, so a chunk is never executed twice.
"""

import time
import uuid
from typing import Any

import websockets.exceptions
import websockets.sync.client
from openpi_client import msgpack_numpy

from rlinf.utils.logging import get_logger

PROTOCOL_VERSION = 1


class RobotServerError(RuntimeError):
    """The robot server answered ``ok: False``."""


class RobotEnvClient:
    def __init__(
        self,
        host: str,
        port: int,
        connect_timeout_s: float = 1800.0,
        retry_interval_s: float = 3.0,
    ):
        self._uri = f"ws://{host}:{port}"
        self._connect_timeout_s = connect_timeout_s
        self._retry_interval_s = retry_interval_s
        self._session = uuid.uuid4().hex[:12]
        self._counter = 0
        self._ws = None
        self._logger = get_logger()

    def _connect(self):
        deadline = time.monotonic() + self._connect_timeout_s
        announced = False
        while True:
            try:
                self._ws = websockets.sync.client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    # Keepalive from this side only: a dead link (robot PC down, tunnel
                    # gone) is noticed within ~80 s instead of blocking recv() forever,
                    # and the idle connection survives a long PPO update. The server
                    # answers pings from its reader thread even while a reset is waiting
                    # for the operator.
                    ping_interval=20,
                    ping_timeout=60,
                    open_timeout=10,
                )
                self._logger.info(f"[icon_arm] connected to robot server {self._uri}")
                return
            except (OSError, websockets.exceptions.WebSocketException, TimeoutError) as e:
                if time.monotonic() > deadline:
                    raise ConnectionError(
                        f"robot env server {self._uri} unreachable for "
                        f"{self._connect_timeout_s:.0f} s: {e!r}"
                    ) from e
                if not announced:
                    self._logger.warning(
                        f"[icon_arm] waiting for robot server {self._uri} ({e!r}); "
                        "start rl_env_server.py on the robot PC (and the ssh -R tunnel, "
                        "if env.*.server.host is 127.0.0.1)"
                    )
                    announced = True
                time.sleep(self._retry_interval_s)

    def _close(self):
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:  # noqa: BLE001
                pass
            self._ws = None

    def call(self, cmd: str, **payload: Any) -> dict:
        """Send one request and block for its response (re-sending across reconnects)."""
        self._counter += 1
        request = msgpack_numpy.packb(
            {"id": f"{self._session}-{self._counter}", "cmd": cmd, **payload}
        )
        warned = False
        while True:
            if self._ws is None:
                self._connect()
            try:
                self._ws.send(request)
                response = msgpack_numpy.unpackb(self._ws.recv())
            except (OSError, websockets.exceptions.ConnectionClosed) as e:
                # Also the answer of a server that is still busy with our own request on
                # the old connection (it closes with 1013): keep retrying, the response
                # is cached under this request's id.
                if not warned:
                    self._logger.warning(
                        f"[icon_arm] connection lost during {cmd!r} ({e!r}); reconnecting"
                    )
                    warned = True
                self._close()
                time.sleep(self._retry_interval_s)
                continue
            if not response.get("ok", False):
                raise RobotServerError(response.get("error") or f"{cmd} failed")
            return response

    def close(self):
        self._close()
