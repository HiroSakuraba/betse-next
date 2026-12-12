"""Zero-Dependency Live Python/JAX -> Browser WebSocket Bridge (RFC 6455).

Streams real-time JAX SimState frames (vmem_mV, ko_mM, time) from Python to any browser
HTML viewer over ws://127.0.0.1:<port> in either compact binary Float32Array frames
(16 + 8*N bytes; 60 FPS at 5,000+ cells) or JSON text frames, and accepts live interactive
commands (pause, resume, reset, cell current-clamp perturbation, set_format).
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import struct
from typing import Any
import jax
import jax.numpy as jnp
import numpy as np

from betse_next.config import SimulationConfig
from betse_next.mesh import TissueMesh
from betse_next.physics import (
    ControlParams,
    SimState,
    default_controls,
    initialize_state,
    mesh_to_jax,
    step_state,
)

_WS_MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
BINARY_FRAME_MAGIC = b"BTNX"


def _ws_accept_key(sec_websocket_key: str) -> str:
    digest = hashlib.sha1((sec_websocket_key.strip() + _WS_MAGIC).encode("utf-8")).digest()
    return base64.b64encode(digest).decode("ascii")


def _encode_ws_frame(payload: bytes, opcode: int = 0x1) -> bytes:
    n = len(payload)
    first_byte = 0x80 | (opcode & 0x0F)
    if n < 126:
        header = struct.pack("!BB", first_byte, n)
    elif n < 65536:
        header = struct.pack("!BBH", first_byte, 126, n)
    else:
        header = struct.pack("!BBQ", first_byte, 127, n)
    return header + payload


def _encode_ws_text_frame(text: str) -> bytes:
    return _encode_ws_frame(text.encode("utf-8"), opcode=0x1)


def _encode_ws_binary_frame(payload: bytes) -> bytes:
    return _encode_ws_frame(payload, opcode=0x2)


def pack_binary_frame(
    t: float,
    vmem_mV: np.ndarray,
    ko_mM: np.ndarray,
    paused: bool = False,
) -> bytes:
    """Pack a simulation telemetry frame into a compact little-endian binary buffer.

    Layout (16 + 8 * N bytes):
      - [0..4]   ASCII magic b"BTNX"
      - [4..8]   uint32 n_cells
      - [8..12]  float32 simulation time t [s]
      - [12..16] uint32 flags (bit 0 = paused)
      - [16 .. 16+4*N]      float32[N] vmem_mV
      - [16+4*N .. 16+8*N]  float32[N] ko_mM
    """
    vm32 = np.asarray(vmem_mV, dtype="<f4").reshape(-1)
    ko32 = np.asarray(ko_mM, dtype="<f4").reshape(-1)
    n_cells = int(vm32.shape[0])
    flags = 1 if paused else 0
    header = struct.pack("<4sIfI", BINARY_FRAME_MAGIC, n_cells, float(t), flags)
    return header + vm32.tobytes() + ko32.tobytes()


async def _read_ws_text_frame(reader: asyncio.StreamReader) -> str | None:
    """Read a single client-masked RFC 6455 WebSocket text frame."""
    try:
        hdr = await reader.readexactly(2)
    except asyncio.IncompleteReadError:
        return None
    opcode = hdr[0] & 0x0F
    if opcode == 0x8:  # close frame
        return None
    masked = (hdr[1] & 0x80) != 0
    length = hdr[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", await reader.readexactly(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", await reader.readexactly(8))[0]
    mask_key = await reader.readexactly(4) if masked else b"\x00\x00\x00\x00"
    data = bytearray(await reader.readexactly(length))
    if masked:
        for i in range(length):
            data[i] ^= mask_key[i & 3]
    return data.decode("utf-8", errors="replace")


class LiveSimulationBridge:
    """Interactive JAX bioelectric simulation server streaming JSON or binary Float32Array frames."""

    def __init__(
        self,
        cfg: SimulationConfig,
        mesh: TissueMesh,
        controls: ControlParams | None = None,
        init_state: SimState | None = None,
        steps_per_frame: int = 5,
        binary_frames: bool = False,
        frame_interval_s: float = 0.016,
    ) -> None:
        self.cfg = cfg
        self.mesh = mesh
        self.mesh_arr = mesh_to_jax(mesh)
        self.controls = default_controls(cfg, mesh) if controls is None else controls
        self.init_state = initialize_state(cfg, mesh) if init_state is None else init_state
        self.state = self.init_state
        self.steps_per_frame = int(steps_per_frame)
        self.binary_frames = bool(binary_frames)
        self.frame_interval_s = float(frame_interval_s)
        self.paused = False

        @jax.jit
        def _advance(st: SimState, ctrl: ControlParams) -> SimState:
            def _body(s, _):
                return step_state(s, self.mesh_arr, ctrl, self.cfg), None
            s_out, _ = jax.lax.scan(_body, st, None, length=self.steps_per_frame)
            return s_out

        self._advance = _advance

    def geometry_payload(self) -> dict[str, Any]:
        """Static mesh payload sent once upon WebSocket connection."""
        return {
            "type": "geometry",
            "n_cells": self.mesh.n_cells,
            "n_edges": self.mesh.n_edges,
            "binary_frames": self.binary_frames,
            "cell_xy": np.asarray(self.mesh.cell_xy, dtype=np.float64).tolist(),
            "edge_src": np.asarray(self.mesh.edge_src, dtype=np.int32).tolist(),
            "edge_dst": np.asarray(self.mesh.edge_dst, dtype=np.int32).tolist(),
        }

    def step_and_serialize(self) -> dict[str, Any]:
        """Advance JAX state by steps_per_frame and return JSON-serializable telemetry frame."""
        if not self.paused:
            self.state = self._advance(self.state, self.controls)
        vm_mV = np.asarray(self.state.vm, dtype=np.float64) * 1.0e3
        ko_mM = np.asarray(self.state.c_env[1], dtype=np.float64)
        return {
            "type": "frame",
            "t": float(self.state.t),
            "paused": self.paused,
            "vmem_mV": np.round(vm_mV, 2).tolist(),
            "ko_mM": np.round(ko_mM, 3).tolist(),
            "mean_vmem_mV": round(float(np.mean(vm_mV)), 2),
        }

    def step_and_pack_binary(self) -> bytes:
        """Advance JAX state by steps_per_frame and return compact binary Float32Array payload."""
        if not self.paused:
            self.state = self._advance(self.state, self.controls)
        vm_mV = np.asarray(self.state.vm, dtype=np.float32) * np.float32(1.0e3)
        ko_mM = np.asarray(self.state.c_env[1], dtype=np.float32)
        return pack_binary_frame(float(self.state.t), vm_mV, ko_mM, paused=self.paused)

    def apply_command(self, msg: dict[str, Any]) -> None:
        """Process an interactive command JSON sent from a browser viewer."""
        cmd = msg.get("cmd")
        if cmd == "pause":
            self.paused = True
        elif cmd == "resume":
            self.paused = False
        elif cmd == "reset":
            self.state = self.init_state
        elif cmd == "set_format":
            fmt = str(msg.get("format", "binary")).lower()
            self.binary_frames = fmt == "binary"
        elif cmd == "perturb":
            idx = int(msg.get("cell_idx", 0))
            i_ext = float(msg.get("i_ext", 0.05))
            if 0 <= idx < self.mesh.n_cells:
                v_clamp = self.controls.v_clamp_i.at[idx].set(i_ext)
                self.controls = self.controls._replace(v_clamp_i=v_clamp)
        elif cmd == "clear_perturb":
            self.controls = self.controls._replace(
                v_clamp_i=jnp.zeros((self.mesh.n_cells,), dtype=jnp.float64)
            )

    async def handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Perform RFC 6455 handshake, send geometry, then stream live frames & handle commands."""
        try:
            raw_req = await reader.readuntil(b"\r\n\r\n")
        except Exception:
            writer.close()
            return

        headers: dict[str, str] = {}
        for line in raw_req.decode("utf-8", errors="replace").split("\r\n")[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        ws_key = headers.get("sec-websocket-key")
        if not ws_key:
            writer.write(b"HTTP/1.1 400 Bad Request\r\n\r\n")
            await writer.drain()
            writer.close()
            return

        accept = _ws_accept_key(ws_key)
        resp = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        )
        writer.write(resp.encode("ascii"))
        await writer.drain()

        # Send initial geometry as JSON text frame
        writer.write(_encode_ws_text_frame(json.dumps(self.geometry_payload())))
        await writer.drain()

        async def _recv_loop():
            while True:
                txt = await _read_ws_text_frame(reader)
                if txt is None:
                    break
                try:
                    self.apply_command(json.loads(txt))
                except json.JSONDecodeError:
                    pass

        recv_task = asyncio.create_task(_recv_loop())
        try:
            while not recv_task.done():
                if self.binary_frames:
                    payload = self.step_and_pack_binary()
                    writer.write(_encode_ws_binary_frame(payload))
                else:
                    frame = self.step_and_serialize()
                    writer.write(_encode_ws_text_frame(json.dumps(frame)))
                await writer.drain()
                await asyncio.sleep(self.frame_interval_s)
        except (ConnectionResetError, BrokenPipeError):
            pass
        finally:
            recv_task.cancel()
            writer.close()

    async def serve(self, host: str = "127.0.0.1", port: int = 8765) -> asyncio.Server:
        """Start the live WebSocket bridge server."""
        return await asyncio.start_server(self.handle_client, host, port)
