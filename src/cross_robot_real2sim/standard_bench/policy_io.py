"""Connector between the benchmark (simulator side) and a method's policy (spec §11).

Self-contained: needs only numpy and the Python standard library, so a method's own environment
(PyTorch, JAX, ...) can use it without installing the simulator. The method writes:

    class MyPolicy:
        def reset(self, task_id: str, robot: str, instruction: str, seed: int) -> None: ...
        def act(self, obs: dict) -> np.ndarray:  # shape [7] or [T, 7]
            ...

    def make_policy(checkpoint: str | None) -> MyPolicy: ...

and names it in submission.yaml as `entrypoint: my_module:make_policy`. The benchmark then runs
`<method python> policy_io.py --entrypoint my_module:make_policy --socket <path>` and talks to it over
a local socket. Messages are a JSON header plus raw array bytes; nothing is unpickled.
"""
from __future__ import annotations

import argparse
import importlib
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

AUTHKEY = b"cross-robot-real2sim-policy"  # guards against stray connections; the socket is a local file


def _encode(message: dict) -> list[bytes]:
    arrays, header = [], {}
    for key, value in message.items():
        if isinstance(value, np.ndarray):
            header[key] = {"__array__": len(arrays), "dtype": value.dtype.str, "shape": list(value.shape)}
            arrays.append(np.ascontiguousarray(value).tobytes())
        elif isinstance(value, dict):
            header[key] = {"__dict__": True, **{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                                 for k, v in value.items()}}
        else:
            header[key] = value
    return [json.dumps(header).encode()] + arrays


def _send(conn, message: dict) -> None:
    parts = _encode(message)
    conn.send_bytes(len(parts).to_bytes(4, "little"))
    for part in parts:
        conn.send_bytes(part)


def _recv(conn) -> dict:
    count = int.from_bytes(conn.recv_bytes(), "little")
    parts = [conn.recv_bytes() for _ in range(count)]
    message = json.loads(parts[0])
    for key, value in message.items():
        if isinstance(value, dict) and "__array__" in value:
            message[key] = np.frombuffer(parts[1 + value["__array__"]], dtype=np.dtype(value["dtype"])) \
                .reshape(value["shape"]).copy()
        elif isinstance(value, dict) and value.pop("__dict__", False):
            message[key] = value
    return message


def load_entrypoint(entrypoint: str, checkpoint: str | None):
    module, _, factory = entrypoint.partition(":")
    if not factory:
        raise ValueError(f"entrypoint must be 'module:factory', got {entrypoint!r}")
    return getattr(importlib.import_module(module), factory)(checkpoint)


def check_action(action) -> np.ndarray:
    action = np.asarray(action, dtype=np.float64)
    if action.ndim == 1:
        action = action[None]
    if action.ndim != 2 or action.shape[1] != 7 or len(action) == 0:
        raise ValueError(f"act() must return shape [7] or [T, 7], got {action.shape}")
    return action


# ---- benchmark side ----------------------------------------------------------------------------

class RemotePolicy:
    """The method's policy running in its own Python process; same reset/act as the policy itself."""

    def __init__(self, python: str, entrypoint: str, checkpoint: str | None, workdir: str, socket_path: Path,
                 log_path: Path, start_timeout_s: float = 600.0):
        socket_path = Path(socket_path)
        socket_path.unlink(missing_ok=True)
        command = [python, str(Path(__file__).resolve()), "--entrypoint", entrypoint, "--socket", str(socket_path)]
        if checkpoint:
            command += ["--checkpoint", checkpoint]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [workdir, os.environ.get("PYTHONPATH")])))
        self.log = open(log_path, "ab")
        self.process = subprocess.Popen(command, cwd=workdir, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + start_timeout_s
        while True:  # the policy may take minutes to load its model; it opens the socket when ready
            if self.process.poll() is not None:
                raise RuntimeError(f"policy process exited with code {self.process.returncode}; see {log_path}")
            if time.monotonic() > deadline:
                self.close()
                raise TimeoutError(f"policy did not start within {start_timeout_s} s; see {log_path}")
            if socket_path.exists():
                try:
                    self.conn = Client(str(socket_path), family="AF_UNIX", authkey=AUTHKEY)
                    break
                except (ConnectionRefusedError, FileNotFoundError):
                    pass
            time.sleep(0.2)

    def _call(self, message: dict) -> dict:
        _send(self.conn, message)
        reply = _recv(self.conn)
        if "error" in reply:
            raise RuntimeError(f"policy raised: {reply['error']}")
        return reply

    def reset(self, task_id: str, robot: str, instruction: str, seed: int) -> None:
        self._call(dict(cmd="reset", task_id=task_id, robot=robot, instruction=instruction, seed=int(seed)))

    def act(self, obs: dict) -> np.ndarray:
        return self._call(dict(cmd="act", **obs))["action"]

    def close(self) -> None:
        try:
            if hasattr(self, "conn"):
                _send(self.conn, dict(cmd="close"))
                self.conn.close()
        except (OSError, EOFError):
            pass
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.log.close()


# ---- method side ---------------------------------------------------------------------------------

def serve(entrypoint: str, socket_path: str, checkpoint: str | None) -> None:
    policy = load_entrypoint(entrypoint, checkpoint)
    listener = Listener(socket_path, family="AF_UNIX", authkey=AUTHKEY)  # opened after the model loaded
    conn = listener.accept()
    try:
        while True:
            message = _recv(conn)
            cmd = message.pop("cmd")
            if cmd == "close":
                return
            try:
                if cmd == "reset":
                    policy.reset(message["task_id"], message["robot"], message["instruction"], message["seed"])
                    _send(conn, dict(ok=True))
                elif cmd == "act":
                    _send(conn, dict(action=check_action(policy.act(message))))
                else:
                    raise ValueError(f"unknown command {cmd!r}")
            except Exception as error:  # reported to the benchmark, which stops the run
                _send(conn, dict(error=f"{type(error).__name__}: {error}"))
    finally:
        conn.close()
        listener.close()  # also removes the socket file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve a policy to the benchmark (started by the benchmark).")
    parser.add_argument("--entrypoint", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()
    # Python put this file's folder (the benchmark package) first on the path; drop it so its modules
    # (runtime, interface, ...) never shadow the method's own, and import from the method's folder.
    script_dir = str(Path(__file__).resolve().parent)
    sys.path[:] = [os.getcwd()] + [p for p in sys.path if p and str(Path(p).resolve()) != script_dir]
    serve(args.entrypoint, args.socket, args.checkpoint)
