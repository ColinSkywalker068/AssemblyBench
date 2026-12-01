"""Serve one AssemblyBench episode over EFE eai-standard/3.0 HTTP."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import os
from pathlib import Path
import struct
import traceback
from urllib.parse import urlsplit

import numpy as np

from assemblybench._efe.standard import rcb1, rcb_limited as rcb

CONTENT_RCB1 = "application/x-rcb1"
POST_PATHS = {"/observe", "/submit", "/kinematics", "/reset", "/finish"}


class BodyTooLarge(ValueError):
    """The request exceeds EFE's body size limit."""


def read_body(raw, path):
    """Validate the envelope before handing it to the shared binary codec."""
    if not raw.startswith(rcb1.MAGIC):
        body = json.loads(raw or b"{}")
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
        return body, {}

    if path == "/kinematics" or len(raw) < 8:
        raise ValueError("kinematics takes JSON; RCB1 frames need an eight-byte prefix")
    header_size, = struct.unpack_from("<I", raw, 4)
    end = 8 + header_size
    header = json.loads(raw[8:end])
    if not isinstance(header, dict) or header.get("v") != 1 or not isinstance(header.get("meta"), dict):
        raise ValueError("invalid RCB1 header")
    parts = header.get("parts")
    if not isinstance(parts, list) or len(parts) > int(path == "/submit"):
        raise ValueError("only /submit can carry a single RCB1 actions part")
    if parts:
        part = parts[0]
        if not isinstance(part, dict) or part.get("name") != "actions" or part.get("kind") != "array":
            raise ValueError("expected an actions array part")
        shape = part.get("shape")
        if (not isinstance(shape, list) or len(shape) != 2
                or any(type(n) is not int or not 0 <= n <= rcb.MAX_BODY for n in shape)):
            raise ValueError("actions shape must have two nonnegative dimensions")
        format_name, length = part.get("dtype"), part.get("len")
        if not isinstance(format_name, str) or len(format_name) > 16:
            raise ValueError("actions dtype must name a real numeric type")
        dtype = np.dtype(format_name)
        if dtype.kind not in "fiu" or dtype.itemsize not in (1, 2, 4, 8):
            raise ValueError("actions dtype must name a real numeric type of at most eight bytes")
        if type(length) is not int or length != dtype.itemsize * math.prod(shape):
            raise ValueError("actions length does not match shape and dtype")
        if "actions" in header["meta"]:
            raise ValueError("provide only one source of action rows")
        end += length
    if end != len(raw):
        raise ValueError("RCB1 part lengths do not match the body")
    return rcb1.decode(raw)


def make_handler(session):
    """Expose only the standard API. Serve serially on the renderer's owning thread."""
    from .session import EpisodeClosed

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status, value, content_type="application/json"):
            if content_type == "application/json":
                value = json.dumps(value, allow_nan=False).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(value)))
                self.end_headers()
                self.wfile.write(value)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _error(self, status, message, **extra):
            self._reply(status, {"error": message, **extra})

        def _simulation_error(self, path):
            traceback.print_exc()
            if path != "/kinematics":
                session.reason = "error"
            self._error(500, "simulator error")

        def _content_length(self):
            values = self.headers.get_all("Content-Length", ["0"])
            if len(values) != 1 or self.headers.get("Transfer-Encoding"):
                raise ValueError("invalid Content-Length")
            size = int(values[0])
            if size < 0:
                raise ValueError("invalid Content-Length")
            if size > rcb.MAX_BODY:
                raise BodyTooLarge("request too large")
            return size

        def do_GET(self):
            session.touch()
            path = urlsplit(self.path).path
            if path == "/spec":
                self._reply(200, session.spec)
            elif path == "/status":
                self._reply(200, session.status())
            else:
                self._error(404, "no such endpoint")

        def do_POST(self):
            session.touch()
            path = urlsplit(self.path).path
            if path not in POST_PATHS:
                return self._error(404, "no such endpoint")
            previous_calls = session.calls
            try:
                size = self._content_length()
                if path == "/finish":
                    self._reply(200, session.finish())
                    return
                if session.reason == "finished":
                    raise EpisodeClosed("episode finished")
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError("request terminated before Content-Length")
                meta, parts = read_body(body, path)
                if path == "/kinematics":
                    self._reply(200, session.query(meta))
                    return
                if path == "/submit":
                    response, returned = session.submit(meta, parts)
                elif path == "/observe":
                    response, returned = session.observe(meta)
                else:
                    response, returned = session.reset(meta)
                self._reply(200, rcb.encode_response(response, returned), CONTENT_RCB1)
            except EpisodeClosed as exc:
                self._error(409, str(exc), reason=session.reason)
            except BodyTooLarge as exc:
                self._error(413, str(exc))
            except (ValueError, TypeError, OverflowError, RecursionError) as exc:
                if session.calls == previous_calls:
                    self._error(400, str(exc)[:300])
                else:
                    self._simulation_error(path)
            except Exception:
                self._simulation_error(path)

    return Handler


def serve(session, host="127.0.0.1", port=8000):
    with HTTPServer((host, port), make_handler(session)) as server:
        print(f"AssemblyBench {rcb.PROTOCOL} listening on http://{host}:{server.server_port}", flush=True)
        server.serve_forever()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="released Breaking Bad fragment bundle")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--robot-assets", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hand", choices=("sharpa", "wuji"), default="sharpa")
    parser.add_argument("--arrangement", choices=("scattered", "organized"), default="scattered")
    args = parser.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "osmesa")

    from assemblybench.environment import Environment, EnvironmentConfig
    from .session import StandardSession

    config = EnvironmentConfig(seed=args.seed, arrangement=args.arrangement, hand=args.hand, max_steps=None,
                               terminate_on_success=False)
    with Environment(args.bundle, config=config, robot_assets=args.robot_assets) as env:
        try:
            serve(StandardSession(env), args.host, args.port)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
