"""Lightweight CPU-only HTTP server & transparent OpenAI proxy for Laya + Qwen3.8 PLE Effort Router.

Zero extra web dependencies (uses stdlib ThreadingHTTPServer + http.client).
Runs strictly on CPU (CUDA_VISIBLE_DEVICES="") so it never competes for upstream GPU VRAM.

Configuration is supplied via CLI flags or environment variables:
  LAYA_ROUTER_HOST           (default: 127.0.0.1)
  LAYA_ROUTER_PORT           (default: 11435)
  LAYA_ROUTER_THREADS        (default: 16)
  LAYA_ROUTER_UPSTREAM       (default: http://127.0.0.1:11434)
  LAYA_ROUTER_MODE           (default: blend; choices: blend, ple_only)
  LAYA_ROUTER_GGUF           (required: path to GGUF containing per_layer_token_embd.weight)
  LAYA_ROUTER_TOKENIZER_DIR  (required: path to directory with vocab.json & merges.txt)
  LAYA_ROUTER_PLE_DIR        (required: path to saved ple_only EffortRouter artifact)
  LAYA_ROUTER_BLEND_DIR      (required for blend mode: path to saved blend EffortRouter artifact)
  LAYA_MODEL                 (default: multilingual; passed to laya.load)
"""
import argparse
import gzip
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import threading
import time
from typing import Optional
from urllib.parse import urlparse

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch

from .ple import PLEExtractor
from .router import EffortRouter

_HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "content-length",
})
_MAX_BODY_BYTES = 32 * 1024 * 1024  # 32 MiB ceiling


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _rss_mb() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return -1.0


def _env_path(name: str) -> Optional[Path]:
    val = os.environ.get(name, "").strip()
    return Path(val) if val else None


def make_handler(state: dict):
    lock = threading.Lock()
    upstream = urlparse(state["upstream"])
    up_host = upstream.hostname or "127.0.0.1"
    up_port = upstream.port or (443 if upstream.scheme == "https" else 80)
    up_cls = http.client.HTTPSConnection if upstream.scheme == "https" else http.client.HTTPConnection
    available_modes = [m for m in ("blend", "ple_only") if state.get(m) is not None]

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _cors_headers(self) -> dict:
            if "Origin" not in self.headers:
                return {}
            return {
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "Authorization, Content-Type, X-Laya-Mode",
                "Access-Control-Expose-Headers": "X-Laya-Effort, X-Laya-Prob-Medium, X-Laya-Route-Ms, X-Laya-Mode",
            }

        def _send_json(self, code: int, payload: dict, extra_headers: dict = None) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            for k, v in self._cors_headers().items():
                self.send_header(k, v)
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, str(v))
            self.end_headers()
            self.close_connection = True
            self.wfile.write(body)

        def _forward_headers(self, body_len: int) -> dict:
            out = {}
            for k, v in self.headers.items():
                lk = k.lower()
                if lk in _HOP_BY_HOP or lk in ("host", "accept-encoding", "content-encoding"):
                    continue
                out[k] = v
            out["Host"] = f"{up_host}:{up_port}"
            out["Accept-Encoding"] = "identity"
            if body_len >= 0:
                out["Content-Length"] = str(body_len)
            return out

        def _read_body(self) -> bytes:
            te = self.headers.get("Transfer-Encoding", "").lower()
            if "chunked" in te:
                chunks = []
                total = 0
                while True:
                    size_line = self.rfile.readline(64)
                    if not size_line:
                        raise ValueError("unexpected EOF in chunked body")
                    size_str = size_line.split(b";", 1)[0].strip()
                    chunk_size = int(size_str, 16)
                    if chunk_size < 0:
                        raise ValueError("negative chunk size")
                    if chunk_size == 0:
                        while True:
                            trailer = self.rfile.readline(1024)
                            if not trailer or trailer in (b"\r\n", b"\n"):
                                break
                        break
                    total += chunk_size
                    if total > _MAX_BODY_BYTES:
                        raise OverflowError(f"request body exceeds {_MAX_BODY_BYTES} bytes")
                    chunk = self.rfile.read(chunk_size)
                    if len(chunk) != chunk_size:
                        raise ValueError("truncated chunked body")
                    chunks.append(chunk)
                    crlf = self.rfile.readline(4)
                    if crlf not in (b"\r\n", b"\n"):
                        raise ValueError("malformed chunk terminator")
                raw = b"".join(chunks)
            else:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0:
                    raise ValueError("invalid negative Content-Length")
                if length > _MAX_BODY_BYTES:
                    raise OverflowError(f"request body exceeds {_MAX_BODY_BYTES} bytes")
                raw = self.rfile.read(length) if length > 0 else b"{}"
            ce = self.headers.get("Content-Encoding", "").strip().lower()
            if ce == "gzip":
                with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
                    raw = gz.read(_MAX_BODY_BYTES + 1)
                if len(raw) > _MAX_BODY_BYTES:
                    raise OverflowError(f"decompressed body exceeds {_MAX_BODY_BYTES} bytes")
            return raw

        def _proxy_request(self, method: str, path: str, body: bytes = None, extra_resp_headers: dict = None) -> None:
            conn = up_cls(up_host, up_port, timeout=600)
            headers_sent = False
            try:
                hdrs = self._forward_headers(len(body) if body is not None else -1)
                conn.request(method, path, body=body, headers=hdrs)
                resp = conn.getresponse()
                ct = resp.getheader("Content-Type", "")
                is_stream = "text/event-stream" in ct.lower()

                cors = self._cors_headers()
                self.send_response(resp.status, resp.reason)
                for k, v in resp.getheaders():
                    lk = k.lower()
                    if lk in _HOP_BY_HOP or (cors and lk.startswith("access-control-")):
                        continue
                    self.send_header(k, v)
                for k, v in cors.items():
                    self.send_header(k, v)
                if extra_resp_headers:
                    for k, v in extra_resp_headers.items():
                        self.send_header(k, str(v))

                if is_stream:
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    headers_sent = True
                    self.end_headers()
                    self.close_connection = True
                    while True:
                        line = resp.readline()
                        if not line:
                            break
                        self.wfile.write(line)
                        self.wfile.flush()
                else:
                    raw = resp.read()
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    headers_sent = True
                    self.end_headers()
                    self.close_connection = True
                    self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except Exception as exc:
                if not headers_sent:
                    self._send_json(502, {"error": f"upstream proxy error: {exc}"})
                else:
                    self.close_connection = True
            finally:
                conn.close()

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Laya-Mode")
            self.send_header("Access-Control-Expose-Headers", "X-Laya-Effort, X-Laya-Prob-Medium, X-Laya-Route-Ms, X-Laya-Mode")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def log_message(self, fmt: str, *args) -> None:
            ts = time.strftime("%H:%M:%S")
            print(f"[{ts}] {self.address_string()} {fmt % args}", flush=True)

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path == "/health":
                payload = {
                    "status": "ok",
                    "device": "cpu",
                    "default_mode": state["default_mode"],
                    "upstream": state["upstream"],
                    "always_auto_proxy": True,
                    "modes": available_modes,
                    "rss_mb": _rss_mb(),
                }
                if state.get("blend") is not None:
                    payload["threshold_blend"] = round(state["blend"].threshold, 4)
                if state.get("ple_only") is not None:
                    payload["threshold_ple_only"] = round(state["ple_only"].threshold, 4)
                self._send_json(200, payload)
                return
            if path in ("/v1/models", "/models"):
                self._proxy_request("GET", self.path)
                return
            self._send_json(404, {"error": f"unknown route: {self.path}"})

        def do_POST(self) -> None:
            path = self.path.split("?")[0]
            try:
                raw = self._read_body()
                data = json.loads(raw.decode("utf-8"))
                if not isinstance(data, dict):
                    self._send_json(400, {"error": "JSON body must be an object"})
                    return
            except OverflowError as exc:
                self._send_json(413, {"error": str(exc)})
                return
            except Exception as exc:
                self._send_json(400, {"error": f"invalid JSON: {exc}"})
                return

            if path == "/v1/chat/completions":
                mode = self.headers.get("X-Laya-Mode", state["default_mode"]).strip().lower()
                if mode not in available_modes:
                    mode = state["default_mode"]
                inp = data.get("messages") if "messages" in data else data.get("prompt", "")
                prev_effort = data.get("reasoning_effort")
                try:
                    with lock:
                        pred = state[mode].predict(inp)
                    level, prob_med, route_ms = pred.level, pred.prob_medium, pred.latency_ms
                except Exception as exc:
                    print(f"[{time.strftime('%H:%M:%S')}] [proxy] routing error (fail-open medium): {exc}", flush=True)
                    level, prob_med, route_ms = "medium", 1.0, 0.0
                data["reasoning_effort"] = level
                print(
                    f"[{time.strftime('%H:%M:%S')}] [proxy] mode={mode} client_effort={prev_effort!r} "
                    f"-> laya={level} (p={prob_med:.4f}, {route_ms:.1f}ms, stream={bool(data.get('stream'))})",
                    flush=True,
                )
                fwd_body = json.dumps(data, ensure_ascii=False).encode("utf-8")
                self._proxy_request(
                    "POST",
                    self.path,
                    body=fwd_body,
                    extra_resp_headers={
                        "X-Laya-Effort": level,
                        "X-Laya-Prob-Medium": f"{prob_med:.4f}",
                        "X-Laya-Route-Ms": f"{route_ms:.2f}",
                        "X-Laya-Mode": mode,
                    },
                )
                return

            if path == "/v1/route/effort":
                mode = data.get("mode", state["default_mode"])
                if mode not in available_modes:
                    self._send_json(400, {"error": f"mode must be one of {available_modes}, got {mode!r}"})
                    return
                inp = data.get("messages") if "messages" in data else data.get("prompt")
                if inp is None:
                    self._send_json(400, {"error": "request must include 'messages' or 'prompt'"})
                    return
                try:
                    with lock:
                        pred = state[mode].predict(inp)
                    self._send_json(200, {
                        "level": pred.level,
                        "reasoning_effort": pred.level,
                        "prob_medium": pred.prob_medium,
                        "threshold": pred.threshold,
                        "mode": mode,
                        "latency_ms": pred.latency_ms,
                    })
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if path == "/v1/decide":
                if state.get("agent") is None:
                    self._send_json(503, {"error": "/v1/decide requires blend mode (Laya agent not loaded)"})
                    return
                if "state" not in data or "questions" not in data:
                    self._send_json(400, {"error": "request must include 'state' and 'questions'"})
                    return
                try:
                    t0 = time.perf_counter()
                    with lock:
                        out = state["agent"].predict(data["state"], data["questions"])
                    ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self._send_json(200, {"result": out, "latency_ms": ms})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            self._send_json(404, {"error": f"unknown route: {path}"})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve Laya + Qwen3.8 PLE effort router & transparent OpenAI proxy on CPU.")
    ap.add_argument("--host", default=os.environ.get("LAYA_ROUTER_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("LAYA_ROUTER_PORT", "11435")))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("LAYA_ROUTER_THREADS", "16")))
    ap.add_argument("--upstream", default=os.environ.get("LAYA_ROUTER_UPSTREAM", "http://127.0.0.1:11434"))
    ap.add_argument("--mode", default=os.environ.get("LAYA_ROUTER_MODE", "blend"), choices=("blend", "ple_only"))
    ap.add_argument("--gguf", type=Path, default=_env_path("LAYA_ROUTER_GGUF"))
    ap.add_argument("--tokenizer-dir", type=Path, default=_env_path("LAYA_ROUTER_TOKENIZER_DIR"))
    ap.add_argument("--ple-dir", type=Path, default=_env_path("LAYA_ROUTER_PLE_DIR"))
    ap.add_argument("--blend-dir", type=Path, default=_env_path("LAYA_ROUTER_BLEND_DIR"))
    ap.add_argument("--laya-model", default=os.environ.get("LAYA_MODEL", "multilingual"))
    args = ap.parse_args()

    if args.gguf is None or args.tokenizer_dir is None:
        ap.error("--gguf and --tokenizer-dir (or LAYA_ROUTER_GGUF / LAYA_ROUTER_TOKENIZER_DIR) are required")
    if args.mode == "blend" and args.blend_dir is None:
        ap.error("--blend-dir (or LAYA_ROUTER_BLEND_DIR) is required when --mode blend")
    if args.ple_dir is None and args.blend_dir is None:
        ap.error("at least one of --ple-dir or --blend-dir is required")

    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    print(f"[laya-router] loading PLE mmap on CPU ({args.threads} threads)...", flush=True)
    ple = PLEExtractor(args.gguf, args.tokenizer_dir)

    r_ple = EffortRouter.load(args.ple_dir, ple) if args.ple_dir is not None else None
    agent = None
    r_blend = None
    if args.blend_dir is not None:
        import laya
        print(f"[laya-router] loading Laya model {args.laya_model!r} on CPU...", flush=True)
        agent = laya.load(args.laya_model, device="cpu")
        r_blend = EffortRouter.load(args.blend_dir, ple, laya_agent=agent)

    if r_ple is not None:
        r_ple.predict("warmup")
    if r_blend is not None:
        r_blend.predict("warmup")

    state = {
        "ple": ple, "agent": agent, "ple_only": r_ple, "blend": r_blend,
        "upstream": args.upstream.rstrip("/"), "default_mode": args.mode,
    }
    srv = ReusableThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(
        f"[laya-router] ready in {time.perf_counter() - t0:.1f}s on http://{args.host}:{args.port} "
        f"-> upstream {state['upstream']} (mode={args.mode}, always_auto=True, rss={_rss_mb()} MB)",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[laya-router] shutting down...", flush=True)
    finally:
        srv.server_close()
        ple.close()


if __name__ == "__main__":
    main()
