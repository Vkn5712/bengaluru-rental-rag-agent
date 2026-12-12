"""A scripted stand-in for the Anthropic Messages API, so the real ChatAnthropic client and the
real agent loop run in tests without an API key. Each POST /v1/messages gets the next scripted
reply; every request body is recorded for assertions. Fixed replies, not model output."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def tool_use(name: str, args: dict, call_id: str) -> dict:
    return {"type": "tool_use", "id": call_id, "name": name, "input": args}


def text(t: str) -> dict:
    return {"type": "text", "text": t}


class MockAnthropic:
    def __init__(self, replies: list[list[dict]]):
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.paths: list[str] = []
        self.headers: list[dict] = []
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                mock.requests.append(body)
                mock.paths.append(self.path)
                mock.headers.append({k.lower(): v for k, v in self.headers.items()})
                content = mock.replies.pop(0) if mock.replies else [text("(no more scripted replies)")]
                stop = "tool_use" if any(b["type"] == "tool_use" for b in content) else "end_turn"
                msg = {"id": f"msg_{len(mock.requests)}", "type": "message", "role": "assistant",
                       "model": body.get("model"), "content": content, "stop_reason": stop, "stop_sequence": None,
                       "usage": {"input_tokens": 900, "output_tokens": 60}}
                if body.get("stream"):
                    self._stream(msg)
                    return
                raw = json.dumps(msg).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("request-id", f"req_{len(mock.requests)}")
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _stream(self, msg):
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                def ev(kind, data):
                    self.wfile.write(f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n".encode())
                start = {**msg, "content": [], "stop_reason": None, "usage": {"input_tokens": 900, "output_tokens": 0}}
                ev("message_start", {"message": start})
                for i, block in enumerate(msg["content"]):
                    if block["type"] == "text":
                        ev("content_block_start", {"index": i, "content_block": {"type": "text", "text": ""}})
                        ev("content_block_delta", {"index": i, "delta": {"type": "text_delta", "text": block["text"]}})
                    else:
                        ev("content_block_start", {"index": i, "content_block": {**block, "input": {}}})
                        ev("content_block_delta", {"index": i, "delta": {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}})
                    ev("content_block_stop", {"index": i})
                ev("message_delta", {"delta": {"stop_reason": msg["stop_reason"], "stop_sequence": None}, "usage": {"output_tokens": 60}})
                ev("message_stop", {})

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
