import json
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple


ACTION_MEANINGS = {
    0: "coast",
    1: "accelerate",
    2: "left",
    3: "right",
    4: "accelerate_left",
    5: "accelerate_right",
    6: "brake",
}


@dataclass
class PendingCommand:
    command_id: int
    kind: str
    payload: Dict[str, Any]


class BrowserBridge:
    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._next_command_id = 1
        self._pending_command: Optional[PendingCommand] = None
        self._result: Optional[Dict[str, Any]] = None

    def issue_command(self, kind: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload = payload or {}
        with self._condition:
            while self._pending_command is not None:
                self._condition.wait()

            command = PendingCommand(
                command_id=self._next_command_id,
                kind=kind,
                payload=payload,
            )
            self._next_command_id += 1
            self._pending_command = command
            self._result = None
            self._condition.notify_all()

            while self._result is None:
                self._condition.wait()

            result = self._result
            self._result = None
            return result

    def poll_command(self) -> Dict[str, Any]:
        with self._condition:
            if self._pending_command is None:
                return {"type": "idle"}

            return {
                "type": self._pending_command.kind,
                "commandId": self._pending_command.command_id,
                **self._pending_command.payload,
            }

    def submit_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        with self._condition:
            if self._pending_command is None:
                return {"accepted": False, "reason": "No pending command."}

            if result.get("commandId") != self._pending_command.command_id:
                return {"accepted": False, "reason": "Command id mismatch."}

            self._result = result
            self._pending_command = None
            self._condition.notify_all()
            return {"accepted": True}


class BrowserBridgeHandler(BaseHTTPRequestHandler):
    bridge: Optional[BrowserBridge] = None
    policy_callback = None
    policy_metadata: Dict[str, Any] = {}

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_common_headers()
        self.end_headers()

    def do_GET(self) -> None:
        if self.path != "/bridge/command":
            if self.path == "/policy/info":
                self._send_json(
                    200,
                    {
                        "ready": self.policy_callback is not None,
                        **self.policy_metadata,
                    },
                )
                return

            self._send_json(404, {"error": "Not found"})
            return

        if self.bridge is None:
            self._send_json(500, {"error": "Bridge is not configured"})
            return

        self._send_json(200, self.bridge.poll_command())

    def do_POST(self) -> None:
        if self.path == "/policy/action":
            if self.policy_callback is None:
                self._send_json(503, {"error": "Policy is not loaded"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8") if length else "{}"
            payload = json.loads(body)
            state = payload.get("state")
            if not isinstance(state, list):
                self._send_json(400, {"error": "Expected a JSON body with a 'state' list"})
                return

            action_index, action_name, q_values = self.policy_callback(state)
            self._send_json(
                200,
                {
                    "action": action_index,
                    "actionName": action_name,
                    "qValues": q_values,
                },
            )
            return

        if self.path != "/bridge/result":
            self._send_json(404, {"error": "Not found"})
            return

        if self.bridge is None:
            self._send_json(500, {"error": "Bridge is not configured"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length else "{}"
        payload = json.loads(body)
        response = self.bridge.submit_result(payload)
        status = 200 if response.get("accepted") else 409
        self._send_json(status, response)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
        self.send_response(status_code)
        self._send_common_headers()
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode("utf-8"))

    def _send_common_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")


class BrowserBridgeServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.host = host
        self.port = port
        self.bridge = BrowserBridge()
        BrowserBridgeHandler.bridge = self.bridge
        self._httpd = ThreadingHTTPServer((self.host, self.port), BrowserBridgeHandler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def set_policy_callback(self, callback, metadata: Optional[Dict[str, Any]] = None) -> None:
        BrowserBridgeHandler.policy_callback = callback
        BrowserBridgeHandler.policy_metadata = metadata or {}

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread.is_alive():
            self._thread.join(timeout=1)


class BrowserSelfDrivingEnv:
    action_meanings = ACTION_MEANINGS

    def __init__(self, host: str = "127.0.0.1", port: int = 8765, max_idle_wait_seconds: int = 300) -> None:
        self.server = BrowserBridgeServer(host=host, port=port)
        self.server.start()
        self.state_size = 10
        self.action_size = len(self.action_meanings)
        self.max_idle_wait_seconds = max_idle_wait_seconds
        self._last_step_time = time.time()

    def action_space_sample(self) -> int:
        return int(time.time_ns() % self.action_size)

    def reset(self) -> Tuple[List[float], Dict[str, Any]]:
        result = self.server.bridge.issue_command("reset")
        self._last_step_time = time.time()
        return result["state"], result.get("info", {})

    def step(self, action: int) -> Tuple[List[float], float, bool, bool, Dict[str, Any]]:
        if action not in self.action_meanings:
            raise ValueError(f"Unknown action {action}. Expected one of {sorted(self.action_meanings)}")

        result = self.server.bridge.issue_command(
            "step",
            {"action": action, "actionName": self.action_meanings[action]},
        )
        self._last_step_time = time.time()

        return (
            result["state"],
            float(result["reward"]),
            bool(result.get("terminated", False)),
            bool(result.get("truncated", False)),
            result.get("info", {}),
        )

    def ensure_frontend_connected(self) -> None:
        if time.time() - self._last_step_time > self.max_idle_wait_seconds:
            raise TimeoutError(
                "The JavaScript frontend has not responded for a while. "
                "Open index.html with ?mode=python before training."
            )

    def close(self) -> None:
        self.server.close()

    def set_policy_callback(self, callback, metadata: Optional[Dict[str, Any]] = None) -> None:
        self.server.set_policy_callback(callback, metadata)
