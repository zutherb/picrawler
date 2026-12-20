"""MCP (Model Context Protocol) over JSON-RPC, without networking.

Only what a tools server needs: initialize, ping, tools/list, tools/call.
The HTTP layer (app.py) authenticates the client first and passes its
scope in; this module decides which tools that scope may see and call.

Scopes:
  observe  look, distance and stop
  move     everything, including walking and turning
Stop is in every scope, like the STOP button for viewers in the web UI.
Grants are tools a client gets on top of its scope, one by one: say.
"""
import base64
import threading
import traceback

from services.agent.tools import TOOL_SCHEMAS, ImageResult

# Newest first; an unknown version in initialize gets the newest.
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26")
SCOPES = {
    "observe": ("look", "distance", "stop", "capture_frame"),
    "move": ("walk", "turn", "do_action", "stop", "look", "distance", "search", "capture_frame"),
}
GRANTS = ("say",)
MAX_STRING = 64                            # string arguments without their own maxLength
SAY_MAX_CHARS = 300                        # the voice service cuts there too (MAX_CHARS)
SAY_TOOL = {
    "name": "say",
    "description": "Speak a short text aloud through the robot's speaker. Everyone in the room hears it. "
                   "Write it in the robot's current speech language, as plain sentences without markup.",
    "inputSchema": {"type": "object", "additionalProperties": False, "required": ["text"],
                    "properties": {"text": {"type": "string", "maxLength": SAY_MAX_CHARS,
                                            "description": "What to say, at most %d characters." % SAY_MAX_CHARS}}},
    "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
}
MOVING = ("walk", "turn", "do_action", "search")
INSTRUCTIONS = (
    "Tools of a PiCrawler, a small four-legged robot. Movement goes through the robot's arbiter: "
    "manual control and the obstacle stop win, so a refusal is normal, not an error to retry at once. "
    "One movement at a time. Call stop whenever in doubt.")

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603


def mcp_tools():
    """TOOL_SCHEMAS (OpenAI format) as MCP tool definitions, plus say."""
    tools = {"say": SAY_TOOL}
    for schema in TOOL_SCHEMAS:
        fn = schema["function"]
        name = fn["name"]
        input_schema = dict(fn["parameters"], additionalProperties=False)
        read_only = name in ("look", "distance", "capture_frame")
        tools[name] = {
            "name": name,
            "description": fn["description"],
            "inputSchema": input_schema,
            "annotations": {"readOnlyHint": read_only, "destructiveHint": False,
                            "idempotentHint": read_only or name == "stop", "openWorldHint": False},
        }
    return tools


def allowed_tools(scope, grants=()):
    """Tool names of a scope plus the client's grants; nothing for an unknown scope."""
    names = SCOPES.get(scope)
    return names + tuple(g for g in grants if g in GRANTS) if names else ()


def loggable(name, args):
    """Arguments for the logs: what was said may be private, its length is enough."""
    if name != "say":
        return args
    text = args.get("text") if isinstance(args, dict) else None
    return {"chars": len(text) if isinstance(text, str) else 0}


def check_arguments(schema, args):
    """Error text if args do not match the (flat) input schema, else None."""
    if not isinstance(args, dict):
        return "arguments must be an object"
    properties = schema.get("properties", {})
    for key in args:
        if key not in properties:
            return "unknown argument: %s" % key
    for key in schema.get("required", []):
        if key not in args:
            return "missing argument: %s" % key
    for key, value in args.items():
        spec = properties[key]
        if spec.get("type") == "string":
            longest = spec.get("maxLength", MAX_STRING)
            if not isinstance(value, str) or len(value) > longest:
                return "%s must be a string of at most %d characters" % (key, longest)
        elif spec.get("type") == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                return "%s must be an integer" % key
            if not spec.get("minimum", value) <= value <= spec.get("maximum", value):
                return "%s must be between %s and %s" % (key, spec.get("minimum"), spec.get("maximum"))
        if "enum" in spec and value not in spec["enum"]:
            return "%s must be one of: %s" % (key, ", ".join(spec["enum"]))
    return None


def error(msg_id, code, message):
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


class McpServer:
    """Answers MCP messages. handle() may block while the robot moves; call it
    on a worker thread. Movement is serialized: a second one is refused at
    once instead of queueing, so stop (never locked) is always answered."""

    def __init__(self, functions, server_version, log=print, on_busy=None, on_event=None):
        self.functions = {f.__name__: f for f in functions}
        self.tools = {name: t for name, t in mcp_tools().items() if name in self.functions}
        self.server_version = server_version
        self.log = log
        self.on_busy = on_busy or (lambda busy, client: None)
        # fn(dict) per tool call for the event log (mcp/event):
        # {"kind": "call" | "denied", "client", "tool", "args", "result", "error"}
        self.on_event = on_event or (lambda event: None)
        self._moving = threading.Lock()

    @property
    def moving(self):
        return self._moving.locked()

    def handle(self, message, client, scope, grants=()):
        """Response dict for a request, None for a notification or a response."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return error(None, INVALID_REQUEST, "expected a single JSON-RPC 2.0 message")
        method, msg_id = message.get("method"), message.get("id")
        if not isinstance(method, str):
            return None                    # a response to us (we send no requests): ignore
        if "id" not in message:
            return None                    # notification, e.g. notifications/initialized
        if isinstance(msg_id, bool) or not isinstance(msg_id, (str, int)):
            return error(None, INVALID_REQUEST, "id must be a string or an integer")
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return error(msg_id, INVALID_PARAMS, "params must be an object")
        if method == "initialize":
            return self._result(msg_id, self.initialize(params))
        if method == "ping":
            return self._result(msg_id, {})
        if method == "tools/list":
            allowed = allowed_tools(scope, grants)
            return self._result(msg_id, {"tools": [t for name, t in self.tools.items() if name in allowed]})
        if method == "tools/call":
            return self.call(msg_id, params, client, scope, grants)
        return error(msg_id, METHOD_NOT_FOUND, "method not found: %s" % method[:64])

    def initialize(self, params):
        requested = params.get("protocolVersion")
        version = requested if requested in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
        return {"protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "picrawler", "title": "PiCrawler", "version": self.server_version},
                "instructions": INSTRUCTIONS}

    def call(self, msg_id, params, client, scope, grants=()):
        name, args = params.get("name"), params.get("arguments") or {}
        if not isinstance(name, str) or name not in self.tools:
            return error(msg_id, INVALID_PARAMS, "unknown tool")
        if name not in allowed_tools(scope, grants):
            self.log("mcp: %s denied %s (scope %s)" % (client, name, scope))
            self.on_event({"kind": "denied", "client": client, "tool": name, "args": loggable(name, args),
                           "scope": scope})
            return self._tool_result(msg_id, "Not allowed for this client (scope %s)." % scope, True)
        problem = check_arguments(self.tools[name]["inputSchema"], args)
        if problem:                        # a tool error, so the model can correct itself
            return self._tool_result(msg_id, "Invalid arguments: %s." % problem, True)
        if name not in MOVING:
            return self._run(msg_id, name, args, client)
        if not self._moving.acquire(blocking=False):
            return self._tool_result(msg_id, "Busy: another movement is running. Call stop to end it.", True)
        try:
            self.on_busy(True, client)
            return self._run(msg_id, name, args, client)
        finally:
            self._moving.release()
            self.on_busy(False, client)

    def _run(self, msg_id, name, args, client):
        try:
            text = self.functions[name](**args)
        except Exception:
            traceback.print_exc()
            self.log("mcp: %s %s %s -> internal error" % (client, name, loggable(name, args)))
            self._event(client, name, args, "internal error", True)
            return self._tool_result(msg_id, "Internal error in the robot tool.", True)
        self.log("mcp: %s %s %s -> %s" % (client, name, loggable(name, args), text))
        failed = text.startswith(("Failed", "The body refused", "Not walking", "Stopped (", "direction must",
                                  "unknown action")) and name != "stop"
        self._event(client, name, args, text, failed)
        return self._tool_result(msg_id, text, failed)

    def _event(self, client, name, args, text, failed):
        self.on_event({"kind": "call", "client": client, "tool": name, "args": loggable(name, args),
                       "result": text[:200], "error": failed})

    @staticmethod
    def _result(msg_id, result):
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def _tool_result(self, msg_id, text, is_error):
        if isinstance(text, ImageResult) and not is_error:
            content = [{"type": "image", "data": base64.b64encode(text.data).decode("ascii"), "mimeType": text.mime},
                      {"type": "text", "text": str(text)}]
        else:
            content = [{"type": "text", "text": str(text)}]
        return self._result(msg_id, {"content": content, "isError": is_error})
