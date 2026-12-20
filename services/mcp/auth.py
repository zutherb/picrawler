"""Bearer tokens for MCP clients.

Each client has its own random token; the config holds only its SHA-256
(tokens are 256 random bits, so a fast hash is enough, unlike passwords).
Create one with

    python3 -m services.mcp.token <client-name>

and put the printed hash into the vault. Remove the entry to revoke it.
"""
import hashlib
import hmac
import re
import secrets

from .protocol import SCOPES

HASH_RE = re.compile(r"^[0-9a-f]{64}$")
MIN_TOKEN_LEN = 32


def hash_token(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def new_token():
    return "pcmcp_" + secrets.token_urlsafe(32)


class Clients:
    """name -> (scope, token hash) and grants, from [clients.<name>] in mcp.toml."""

    def __init__(self, clients_cfg):
        self._clients = []
        self._grants = {}                 # name -> tools on top of the scope
        for name, spec in (clients_cfg or {}).items():
            scope = spec.get("scope", "observe")
            if scope not in SCOPES:
                raise ValueError("client %s: scope must be one of %s" % (name, ", ".join(SCOPES)))
            digest = str(spec.get("token_sha256", "")).lower()
            if not HASH_RE.match(digest):
                raise ValueError("client %s: token_sha256 must be 64 hex digits (python3 -m services.mcp.token)" % name)
            say = spec.get("say", False)
            if not isinstance(say, bool):
                raise ValueError("client %s: say must be true or false" % name)
            self._grants[name] = ("say",) if say else ()
            self._clients.append((name, scope, bytes.fromhex(digest)))

    def __len__(self):
        return len(self._clients)

    def grants(self, name):
        return self._grants.get(name, ())

    def check(self, authorization):
        """(name, scope) for a valid 'Authorization: Bearer <token>' header, else None.
        Compares against every client in constant time, so timing tells nothing."""
        if not isinstance(authorization, str) or not authorization.startswith("Bearer "):
            return None
        token = authorization[len("Bearer "):].strip()
        if len(token) < MIN_TOKEN_LEN or len(token) > 256:
            return None
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        found = None
        for name, scope, expected in self._clients:
            if hmac.compare_digest(digest, expected) and found is None:
                found = (name, scope)
        return found
