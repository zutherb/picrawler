"""Print a new MCP client token and the hash for the vault.

    python3 -m services.mcp.token laptop
"""
import sys

from .auth import hash_token, new_token


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "client"
    token = new_token()
    print("Token for the client (keep it secret, shown once):\n  %s\n" % token)
    print("Hash for the vault (e.g. vault_mcp_token_sha256_%s):\n  %s" % (name.replace("-", "_"), hash_token(token)))


if __name__ == "__main__":
    main()
