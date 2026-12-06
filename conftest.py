"""pytest collection guards for optional-dependency modules.

``petersburg/mcp_server.py`` imports fastmcp at module level (a Python
3.10+ optional extra). When fastmcp is not installed, tell pytest to
skip that module during ``--doctest-modules`` collection instead of
failing the run with an ImportError.
"""

try:
    import fastmcp  # noqa: F401
except ImportError:  # pragma: no cover - environment dependent
    collect_ignore = ["petersburg/mcp_server.py"]
else:
    collect_ignore = []
