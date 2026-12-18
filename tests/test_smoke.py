"""Smoke test: the project packages import. Real functional tests are added per user story."""


def test_packages_import():
    import agent, benchmark, mcp_servers, provenance, pruning, verification  # noqa: F401
