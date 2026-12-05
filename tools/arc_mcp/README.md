# arc-mcp

An optional stdio MCP server that lets an AI agent on your own machine validate ARC inputs, read
a project's status, results and log, and (when started with `--allow-runs`) start or restart an
ARC run. It needs an environment that can import `arc`.

Install with `pip install -e tools/arc_mcp` from the ARC repository root; see
`docs/source/mcp.rst` for the tools, the guards and a worked session.
