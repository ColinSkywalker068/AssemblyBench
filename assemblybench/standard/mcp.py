"""Run the EFE robot MCP stdio bridge for an AssemblyBench HTTP episode."""

import argparse
import os
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="AssemblyBench standard HTTP service URL")
    parser.add_argument("--workspace", required=True, type=Path, help="directory for MCP observation and action files")
    args = parser.parse_args(argv)

    workspace = args.workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    standard = Path(__file__).resolve().parents[1] / "_efe" / "standard"
    bridge = standard / "mcp"
    env = os.environ.copy()
    env.update(SIM_URL=args.base, EFE_MCP_TOOLS_DIR=str(standard), EFE_MCP_WORKSPACE=str(workspace))
    env.setdefault("EFE_MCP_LOG", str(workspace / "efe-mcp.jsonl"))
    os.execve(
        sys.executable,
        [sys.executable, str(bridge / "server.py"), "--manifest", str(bridge / "manifest.json")],
        env,
    )


if __name__ == "__main__":
    main()
