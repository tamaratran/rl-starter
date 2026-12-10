"""Compatibility entry point for existing grocery MCP configurations."""

from .grocery.mcp import Task, create_server, main, replay

__all__ = ["Task", "create_server", "replay"]

if __name__ == "__main__":
    main()
