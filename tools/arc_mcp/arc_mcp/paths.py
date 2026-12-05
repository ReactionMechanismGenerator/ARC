"""
Resolve the one path argument a tool takes: an ARC project directory or an input ``.yml`` file.
"""

import os
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError as SdkToolError

PROJECT_MARKERS = ('input.yml', 'restart.yml', 'arc.log')
YAML_SUFFIXES = ('.yml', '.yaml')


class ToolError(SdkToolError):
    """A tool call that cannot be served; the SDK returns the message to the client as a tool error."""


def _real(path: str) -> Path:
    """Expand ``~`` and resolve symbolic links."""
    if not isinstance(path, str) or not path.strip():
        raise ToolError('A path is required: an ARC project directory or an ARC input .yml file.')
    return Path(os.path.realpath(os.path.expanduser(path)))


def is_project_dir(path: Path) -> bool:
    """
    Check whether a directory looks like an ARC project directory.

    Args:
        path (Path): The directory.

    Returns:
        bool: Whether it holds input.yml, restart.yml or arc.log.
    """
    return path.is_dir() and any((path / marker).is_file() for marker in PROJECT_MARKERS)


def resolve_project(path: str) -> Path:
    """
    Resolve a tool's path argument to an ARC project directory.

    Args:
        path (str): A project directory, or a ``.yml``/``.yaml`` file inside one.

    Returns:
        Path: The resolved project directory.
    """
    real = _real(path)
    if real.is_file():
        if real.suffix not in YAML_SUFFIXES:
            raise ToolError(f'{real} is not a .yml file. Give an ARC project directory or an ARC input .yml file.')
        return real.parent
    if not real.exists():
        raise ToolError(f'{real} does not exist.')
    if not is_project_dir(real):
        raise ToolError(f'{real} is not an ARC project directory: it holds none of '
                        f'{", ".join(PROJECT_MARKERS)}.')
    return real


def resolve_yml_file(path: str, default_name: str) -> Path:
    """
    Resolve a tool's path argument to one ARC ``.yml`` file.

    Args:
        path (str): A ``.yml``/``.yaml`` file, or a project directory.
        default_name (str): The file to use inside a directory (e.g., ``input.yml``).

    Returns:
        Path: The resolved file. It exists.
    """
    real = _real(path)
    if real.is_dir():
        candidate = real / default_name
        if not candidate.is_file():
            raise ToolError(f'{real} holds no {default_name}.')
        return candidate
    if not real.exists():
        raise ToolError(f'{real} does not exist.')
    if real.suffix not in YAML_SUFFIXES:
        raise ToolError(f'{real} is not a .yml file.')
    return real
