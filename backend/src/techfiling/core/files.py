"""File helpers shared by pipeline steps."""

from pathlib import Path


def write_atomic(path: Path, content: bytes) -> None:
    """Write ``content`` to ``path`` so readers never see a half-written file."""
    tmp_path = path.with_name(path.name + ".part")
    tmp_path.write_bytes(content)
    tmp_path.replace(path)
