"""Bounded archival snapshots alongside mandatory latest and backup files."""

from pathlib import Path

from .cache import atomic_copy


def archive_snapshot(path, sequence, retention):
    path = Path(path)
    limit = retention - 2
    if limit <= 0:
        return
    destination = path.with_name(f"{path.name}.snapshot-{sequence:020d}")
    atomic_copy(path, destination)
    prefix = f"{path.name}.snapshot-"
    snapshots = sorted(candidate for candidate in path.parent.glob(prefix + "*")
                       if candidate.is_file() and candidate.name[len(prefix):].isdigit())
    for old in snapshots[:-limit]:
        old.unlink()
