"""Fail-closed Git worktree inspection without fabricating repository history."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, List, Sequence


class SourceRevisionError(RuntimeError):
    """Raised when no clean, tagged, reproducible source revision can be recorded."""


def _git(root: Path, *arguments: str) -> str:
    try:
        return subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.rstrip("\r\n")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SourceRevisionError(
            f"Git no pudo ejecutar {' '.join(arguments)} en {root}."
        ) from exc


def _git_repository_root(root: Path) -> Path:
    """Resolve the worktree root while preserving an actionable no-repository error."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        raise SourceRevisionError("El ejecutable Git no está disponible.") from exc
    if result.returncode != 0:
        raise SourceRevisionError(
            f"No existe un repositorio Git válido en {root}; ejecute git init/import antes del freeze."
        )
    return Path(result.stdout.strip()).resolve()


def _require_commit(root: Path) -> None:
    """Distinguish an initialized repository from one that has no source commit."""
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD^{commit}"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SourceRevisionError(
            "El repositorio Git está inicializado pero no contiene un commit HEAD."
        )


def capture_source_revision(
    project_root: str,
    require_clean: bool = True,
    require_tag: bool = False,
    required_tracked_paths: Sequence[str] = (),
) -> Dict[str, object]:
    """Capture repository root, object format, commit/tree, exact tags, and status."""
    root = Path(project_root).resolve()
    if not root.is_dir():
        raise SourceRevisionError(f"La raíz del proyecto no existe: {root}")
    repository_root = _git_repository_root(root)
    if repository_root != root:
        raise SourceRevisionError(
            f"La raíz Git {repository_root} no coincide exactamente con el proyecto {root}."
        )
    _require_commit(root)
    object_format = _git(root, "rev-parse", "--show-object-format")
    if object_format not in {"sha1", "sha256"}:
        raise SourceRevisionError(f"Formato de objetos Git no soportado: {object_format}")
    commit = _git(root, "rev-parse", "HEAD").lower()
    tree = _git(root, "rev-parse", "HEAD^{tree}").lower()
    expected_length = 40 if object_format == "sha1" else 64
    for label, value in (("commit", commit), ("tree", tree)):
        if len(value) != expected_length or any(c not in "0123456789abcdef" for c in value):
            raise SourceRevisionError(f"Git no devolvió un {label} completo en formato {object_format}.")

    status_records = _git(
        root,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "-z",
    ).split("\0")
    status_entries = []
    record_index = 0
    while record_index < len(status_records):
        record = status_records[record_index]
        record_index += 1
        if not record:
            continue
        if len(record) < 4 or record[2] != " ":
            raise SourceRevisionError(
                f"Git devolvió una entrada porcelain v1 inválida: {record!r}."
            )
        code = record[:2]
        path = record[3:]
        if "R" in code or "C" in code:
            if record_index >= len(status_records) or not status_records[record_index]:
                raise SourceRevisionError(
                    f"Git devolvió un rename/copy porcelain incompleto para {path!r}."
                )
            record_index += 1
        status_entries.append((code, path))

    staged: List[str] = []
    modified: List[str] = []
    untracked: List[str] = []
    for code, path in status_entries:
        if code == "??":
            untracked.append(path)
        else:
            if code[0] != " ":
                staged.append(path)
            if code[1] != " ":
                modified.append(path)
    if require_clean and status_entries:
        raise SourceRevisionError(
            "El árbol Git tiene cambios sin congelar: "
            f"staged={staged}, modified={modified}, untracked={untracked}."
        )

    tags = sorted(
        tag for tag in _git(root, "tag", "--points-at", "HEAD").splitlines() if tag.strip()
    )
    if require_tag and not tags:
        raise SourceRevisionError("HEAD no tiene un tag exacto; la revisión no está congelada.")

    untracked_critical: List[str] = []
    ignored_critical: List[str] = []
    for declared in required_tracked_paths:
        relative = Path(declared)
        if relative.is_absolute() or ".." in relative.parts:
            raise SourceRevisionError(f"Ruta crítica insegura en configuración: {declared}")
        tracked = _git(root, "ls-files", "--", relative.as_posix()).splitlines()
        if not tracked:
            untracked_critical.append(relative.as_posix())
            try:
                subprocess.run(
                    ["git", "check-ignore", "--no-index", "--quiet", "--", relative.as_posix()],
                    cwd=root,
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except subprocess.CalledProcessError:
                pass
            else:
                ignored_critical.append(relative.as_posix())
    if untracked_critical:
        raise SourceRevisionError(
            f"Rutas críticas no versionadas: {untracked_critical}; ignoradas={ignored_critical}."
        )
    return {
        "git_repository_root": str(repository_root),
        "git_object_format": object_format,
        "git_commit": commit,
        "git_tree_hash": tree,
        "git_tags_at_head": tags,
        "git_worktree_status": "CLEAN" if not status_entries else "DIRTY",
        "git_staged_paths": staged,
        "git_modified_paths": modified,
        "git_untracked_paths": untracked,
        "git_required_tracked_paths": list(required_tracked_paths),
    }


def capture_reproducibility_metadata(project_root: str) -> Dict[str, object]:
    """Capture available Git/worktree metadata without blocking development runs."""
    root = Path(project_root).resolve()
    try:
        revision = capture_source_revision(
            str(root),
            require_clean=False,
            require_tag=False,
            required_tracked_paths=(),
        )
        return {
            "git_available": True,
            **revision,
        }
    except SourceRevisionError as exc:
        return {
            "git_available": False,
            "git_repository_root": str(root),
            "git_object_format": None,
            "git_commit": None,
            "git_tree_hash": None,
            "git_tags_at_head": [],
            "git_worktree_status": "UNAVAILABLE",
            "git_error": str(exc),
        }
