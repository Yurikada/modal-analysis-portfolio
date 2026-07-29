"""Normalize and validate GitHub-compatible math in Markdown files."""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
INLINE_CODE = re.compile(r"`[^`\n]*`")
FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")


def markdown_files(root: Path = REPOSITORY_ROOT) -> list[Path]:
    """Return public Markdown files in deterministic order."""
    files = [root / "README.md"]
    files.extend(sorted((root / "docs").rglob("*.md")))
    return [path for path in files if path.is_file()]


def normalize_display_math(text: str) -> str:
    """Convert standalone ``$$`` display delimiters to fenced math blocks."""
    output: list[str] = []
    source_fence: str | None = None
    in_display_math = False

    for line in text.splitlines(keepends=True):
        stripped = line.strip()

        if source_fence is None and stripped == "$$":
            indentation = line[: len(line) - len(line.lstrip())]
            newline = "\n" if line.endswith("\n") else ""
            output.append(f"{indentation}{'```' if in_display_math else '```math'}{newline}")
            in_display_math = not in_display_math
            continue

        if not in_display_math:
            fence_match = FENCE.match(line)
            if fence_match:
                marker = fence_match.group(1)
                if source_fence is None:
                    source_fence = marker[0]
                elif marker[0] == source_fence:
                    source_fence = None

        output.append(line)

    if in_display_math:
        raise ValueError("unclosed $$ display math block")
    return "".join(output)


def validate_markdown_math(path: Path) -> list[str]:
    """Return GitHub math-formatting problems for one Markdown file."""
    problems: list[str] = []
    fence_marker: str | None = None
    fence_kind: str | None = None
    math_fence_start: int | None = None
    math_fence_has_content = False

    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        fence_match = FENCE.match(line)
        if fence_match:
            marker, info = fence_match.groups()
            if fence_marker is None:
                fence_marker = marker[0]
                fence_kind = info.strip().lower()
                if fence_kind == "math":
                    math_fence_start = line_number
                    math_fence_has_content = False
            elif marker[0] == fence_marker:
                if fence_kind == "math" and not math_fence_has_content:
                    problems.append(f"{path}:{math_fence_start}: empty math fence")
                fence_marker = None
                fence_kind = None
                math_fence_start = None
            continue

        if fence_marker is not None:
            if fence_kind == "math" and line.strip():
                math_fence_has_content = True
            continue

        prose = INLINE_CODE.sub("", line)
        if "$$" in prose:
            problems.append(
                f"{path}:{line_number}: use a fenced ```math block instead of $$ display delimiters"
            )
        if r"\(" in prose or r"\)" in prose:
            problems.append(
                f"{path}:{line_number}: use $...$ instead of unsupported \\(...\\) inline delimiters"
            )
        if r"\operatorname" in prose:
            problems.append(
                f"{path}:{line_number}: use a GitHub-tested macro such as \\mathrm instead of \\operatorname"
            )

        unescaped_dollars = len(re.findall(r"(?<!\\)\$", prose))
        if unescaped_dollars % 2:
            problems.append(f"{path}:{line_number}: unpaired inline $ delimiter")

    if fence_marker is not None:
        problems.append(f"{path}: unclosed {fence_kind or 'code'} fence")

    return problems


def validate_repository(root: Path = REPOSITORY_ROOT) -> list[str]:
    """Return all public Markdown math-formatting problems."""
    problems: list[str] = []
    for path in markdown_files(root):
        problems.extend(validate_markdown_math(path))
    return problems


def main() -> int:
    """Normalize display blocks with ``--fix`` or validate the repository."""
    if sys.argv[1:] == ["--fix"]:
        for path in markdown_files():
            original = path.read_text(encoding="utf-8")
            normalized = normalize_display_math(original)
            if normalized != original:
                path.write_text(normalized, encoding="utf-8")
        return 0

    if sys.argv[1:]:
        print("usage: python validation/markdown_math.py [--fix]")
        return 2

    problems = validate_repository()
    if problems:
        print("\n".join(problems))
        return 1
    print("Markdown math validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
