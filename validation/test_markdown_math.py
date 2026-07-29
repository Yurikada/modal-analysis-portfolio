from pathlib import Path

from validation.markdown_math import (
    markdown_files,
    normalize_display_math,
    validate_repository,
)


def test_public_markdown_uses_github_compatible_math() -> None:
    assert markdown_files(), "No public Markdown files were found"
    assert validate_repository() == []


def test_normalize_display_math_uses_fenced_math() -> None:
    source = "Before\n\n$$\nx^2 + y^2\n$$\n\nAfter\n"

    assert normalize_display_math(source) == (
        "Before\n\n```math\nx^2 + y^2\n```\n\nAfter\n"
    )


def test_validator_rejects_fragile_or_unpaired_delimiters(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text("# Test\n", encoding="utf-8")
    (tmp_path / "docs" / "bad.md").write_text(
        "$$\nx^2\n$$\nInline \\(x\\)\nUnpaired $x\n",
        encoding="utf-8",
    )

    problems = validate_repository(tmp_path)

    assert any("instead of $$" in problem for problem in problems)
    assert any("unsupported \\(...\\)" in problem for problem in problems)
    assert any("unpaired inline $" in problem for problem in problems)
