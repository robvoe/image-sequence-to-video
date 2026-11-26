# Repository instructions

## Toolchain (uv)

The project uses **uv** for its managed virtual environment. Everything runs
through uv — never activate `.venv` directly and never use a manually created
environment:

- setup: `uv sync`
- run: `uv run <command>` (scripts, tests, tools)
- dependencies: `uv add <package>`, or `uv add --dev <package>` for tooling —
  never a bare `pip install` that bypasses the lockfile

`pyproject.toml` and `uv.lock` are the single source of truth for dependencies
and installed versions.

## Docs as constraints

Once they exist, `GLOSSARY.md` holds the canonical domain language, `docs/` the
design and specification documents, and `docs/adr/` the accepted decisions.
Before implementing, modifying, or grilling about any part of the project, read
and follow those sources together — they are constraints, not background
reading. Material the project does not mark normative (backlogs, session recaps,
open-question lists) is a working artifact and is exempt.

- **Approval gate**: never silently change normative documentation or accepted
  decisions. Present the proposed change, wait for explicit approval, then
  update all affected documents consistently.
- **Version mentions**: do not restate dependency release versions in
  `GLOSSARY.md`, the spec documents, or `docs/adr/`. `pyproject.toml` and
  `uv.lock` are the single source of truth; keep module names, not their release
  versions. A dependency version may appear in a normative document only as an
  explicitly user-authorized exception, recorded inline at the mention, e.g.
  `Pydantic v2 (user-authorized version mention)`. The same gate applies to
  adding a new version and to keeping an existing one. Runtime/API compatibility
  boundaries (for example the minimum Python version) follow the same
  authorization gate because they can go stale. External schema, API, and
  protocol versions are contract identifiers, not dependency pins, and may
  remain without this gate. Transient docs are exempt.

## Quality gates

Before considering work done (commit, merge, hand-off), detect the quality tools
configured in the project — from `[tool.*]` sections in `pyproject.toml`, the CI
pipeline, and any pre-commit config — and run those that are configured, in
their documented order. Do not rely on a fixed list; re-discover it from the
live config. The intended tool set for this project is ruff (lint and format),
mypy (type checking), and pytest (tests).

- **Testing policy**: TDD for logic — write the failing test first for pure
  functions and the image/video pipeline stages. The CLI and media I/O path may
  be covered by an end-to-end smoke run on real inputs instead of unit tests.

## Python coding and review standards

Apply the standards in `.github/python-coding-rules.md` before considering work
done. Other language-specific guides supersede it for non-Python code.
