# Python Coding & Review Rules

Coding and review standards for this repository's Python code. Python-only —
other languages have their own guides.

## General principles

- DRY: if a pattern repeats, extract a shared helper — when writing *and* when
  reviewing.
- Clarity over compactness: an explicit loop beats a dense comprehension;
  micro-optimize only a measured hot path and say so in a comment.
- Prefer libraries over hand-rolled logic: a small, low-overhead library that
  removes a real chunk of own code should be used. Libraries are authoritative —
  delegate validation and formatting to them; delete local duplicates.
- No dead code, redundant checks, or unnecessary complexity.
- Ask instead of guessing: never assume a path, name, or API you cannot see; if
  an instruction or comment is unclear, ask before acting on it.
- No debugging residue: commented-out code, stray prints, context-free TODOs,
  or notes addressed to a future session.

## Names, style, formatting

- PEP 8; 4-space indentation; snake_case for functions/variables, PascalCase for
  classes, UPPER_CASE for constants.
- Meaningful, descriptive names. Full words (`candidate`, `separator`, not `c`,
  `sep`); single letters only for short loop/comprehension variables.
- Function names start with a verb (`build_annotations`, `extract_ids`,
  `send_message`); predicates read as questions (`is_valid`, `has_currency`,
  `overlaps`).
- Define something only when it earns its name: a constant, variable, helper, or
  type must be reused or document the code so well that it needs no comment.
- Name variables, parameters, and fields to make clear both what they refer to
  and what role or kind of value they hold. Add specific qualifiers when needed
  to distinguish their meaning; do not rely on a primitive type or surrounding
  context to make a name clear. For example, use `llm_annotator_config_path`,
  `model_label_color`, or `ams_annotation_schema` rather than a name that omits
  the relevant owner, role, or kind.
- Keep established external interface names, such as CLI options and YAML keys,
  unchanged. When an internal Python name needs to be more precise, use an
  explicit alias to preserve the external name.
- f-strings, never concatenation or `%`-formatting.
- No emoji or emoji-like unicode (✓, ✗) in code.
- Never leak the original user prompt or "what this file contains" in comments.

## Types & data

- Return the most structured type, not a formatted string; formatting is the
  caller's last-mile concern. Convert only at boundaries, never round-trip.
- Use exact decimal types, not binary floats, for quantities from human
  communication (prices, amounts, measurements).
- Never re-convert a value already in the target type.
- Mappings, not lists of pairs, where access is key-based.
- Keep parallel structures in sync, or derive one from the other.
- Shallow classes: a module-level typed data holder over a nested class.
- Let libraries format: pass structured values in.
- Instantiate directly through typed constructors, never through untyped
  `from_dict` / `model_validate`-style paths; parse raw data only where it
  genuinely arrives untyped (JSON files, request payloads, CLI arguments).

## Control flow

- Guard clauses first (`if not text: return []`, not wrapping the body).
- Positive predicates in loops (`if predicate(item): result.append(item)`).
- `with suppress(ValueError):` for expected, ignorable exceptions — never a bare
  `except: pass`.
- Meaningful loop conditions instead of `while True` with an internal break.
- Trust sentinels: a search returning a "not found" sentinel needs no preceding
  membership check.
- Trust type annotations: no guard clauses for impossible types.
- Early returns reduce nesting; no double negatives.

## Functions & classes

- Single responsibility per function/class; roughly 10-30 lines reading as a
  sequence of named steps; extract a named helper instead of growing it.
- Name intermediate results rather than nesting calls.
- Never use mutable default arguments.
- Limit parameters to ~5 or fewer.
- Simple `__init__` — no complex logic.
- Prefer composition over inheritance; dataclasses for simple data containers;
  `@property` for computed attributes.

## Text & patterns

- Built-in string/dict methods beat regex for membership tests and fixed-set
  stripping.
- One combined pattern, one scan — merge patterns scanning the same text.

## Docstrings

- A docstring is one imperative summary line — no prose, rationale, or history.
  For public functions/classes/methods document parameters, returns, and raised
  exceptions where the signature leaves them unclear (`Args:`, `Returns:`,
  `Raises:`); add short examples for complex functions.
- Reasoning belongs in a line comment; behavioral detail in a test. When
  behavior changes, update the summary and the tests.

## Comments

- Names say what, comments say why: explain the reason behind the code — a
  threshold's origin or why a case is excluded — never narrate obvious code.
- Keep comments local and short: explain only the code next to them; never refer
  to code in other modules.
- A comment never explains a name or decodes hard-to-read code; rename or
  simplify instead.

## Testing

- Tests are documentation: use descriptive names, realistic inputs, and
  table-driven cases.
- Use one parametrized test function per behavior, with a descriptive
  `pytest.param(..., id=...)` for each case.
- Do not use helpers to build test inputs or expected outputs; put each case's
  values directly in its `pytest.param`. Duplication across cases is fine; an
  untrustworthy shortcut is not.

## Typing & tooling

- Type hints for all function signatures.
- No casts, dynamic attribute access, or nested-attribute helpers that bypass
  the type checker.
- Import the module when an imported name hides its origin, then qualify every
  name from it (`decimal.Decimal`, `decimal.localcontext()`).
- No linter-suppression comments; split long expressions or use verbose regex
  instead.
- No `assert` in production code for input validation — raise the fitting
  built-in exception with a message naming the violated expectation (`assert`
  belongs in tests only).

## Imports & dependencies

- No wildcard imports.
- Organize: standard library, third-party, local.
- Use relative imports for private sibling modules (`from ._utils import …`);
  imports from a parent package stay absolute.
- Dependencies documented in `pyproject.toml`; installed via the project's
  manager (never a bare `pip install` that bypasses the lockfile).

## Error handling

- Catch specific exceptions, never bare `except:` or silently swallow.
- Use context managers (`with`) for resource cleanup.
- Log meaningful error messages; prefer `logger.error` over `print` for errors.

## Security & privacy

- Never store secrets, API keys, or credentials in code. Supply secrets through
  runtime inputs such as injected environment variables or Vault. Local `.env`
  files must be gitignored and excluded from configuration archives. Never log
  or print URLs containing an API key.
- Never emit sensitive information through logging, stdout/stderr diagnostics,
  debug output, or exception reporting, at any log level. This includes secrets,
  credentials, personal/customer data, confidential content, and sensitive
  derived values. Do not emit raw request/response bodies, object dumps, or
  unsanitized dependency/validation exceptions that may contain such data.
  Use explicitly allowlisted diagnostic fields and fixed error categories;
  identifiers may be included only when the project's governing contract
  explicitly permits them for traceability. Apply this boundary to third-party
  logging and error paths as well.
- If the project handles real user/customer data, treat it as personal data:
  no content in logs, code, tests, or commit messages; keep fixtures synthetic;
  keep data-dump artifacts untracked.

## Review / diff hygiene

- One concern per diff: never mix refactoring/reformatting/renaming with a
  behavioral change.
- No magic values — every threshold, limit, or character set is a named
  module-level constant carrying its rationale.
- Legible regexes: composed from named fragments or written verbose, with an
  example match in a comment.
- Predictable module layout: constants first, each private helper beside the
  public function it serves.
- Obvious over compact; no hidden side effects.

## Before considering work done

- Run the project's configured quality gates (tests, type check, linter,
  formatter) — re-discover them from the config rather than assuming a list.
- No commented-out code, no debug statements, no stray TODOs.
- No hardcoded credentials.
- Keep the diff minimal and self-explanatory for a reviewer who reads it
  top-to-bottom without your session context; optimize for the reader, never
  for cleverness.
