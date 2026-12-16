# Coding standards

Judgement calls the reviewer enforces. Mechanical rules live in ruff, mypy and the tests that CI runs.

- **Config is the single source of truth for tunables.** Weights, thresholds, subreddits, keywords, counts and User-Agents live in `config.toml` only. A Source or module reads them from config with no fallback copy in code, so editing config always changes behaviour.
- **Fixtures are real captures, trimmed.** Save a real response, then cut it down to the elements the parser reads (for an HTML page, a minimal document around the unmodified rows). Hand-build a fixture only when no real capture is possible, and say so in the test.
- **Format changes fail loudly (ADR-0003).** A Source raises when a document lacks the structure it parses. `tests/sources/test_source_contract.py` checks the obvious case per Source; review the partial ones it can't see (a field that silently becomes empty on every Item should at least log a warning).
