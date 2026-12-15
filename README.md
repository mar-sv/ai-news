# AI News Digest

A personal daily email of the most important AI news. See `GLOSSARY.md`, `docs/adr/` and issue #1.

## Development

```sh
uv sync
uv run ai-news --dry-run      # fetch live Sources, write out/digest-YYYY-MM-DD.html, send nothing
uv run ai-news --dry-run --debug-clusters  # also write out/clusters-YYYY-MM-DD.txt (tune similarity_threshold)
uv run pytest                 # tests (no network)
uv run ruff check && uv run ruff format --check
uv run mypy
```

Config lives in `config.toml`; secrets in env vars or `.env` (see `.env.example`).

Picks are chosen by one Claude call (`[llm]` in `config.toml`) that reads your Profile,
`profile.md`, verbatim: edit it to match your interests. Without `ANTHROPIC_API_KEY`, or if
the call fails, Picks are the top Stories by score and the Digest footer says so.

### Adding a Source

Add `src/ai_news/sources/<key>.py` exposing `create(settings, config) -> Source` (see
`ai_news.sources.Source`: `fetch(now)` does the HTTP, `parse(raw) -> list[Item]` is pure),
then a `[sources.<key>]` table in `config.toml`. Test `parse` against a saved real
response in `tests/fixtures/`.
