# AI News Digest

A personal daily email of the most important AI news. See `GLOSSARY.md`, `docs/adr/` and issue #1.

## What it does

Run once a day (cron at 06:00), it:

1. fetches the last 36 hours of Items from Hacker News, Reddit, the OpenAI, Anthropic,
   DeepMind and Meta blogs, Hugging Face Daily Papers, GitHub trending, Claude Code releases,
   Simon Willison, Latent Space, and the Cursor and GitHub Copilot changelogs;
2. groups Items about the same event into Stories (local CPU embeddings, no PyTorch);
3. scores Stories by Distinct Sources, Authority and freshness;
4. drops Seen Stories already sent in the last 14 days;
5. asks Claude once, with your Profile (`profile.md`), to choose up to 7 Picks and up to 2 Paper
   Picks (from Hugging Face Daily Papers Stories, in their own Papers section), write a headline
   and blurb for each and flag Big Stories;
6. emails the HTML Digest to you (or writes it to a file with `--dry-run`);
7. remembers what was sent, and writes a run record for tuning.

Everything tunable is in `config.toml`. Secrets live in env vars or `.env`, never in config or git.

## Local dry run

Needs [uv](https://docs.astral.sh/uv/). Python is pinned to 3.13 (`.python-version`): uv
installs it for you. `pyproject.toml` allows `>=3.12,<3.15`: don't move to a newer Python until
`onnxruntime` (used by fastembed) ships wheels for it.

```sh
uv sync
cp .env.example .env          # then fill in what you have; everything is optional for a dry run
uv run ai-news --dry-run      # fetch live Sources, write out/digest-YYYY-MM-DD.html, send nothing
```

- The first run downloads the embedding model (`BAAI/bge-small-en-v1.5`, tens of MB) to
  `data/models/` (beside the database; set `[paths] model_cache` to move it); later runs reuse it.
- `--dry-run` sends nothing and leaves Seen Stories untouched, so you can rerun it all day. It does
  record known Anthropic URLs (fetch state, not Digest state): the very first run, dry or not,
  records every current Anthropic post silently so the first Digest isn't flooded with old ones.
  Posts first seen by a dry run are stored and still reach the next sent Digest.
- Hugging Face Daily Papers needs no credentials (`[sources.hf_daily_papers]`). Its Items are
  papers; the top 10 paper Stories by upvotes join the Candidates (`[candidates] papers`) and
  Claude picks up to 2 Paper Picks (`[picks] papers`).
- Claude is called through Claude Code in headless mode on your Claude subscription
  (`[llm] backend = "claude-cli"`, the default; no API billing). Locally, a logged-in `claude`
  CLI is enough. Set `backend = "api"` to use `ANTHROPIC_API_KEY` instead. If the backend is
  unavailable or the call fails, Picks are the top Stories by score and the footer says so. Without Reddit credentials, Reddit is skipped and the footer says so.
- Add `-v` for debug logging.

## Server deploy (Linux)

1. Copy the project to the server, e.g. `/opt/ai-news` (git clone or `rsync`; leave out `.venv`,
   `.env`, `data/`, `out/`, `runs/`, `logs/`).
2. Install uv and Claude Code (`curl -fsSL https://claude.ai/install.sh | bash`), then in the
   project directory:

   ```sh
   uv sync --frozen
   cp .env.example .env && chmod 600 .env
   claude setup-token            # log in with your subscription; prints a long-lived token
   ```

   Put the token in `.env` as `CLAUDE_CODE_OAUTH_TOKEN=...`, and set `[llm] command` in
   `config.toml` to the CLI's full path (`which claude`), since cron's `PATH` is minimal.

3. Fill in `.env` (see [Secrets](#secrets)), and in `config.toml`:
   - set `[email] recipient` to your address (sending fails without it);
   - replace `YOUR_REDDIT_USERNAME` in `[sources.reddit] user_agent` with your Reddit username.
4. Check it end to end: `uv run ai-news --dry-run` (also downloads the embedding model to
   `[paths] model_cache`, by default `data/models/`; the cron user must be able to write
   there), then once without `--dry-run` to see an email arrive.
5. Add one cron line (`crontab -e`). cron's `PATH` is minimal, so give uv's full path
   (`which uv`), and `cd` first: `config.toml` and `.env` are read from the working directory.

   ```cron
   0 6 * * * cd /opt/ai-news && mkdir -p logs && $HOME/.local/bin/uv run ai-news >> logs/ai-news.log 2>&1 || echo "ai-news failed: see /opt/ai-news/logs/ai-news.log"
   ```

   The log gets every run's output. The `echo` runs only on a non-zero exit, so with `MAILTO` set
   in the crontab, cron mails you only when something is really broken. Cron runs in the server's
   local time zone, and the Digest is dated by that local day.

State all lives in the project directory: `data/ai-news.db` (SQLite: Seen Stories, known
Anthropic posts), `data/models/` (embedding model cache, re-downloadable), `runs/` (run records)
and `out/` (dry-run output). Back up `data/ai-news.db`.

### Exit codes

`ai-news` exits 1 when:

- **every enabled Source failed**: no Source ran successfully and at least one failed. The Digest is
  still sent (or written, on a dry run) with the failures in its footer, and the run record is
  still written. A *skipped* Source (e.g. Reddit without credentials) is not a failure: if some
  Sources failed and all the others were skipped, that still counts as every Source failing;
  if every Source was skipped and none failed, the run exits 0 (nothing is broken, it's configured
  that way) with an empty Digest.
  A *partial* Source (it ran but could not load everything, e.g. some Anthropic pages) counts as
  having run; the footer lists it under "Partial Sources".
- **sending failed** (missing recipient or SMTP settings, SMTP error). Nothing is recorded as seen,
  so the next run can send the same Stories.

Otherwise it exits 0, including when some (not all) Sources failed.

## Secrets

Read from the environment, falling back to `.env` (environment wins). `.env.example` lists them:

| Variable | Needed for |
| --- | --- |
| `CLAUDE_CODE_OAUTH_TOKEN` | Claude choosing the Picks with `backend = "claude-cli"` on a server (from `claude setup-token`; not needed where `claude` is already logged in) |
| `ANTHROPIC_API_KEY` | Only with `backend = "api"`. Never passed to the CLI backend, so it can't switch billing to the API |
| `SMTP_HOST`, `SMTP_PORT` | Sending. Gmail: `smtp.gmail.com`, `465` (465 = implicit TLS, any other port = STARTTLS) |
| `SMTP_USER` | Sending; also the sender address |
| `SMTP_PASSWORD` | Sending; for Gmail an app password (below) |
| `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET` | The Reddit Source (optional: skipped without them) |

### Gmail app password

1. Turn on 2-Step Verification for the Google account that sends the Digest
   (myaccount.google.com → Security).
2. Open myaccount.google.com/apppasswords, create an app password (name it e.g. "ai-news").
3. Put the 16-character password in `SMTP_PASSWORD` (no spaces), the Gmail address in `SMTP_USER`,
   `SMTP_HOST=smtp.gmail.com`, `SMTP_PORT=465`.

### Reddit script app

Reddit blocks unauthenticated requests from datacenter IPs, so the Reddit Source uses app-only
OAuth.

1. Log in to Reddit and open reddit.com/prefs/apps → "create another app".
2. Choose **script**, give it a name, and any redirect URI (e.g. `http://localhost:8080`; unused).
3. The string under the app name is `REDDIT_CLIENT_ID`; "secret" is `REDDIT_CLIENT_SECRET`.
4. Set `user_agent` in `[sources.reddit]` to include your username. New apps may need Reddit's
   API approval; until then, leave the credentials empty and Reddit is skipped.

## Tuning

- **Profile**: `profile.md` is passed to Claude verbatim. Edit it as your interests drift: what to
  favour, what to skip.
- **Similarity threshold**: `similarity_threshold` in `config.toml` (start 0.85) decides when Items
  join one Story, and when a Story matches a Seen Story. bge similarities run high. To tune it:

  ```sh
  uv run ai-news --dry-run --debug-clusters   # also writes out/clusters-YYYY-MM-DD.txt
  ```

  The dump lists each Story with its Items, their Sources and each Item's similarity to the Story.
  Unrelated Items in one Story: raise the threshold. The same event split over several Stories:
  lower it.
- **Run records**: every run (dry runs too) writes `runs/run-YYYY-MM-DDTHHMMSS.json`: all Stories
  with scores, Items and similarities, which were Seen and which are papers (with upvotes), the
  Candidates (paper Candidates included), the Big Stories, Picks and Paper Picks, the Claude request
  and raw reply, and failed and skipped Sources. Each run deletes records older than 30 days.
  Use them in the first week to tune `[authority]`, the window and counts.
  They hold no secrets.

## Development

```sh
uv run pytest                 # tests (no network, no model download)
uv run ruff check && uv run ruff format --check
uv run mypy
```

### Adding a Source

Add `src/ai_news/sources/<key>.py` exposing `create(settings, config) -> Source` (see
`ai_news.sources.Source`: `fetch(now)` does the HTTP, `parse(raw) -> list[Item]` is pure),
then a `[sources.<key>]` table in `config.toml`. Test `parse` against a saved real
response in `tests/fixtures/`.

For a plain feed, wrap a shared reader with the feed URL instead of writing a parser: the RSS
reader (`_rss.RssSource`, e.g. `openai.py`) or the Atom reader (`_atom.AtomSource`, e.g.
`simon_willison.py`). They are kept apart on purpose: each raises on the other's format, so a
feed that switches format shows as a failed Source. Add the module's display name to
`[authority]` and a format-change case to `tests/sources/test_source_contract.py`.
