# Script-first pipeline with a single LLM call as reranker

Everything that runs the same way every day (fetching, embedding, clustering, scoring, novelty) is plain Python. The only model judgment is one Claude call that picks the Digest's Picks from at most 60 Candidates and combines Candidates about the same event. There is no agent loop, no vector database and no cross-encoder reranker. At roughly 200–500 Items a day, SQLite plus in-memory numpy is enough, and one call keeps the daily cost to cents.

## Considered Options

- pgvector/Postgres: rejected, since this volume doesn't need it and it adds a server to run.
- A dedicated reranker model: rejected, since the LLM already ranks against the Profile.
- An agent that browses the sources: rejected as too expensive and nondeterministic for a daily job.
