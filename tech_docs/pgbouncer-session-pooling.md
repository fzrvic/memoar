---
service: postgres-proxy
topic: database
last_updated: 2026-09-20
version: "1.21"
---

# PgBouncer Transaction Pooling & Prepared Statements

## Configuration

Production services connect to PostgreSQL through PgBouncer configured with `pool_mode = transaction` and `max_prepared_statements = 0` (server-side prepared statements disabled).

## Why Migrations or ORMs Stall

When an ORM or migration runner issues `PREPARE` / unnamed extended-query protocol statements across pooled connections, the backend server slot can be reassigned mid-transaction, causing `prepared statement "..." does not exist` errors or client connection hangs waiting for session-pinned locks.

## Mitigation

1. Run schema migrations against the direct session-mode endpoint (`port 5433`, `pool_mode = session`), never the transaction pooler (`port 6432`).
2. For application drivers (`psycopg`, `asyncpg`), set `prepare_threshold=None` or `statement_cache_size=0` when connecting through `pool_mode = transaction`.
