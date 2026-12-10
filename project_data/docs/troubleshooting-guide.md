# NimbusPay Troubleshooting Guide

## ERR_LEDGER_429 — Ledger Pool Exhaustion & Lock Contention

- **Symptoms:** `ledger-worker` error rate spikes above `1.5%`, p99 latency exceeds `350ms`, and logs emit `ERR_LEDGER_429: PgBouncer pool wait timeout`.
- **Root Cause:** Long-running batch settlement transactions or unindexed `journal_entries` queries hold PgBouncer server connections beyond `idle_in_transaction_session_timeout`.
- **Mitigation:**
  1. Pause non-urgent batch reconciliation jobs via `ledgerctl pause-batch`.
  2. Inspect `pg_stat_activity` for blocked `ACCESS EXCLUSIVE` locks and terminate idle transactions older than 60s.
  3. Temporarily scale `ledger-worker` concurrency down from 32 to 16 workers to relieve PgBouncer pressure.

## ERR_WEBHOOK_5042 — Downstream Timeout & DLQ Replay

- **Symptoms:** `webhook-dispatcher` logs `ERR_WEBHOOK_5042` when partner endpoints fail to respond within `5s`.
- **Mitigation:** Messages automatically route to `webhooks.dlq` after 5 retries. Replay once partner health recovers using `webhookctl replay --dlq --since 1h`.

## ERR_AUTH_301 — Stale JWKS Cache

- **Symptoms:** `auth-gateway` rejects valid JWTs with `ERR_AUTH_301` immediately after key rotation.
- **Mitigation:** Flush the Redis JWKS cache (`redis-cli DEL jwks:active_keys`) and verify `auth-gateway` reloads keys within 15 seconds.
