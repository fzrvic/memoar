# NimbusPay Deployment Runbook

## Canary Rollout Stages

All Tier-1 services (`checkout-api`, `ledger-worker`, `auth-gateway`) must follow the three-stage canary promotion process:

1. **Stage 1 (5% traffic, 15 minutes):** Verify error rate stays below `0.5%` and p99 latency stays under `250ms`.
2. **Stage 2 (25% traffic, 30 minutes):** Confirm database connection pool utilization remains under `75%` and zero `5xx` spikes occur.
3. **Stage 3 (100% traffic):** Promote full production traffic and archive the previous release tag.

## Automatic Rollback Triggers

`deployctl` automatically aborts a canary and rolls back to the previous healthy version if any of the following thresholds breach for 3 consecutive minutes:

- HTTP or worker **error rate > 1.5%**
- **p99 latency > 350ms** on Tier-1 services
- PgBouncer waiting-client queue exceeds `25`

## Database Migration Safety

- Always create indexes with `CREATE INDEX CONCURRENTLY` to avoid `ACCESS EXCLUSIVE` table locks on `journal_entries`.
- Never run backfill updates inside the same transaction as schema DDL.
