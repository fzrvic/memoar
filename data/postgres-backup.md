# PostgreSQL Backup and Recovery Runbook

## Logical vs. Physical Backups

Use `pg_dump` for portable, single-database logical exports before schema migrations. Use `pg_basebackup` for full-cluster physical snapshots required for point-in-time recovery (PITR).

```bash
# Logical backup (single database, custom compressed format)
pg_dump -Fc -h localhost -U postgres app_prod > app_prod_$(date +%F).dump

# Physical base backup (entire cluster + WAL stream)
pg_basebackup -h localhost -U replicator -D /var/backups/pg_base -Ft -z -Xs -P
```

## WAL Archiving and Point-in-Time Recovery

Continuous archiving ships completed Write-Ahead Log segments to object storage via `archive_command`. To recover to a specific timestamp, restore the latest base backup, set `recovery_target_time` in `postgresql.conf`, create a `recovery.signal` file, and start PostgreSQL.

## Connection Pool Exhaustion

If applications report `FATAL: sorry, too many clients already`, the database has hit `max_connections`. Inspect idle sessions in `pg_stat_activity`, terminate stuck idle-in-transaction backends, and route app traffic through PgBouncer.

| Instance RAM | Recommended `max_connections` | `shared_buffers` |
| --- | --- | --- |
| 4 GB | 100 | 1 GB |
| 16 GB | 250 | 4 GB |
| 64 GB | 500 | 16 GB |
