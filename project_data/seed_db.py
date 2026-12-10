"""Deterministic SQLite seeder for the NimbusPay Multi-Source Project Assistant."""

from __future__ import annotations

import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "project.db"


def seed_database(db_path: Path = DEFAULT_DB_PATH) -> Path:
    """Create and populate project.db with deterministic sample tables."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE services (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                owner_team TEXT NOT NULL,
                tier TEXT NOT NULL,
                monthly_budget_usd REAL NOT NULL,
                sla_target_pct REAL NOT NULL,
                on_call_lead TEXT NOT NULL
            );

            CREATE TABLE deployments (
                id INTEGER PRIMARY KEY,
                service_id INTEGER NOT NULL REFERENCES services(id),
                version TEXT NOT NULL,
                environment TEXT NOT NULL,
                deployed_at TEXT NOT NULL,
                status TEXT NOT NULL,
                rollback_from TEXT,
                notes TEXT
            );

            CREATE TABLE metrics_weekly (
                id INTEGER PRIMARY KEY,
                service_id INTEGER NOT NULL REFERENCES services(id),
                week_start TEXT NOT NULL,
                p99_latency_ms INTEGER NOT NULL,
                error_rate_pct REAL NOT NULL,
                uptime_pct REAL NOT NULL,
                incidents_count INTEGER NOT NULL
            );
            """
        )

        cur.executemany(
            "INSERT INTO services VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (1, "checkout-api", "checkout", "tier-1", 4200.0, 99.95, "Maya Lin"),
                (2, "ledger-worker", "payments", "tier-1", 3800.0, 99.95, "Devon Patel"),
                (3, "auth-gateway", "platform", "tier-1", 2900.0, 99.95, "Sofia Reyes"),
                (4, "webhook-dispatcher", "integrations", "tier-2", 1650.0, 99.90, "Liam O'Connor"),
            ],
        )

        cur.executemany(
            "INSERT INTO deployments VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (1, 1, "v2.14.0", "production", "2026-12-01T14:20:00Z", "succeeded", None, "Idempotency TTL tuning"),
                (2, 2, "v1.9.3", "production", "2026-12-03T09:10:00Z", "succeeded", None, "Batch settlement consumer"),
                (3, 2, "v1.9.4", "production", "2026-12-08T11:45:00Z", "rolled_back", "v1.9.3", "Auto-rollback on ERR_LEDGER_429 spike"),
                (4, 3, "v3.4.1", "production", "2026-12-06T16:00:00Z", "succeeded", None, "JWKS rotation interval update"),
                (5, 4, "v1.4.2", "production", "2026-12-05T10:30:00Z", "canary_paused", None, "Partner webhook timeout investigation"),
                (6, 1, "v2.15.0-rc1", "staging", "2026-12-09T18:00:00Z", "succeeded", None, "3DS2 challenge flow"),
            ],
        )

        cur.executemany(
            "INSERT INTO metrics_weekly VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                # Week 2026-11-23
                (1, 1, "2026-11-23", 175, 0.28, 99.98, 0),
                (2, 2, "2026-11-23", 210, 0.41, 99.96, 0),
                (3, 3, "2026-11-23", 145, 0.19, 99.99, 0),
                (4, 4, "2026-11-23", 240, 0.65, 99.94, 0),
                # Week 2026-11-30
                (5, 1, "2026-11-30", 190, 0.32, 99.97, 0),
                (6, 2, "2026-11-30", 230, 0.55, 99.95, 1),
                (7, 3, "2026-11-30", 160, 0.25, 99.98, 0),
                (8, 4, "2026-11-30", 260, 0.80, 99.93, 1),
                # Latest week 2026-12-07
                (9, 1, "2026-12-07", 185, 0.35, 99.97, 0),
                (10, 2, "2026-12-07", 412, 2.45, 99.82, 2),
                (11, 3, "2026-12-07", 310, 0.85, 99.91, 1),
                (12, 4, "2026-12-07", 275, 1.15, 99.92, 1),
            ],
        )

        conn.commit()
    finally:
        conn.close()
    return db_path


if __name__ == "__main__":
    out = seed_database()
    print(f"Seeded {out}")
