# NimbusPay Architecture Overview

NimbusPay is a modular payment processing platform composed of four core services:

## Core Services

- **`checkout-api`** (`checkout` team, Tier-1): Public REST gateway handling payment intents, cart validation, and idempotency-key enforcement (`Idempotency-Key` header cached in Redis for 24 hours).
- **`ledger-worker`** (`payments` team, Tier-1): Asynchronous double-entry accounting worker consuming Kafka settlement events and writing immutable journal rows to PostgreSQL.
- **`auth-gateway`** (`platform` team, Tier-1): Edge token verification and API key rate-limiting service using a Redis fixed-window counter per tenant.
- **`webhook-dispatcher`** (`integrations` team, Tier-2): Outbound event delivery worker with exponential backoff and dead-letter queue (DLQ) replay support.

## Data & Caching Topology

- Primary transactional store: PostgreSQL 16 with PgBouncer transaction pooling (`max_client_conn=400`, `default_pool_size=40`).
- Distributed cache & rate limiting: Redis 7 Cluster (`auth-gateway` enforces 1,200 req/min per API key via fixed-window `INCR` + `EXPIRE`).
- Event bus: Kafka 3.x with 12 partitions on `payments.settlements`.
