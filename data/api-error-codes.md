# Platform API Error Codes Reference

## `ERR_AUTH_4019` — Expired HMAC Request Signature

Returned with HTTP `401` when the `X-Signature-Timestamp` header differs from server UTC time by more than `30` seconds or the HMAC-SHA256 digest does not match the raw request body. Sync host NTP clocks and ensure middleware computes signatures before JSON re-serialization.

## `ERR_QUOTA_4291` — Token-Bucket Burst Limit Exceeded

Returned with HTTP `429` when a workspace exceeds its per-second burst allowance. Clients must read the `X-Retry-After-Ms` response header and wait at least that duration before retrying; in the SDK CLI pass `--retry-backoff-ms 500` to enable exponential jittered retries.

## `ERR_UPSTREAM_5024` — Payment Gateway Timeout

Returned with HTTP `502` when the upstream payment processor does not respond within `4,000 ms`. Because the gateway may have already committed the transaction, callers must pass a unique `Idempotency-Key` HTTP header (or `--idempotency-key <uuid>` in CLI tools) before retrying to prevent duplicate charges or double mutations.

## `ERR_WEBHOOK_5042` — Webhook Delivery Timeout

Returned when a subscriber endpoint fails to return HTTP `2xx` within `5,000 ms`. After five consecutive timeouts, events move to the dead-letter queue (DLQ). Inspect and replay failed deliveries once the consumer recovers:

```bash
memoar-dlq list --status failed
memoar-dlq replay --event-id evt_9f8a7b --max-retries 3
```
