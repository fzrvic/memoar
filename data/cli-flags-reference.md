# `deployctl` CLI Flags Reference

## Traffic Shifting & Canary Releases

### `--canary-weight <pct>`
Controls the percentage of live production requests routed to the newly deployed revision (`0` to `100`, default `0`). Start with `--canary-weight 5` for 10 minutes before promoting traffic to `50` and `100`.

### `--rollback-on-5xx <threshold>`
Automatically aborts the rollout and restores the previous healthy revision if the canary error rate exceeds `<threshold>` (for example, `--rollback-on-5xx 0.02` triggers an automatic rollback above 2% HTTP 5xx responses over a 60-second window).

## Graceful Shutdown & Connection Draining

### `--drain-timeout-sec <sec>`
Maximum number of seconds `deployctl` waits for active in-flight HTTP and gRPC streams to finish after deregistering an instance from the load balancer (default `30`). Set `--drain-timeout-sec 90` for long-lived upload endpoints.

## Database Migration Safety

### `--strict-schema-lock`
Blocks any deploy whose migration script acquires an `ACCESS EXCLUSIVE` lock or drops columns without a backward-compatible expand-and-contract step, preventing zero-downtime rollout outages.

```bash
deployctl release --env prod --canary-weight 10 --rollback-on-5xx 0.01 --drain-timeout-sec 60 --strict-schema-lock
```
