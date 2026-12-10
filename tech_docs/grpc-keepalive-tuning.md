---
service: grpc-mesh
topic: networking
last_updated: 2026-08-12
version: "1.5"
---

# gRPC Keepalive & GOAWAY Tuning

## Symptom: `ENHANCE_YOUR_CALM` / `too_many_pings`

If a gRPC client sends HTTP/2 `PING` frames more frequently than the server's `GRPC_ARG_HTTP2_MIN_RECV_PING_INTERVAL_WITHOUT_DATA_MS` (default `300000ms` / 5 minutes), the server responds with a `GOAWAY` frame carrying `ENHANCE_YOUR_CALM` and closes the TCP connection.

## Recommended Client Settings

- Set `keepalive_time_ms` to `60000` only when `keepalive_permit_without_calls` is `false`.
- Ensure server `min_ping_interval_without_data_ms` matches or is lower than the client's `keepalive_time_ms`.
