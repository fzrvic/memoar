---
service: internal-gateway
topic: auth
last_updated: 2026-10-15
version: "2.4"
---

# Internal Gateway mTLS & Auth Runbook

## Overview

All internal service-to-service traffic passes through the Envoy-based `internal-gateway` mesh. Every caller must present a valid SPIFFE mTLS client certificate and propagate `X-Memoar-Trace` for distributed request tracing.

## Error Codes

### `ERR_GATEWAY_4012` — Untrusted or Expired SPIFFE Identity

**Cause:** The upstream workload's SPIFFE SVID certificate expired or was issued by a non-matching trust domain.

**Resolution:**
1. Verify the workload's SVID TTL with `memoar-gw cert inspect --pod <pod-name>`.
2. Restart the local `spire-agent` DaemonSet pod on the affected node to force an immediate SVID rotation.
3. Confirm `X-Memoar-Trace` headers are intact in gateway logs before retrying failed requests.
