---
service: k8s-rollouts
topic: deployment
last_updated: 2026-11-02
version: "1.8"
---

# Kubernetes Canary Rollout Runbook

## Canary Promotion Thresholds

Argo Rollouts evaluates Prometheus metrics every 60 seconds during a canary step:
- HTTP 5xx error rate must remain below `0.5%`.
- p99 request latency must remain below `350ms`.

## Manual Promotion & Rollback

- Promote a paused canary manually: `kubectl argo rollouts promote <rollout-name> -n prod`
- Abort and roll back immediately on regression: `kubectl argo rollouts abort <rollout-name> -n prod`
