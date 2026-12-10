# SLA & Incident Response Policy

## Service Tier Targets

| Tier | Uptime SLA (Weekly/Monthly) | Max p99 Latency | Escalation Window |
| :--- | :--- | :--- | :--- |
| **Tier-1** | `99.95%` | `250ms` | 10 minutes (page on-call lead) |
| **Tier-2** | `99.90%` | `400ms` | 30 minutes (Slack + ticket) |

## Severity Definitions

- **P0 (Critical):** Full service outage or payment data loss; requires immediate war room and executive update every 30 minutes.
- **P1 (High):** Tier-1 SLA breach, elevated error rate (`> 1.5%`), or degraded checkout flows; requires postmortem within 24 hours of mitigation.
- **P2 (Medium):** Non-blocking bug or Tier-2 degradation with available workaround.
- **P3 (Low):** Minor cosmetic or internal tooling issue.

## Postmortem Rules

Every P0 and P1 incident must link its root cause, affected deployments, and remediation steps in the incident log (`issues.json`) and reference the corresponding runbook section.
