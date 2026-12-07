# Incident Response & Escalation Playbook

## Severity Definitions

- **SEV1 (Critical):** Full customer-facing service unavailability or data-loss risk. Immediate paging; 15-minute status page cadence.
- **SEV2 (High):** Major feature degradation or elevated error rates affecting a subset of users. Acknowledge within 15 minutes; 30-minute status updates.
- **SEV3 (Low):** Minor bug or internal tooling slowdown with an available workaround. Handle during business hours.

## On-Call Escalation Path

1. Primary on-call acknowledges the alert in PagerDuty and opens a dedicated `#inc-YYYYMMDD` Slack channel.
2. Assign an Incident Commander (IC) for SEV1/SEV2 events to coordinate triage and external communications.
3. If root cause is not isolated within 30 minutes, page the secondary specialist for the affected subsystem.
4. Post regular updates to the public status page until error budgets and latency stabilize for 15 consecutive minutes.

## Blameless Postmortem Requirements

Every SEV1 and SEV2 incident requires a written blameless postmortem published in the engineering wiki within **48 hours** of resolution. The document must include a UTC timeline, contributing factors, detection gaps, and tracked remediation owners with due dates.
