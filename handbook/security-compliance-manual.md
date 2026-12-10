---
title: Security and Compliance Manual
category: security
department: security
effective_date: 2026-02-01
version: 3.1
---

# Security and Compliance Manual

## 1. Data Classification and Handling

### 1.1 Classification Tiers
All company information falls into four classification tiers: **Public**, **Internal**, **Confidential**, and **Restricted**. Customer PII, payment tokens, production credentials, and unannounced financial results are always classified as **Restricted**.

Restricted data may never be pasted into unapproved third-party web tools, personal cloud drives, or local unencrypted scratch folders.

### 1.2 Retention and Disposal
Temporary diagnostic logs containing customer identifiers must expire automatically within 30 days. Deprecated database snapshots must be cryptographically wiped using approved KMS key-destruction workflows.

---

## 2. Access Control, MFA, and Device Security

### 2.1 Hardware-Backed Authentication
All production SSH, cloud console, GitHub organization, and SSO logins require phishing-resistant FIDO2 hardware keys or TouchID-backed WebAuthn passkeys. SMS-based two-factor authentication is strictly prohibited for any internal or production system.

### 2.2 Laptop Encryption and International Travel Rules
Every corporate laptop must run full-disk encryption (FileVault on macOS or LUKS on Linux) with screen lock enforced after 5 minutes of idle time and automatic OS security patches enabled.

**International Travel Restrictions:** When traveling internationally to high-risk jurisdictions designated by Security Operations, engineers must leave their primary development laptops in the home office and request a clean loaner laptop pre-configured with ephemeral SSO credentials and zero local production secrets. Upon return, loaner devices must be surrendered to IT within 48 hours for secure re-imaging.

---

## 3. Vendor Risk Review and Software Procurement

### 3.1 Security Questionnaire and DPA
Before connecting any new SaaS vendor or AI API to Internal or Confidential data, the requesting team must submit a Vendor Risk Ticket including the vendor's SOC 2 Type II report and a signed Data Processing Addendum (DPA).

### 3.2 Shadow IT Prohibition
Purchasing software subscriptions on personal corporate cards without Security Operations sign-off is prohibited. Trial accounts using synthetic test data are permitted for up to 14 days only after registering the evaluation in the procurement tracker.

---

## 4. Incident Escalation and Breach Notification SLAs

### 4.1 Internal Escalation
Suspected credential leaks, unauthorized data exports, or ransomware indicators must be reported immediately in `#sec-incidents` and paged to the Security On-Call rotation within 15 minutes of discovery.

### 4.2 External Breach Notification SLA
Once a security breach involving customer Restricted or Confidential data is confirmed by Incident Command, the company must notify affected customers and relevant regulatory authorities within 72 hours of confirmation.

All external customer advisories and regulatory filings must be reviewed and co-signed by the CISO and General Counsel before transmission. Engineers must not communicate breach specifics directly to external parties or social channels during an active investigation.
