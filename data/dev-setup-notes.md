# Local Development Setup Notes

## Docker Bridge Networking Quirks

Containers on the default `bridge` network cannot resolve each other by container name. Create a user-defined bridge network so embedded DNS works automatically:

```bash
docker network create dev-net
docker run -d --name api --network dev-net my-api:latest
```

To reach a service running on the macOS host from inside a Linux container, use `host.docker.internal` instead of `localhost`.

## SSH Port Forwarding for Staging Databases

Never expose staging PostgreSQL ports directly to the public internet. Open an encrypted local tunnel through the bastion host when running read-only diagnostics:

```bash
ssh -N -L 15432:staging-db.internal:5432 bastion.example.com
psql -h localhost -p 15432 -U readonly app_staging
```

## Fixing macOS Port 5000 Conflicts

On macOS Monterey and newer, the **AirPlay Receiver** system service binds to TCP port `5000` by default, causing local Flask or Vite dev servers to fail with `Address already in use`. Disable AirPlay Receiver in *System Settings -> General -> AirDrop & Handoff*, or bind your local dev server to port `5050` instead.
