# Nginx Reverse Proxy Runbook

## Graceful Configuration Reload

Whenever you modify `/etc/nginx/nginx.conf` or a site vhost file, validate syntax before applying changes so a typo never takes down production traffic.

```bash
sudo nginx -t
sudo nginx -s reload
```

A graceful reload spawns new worker processes with the updated configuration while existing workers finish serving active HTTP requests without dropping open client connections.

## Restarting the Reverse Proxy Daemon

Only perform a hard restart if a reload fails or a binary upgrade is required, because restarting terminates in-flight requests:

```bash
sudo systemctl restart nginx
sudo systemctl status nginx --no-pager
```

## TLS Certificate Renewal

Certificates are managed with Certbot and renew automatically via systemd timer. To test or force a manual renewal and reload Nginx afterward:

```bash
sudo certbot renew --dry-run
sudo certbot renew --deploy-hook "systemctl reload nginx"
```

## Diagnosing HTTP 502 Bad Gateway Errors

HTTP 502 responses indicate Nginx could not reach the upstream application socket or port. Check `/var/log/nginx/error.log` for `connect() failed (111: Connection refused)` and verify the backend service is listening on the expected upstream port.
