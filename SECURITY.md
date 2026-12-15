# Security and data handling

Report security issues privately to the maintainers with a minimal synthetic
reproduction and affected version. Keep live tokens, data and configuration
out of reports and public issues.

Bind local services to loopback. Configure authentication and transport protection
before exposing an endpoint. Protect signing and encryption keys separately from
the ledger and backups. Anyone with the shared HMAC signing key can forge records.
A valid quote alone cannot establish relevance, current truth or authorization.

See [retention limits](docs/RETENTION.md) before processing personal information.
The source package excludes model weights, private corpora and live credentials.
