# Security Policy

## Reporting a Vulnerability

If you discover a security issue in `gpudyno` (including sandbox/path handling in `gpudyno api`, the remote `/mcp` endpoint, or `FakeTensorMode` script loading), please do not open a public GitHub issue.

Email **sudhendrakambhamettu@gmail.com** with:
- A description of the issue and affected component
- Minimal reproduction steps or proof of concept
- Any suggested fix

We will acknowledge reports within 48 hours and coordinate a fix before public disclosure.

## Scope Notes

- **Local CLI / stdio MCP (`gpudyno dryrun`, `gpudyno mcp`):** `FakeTensorMode` imports and executes the target Python file in-process on your machine. Only run `gpudyno dryrun` locally on code you trust.
- **Hosted remote MCP (`https://gpudyno.dev/mcp`):** Rejects arbitrary host filesystem paths (`file_path`, `before_path`, `after_path`, `receipt_path`) and enforces a 256 KiB payload size cap.
