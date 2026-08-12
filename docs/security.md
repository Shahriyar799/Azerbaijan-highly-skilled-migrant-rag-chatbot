# Security and privacy

`RequestValidator` handles malformed/oversize payloads only. `InputGuard` handles explicit prompt-instruction overrides, prompt extraction, secret extraction and role injection. It deliberately does not block money, investment, legislation, permits, or normal technical terms. Rejections include component, rule ID, category and a redacted/truncated preview in server logs; do not return internals to clients.

Never log API keys, full prompts, raw session IDs, full histories or documents. Use opaque session IDs and hash them before adding external telemetry.
