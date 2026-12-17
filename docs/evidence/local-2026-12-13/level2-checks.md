# Level 2 local checks, 2026-12-13

Native llama-server (Qwen3.5-2B Q4_K_M, Metal, 4 slots) + gateway, Redis 7 and DynamoDB Local in docker-compose.
Gateway log lines from these runs: `level2-gateway-log.jsonl`.

| Check | Result |
|---|---|
| Anonymous request (the TAs' Artillery shape) | 200, `RateLimit-Policy: "tokens";q=8000;w=60` |
| Request with alice's API key | 200, `q=3000` (her own budget) |
| Forged key | 401, `WWW-Authenticate: ApiKey` |
| API keys table | holds only SHA-256 hashes and user ids |
| bob (600 tokens/min) rotating the body `user_id` 5 times | 200, 200, 429, 429, 429 (`token budget used: 470 of 600`) |
| alice right after bob is throttled | 200 (budgets are per user) |
| Two-turn conversation, server-side history | turn 1 answered "You are Dias, and you study systems design" |
| Client-supplied assistant turn with a conversation_id | 400 |
| Two concurrent requests for the same turn | one 200, one 409 before any generation |
| Redis stopped | requests stay 200 (first waits the 0.5 s timeout, then about 0.17 s); `/debug/config` shows `local (degraded)`; `budget_store_fallback` logged |
| Redis started again | back on Redis after the 5 s cool-down |
| Tests | gateway 75 passed, stack 27 passed, `cdk synth` OK |
