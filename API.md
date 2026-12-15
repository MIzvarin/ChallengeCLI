# FitAgent API
JSON, /api prefix, errors {"detail":"текст на русском"}. Bearer access_token.
POST /api/auth/register and /api/auth/login {"username":"...", "password":"..."} → {"access_token":"...","refresh_token":"..."}.
POST /api/auth/refresh and /api/auth/logout {"refresh_token":"..."} → same token pair or 204 on logout.
GET /api/health → {"status":"ok"}.
GET /api/state → state. POST /api/chat {"text":"..."} → updated state. Supports onboarding, all chat commands and /clear. Allow 300 s for chat.
State shape (all keys required, examples):
{"messages":[{"role":"assistant","content":"..."}],"profile":"Markdown","progress":[{"date":"2026-12-15","weight":80.0}],"logs":["..."],"tokens":{"input":0,"output":0,"total":0,"points":[0,null]},"choices":["..."]}
Choices are literal chat replies. Profile read-only. App language Russian. Account names 3–64 ASCII letters, digits, dot, underscore or hyphen, passwords 8–128 chars.

State also includes profile_ready (boolean). Token counters and individual points may be null when usage data is unavailable. Each login is an independent confirmation context. Text limit 8000 characters. OpenAPI schema available at /api/openapi.json.
