# Agentisk KI-arbeidsflyt (kort)

Dette er en **agentisk LangChain/LangGraph-workflow** der en `StateGraph` kjører noder deterministisk fra ingest til quiz-output uten human-in-the-loop.  
State er eksplisitt modellert (input/intermediate/output/meta), og hver node gjør en avgrenset transformasjon med **guardrails** (policy gates for format, språk, lengde og likhet).  
Flyten er produksjonsklar med retries + timeout + rate limiting i eksternkall, samt checkpointing/idempotens via JSON snapshots + SQLite (`run_id` + `input_hash`).  
Før streng ingest-validering kjører et fetch-steg som kan hente manglende lyrics/metadata via en provider-adapter; resultatet lagres i `intermediate.fetched_song_context`.  
Observability er strukturert JSON-logging per node (`run_id`, latency, error class), og recovery støtter resume fra vilkårlig node.
LLM-laget er bevisst satt til en svært enkel/lavkvalitets adapter (`HeuristicLLMAdapter`) for å holde kostnadene lave og samtidig gi mer “degradert” tekstkvalitet i quiz-mutering.
Per run beregnes også kostnadsmonitorering i `meta.cost_monitoring` (token-bruk, oversatte tegn, rate cards, ekstra AI-koblinger, credits-kost i loggen + Suno, estimert total kost, estimert energiforbruk i kWh/CO2e og grov “tree-equivalent” energisammenlikning).
Kvalitetsgates i utviklingsløpet er `pytest` (testsuite), `ruff` (linting) og `mypy` (type checks), som kjøres før endringer anses som valide.
