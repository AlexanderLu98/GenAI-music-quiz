# GenAI Music Quiz Pipeline

Dette prosjektet implementerer en deterministisk, stateful pipeline for:
- input-ingest og validering
- oversettelseskjede (language chain)
- stil-ekstraksjon
- omskriving av lyrics med policy-gates
- quiz-pakke-output (`generated_lyrics` + `facit`)

Kjeden kjører uten approval-node og uten human-in-the-loop.

## Viktig

Denne kodebasen er **fullt AI-generert**.
