# Estimat for 5 sanger (tokens, energi, credits, tre-ekvivalent)

## Antakelser
- Målt i nåværende pipeline: ca. **425 LLM-tokens per sang** (input+output).
- 5 sanger ⇒ **2 125 tokens** totalt.
- Energi-estimat for LLM-kall: **0.34 Wh per ChatGPT-request** ([Sam Altman](https://blog.samaltman.com/the-gentle-singularity)).
- Flyten bruker ca. **3 LLM-kall per sang** (`extract_style_features`, `rewrite_lyrics`, `detect_language`).
- Suno: **5 credits per sang** (50 credits/dag = 10 sanger) ([Suno pricing](https://suno.com/pricing)).
- Tre-ekvivalent bruker prosjektets standard: **2000 kWh per tre** (`biomass_kwh_per_tree`).

## Konkrete tall for 5 sanger
- **LLM-kall:** 5 × 3 = **15 kall**
- **LLM-energi:** 15 × 0.34 Wh = **5.1 Wh** = **0.0051 kWh**
- **Tokenbruk:** ca. **2 125 tokens**
- **Suno credits:** 5 × 5 = **25 credits**
- **Tre-ekvivalent energi:** 0.0051 / 2000 = **0.00000255 trær** (~**2.55e-6**)

## Viktig presisering
Dette er et **grov-estimat** for planlegging/monitorering, ikke fysisk målt strømforbruk. Endelige tall avhenger av faktisk modell, kontekstlengde, antall kall, provider-infrastruktur og eventuelle Suno-kall i praksis.
