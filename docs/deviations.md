# Deviations from the pre-registration

Every change to the registered plan ([`preregistration.md`](preregistration.md), codebook v1)
is logged here with its date, reason and expected impact. Entries are append-only.

| # | date | section | change | reason | impact on conclusions |
|---|---|---|---|---|---|
| 1 | 2026-12-22 | 3.1 | Temperature 0 is sent only to the Google annotator. The Anthropic and OpenAI annotators run without a temperature setting, at low reasoning effort. | The current models of these two providers do not accept the parameter. Decided before any repair label existed. | Repeated runs may differ slightly. Agreement with the blind hand labels (κ) is measured on the labels actually used. |
