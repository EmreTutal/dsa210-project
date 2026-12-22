# Research design

## Motivation

People increasingly delegate work to AI through short natural-language requests. When the
AI misreads a request, the human has to notice it and repair it: rephrase, correct, revert,
restart. That repair is the hidden cost of miscommunication. It is rarely measured outside
lab studies or anonymous chat corpora, and almost never longitudinally for one person
across both chat assistants and autonomous coding agents.

This project measures it in 22 months of the author's own logs from six tools, asks which
prompt properties precede repair, whether the author got better at avoiding it, and whether
repair can be predicted *before* the AI answers.

## Constructs

| construct | operationalisation |
|---|---|
| **Repair** (outcome) | Layer A: platform-recorded behaviour (edit-and-resend, regenerate, interrupt, mid-turn interjection, rejected tool call). Layer B: LLM-panel label of the next human message (codebook R1–R7), validated against the author's blind hand labels (κ). |
| **Specificity** (main predictor) | Specificity Index from referents, constraints, examples, unresolved deixis and vague terms, plus an LLM rating of the prompt alone. |
| **Experience** | chronological index of the prompt across all tools; per-tool index; prior prompts in the same project. |
| **Cost** | extra human turns, elapsed time and tokens inside repair episodes; "miscommunication tax" = their share of all turns, time and tokens. |

Full operational definitions, hypotheses, tests and decision rules: [`preregistration.md`](preregistration.md).

## Design choices and why

* **Pre-registration before labelling.** Hypotheses, exclusions, models and success criteria
  are committed before any repair label exists, so the analysis cannot be tuned to the result.
  Exploratory analysis before registration was restricted to outcome-free descriptives.
* **Two independent outcome layers.** Behavioural signals are objective but platform-specific;
  linguistic labels are comparable across platforms but noisy. Using both, and reporting their
  agreement, gives convergent validity and a principled choice of outcome for each comparison.
* **Multi-vendor LLM panel.** Three annotators from three providers, majority vote, and a
  leave-same-vendor-out check guard against an annotator favouring its own vendor's responses.
* **Dev/test split for the codebook prompt.** Prompt iteration happens on 100 gold items; κ is
  reported on 300 untouched items, so annotator quality is not over-estimated.
* **GEE with conversation clusters.** Turns in a conversation are not independent; robust SEs
  handle that without strong distributional assumptions. A mixed model is the sensitivity check.
* **Temporal hold-out for prediction.** The model is trained on the past and tested on the
  future, the way a "repair-risk" warning would actually be used.
* **Censoring bounds.** Unanswered final turns are neither assumed successes nor failures; every
  primary estimate is bracketed by both assumptions.

## Threats to validity and mitigations

| threat | mitigation |
|---|---|
| N = 1 | framed as an idiographic study; claims limited to the author |
| model improvement mistaken for user learning | model-family covariates; within-platform slopes; specificity trend (H2b) as a user-side mechanism |
| platform mix changes over time (chat → agents in 2026) | platform fixed effects; family comparisons restricted to the Apr–Dec 2026 window where all six tools were in use |
| reactivity (studying oneself changes behaviour) | data cutoff at the day the study was conceived; the project's own sessions excluded |
| missing data (deleted transcripts, deleted chats) | documented in the data card; prompt-only turns used only in sensitivity analyses |
| label error | κ against blind gold labels; broad/narrow repair definitions; Layer A vs B agreement |
| multiple testing | Benjamini–Hochberg across the seven confirmatory tests |

## Privacy architecture

```
~/dsa210-private/                      (outside the repo, owner-only permissions)
├── raw/2026-12-20/                    read-only snapshot + SHA-256 manifest
├── processed/turns.parquet            one row per human turn (contains text)
├── labels/                            frozen gold sample + label log (codes only, no text)
├── fingerprints/prompt_shingles.txt   hashed 10-word shingles of the author's prompts
└── secrets/hmac_salt.hex              key for pseudonymous identifiers

repository (public)                    code · aggregate tables · figures · synthetic fixtures
```

* Identifiers are keyed hashes; repository and project names never appear in outputs.
* A pre-commit hook blocks raw-data file types, secrets, e-mail addresses, home paths,
  notebooks with outputs, and **any staged passage that matches the fingerprint index**, so a
  real prompt cannot be committed by accident, even inside a README. If the index is
  missing, the commit is blocked.
* Text sent to LLM annotators first passes a redaction filter (API keys, tokens, e-mails,
  phone numbers, IBANs, passwords, home paths).
* Examples in the report are synthetic or explicitly approved by the author.

## Timeline (deadline 10 January 2027)

| week | dates | deliverables |
|---|---|---|
| 1 | 20–27 Dec | data snapshot · six adapters · unified turn table · privacy guard · tests · outcome-free EDA · codebook v1 · **pre-registration** |
| 2 | 28 Dec – 3 Jan | gold-set labelling (author) · LLM panel pilot and full run · κ validation · features · H1–H4 · cost analysis |
| 3 | 4–10 Jan | prediction (H5) · figures · README and PDF report · repository made public |
