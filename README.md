# The Cost of Miscommunication

**A longitudinal, cross-platform study of human–AI interaction and conversational repair**

*DSA 210 term project · Sabancı University · Fall 2026*

When an AI misreads a request, the human has to notice it and repair it: rephrase,
correct, interrupt, revert. This project measures that repair in **22 months of my own
conversations with six AI tools** (ChatGPT, Claude.ai, Gemini, Codex, Claude Code, Cursor),
asks which properties of a prompt precede it, whether I got better at avoiding it, what it
costs, and whether it can be **predicted before the AI answers**.

> **Status: week 1 of 3 complete.** The data pipeline, privacy safeguards, descriptive
> analysis and the [pre-registered analysis plan](docs/preregistration.md) are done.
> Repair labelling and hypothesis tests follow; no outcome has been analysed yet.

![Monthly prompts by platform](reports/figures/fig01_monthly_volume.png)

## The data at a glance

* **11,738 prompts** in **3,213 conversations**, February 2025 → December 2026
  ([data card](docs/data_card.md)).
* Usage shifted from chat assistants to **agentic coding tools** in mid-2026
  (Codex, Cursor, Claude Code), which is why chat and agents are compared only over the period when
  both were in use.
* Prompts are short (median **9–15 words** on every platform) and mostly **Turkish**: about three in four language-identifiable prompts since mid-2025, after an English-first start.

<p>
<img src="reports/figures/fig02_prompt_length.png" width="49%" alt="Words per prompt by platform">
<img src="reports/figures/fig04_turkish_share_by_month.png" width="49%" alt="Share of prompts in Turkish by month">
</p>

## Research questions

1. Which prompt properties, known *before* the response, precede corrective intervention?
2. Has my need for repair declined with experience, net of platform, model and task?
3. How do chat assistants and coding agents differ in repair frequency, type and cost?
4. Does the prompt's language (Turkish / English / mixed) matter?
5. What does miscommunication cost in turns, time and tokens?
6. Can repair be predicted before the AI generates its response?

Hypotheses H1–H5, the outcome definition, models, exclusions and success criteria are
fixed in [`docs/preregistration.md`](docs/preregistration.md), committed **before** any repair label
was produced.

## How repair is measured

```mermaid
flowchart LR
    A[6 raw exports] --> B[adapters]
    B --> C[one row per human turn]
    C --> D{repair?}
    D -->|Layer A| E[platform signals<br/>edit · regenerate · interrupt<br/>interject · reject tool]
    D -->|Layer B| F[3-vendor LLM panel<br/>codebook R1–R7]
    F --> G[validated vs blind<br/>hand labels, κ]
    E & G --> H[H1–H4 · GEE]
    E & G --> I[cost of repair episodes]
    C --> J[pre-response features] --> K[H5 · temporal hold-out prediction]
```

* **Layer A**: what the platforms recorded (an edited and resent prompt, a regenerated answer, an
  interrupted agent, a message typed while the agent was still working, a rejected tool call).
* **Layer B**: the next message is classified with a [codebook](docs/codebook.md) grounded in
  conversation analysis (clarify intent, correct error, enforce constraint, scope correction,
  format, reject, frustration) by three LLMs from three vendors, validated against my blind hand labels.

## Privacy by design

The repository is public; the conversations are not.

* Raw exports and processed tables live **outside the repository** in a private, read-only snapshot.
* The repo contains only code, **aggregate** tables, figures and **synthetic** test fixtures.
* Identifiers (conversations, projects) are keyed hashes.
* A **pre-commit guard** blocks raw-data files, secrets, e-mail addresses and home paths, and
  compares every staged file against a hashed fingerprint index of my real prompts, so no
  sentence I actually typed can be committed by accident.

Details: [`docs/research_design.md`](docs/research_design.md#privacy-architecture).

## Repository

```
src/miscomm/
  ingest/          one adapter per platform → unified Turn records
  turns.py         assembly: successors, exclusions, experience, descriptors
  eda.py           outcome-free descriptive figures and tables
  privacy.py       pseudonymisation, redaction, fingerprints
  items.py         what every annotator sees for one turn (author and LLMs alike)
  features.py      Specificity Index: frozen Turkish / English lexicons
  annotate.py      three-vendor LLM panel through tool-free, isolated CLIs (dry run by default)
  gold.py          gold sample (400, stratified) and append-only label log
  label_app.py     local, blind hand-labelling tool
  agreement.py     Cohen's κ of the annotators against the hand labels
  outcome.py       panel vote + platform signals → registered outcomes, repair episodes
  confirm.py       confirmatory tests H1–H4, FDR control and robustness checks
scripts/privacy_guard.py   pre-commit guard (installed via .githooks/)
tests/             unit tests + synthetic raw exports for every platform
docs/              pre-registration · codebook · data card · research design · deviations
reports/           figures and aggregate tables (the only data-derived files in the repo)
```

## Reproduce

Requires [uv](https://docs.astral.sh/uv/).

```bash
make install       # Python 3.12 environment from uv.lock
make test          # unit tests on the synthetic fixtures
make demo          # whole pipeline on the synthetic fixtures (writes to a temp folder)
```

With your own exports placed as described in the [data card](docs/data_card.md),
`make all` rebuilds the turn table and the figures. Commits are checked by the privacy guard
after `git config core.hooksPath .githooks`.

## Limitations

Single participant; observational data (associations, not causes); model upgrades and personal
learning are only partly separable; platforms log different things; some Claude Code transcripts
were deleted by the tool before the study began. See the
[pre-registration](docs/preregistration.md#10-known-limitations-decided-in-advance).
