# The Cost of Miscommunication

**A longitudinal, cross-platform study of human–AI interaction and conversational repair**

*DSA 210 term project · Sabancı University · Fall 2026*

When an AI misreads a request, the human has to notice it and repair it: rephrase,
correct, interrupt, revert. This project measures that repair in **22 months of my own
conversations with six AI tools** (ChatGPT, Claude.ai, Gemini, Codex, Claude Code, Cursor),
asks which properties of a prompt precede it, whether I got better at avoiding it, what it
costs, and whether it can be **predicted before the AI answers**.

## The short answer

**What I asked for mattered more than how I worded it.** About **26%** of my prompts needed a
correction. Coding (43%) and writing (40%) needed one about twice as often as everything else
(20–23%). Writing a more specific prompt was not reliably linked to fewer corrections.

![Correction rate by task type](reports/figures/fig06_repair_by_task.png)

| Question | Answer | Evidence |
|---|---|---|
| Do more specific prompts need fewer corrections? | No evidence | H1 not supported: odds ratio 0.98 (0.86–1.11) |
| Did I need fewer corrections with experience? | No evidence | H2a not supported: 0.99 (0.89–1.11) |
| Did my prompts become more specific? | **Yes, modestly** | H2b supported: about half an SD from my 100th to my 10,000th prompt |
| Do agents and chat assistants fail differently? | **Yes** | H3a supported: Cramér's V = 0.24; scope corrections +5.6 points in agents (0.8–10.2) |
| Is a correction more expensive with agents? | Not shown | H3b not supported: 1.12× the time, 0.95× the turns |
| Do agents need more corrections? | No evidence | H3c not supported: 0.86 (0.70–1.05) |
| Does the language matter? | Unclear | H4 not supported: English 1.24 (1.05–1.46), but not after correcting for seven tests |
| Can a correction be predicted before the AI answers? | **Partly** | H5 supported: PR-AUC 0.34 against 0.28 for the best baseline |

"No evidence" does not mean "no effect": the correction labels are noisy
([see below](#how-good-are-the-labels)), and noise hides small effects.

**Try it:** [`web/`](web/) holds a small page that compares your prompt with mine. Download the
repository and open `web/index.html`; it runs in the browser and sends nothing.

## The data at a glance

![Monthly prompts by platform](reports/figures/fig01_monthly_volume.png)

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

## Results

Everything below comes from the [pre-registered plan](docs/preregistration.md), which was committed
before any correction label existed. Changes to the plan are listed in
[`docs/deviations.md`](docs/deviations.md); all numbers are in [`reports/tables/`](reports/tables/).

### Wording, experience and language

![Odds ratios of the registered tests](reports/figures/fig07_hypotheses.png)

None of these four effects passed the registered tests. My prompts did become more specific over time
(H2b), but my correction rate did not fall with them:

![Correction rate by month](reports/figures/fig09_monthly_rate.png)

As a check, I replaced my word-based index with a specificity rating by an AI model. Prompts rated as
*more* specific were then corrected slightly *more* often. One possible reason is that I write
longer instructions for harder tasks; the data cannot confirm it.

### Agents and chat assistants fail differently

![Types of correction](reports/figures/fig08_repair_types.png)

With coding agents, the most common correction is about an error in the output. In chat, it is about what I
meant. Agents are also told more often that they did too much or too little.

### What corrections cost

![Share of time spent on corrections](reports/figures/fig10_time_cost.png)

* **16%** of my prompts followed an answer that had failed (15–17%).
* **21%** of my active time went into corrections (19–23%): 28% with agents and 15% in chat. This includes
  reading and waiting, and every gap counts for at most 30 minutes.
* **15%** of the tokens in Codex and Claude Code answered correction prompts (11–20%).
* A typical correction episode lasted 6.5 minutes with agents and 2 minutes in chat (medians).

### Predicting a correction

![Prediction results](reports/figures/fig11_prediction.png)

The models learned from the first 80% of the prompts and were tested on the most recent 20%. The selected model
beats the best baseline by 0.06 PR-AUC (0.02–0.10). That is a real but small gain. The strongest signals are
an earlier correction in the same conversation and a coding task. The model overestimates the risk, so its
percentages should not be taken literally.

The wording alone does not separate prompts *within* a task type: AUC 0.55 (0.49–0.61), where 0.50 is a coin
flip. This is why the web page gives no score.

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

### How good are the labels?

Three AI models labelled 7,608 messages, and I labelled a random sample without seeing their answers.

* **The registered quality target was missed.** On 100 test messages, the panel agreed with me on 84%, κ = **0.46**
  (0.21–0.67). The target was 0.60. I kept the labels and did not switch to the best single model, because
  choosing it after seeing the test result would be tuning on the test set.
* **Platform signals and panel labels hardly overlap** (κ = 0.02 on 7,608 prompts). Stopping an agent or editing a
  prompt is mostly a different event from writing a correction. Only 286 of these prompts had such a signal, so the
  results rest mainly on the panel.
* **One test was not blind.** I saw the p-value of H2b while checking the code. Its formula was already fixed.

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
  results.py       runs the tests on the real labels → reports/tables
  predict.py       H5: prediction before the AI answers
  cost.py          what repair episodes cost
  figures.py       result figures from the published tables
  website.py       numbers and text rules behind the page
web/               prompt comparison page (static, no server)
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
make demo          # data pipeline on the synthetic fixtures (writes to a temp folder)
make figures       # result figures from the published tables
```

With your own exports placed as described in the [data card](docs/data_card.md),
`make all` rebuilds the turn table and the descriptive figures. After labelling, `make results`
rebuilds the result tables. Commits are checked by the privacy guard
after `git config core.hooksPath .githooks`.

## Limitations

Single participant; observational data (associations, not causes; coding may need more corrections simply
because it is harder); noisy correction labels (κ = 0.46); model upgrades and personal
learning are only partly separable; platforms log different things; some Claude Code transcripts
were deleted by the tool before the study began. See the
[pre-registration](docs/preregistration.md#10-known-limitations-decided-in-advance).
