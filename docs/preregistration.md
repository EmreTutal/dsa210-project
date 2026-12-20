# Pre-registration: The Cost of Miscommunication

**Study type.** Longitudinal, single-user (N = 1), observational study of the author's own
human–AI conversation logs across six platforms.
**Registered.** 2026-12-20. This file is committed to the repository *before* any repair
label is produced and before any outcome–predictor association is computed; the commit
hash and timestamp are the registration record. Later changes go to
[`deviations.md`](deviations.md), never silently into this file.

---

## 1. Research questions

| | Question |
|---|---|
| RQ1 | Which characteristics of a prompt, known *before* the AI answers, are associated with the need for corrective human intervention (repair)? |
| RQ2 | Has the author's need for repair changed with experience, net of platform, model and task mix? |
| RQ3 | Do conversational assistants and agentic coding tools differ in how often repair is needed, what kind of repair it is, and what it costs? |
| RQ4 | Is prompt language (Turkish, English, mixed) associated with repair? |
| RQ5 | What does miscommunication cost, in extra turns, elapsed time and tokens? |
| RQ6 | Can the need for repair be predicted from information available before the response is generated? |

## 2. Data and analysis window

* Sources: ChatGPT, Claude.ai, Gemini (Google Takeout), OpenAI Codex, Claude Code, Cursor.
  Read-only snapshot taken 2026-12-20 and verified by SHA-256 manifest (kept privately).
* **Window:** all interactions before **2026-12-19 00:00 Europe/Istanbul**, the day the study
  was conceived. Later data are excluded to avoid reactivity.
* **Unit of analysis:** one *human turn*, a message the author sent, with an aggregate of
  the AI response up to the next human message. Branches of edited conversations are kept.
* **Exclusions** (applied in this order, recorded per row as `excl_reason`):
  1. after the cutoff; 2. sessions inside this project's own repository;
  3. non-interactive runs (`codex exec`, Claude Code SDK entry points);
  4. non-prompts (slash commands, shell escapes, answers to an agent's question);
  5. prompts with no text (attachment-only).
* Resulting analysis set at registration: **12,027 turns** (11,143 with the AI response,
  884 prompt-only Claude Code turns whose transcripts were deleted by the tool).

## 3. Outcome: repair

**Repair** = the author signals that the AI response did not meet their intent and asks for
a change to the same deliverable. Defined operationally by two independent layers:

* **Layer A: behavioural signals** recorded by the platforms: the prompt was later
  *edited and resent* (ChatGPT, Claude.ai); the answer was *regenerated* (ChatGPT, Claude.ai);
  the agent was *interrupted* (Codex, Claude Code, Cursor); the user *interjected while the
  agent was still working* (Codex, Claude Code queued prompts, Cursor, the last one inferred); a tool call
  was *rejected by the user* (Claude Code).
* **Layer B: linguistic repair** in the next human turn, labelled by an LLM panel following
  [`codebook.md`](codebook.md) (repair categories R1–R7).

**Primary binary outcome** `Y = 1` if any Layer-A signal is present **or** the panel labels
the successor turn as a repair (R1–R7); `Y = 0` if a successor exists, it is not a repair,
and no Layer-A signal is present. Platform errors (`sig_error`) and retries after technical
failure are **not** repairs; they are analysed separately as technical failures.

**Measurement invariance.** Layer-A signals differ by platform (edits exist only in chat
tools, interrupts mostly in agents), so `Y` is not measured identically everywhere.
Therefore **comparisons across families or platforms (H3a, H3c) use `Y_B`**, the Layer-B label
alone, which is produced identically on every platform; `Y` is their sensitivity outcome.
Within-platform analyses (H1, H2, H4, H5) use `Y` with platform fixed effects, and `Y_B`
as sensitivity. Under `Y_B`, an edited prompt has no successor on its branch and is censored.

**Censoring.** Turns with no successor and no Layer-A signal have unknown outcome and are
excluded from the primary analyses. Sensitivity: treat them all as `Y = 0` (silent success)
and all as `Y = 1` (silent abandonment) to bound every primary estimate.

**Broad definition (sensitivity).** Additionally count *refinements* (codebook N6) as repair.

### 3.1 Labelling protocol and validation

* **Panel:** three LLMs from three different providers (Anthropic, OpenAI, Google), temperature 0,
  JSON-schema output, identical codebook prompt. Final label = majority vote on
  repair / non-repair; category = plurality (ties resolved by the annotator with the highest
  agreement with the human gold set).
* **Input to annotators:** previous prompt (context), the prompt, the AI response (agentic
  responses: final message plus a count of tool calls; long texts truncated head + tail),
  and the successor turn. All text passes the secret / e-mail / phone redaction filter first.
* **Self-preference check:** each platform is re-labelled without the annotator from the
  same vendor (e.g. Claude Code without the Anthropic model); results must not change sign.
* **Gold standard:** 400 turns sampled at random, stratified by platform (about 67 each),
  hand-labelled by the author *blind* to model labels. Split once, at random:
  **100 development** items (codebook prompt may be iterated on these) and
  **300 test** items (touched once, after the prompt is frozen).
  50 test items are re-labelled by the author ≥ 7 days later (intra-rater reliability).
* **Acceptance criterion:** Cohen's κ between panel majority and author on the binary
  outcome ≥ 0.60 on the 300 test items. If not met, the codebook prompt may be revised once on the
  development set; both results are reported. Convergent validity: agreement between
  Layer A and Layer B on turns where both are observable is reported.

## 4. Predictors (all available before the AI responds)

* **Prompt text:** log word count; lines; code block; URL; file path; question form;
  language (`tr`, `en`, `mixed`; lingua detector after removing code, URLs and paths).
* **Specificity Index (SI)**, the primary RQ1 predictor:
  `SI = mean( z(log1p referents), z(log1p constraints), z(example present), −z(deictic rate), −z(log1p vague terms) )`
  * *referents*: file paths, code identifiers (camelCase / snake_case / dotted), numbers, quoted strings, URLs;
  * *constraints*: bilingual lexicon of restrictive or obligatory markers (e.g. *only, must, don't, without*,
    *sadece, mutlaka, olmadan, -mA* negated imperatives);
  * *example present*: *e.g., for example, such as, örneğin, mesela, gibi* + an example span;
  * *deictic rate*: unresolved demonstratives / pronouns per word (*this, that, it, bunu, şunu, onu, böyle*);
  * *vague terms*: *better, fix it, some, a bit, düzelt, daha iyi, biraz, bir şeyler*.
  z-scores use training-period means and SDs only. Lexicons are frozen in code before labelling.
  *Secondary operationalisation:* LLM-rated specificity (1–5) from the prompt alone.
* **Task type** (LLM-classified from the prompt alone): coding / debugging, writing / editing,
  explanation / learning, information lookup, analysis / math, planning / ideation, other.
* **Context:** position in the conversation; log time since the previous prompt; number of
  earlier repairs in the same conversation (lagged, so known before the response);
  attachments / images / pasted content.
* **Setting:** platform; family (conversational vs agentic); model family; mode; hour; weekday.
* **Experience:** log(1 + chronological index of the prompt across all platforms);
  per-platform index; prior prompts in the same project (agentic tools).

## 5. Hypotheses and confirmatory tests

All tests two-sided, α = 0.05, with Benjamini–Hochberg FDR control at q = 0.05 across the
seven confirmatory tests H1, H2a, H2b, H3a, H3b, H3c, H4. Effects reported with 95% CIs.
**Primary model:** logistic GEE (exchangeable working correlation, robust sandwich SEs,
clusters = conversations). **Sensitivity model:** Bayesian logistic mixed model with a
random intercept per conversation.

| ID | Hypothesis | Test |
|---|---|---|
| **H1** | Higher prompt specificity is associated with lower odds of repair. | GEE: `Y ~ SI + log_words + lang + position + prior_repairs + task_type + platform`; coefficient of SI < 0. |
| **H2a** | Repair odds decline with experience, within platform. | GEE: `Y ~ log_experience + platform + model_family + task_type + lang`; coefficient < 0. Per-platform slopes reported. |
| **H2b** | Prompt specificity increases with experience, within platform. | Linear GEE: `SI ~ log_experience + platform + task_type + lang`; coefficient > 0. |
| **H3a** | Repair *types* differ between conversational and agentic tools; scope corrections (R4) are relatively more frequent in agentic tools. | Among Layer-B repairs, Apr–Dec 2026 window: χ² test of family × category; Cramér's V; R4 share difference with bootstrap CI. |
| **H3b** | A repair episode costs more elapsed time and more human turns in agentic tools. | Episode-level GEE on log elapsed time and on extra turns, family + task type, Apr–Dec 2026 window. |
| **H3c** | Repair rates differ between families (no direction predicted). | GEE: `Y_B ~ family + log_words + SI + task_type + lang + position`, Apr–Dec 2026 window. |
| **H4** | Repair rates differ by prompt language (no direction predicted). | GEE with language (tr / en / mixed) + H1 controls; joint Wald test. |

**Interpretation rule.** A hypothesis is "supported" only if its test survives FDR control
*and* the sign is unchanged under (i) the censoring bounds, (ii) the leave-one-vendor-out
labelling, and (iii) the mixed-model sensitivity analysis. Otherwise it is reported as
"not supported" or "not robust". All results are associations, not causal effects.

## 6. RQ5: cost of miscommunication (estimation, no hypothesis test)

* **Repair episode:** starts at a turn with `Y = 1` and continues through consecutive repair
  turns until the first non-repair successor (resolved) or the end of the branch (unresolved).
* **Costs per episode:** extra human turns; elapsed time from the failing prompt to the
  resolving prompt (includes reading time, so it is *elapsed* time, not effort); tokens consumed by
  repair turns (Codex, Claude Code); API-equivalent USD for those tokens at public list prices
  documented in the repo (an estimate: the author used subscriptions).
* **Miscommunication tax:** share of all turns, elapsed time and tokens spent inside repair
  episodes; per platform and overall, with conversation-cluster bootstrap 95% CIs.

## 7. RQ6: prediction (H5)

* **Eligible rows:** primary-outcome rows with full-quality data.
* **Split:** temporal. Test set = the last 20% of eligible turns in time (at registration
  this boundary falls on 2026-10-03); training = everything before it. Hyper-parameters are
  tuned by 5-fold GroupKFold (groups = conversations) inside the training period only.
* **Baselines:** (b1) platform base rate; (b2) "a repair already happened in this conversation";
  (b3) logistic regression on log word count only.
* **Models:** (m1) regularised logistic regression on §4 features; (m2) gradient-boosted trees
  on the same features; (m3, if time allows) m1 plus multilingual sentence embeddings computed locally.
* **Primary metric:** PR-AUC on the test set. **H5** is supported if the best model's PR-AUC exceeds
  the best baseline's and the 95% conversation-cluster bootstrap CI of the difference excludes 0.
  Secondary: ROC-AUC, Brier score, calibration curve / ECE, leave-one-platform-out PR-AUC.
  Interpretation: SHAP values and logistic coefficients.
* **Leakage rules:** no feature may use the AI response, the successor turn, or any data
  timestamped after the predicted prompt; z-scores and lexicon statistics are fitted on training
  data only.

## 8. Exploratory (clearly labelled as such in the report)

Trouble-source attribution (under-specified prompt vs model error vs lost context);
change-points in the repair rate; AI-initiated clarification questions in agentic tools;
time-of-day and fatigue effects; Gemini session-gap thresholds (10 / 30 / 60 min).

## 9. Disclosure: what was seen before registration

During data inventory and parser validation the author and the assistant saw **raw counts**
of behavioural signals per platform (e.g. edited prompts in ChatGPT and Claude.ai, interrupted
or steered agent turns in Codex, Claude Code and Cursor) and the outcome-free descriptive
statistics in `reports/`. No repair labels existed, and no rate of any signal was computed
conditional on any predictor, language, time period or family.

## 10. Known limitations (decided in advance)

N = 1 (no generalisation beyond the author); observational (no causal claims); model
improvements over time are only partly separable from the author's learning (model-family
covariates, within-platform slopes); platform logs differ in what they record (Layer-A
signals are not comparable across platforms, so cross-platform contrasts rely on Layer B);
missing Claude Code transcripts before November 2026; Gemini model unknown; Cursor
steering is inferred; LLM labels carry error (quantified by κ).
