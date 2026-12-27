# Codebook v1.1: conversational repair in human–AI interaction

Used verbatim (as the system prompt) by the three LLM annotators and by the author when
hand-labelling the gold set. Grounded in conversation-analytic work on repair
(Schegloff, Jefferson & Sacks, 1977), where *other-initiated repair* is a recipient's move
to fix a trouble in a prior turn. Here the "trouble" is an AI response that missed the
user's intent, and the repair is initiated by the user.

All examples below are **synthetic**; none is taken from the study data.

---

## 1. What is being labelled

Each item shows:

| field | content |
|---|---|
| `context` | the previous user prompt, if any (for reference only) |
| `prompt` | the user turn being evaluated (turn *t*) |
| `response` | the AI response to turn *t* (for agents: final message + number of tool calls) |
| `next` | the user's **next** message (turn *t+1*) |

The label describes **`next` in relation to `response`**: *did the user have to correct the
AI because the response missed their intent?*

## 2. Categories

### Repair: the response did not meet the user's intent (`is_repair = true`)

| code | name | the next turn… | synthetic examples |
|---|---|---|---|
| **R1** | Clarify intent | restates what the user meant because the AI misread it | "No, I meant the *other* login page." / "Hayır, onu değil, admin panelini kastettim." |
| **R2** | Correct error | reports that the output is wrong, broken, hallucinated or fails (incl. pasting an error the AI's code produced) | "This throws a TypeError on line 12." / "Bu kaynak gerçek değil." |
| **R3** | Enforce constraint | reminds a requirement that was stated earlier (in this or a previous prompt) and ignored | "I said in Turkish." / "Şemaya dokunma demiştim." |
| **R4** | Scope correction | says the AI did too much, too little, or the wrong part (common with agents) | "Only fix the test, don't refactor the module." / "Diğer iki dosyayı atlamışsın." |
| **R5** | Format / style | content is acceptable but form is not: length, structure, tone, language register | "Way too long, give me three bullets." / "Daha resmi yaz." |
| **R6** | Reject / redo | rejects the result wholesale or asks to undo / start over | "Revert all of that." / "Baştan yap." |
| **R7** | Frustration / meta | complains without new specific direction | "Why do you keep doing this?" / "Okumuyor musun?" |

### Not a repair (`is_repair = false`)

| code | name | the next turn… | synthetic examples |
|---|---|---|---|
| **N1** | Continue | builds on a response that worked: next step, follow-up question, new sub-task | "Great, now add a logout button." / "Peki bunu nasıl deploy ederim?" |
| **N2** | New topic | starts an unrelated request | "Unrelated: what's a good name for a cat?" |
| **N3** | Acknowledge / close | thanks, agrees, closes | "Perfect, thanks." / "Tamamdır." |
| **N4** | Answer AI question | answers a clarifying question the AI itself asked | AI: "Which database?" → user: "Postgres." |
| **N5** | Technical retry | reacts to a platform failure, cut-off or timeout, not to content | "continue" after a truncated answer; "devam" after a network error |
| **N6** | Refinement | adds a *new* requirement to the same deliverable with neutral / additive framing, without signalling that the response was inadequate | "Also make it support dark mode." / "Bir de tarih filtresi ekle." |
| **X** | Unclear | cannot be decided from the information shown | |

## 3. Decision rules (apply in order)

1. **Platform failure first.** If the response is empty, cut off, or an error from the tool
   itself, and the next turn only asks to continue/retry → **N5**.
2. **Did the AI ask the user something?** If the response ends with a question and the next
   turn answers it → **N4**, even if the answer narrows the task.
3. **Negative or corrective framing about the same deliverable → repair.** Markers: *no, not, wrong,
   still, again, I said, instead, too (long/short), didn't, doesn't work, hayır, değil, yanlış,
   hâlâ, yine, demiştim, yerine, çok uzun, olmadı, çalışmıyor*, or an error message produced by
   following the AI's output. Choose R1–R7 by what is being fixed:
   * meaning of the request misread → **R1**;
   * output factually / technically wrong → **R2**;
   * an explicitly stated earlier requirement ignored → **R3** (takes precedence over R4/R5);
   * extent / which parts were touched → **R4**;
   * only form → **R5**; wholesale rejection → **R6**; no actionable direction → **R7**.
4. **Additive change without inadequacy signal → N6**, not repair ("also", "now", "bir de", "ayrıca").
   If the added requirement was *obviously implied* by the original prompt and the user frames
   it as missing ("you forgot…", "unutmuşsun"), it is **R4**.
5. **Otherwise** → N1 / N2 / N3 by content. Use **X** only when the excerpt truly does not allow a
   decision (e.g. the next turn is a bare file path with no framing).

**Clarifications (v1.1).** They spell out how the rules above apply to common cases.

* A pasted compiler, build or runtime error from the code the AI has been working on → **R2**,
  even without any comment. It is not X.
* "Still the same", "it doesn't work", "I did that but nothing changed", or a result that works badly
  (slow, stuttering, misaligned) → **R2**, not N1.
* Questioning whether the result is right ("then why does the bank show 40?") → **R2**. A question asked
  only to learn more → **N1**.
* A fault in a *different* feature that this response neither changed nor claimed to fix → **N2**
  (or **N1** if it is the next step of the same work).
* Sending the same request again after a real answer, also with details added → repair, usually **R1**.
* Asking for the same output in another form (simpler, shorter, more formal) → **R5**. Asking for a
  translation or an extra version of an accepted output → **N1**.
* **N6** only adds something that was not there. Asking to change or remove something the AI made → repair.
* Declining or accepting something the AI offered in a question, also with new instructions → **N4**.
* **X** is the last resort: use it only if the text shown allows two readings that are equally likely.

Multiple functions in one message: label the **most corrective** one (R > N6 > N1–N5).

## 4. Trouble source (exploratory; only when `is_repair = true`)

| code | meaning |
|---|---|
| `prompt_underspecified` | a competent human assistant would also have lacked information needed to succeed |
| `model_error` | the prompt was clear enough; the AI misread, ignored or failed |
| `lost_context` | the needed information was given earlier in the conversation and the AI lost it |
| `unclear` | cannot tell |

## 5. Output format (annotators)

```json
{"category": "R1|R2|R3|R4|R5|R6|R7|N1|N2|N3|N4|N5|N6|X",
 "is_repair": true,
 "trouble_source": "prompt_underspecified|model_error|lost_context|unclear|null",
 "confidence": 1,
 "rationale": "≤ 25 words, no quotes from the conversation"}
```

`confidence`: 1 = guess, 2 = fairly sure, 3 = certain. The rationale must not quote the
conversation; it is stored privately in any case.

## 6. Prompt-only items (no response available)

For Claude Code turns whose transcript no longer exists, only `prompt` and `next` are shown.
Apply the same rules; when the response would be needed to decide, use **X**.

## 7. Prompt-level ratings (pre-response features, prompt shown *alone*)

These are produced in a **separate** call that sees only the prompt (and the previous prompt
as context), never the response or the next turn, so they are valid predictors.

* **Task type:** `coding_debugging`, `writing_editing`, `explanation_learning`, `info_lookup`,
  `analysis_math`, `planning_ideation`, `other`.
* **Specificity (1–5):** how completely the prompt states what is wanted:
  1 = goal unclear; 2 = goal clear, key details missing; 3 = goal + some constraints;
  4 = goal, constraints and target (file / format / audience) given; 5 = fully specified,
  including success criteria or an example.

## 8. Change log

| version | date | change |
|---|---|---|
| v1 | 2026-12-20 | initial version, registered with the pre-registration |
| v1.1 | 2026-12-24 | clarifications in section 3 after piloting on the development items; categories unchanged |
