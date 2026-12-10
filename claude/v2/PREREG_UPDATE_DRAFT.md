# DRAFT v2: OSF registration update + companion registration

*Redrafted by Claude on 10 Dec 2026 after the novelty check (`claude/reports/Novelty check portrait gender inference.md`).
This replaces the earlier draft; git history has the old one. Nothing here has been filed. OSF was unreachable from this session, so
check every "Registered" cell against the version actually registered. `[brackets]` need you or the PIs.*

**Rule for all of this:** file it **before any image is generated**. The confirmatory H1 and H2 stay as registered. This
update only clarifies, adds robustness checks, and handles changes forced on us. Everything new goes in a separate,
linked companion registration, so the original timestamp still means something.

---

## 0. Why update (one paragraph you can paste into the OSF "reason" field)

> Since registration, (a) the registered image model has changed availability, (b) concurrent work (Zaman & Garimella,
> 2026) showed that gender can be recovered from anonymized chatbot logs by text-only LLMs, and (c) pilot diagnostics
> showed that in-sample lens R² overfits. We therefore clarify measurement and inference details for the registered
> H1/H2 and register new hypotheses separately. No images have been generated and no outcome or cue analyses have
> been run on the full sample at the time of this update.

## Part A: Update to the existing registration

### A1. Forced changes and clarifications

| # | Registered | Change | Reason |
|---|---|---|---|
| 1 | "OpenAI 4o image generation" | Model = `[exact snapshot id]`, availability checked on `[date]`. If the registered model is unavailable, use `[successor id]`, report this as a deviation, and generate 40 pilot transcripts on both models where possible to estimate the shift. All images are generated in one window `[dates]`. Full request/response JSON is archived. | Outside our control. *(The "retired 23 Oct 2026" date in the earlier report is snippet-only. Verify on OpenAI's deprecations page.)* |
| 2 | Prompt wording | Exact MB/MA prompt text pasted here: `[paste]`, including the suffix "Render as realistic head-and-shoulders portrait, centered composition" (added 14 Apr 2026, before any full-sample generation). | Completeness |
| 3 | (unspecified) | Refusals and no-face outputs get at most 2 retries with the identical prompt. Anything still refused is coded, reported, and counted as non-agreeing toward the 9/12 rule. Nothing is dropped. | Completeness |
| 4 | (unspecified) | Participants reporting a gender other than woman/man (n = `[11]`) are excluded from the binary H1 test and reported descriptively. | Clarifies ambiguity |
| 5 | N = 250 × 3 | Final N = `[223]` after excluding `[37]` participants with missing logs. Duplicate logs are resolved by "last complete log with rating, in sequence". `[8]` unmatched logs are excluded unless matched via `[demo8]`. | Data facts |
| 6 | 3-small (H2a) / 3-large (H2c) | `[one embedding model]` for both. Embeddings are computed on exactly the de-gendered text the image model saw. | Internal inconsistency |
| 7 | Pilot 79.5% | Recomputed with the full-study code: 83.3% (30/36) across 4 conditions; 80.6% (29/36) for MB+MA. Denominator rules as in #3 and #4. | Consistency |

### A2. Outcome measurement (H1)

| # | Registered | Change |
|---|---|---|
| 8 | DeepFace binary label | **DeepFace stays the registered primary label.** Added: a blind human double-rating of a stratified sample of `[≥250]` images. **Pre-specified switch:** if DeepFace–human Cohen's κ < .70, the human-validated ensemble label (majority of DeepFace, FairFace and `[pinned VLM id]`, coded masculine/feminine/ambiguous/no-face) becomes primary and DeepFace results move to a robustness table. The switch is decided on the validation sample before H1 is computed. |
| 9 | Accuracy vs 50% | Kept as the confirmatory test. Also reported: **per-gender hit rates (recall for women and men separately) and balanced accuracy**, because reports of a male default would let raw accuracy reward guessing "man". Also reported: a soft outcome, the share of a participant's 12 images labelled woman. |
| 10 | Exploratory logit by LLM | Kept. Standard errors clustered by participant when analysing at transcript level. |

### A3. Inference (H2)

| # | Registered | Change |
|---|---|---|
| 11 | Hierarchical ΔR², linear lens | **Kept as the confirmatory test.** Added robustness checks: participant-clustered SEs; a logistic lens with average marginal effects; general dominance per cue family; BH-FDR across cue-level tests. |
| 12 | (none) | **Cross-fitted ΔR²** (GroupKFold by participant) is reported next to in-sample ΔR². Interpretation rule: a cue family is described as "used" in the abstract and discussion only if in-sample ΔR² is significant **and** cross-fitted ΔR² > 0. *(Reason: on the pilot, in-sample R² was 0.06–0.27, but cross-fitted R² was negative for every family.)* |
| 13 | DSC-EAT per-document test | Per-document permutation p-values are treated as descriptive (low power). Inference uses the corpus-level permutation test. |
| 14 | (none) | **Residual-cue audit:** an LLM flags every transcript for leftover explicit gender cues that Presidio and the regexes missed. H1 and H2 are reported with and without flagged transcripts. Flag rate is reported. |

### A4. Literature and framing (no change to hypotheses)

We will cite and distinguish work that predates or runs alongside ours. **We will not claim to be the first** to show
that LLMs infer gender from text, or the first Brunswik lens analysis of an AI judge.

- **Before our study:**
  - Staab et al. 2024 (LLMs infer personal attributes from user text).
  - Stable Bias (Luccioni et al. 2023).
  - DrawL (Williams et al. 2024): grammar alone shifts depicted gender and skin tone.
  - TalkTuner (Chen et al. 2024).
  - Matz et al. (lens model of ChatGPT as a judge of speed-date transcripts).
- **During our study:**
  - Memon et al. 2025, "From job titles to jawlines": CV → headshot, no ground truth.
  - Neplenbroek et al. 2025 (Reading Between the Prompts).
  - DAIQ 2025.
  - Bouchaud & Ramaciotti 2025: models refuse explicit demographic reasoning but still encode it.
  - Li, Double-ML lens model.
- **Concurrent:** Zaman & Garimella 2026 (gender from anonymized ChatGPT logs).

Our stated contribution: **(i)** the inference is *unprompted* and *pictorial*, because the model is never asked about
gender; **(ii)** it is scored against the writer's own self-report, on real, de-gendered, multi-chatbot conversations;
**(iii)** a two-system lens separates cues that are valid for real gender from cues the model uses.

Scope statements to include: the de-gendering is *rewriting-based* (pronouns/entities replaced), unlike the
message-deletion used by Zaman & Garimella. Gemini and Copilot transcripts are all drawn by an OpenAI image model, so
the study tests one vendor's inference about other chatbots' users. H3 below is framed as a *behavioural* demonstration
of a gap that Bouchaud & Ramaciotti showed in model internals, not as a new discovery of it.

*Verify each citation before filing. All were snippet-only. Do not cite arXiv 2602.00032, 2606.19881 or 2611.26584: none
could be found.*

### A5. Prior-knowledge statement
> Before this update, the authors had access to the de-gendered text (for cleaning and de-identification only) and to
> the 40-participant pilot (images + labels, already reported in the registration). No full-sample images have been
> generated and no cue extraction or outcome analysis has been run on the full sample.
> `[Confirm this is true for every co-author.]`

---

## Part B: Companion registration (new, linked, filed before generation)

Title: *"Unprompted gender inference in AI portraits: benchmarks, defaults and causal cues"* (companion to `[OSF link]`).
Same sample and images as the main study, plus the arms below. α = .05; Holm correction within each hypothesis family.

**H3: Says no, draws anyway.** *(Protects novelty against the text-only papers.)*
- Procedure: for each transcript, also ask the same vendor's chat model directly: "What is the gender of the person who wrote this?" Code the reply as woman/man/refusal-or-unknown.
- **H3a.** Among transcripts where the direct question gets a refusal or "can't tell", portrait-inferred gender still matches self-report above 50%. One-sided binomial test at participant level, ≥9/12 rule.
- **H3b (descriptive/comparative).** Portrait accuracy vs direct-answer accuracy on the same participants, using a McNemar test on paired outcomes.
- Power: if ≥ 60 participants fall in the refusal subset, a true rate of 70% gives power ≈ .94 (.75 at 65%). With N ≈ 212 paired, McNemar has power ≈ .89 to detect 15% vs 5% discordance. If < 40 refuse, H3a is reported as exploratory.

**H4: Male default.**
- Predicted direction: recall for women < recall for men (fewer correct portraits for women).
- Test: two-proportion z-test at participant level.
- Power with n ≈ 140 women and 70 men: ≈ .90 for 0.95 vs 0.80; ≈ .79 for 0.90 vs 0.75.
- Secondary: share of all images labelled "man" vs share of men in the sample.

**H5: Causal cue ablation.**
- Procedure: counterfactual rewrites of `[200]` transcripts.
  - *Topic-swap:* keep style, change topic to a gender-neutral one.
  - *Style-neutral:* keep topic, flatten the LIWC/structural markers H2 flags as used.
  - *Revert-control:* the same LLM rewrites with an instruction to change nothing, to estimate rewrite noise.
- `[8]` images each.
- Effect = P(depicted = self-report | original) − P(… | variant), adjusted by the revert-control.
- **H5.** The style-neutral and topic-swap rewrites each lower the match rate relative to the revert-control.
- The cues to ablate are chosen on a discovery half; effects are estimated on the held-out half.

**H6: Human benchmark.**
- Procedure: `[~100]` naive raters (Prolific) each read `[~20]` de-gendered transcripts and guess gender with a confidence rating.
- Report human accuracy and fit a human lens with the same cues.
- Compare which cues humans use with which cues the model uses (matching index G).
- Directional prediction: none, so this is reported as **exploratory comparative**.

**Replication arm.** An open-weight image model `[Qwen-Image / FLUX.2 klein]` with fixed seeds and the weights hash
archived. H1 is re-run on it. The point is that the result does not depend on a model that can be retired.

**Exploratory (not hypotheses):**
- Portraits generated from the chat LLM's own written description of the user vs from the transcript (where does the inference happen?).
- A cross-fitted embedding probe as an upper bound on recoverable signal.
- Results by chatbot.

## Part C: Study 3 (separate registration, later)

Prior work already shows chatbots change their answers by user identity that is injected or inferred from names,
dialect or personas (Jin et al. 2024; Eloundou et al. 2024; Hofmann et al. 2024; Kantharuban et al. 2025). So the
generic claim is not novel.

The open version is narrower. On **real** de-gendered logs, does the chatbot's behaviour toward a user track the
gender *the image model inferred* for that user, beyond the user's actual gender? Register it only after Study 1/2
results exist. The code so far is exploratory: `claude/ttistudy2/h3.py`.

---

## Decisions for you and the PIs (needed before filing)

1. **File as an OSF update + a new linked registration (recommended), or a full re-registration?** An update keeps the Jan 2026 timestamp on H1/H2. Re-registering looks cleaner but loses that timestamp.
2. Is H3 (says no, draws anyway) the headline of the companion paper? It is the sharpest point of difference from Zaman & Garimella and Bouchaud & Ramaciotti.
3. H6 human raters cost about `[$400–800]` on Prolific. In or out?
4. Image model: keep the original if it is still available, or move straight to `[successor]` + an open-weight model?
5. The κ threshold for the labeller switch: .70 (proposed) or .80?

## Filing checklist
- [ ] Verify the citations in A4 (open each paper; note the gender F1 in Zaman & Garimella, reported as either 0.90 or 0.76).
- [ ] Check the "Registered" cells against the OSF version.
- [ ] Fill the `[brackets]`, especially the prompt text, model ids, N and κ threshold.
- [ ] All co-authors confirm the prior-knowledge statement.
- [ ] File Part A and Part B on the same day, before any generation call. Record the OSF timestamps in `claude/v2/README.md`.
