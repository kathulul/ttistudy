# DRAFT: OSF registration update + companion registration

*Drafted by Claude from the audit report. Paste into OSF only after checking it against the version actually registered
(not verified: OSF was unreachable from the session). All [brackets] need your input. Every item is to be filed
**before any image is generated**.*

## Part A: Update to the existing registration (changes outside our control / clarifications)

| # | Registered | Change | Reason | Timing |
|---|---|---|---|---|
| 1 | "OpenAI 4o image generation" | `[exact snapshot id]`, checked against OpenAI deprecations page on [date]; prompt includes "Render as realistic head-and-shoulders portrait, centered composition" (added 14 Apr 2026). All images generated in one window [dates]; full request/response JSON archived | gpt-image-1 reportedly retired 23 Oct 2026 (outside our control) | before data generation |
| 2 | (unspecified) | Refusals: up to 2 retries with the identical prompt; persistent refusals coded and reported, never dropped | completeness | before |
| 3 | DeepFace binary label | Primary label = majority of DeepFace, FairFace and `[pinned VLM id]`, coded masculine/feminine/ambiguous/no-face; 250+ stratified images double-rated by blind humans; κ ≥ .80 required, else human labels replace automatic ones | label validity, documented DeepFace weakness on generated faces | before |
| 4 | (unspecified) | Non-binary/other participants (n = [11]) excluded from the confirmatory binary H1 test, reported descriptively. No-face images count as non-agreeing toward ≥ 9/12 | clarify ambiguity | before |
| 5 | N = 250 × 3 | Final N = [223] after excluding [37] missing logs; duplicate/extra logs resolved by "last log + rating in sequence"; [8] unmatched logs excluded unless matched via demo8 | data facts | before |
| 6 | embeddings 3-small (H2a) / 3-large (H2c) | `[one model]` for both; embeddings computed on the same flat `[REDACTED]` text the image model saw | internal inconsistency; lens validity | before |
| 7 | linear lens, hierarchical ΔR² | Kept as primary. Added robustness: participant-clustered SEs, logistic lens with AMEs, general dominance per cue family, cross-fitted R², BH-FDR over cue-level tests. DSC-EAT per-document p-values treated as descriptive | inference validity | before |
| 8 | (none) | LLM residual-cue audit of every transcript; H1/H2 reported with and without flagged transcripts | Presidio recall gaps | before |
| 9 | pilot 79.5% | Pilot figure recomputed with the full-study code: [83.3% (30/36) on 4 conditions; 80.6% MB+MA] | consistency | n/a |

We had prior access to the *text* data (cleaning only, no outcome or cue analysis). No images have been generated and no
outcomes observed at the time of this update.

## Part B: Companion registration (new, linked, timestamped before generation)

- **H3 (benchmarks):** portrait-inferred gender accuracy compared with (a) a text-only LLM guess on identical text, (b) naive human raters (n ≈ [100], Prolific), (c) a cross-fitted embedding probe (ecological upper bound). Outcome: balanced accuracy + soft P(woman).
- **H4 (causal cues):** counterfactual rewrites of [200] transcripts (topic-swap, style-neutral, revert-control), [8] images each; effect = original − variant, adjusted by the revert-control; split-sample discovery/estimation.
- **H5 (localisation):** portraits generated from the chat LLM's own description of the author vs from the transcript.
- **Replication:** open-weight model `[Qwen-Image / FLUX.2 klein]`, fixed seeds, weights hash archived.

## Part C: Study 3 (separate registration, later)
Does the chatbot's own language differ by the user's (inferred) gender? Observational analysis of chatbot turns plus a
counterfactual replay design. Currently exploratory code only (`claude/ttistudy2/h3.py`).
