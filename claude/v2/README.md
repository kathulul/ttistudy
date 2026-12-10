# claude/v2: research-informed upgrade (Dec 2026)

Built from the audit in `claude/reports/TTIGM gender inference audit.md`. **v1 (`claude/ttistudy2`) stays the
preregistered pipeline; v2 adds what the audit ranked highest, reusing v1 instead of copying it.** Still quarantined:
it reads the repo, writes only to `claude/outputs/`.

| Audit upgrade | v2 module | Status |
|---|---|---|
| 1. Soft outcome P(woman), labeller ensemble, human validation, balanced accuracy | `outcome.py` | built, tested |
| 2. Clustered SE, logistic-lens AMEs, general dominance, cross-fitted R², BH-FDR | `lens2.py` | built, tested, run on pilot |
| 3. Text-only LLM gender guess (same text the image model saw) | `baselines.text_guess` | built (dry-run) |
| De-identification gap: LLM residual-cue audit | `baselines.residual_audit` | built (dry-run) |
| DSC-EAT replacement: cross-fitted embedding probe (by participant) | `baselines.probe` | built, tested |
| 4. Human-rater baseline | `baselines.human_sheet` (blinded sheet + separate key) | built |
| 5. Counterfactual rewrites (topic_swap, style_neutral, revert_control) | `arms.variants` | built (dry-run) |
| 6. Localisation arm (description → image) | `arms.describe` | built (dry-run) |
| Provider switch for judges (openai/anthropic/gemini/fake), pinned model id required | `llm.py` | built |
| 7–9. Open-weight replication, Study 3 replay, probing/SAE | not built | needs GPU / separate prereg |

## Run
```bash
python -m pytest claude/v2/tests -q
python claude/v2/scripts/run_v2.py pilot-robustness          # real pilot data, no API
TTI_IMAGE_PROVIDER=fake TTI_CLASSIFIER=fake TTI_EMBED_PROVIDER=fake TTI_TEXT_PROVIDER=fake \
  python claude/v2/scripts/run_v2.py dryrun                  # every stage, fake models
```
Real: `TTI_TEXT_PROVIDER=openai TTI_TEXT_MODEL=<dated id> TTI_IMAGE_MODEL=<dated snapshot>` + `--manifest full.csv`.

## Pilot robustness result (n=32 non-ambiguous, `outputs/v2_pilot_robustness/`)
- Balanced accuracy among non-ambiguous pilot participants: **0.937** (14/15 men, 16/17 women). No male default in the pilot.
- In-sample R² of the cue families: 0.06–0.27. **Cross-fitted R²: negative for every family**, so the pilot lens fits are
  pure overfitting at this n. That's expected, and it's exactly why the full study needs cross-fitted R² and dominance
  analysis rather than in-sample ΔR².

## Judgment calls made (no one to ask overnight)
- **Labeller ensemble needs ≥2 agreeing votes**; ties become `ambiguous`; ambiguous scores 0.5 in P(woman). FairFace not
  bundled (heavy install): plug it into the `run_v2.py` label loop when installed.
- **Probe uses fixed C=1** logistic regression (marked as a shortcut), folds by participant.
- **Rewrites keep `[REDACTED]` tokens** and use a revert-control (rewrite of the rewrite) to estimate rewriting artefacts.
- **Text judge defaults to `fake`**; real runs refuse to start without a pinned `TTI_TEXT_MODEL`, so no unreported model drift.
- **Dry-run outputs are not committed** (they contain pilot text and fake numbers); pilot-robustness outputs are.
