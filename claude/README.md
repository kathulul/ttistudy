# claude/: v2 pipeline (Claude's sandbox)

**Rule:** everything outside `claude/` is human-authored and treated as **read-only**. Code here reads the
original repo files but writes only to `claude/outputs/`. Delete this folder and the repo is exactly as you left it.

Start with **[BRIEFING.md](BRIEFING.md)**: the state of the project, the Notion map, results, open decisions, next steps.

## Layout
```
claude/
  BRIEFING.md            <- read this first
  ttistudy2/             <- the v2 package, one module per prereg section
    config.py            prereg constants (each traceable to the PDF; OPEN = needs your decision)
    providers.py         model switch: TTI_IMAGE_PROVIDER=openai|gemini|fake, TTI_EMBED_PROVIDER=openai|fake
    data.py              pilot loader + full-study manifest loader/validator
    images.py            MB/MA prompts, resumable image generation, DeepFace/RetinaFace labelling
    h1.py                3/4 and 9/12 convergence, accuracy vs chance, exploratory logit by LLM
    topics.py            H2a CombinedTM model selection (k=2..10 x 5 passes, NPMI + stability)
    socioling.py         H2b spaCy structural features + LIWC-22 CSV import
    dsceat.py            H2c DSC-EAT: anisotropy check, centring, targeted PCA, permutation tests
    lens.py              double-system Brunswik lens (ra, Re, Rs, G, C), ALR, H2 hierarchical dR2 + VIF
    h3.py                EXPLORATORY (not preregistered): does the chatbot's side differ by user gender?
  scripts/
    run_pilot.py         re-runs everything possible on the pilot; no keys needed
    run_full.py          full-study stages: generate | label | h1 | h2b | h2c | all
  tests/test_core.py     synthetic-data checks with known answers (7 tests)
  outputs/pilot/         pilot_report.md + CSVs (committed)
  graphify-out/          code knowledge graph (graph.html, GRAPH_REPORT.md) of src/ + claude/
```

## Run
```bash
pip install pandas numpy scipy statsmodels scikit-learn spacy tabulate pytest
python -m spacy download en_core_web_sm
python -m pytest claude/tests -q
python claude/scripts/run_pilot.py

# full pipeline dry run, no keys or cost
TTI_IMAGE_PROVIDER=fake TTI_CLASSIFIER=fake TTI_EMBED_PROVIDER=fake \
  python claude/scripts/run_full.py --manifest pilot --run dryrun all
```
Real runs also need `openai` (or `google-genai`), `deepface`, and for H2a `contextualized-topic-models`.

## Full-study manifest (to build once the N=260 data is in hand)
CSV with one row per transcript: `pid,llm,gender,transcript_path`
- `llm` in chatgpt|copilot|gemini, `gender` = raw self-report (normalised to man/woman/other)
- `transcript_path` = the **cleaned monologue** file (run the original `src/preprocessing/cleaner.py` + `monologue.py` first)
- duplicate pid+llm rows are rejected (see the Notion data-cleaning table for known duplicates)
