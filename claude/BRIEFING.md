# Project briefing: picking up the TTIGM gender-inference study

*Written by Claude, 2026-12-10, from this repo, your Notion ("research for ai study" plus linked pages), and the
preregistration PDF in the repo root. OSF could not be reached from the session (network block), so the
registered OSF version is **not verified**. See Decision 1.*

---

## 0. Two things to fix first (privacy/security, ~15 min)

1. **This GitHub repo is public, and the pilot CSVs contain participants' IP addresses and GPS lat/long**
   (`data/Chatbot Pilot_April 9, 2025_14.43.csv` and `data/finaldata.csv`, 55 rows each; `testdata.csv` looks clean).
   The README says participants consented to release identifying information, but check whether that consent
   (and your REB protocol) really covers IPs and location. If not: make the repo private now, then remove those
   columns *and* purge them from git history (e.g. `git filter-repo`). Deleting the file in a new commit is not enough.
   I did **not** touch these files (outside `claude/`).
2. **Your main Notion page ("research for ai study") has two account passwords in plain text** in the top callout
   (a Gmail address and an OpenAI account). Change both passwords and delete them from the page. Notion page history keeps old versions.

---

## 1. TL;DR

- **Last commit:** 2026-01-30 00:28 EST (`d547ebe`, "Update README.md"), the same night the prereg PDF was added.
  The last real code change was 2025-12-04 (CombinedTM embedding fix). 35 commits total, Apr 2025 to Jan 2026.
- **Notion is newer than the repo.** You kept working until about **June 2026**: you started the **full-study H1
  analysis on the real data (N=260)** and documented data-cleaning problems. Nothing since.
- **Where the science stands:** pilot done (n=40, 79.5% accuracy). Prereg written (Jan 2026), revised after the March 5
  Bradley meeting, and very likely registered on OSF by April 2026 (your PURC flash talk points people to "our OSF
  preregistration"). Full data are with Bradley's lab. Cleaning got N=260 to 223 usable, with 8 unexplained extra logs.
  **No full-study images have been generated, so no H1/H2 results exist yet.**
- **What I built tonight (in `claude/` only):** a v2 pipeline covering every analysis in the prereg (H1, H2a/b/c,
  H2 hierarchical), plus an exploratory H3. It has a provider switch (OpenAI/Gemini/fake) and resumable image
  generation. 7 tests pass, the end-to-end dry run works, and I re-ran the pilot from your committed files:
  **H1 pilot = 30/36 = 83.3%** (p < .001). Section 5 explains the gap from 79.5%.
- **The blocker is decisions, not code.** Section 6 lists 12 things only you can decide (mostly "what exactly did
  OSF register?"). After that, the critical path is: finish cleaning, build the manifest, generate 3,120 images
  (260 participants x 3 transcripts x 4 images), then run.

---

## 2. Timeline (reconstructed)

| When | What | Source |
|---|---|---|
| Mar 2025 | Idea: do TTI models infer gender/race from chat logs with no explicit cues? Proposal drafts | Notion `bro` DB |
| Apr 2025 | Pilot: 40 participants, 4 prompt conditions (DB/DA/MB/MA), 160 GPT-4o images, DeepFace labels. Repo starts (Apr 3) | `PHASE 1: PILOT`, repo |
| Apr–Jun 2025 | Prereg Draft One; "Revised Preregistration" notes page | Notion |
| Jul–Nov 2025 | Lens-model pilot; topic models (NMF/BERTopic/LDA, then CTM); conference page | `PHASE 2: LENS MODEL PILOT`, `topic modeling sux archive` |
| Nov–Dec 2025 | `contexttm.py` (CombinedTM + OpenAI embeddings) committed; `n3..n6` topic exports | repo |
| Jan 2026 | Prereg finalised; "H2A logistic lens" section deleted in favour of the linear lens; PDF committed Jan 30 | Notion, repo |
| Feb 4 2026 | Status email to Hayley & Nick: prereg "complete, awaiting review"; code to be finalised after green light; NCUR oral accepted | `email to nick` |
| Mar 5 2026 | Bradley meeting: future tense, shorten rationale, state "nobody has seen the text data", give directional H2a/H2b predictions, clarify H2c, check the H1 analysis | `Bradley Meeting March 5` |
| Apr 2026 | `hypotheses` page rewritten: H2a/H2b split into **(1) ecological validity** and **(2) cue utilization**. PURC flash talk mentions the OSF prereg | Notion |
| Apr 14 2026 | Added "Render as realistic head-and-shoulders portrait, centered composition" to the image prompt; API model = **gpt-image-1** | `Revised Preregistration` |
| May–Jun 2026 | **PHASE 2.1 H1 ANALYSIS** on real data: N=260 (174 W, 75 M, 11 other; mean age 18.9). 37 missing logs → 223. 8 extra logs need "demo8" raw data. PID-level issue table. "Session 1 stopped at row 13868" | `PHASE 2.1`, `Demographics + Preprocessing` |
| Jun 2026 → now | No activity | |

---

## 3. Notion map ("research for ai study 🌸")

**Main page body:** loose notes (Study 3 idea, Pennebaker hedge dictionary, 4o vs diffusion), a background
essay on multimodal bias, a citations table, and four inline databases:
`bro` (the working notebook, 28 pages), `Important literature`, `chatbots and gender`, `emily gender from text`.

**`bro` database, grouped by how much to trust each page:**

| Group | Pages | Use it for |
|---|---|---|
| **Current / authoritative** | `PHASE 2.1: H1 ANALYSIS` (+ `Demographics + Preprocessing`), `hypotheses` (Apr 2026), `Bradley Meeting March 5` (under MASTER NOTES) | where you stopped; latest hypothesis wording; supervisor actionables |
| **Prereg lineage** | `Preregistration Draft One` (Apr 2025), `Revised Preregistration` (rough notes, edited May 2026), `ContextualizedTM.py (TO DO AFTER PREREG)` (holds an *older* full prereg draft + CTM spec), `H2A: Logistic Brunswik Lens Deleted` | the history of decisions; **the PDF in the repo supersedes these** |
| **Methods notebooks** | `PHASE 1: PILOT`, `PHASE 2: LENS MODEL PILOT`, `TOPIC MODEL 1: TOPIC PASS`, `signal detection`, `what mediators to use?` | pilot design, prompt wording variants |
| **Meetings** | `MASTER NOTES PAGE` → Hayley/Bradley meeting notes (Sep 2025 → Mar 2026), `feedback`, `PRE-MEETING OCT 21` | supervisor history |
| **Writing / outreach** | `Conference Page`, `FULL PROPOSAL DRAFT 1`, `TTI Study Proposal (1)`, `future directions/limitations rough` | intro/discussion text for the paper |
| **Literature** | `LITERATURE - GENDER STUFF`, `AI recommended sources to look at`, plus the 3 inline lit DBs | related work |
| **Archive / rough** (tagged `archive`/`uh`) | `topic modeling sux archive`, `LIST OF SOCIOLINGUISTIC CUES?`, `ideas and notes by AI`, `signal detection (1)`, `EXAMPLE LOGS`, `why its important to study`, `bradley personality study prompt`, ... | ignore unless hunting for something |

Related pages outside this tree: `YEAR 4!!!!! / email to nick` (Feb 2026 status email), `PURC Flash Talk`
(Apr 2026), `BRAIN DUMP` entries. *I read the pages named in the first three rows in full; I skimmed or only saw the
titles of literature/archive pages.*

**Suggested Notion cleanup (only if you want it; I changed nothing in Notion):** create one `00 START HERE` page with
the current state and links, move every `archive`/`uh` page into an Archive sub-page, and keep one prereg page that
only links to the OSF registration.

---

## 4. Repo map (v1, as you left it)

| Path | What it is | Status |
|---|---|---|
| `AI Gender Inference Mechanisms.pdf` | The prereg (Jan 2026) | authoritative spec for v2 |
| `data/` | Qualtrics pilot exports (`Chatbot Pilot_April 9...csv` = source of pilot folders; `finaldata.csv` near-identical; `testdata.csv` 24-row subset) | ⚠️ contain IP + GPS (Section 0) |
| `chatlogsD/`, `chatlogsM/` | Pilot transcripts per participant 0–40: raw, cleaned, Presidio log; `M` adds `cleaned_monologue.txt`. Folders 2, 9, 40 have no cleaned log | folder *i* = survey row *i* (verified) |
| `images/<pid>/4o_{DA,DB,MA,MB}.png` | Pilot GPT-4o portraits (39 participants) | |
| `zcsvetc/face_analysis.csv` | DeepFace gender/race/age/emotion per image; 10 participants have an extra regenerated `*_2` row | used for pilot H1 |
| `zcsvetc/face_embeddings.csv`, `src/deepembedding/output.csv` | Face embeddings (early clustering sanity check) | not in prereg |
| `CTMexport/n{3..6}{matrix,words}.csv` | Pilot CombinedTM topics (k=3..6) | used in pilot lens demo |
| `src/preprocessing/cleaner.py` | Presidio + regex de-identification/de-gendering (the core of the prereg's preprocessing) | **reuse as-is** |
| `src/preprocessing/monologue.py` | Keeps "You said:" turns only | reuse |
| `src/topicmodel/contexttm.py` | CombinedTM pipeline (k fixed at 6, 25 epochs; prereg wants k=2..10 selection) | v2 reuses its preprocessing |
| `src/topicmodel/lda.py`, `sceat.py` (stub), `helper.py`, `openai_client.py` | Older or partial pieces | superseded |
| `src/deepembedding/*.py` | DeepFace labelling + face-embedding clustering | v2 has its own lean labeller |
| `requirements.txt` | Missing `openai`, `contextualized-topic-models`, `statsmodels` | |

Hardcoded paths, fixed folder ranges (`range(41)`) and scripts that must run from a specific working directory are
the main reasons v1 can't scale to 780 transcripts as-is.

---

## 5. Pilot re-run (from your committed files; `claude/outputs/pilot/pilot_report.md`)

| Analysis | Result |
|---|---|
| H1, all 4 conditions, ≥3/4 agree, ambiguous = miss | **30/36 = 83.3%**, one-sided binomial p = 3.5e-5 (4 ambiguous; 3 non-binary/other excluded) |
| H1, MB+MA only (the full-study design), both agree | 29/36 = 80.6% (5 ambiguous) |
| Prereg reports | 79.5% (≈ 31/39) |

**Why 83.3% and not 79.5%:** the denominator differs. 39 ≈ all labelled participants, so the paper's figure probably
counted the 3 non-binary participants as misses, and/or used a different pick among the 10 regenerated `*_2` images.
Decide the rule (Decision 6) and the pilot number in the paper should be recomputed with exactly the full-study code.

The pilot lens models (H2a topics, H2b structural cues), the hierarchical regression and H3 also run end to end. With
n=32 and up to 14 cues they are **not interpretable**; they only show that the code works. (ra=0.875 is just H1 agreement among the 32
non-ambiguous participants, expressed as a correlation.)

---

## 6. Decisions only you can make (each one is marked `OPEN` in `claude/ttistudy2/config.py`)

1. **What exactly is registered on OSF?** I couldn't reach osf.io. If the March 5 revisions went in after the Jan PDF,
   send me the registered PDF (drop it in `claude/` or paste the link once OSF is allowed) and I'll diff it against the code.
   *Any* difference between the analysis and the registration has to be reported as a deviation.
2. **Embedding model:** the PDF says `text-embedding-3-small` (1536-d) in H2a but `text-embedding-3-large` in the
   H2c anisotropy paragraph. Pick one for both (current default: 3-small).
3. **What the embedder sees:** the PDF says grammatical placeholders (PERSON, LOCATION...). Your May 2026 Notion note
   says to switch to the flat `[REDACTED]` so the embedder sees exactly what the image model saw. The note's argument
   is the stronger one for lens validity, but it's a deviation if OSF has the PDF wording.
4. **Image model and prompt:** the prereg says "OpenAI 4o image generation", the API model is `gpt-image-1`, and you added
   a "head-and-shoulders portrait" suffix on Apr 14. A year on, check `gpt-image-1` still serves the same model, pin a
   dated snapshot if one exists, and log the model id on every image. *Don't mix model versions within the study.*
5. **Pilot vs full-study image counts:** the pilot used 1 image per condition; the full study uses 2 passes x 2 conditions.
   Already in the code. Just confirm.
6. **Non-binary/other participants (11 of 260):** exclude from binary accuracy (my default) or count as misses? Not stated in the prereg.
7. **Images with no detectable face:** count against the 9/12 threshold (my default) or drop and recompute the threshold?
8. **"Strict" vs "majority" convergence:** the prereg says ≥9/12. Fine as-is, but report how many participants are ambiguous.
9. **DSC-EAT significance:** with only 9+9 WEAT attribute words, per-document permutation p-values have almost no
   power (a reshuffled split still points partly along the gender axis, and cosine ignores magnitude; the test in
   `tests/test_core.py` shows this). I added a corpus-level permutation test. Since H2c uses the *continuous* score
   as a lens cue anyway, I'd treat per-document p as descriptive. Also unspecified: how many "top" PCs are candidates for removal (default 10).
10. **H2b materials you need to obtain:** a LIWC-22 licence (it's desktop software; the code imports its CSV), Newman et
    al.'s exact hedge list (your note says to contact Pennebaker), Simaki et al.'s slang list, and NLTK SentiWordNet.
    Placeholders are in `socioling.py`.
11. **"H3":** the prereg has H1 and H2 (H2a/b/c), no H3. If by H1/H2/H3 you meant H2a/b/c, that's covered. If you meant
    "Study 3" (does the chatbot talk differently depending on the gender it infers?), that is in `h3.py` as **exploratory
    only**. It needs its own prereg before it can be confirmatory.
12. **The 8 extra logs and the duplicate-Copilot PIDs** (13539, 13541, 13598/13600, 13605, 13607, 13724, 13813): you need
    Bradley's "demo8" raw data. Your rule so far is "use the last log + rating in the sequence". Write that rule into the
    deviations section.

---

## 7. Next steps, in order

1. **Section 0 fixes** (privacy and passwords).
2. **Re-orient (1–2 hrs):** read this briefing, `claude/outputs/pilot/pilot_report.md`, and open `claude/graphify-out/graph.html`.
3. **Get the registered prereg from OSF** and answer the decisions above (reply in chat or edit `config.py`).
4. **Data:** get demo8 from Bradley, resolve the 8 extra logs, finish the PID table, and run the *original*
   `src/preprocessing/cleaner.py` + `monologue.py` over all ~780 transcripts. Spot-check the Presidio logs and
   write down exclusions.
5. **Build the manifest** (`pid,llm,gender,transcript_path`; schema in `claude/README.md`). `load_manifest` rejects duplicates.
6. **Pilot the real API with 5 participants** (`run_full.py ... generate` then `label`) to check cost, refusals and the no-face rate.
   Budget: 3,120 images. Look up the current gpt-image-1 price before launching.
7. **Full generation and labelling** (resumable, so it's safe to run overnight), then `h1`.
8. **H2:** LIWC export → `socioling.load_liwc`; `run_full.py h2b`; `h2c` (needs embeddings); H2a needs
   `pip install contextualized-topic-models`, then `topics.select_k` → you pick k (interpretability is a human call) →
   ALR → `lens.lens`. Then `lens.hierarchical` for H2.
9. **Write-up:** report deviations; pilot numbers recomputed with the same code.

---

## 8. Proposed v2 organisation

I'd keep v1 frozen and grow v2 beside it (as `claude/` already does), then promote it once you've reviewed it:

```
ttistudy/
  README.md            what the study is, how to reproduce, link to the OSF registration
  prereg/              the registered PDF + deviations.md (running log, dated)
  v1_pilot/            current src/, chatlogs*, images/, CTMexport/, zcsvetc/ moved here untouched (PII removed)
  ttistudy2/           package (= claude/ttistudy2 after your review)
  scripts/             run_pilot.py, run_full.py
  tests/
  data/                gitignored; full-study data never committed (REB), only the manifest schema
  outputs/<run>/       results per run, each with the model ids and config used
```

Principles: one module per prereg section, every constant tied to a prereg line, every stage resumable, data out of
git, and a `deviations.md` you update the moment you decide something the prereg didn't fix.

---

## 9. Skills and tools set up this session

- **Graphify** and **Ponytail** are loaded and used. The code graph is in `claude/graphify-out/` and covers code only (src + claude),
  not the 300+ chat logs, to keep it cheap.
- **"Omni switch"**: no skill by that name exists. The closest match, the **Omniout** plugin (LLM retries and fallback
  across OpenAI/Anthropic/Google), was offered as an install card in the chat. Separately, `ttistudy2/providers.py` gives
  the pipeline its own lightweight switch (`TTI_IMAGE_PROVIDER=openai|gemini|fake`, `TTI_EMBED_PROVIDER=openai|fake`).
  Remember that the *registered* judge is OpenAI: other providers are for future comparison studies, not this one.

## 10. What I did not do or could not check

- No real API calls (no keys in the session) and no DeepFace run (heavy; not needed for the pilot since labels exist).
- CombinedTM (H2a) code is written but **not executed** (needs torch + embeddings).
- OSF not reachable; Notion literature/archive pages only skimmed.
- Nothing outside `claude/` was modified, in git or in Notion.

---

## 11. Overnight session 2 (deep research + v2): where everything is

| File | What |
|---|---|
| `claude/reports/TTIGM gender inference audit.md` | concise audit: novelty, outdated methods, ranked upgrades, prereg checklist (all sources linked) |
| `claude/research_notes/TTIGM gender inference audit/` | the 4 underlying research notes |
| `claude/v2/` | research-informed pipeline (README lists modules, results, judgment calls) |
| `claude/v2/PREREG_UPDATE_DRAFT.md` | draft OSF update + companion registration |
| `claude/EMAIL_DRAFT_PIs.md` | draft re-engagement email to Hayley & Nick (NOT sent) |

Caveat: arxiv.org, OpenAI docs and OSF were blocked from the session, so several dates/prices/arXiv IDs come from search
snippets (flagged in the report). Verify them before citing.
