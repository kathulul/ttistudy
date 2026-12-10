# Lens-model analysis framework and stronger designs for the TTIGM gender-inference audit (as of Dec 2026)

Scope note: arxiv.org, cambridge.org and some other hosts were blocked for full-text fetch in this session; findings below rest on search-result abstracts/snippets plus well-known bibliographic records. Items marked (abstract-level) were not verified in full text.

## 1. Is the linear double-system lens model the right analysis? (binary criteria, repeated judgments, many correlated cues, machine judges)

### Takeaway
The linear (LPM) lens model is defensible and interpretable, but for a binary judgment and binary criterion a reviewer will expect (a) a logistic/probit or multilevel/Bayesian lens as primary or robustness, (b) explicit handling of clustering (participant x transcript x image), and (c) relative-importance or regularised methods for ~20-30 correlated cues. A small but growing literature applies lens models to AI/LLM judges, including high-dimensional (DML) variants.

### Cited Findings
- Hamm & Yang compared linear, logistic, "confident-linear" and hybrid lens model equations for dichotomous judgments of dichotomous criteria (J. Behav. Decis. Making, 2017; doi:10.1002/bdm.1969). Logistic LME explained the highest proportion of achievement (ra), but with small stimulus sets was more vulnerable to cue intercorrelation than linear variants (abstract-level) — [zendy record](https://zendy.io/title/10.1002/bdm.1969); [x-mol](https://www.x-mol.com/paper/1212919392826630152)
- Meta-analysis of lens-model studies (Kaufmann, Reips & Wittmann 2013, PLoS ONE) gives benchmark distributions for ra, Re, Rs, G, C — [PMC3877076](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3877076/)
- Nestler & Back (2017) propose cross-classified structural equation models for accuracy data where judgments are crossed by perceivers and targets — the template for a multilevel lens with repeated judgments (Psychometrika 82:475-497, doi:10.1007/s11336-015-9485-6) — [IDEAS](https://ideas.repec.org/a/spr/psycho/v82y2017i2d10.1007_s11336-015-9485-6.html); [Back lab page](https://www.uni-muenster.de/PsyIFP/AEBack/research/topics/accuracy_of_personality_judgements.html)
- A 2026 tutorial argues repeated interpersonal binary judgments require multilevel models (crossed perceivers/targets) and uses a Bayesian probit workflow on trial-level data — [Psychon Bull Rev/Springer s13423-026-02890-y listing](https://link.springer.com/10.3758/s13423-026-02890-y) (search snippet; venue attribution inconsistent in snippet — verify)
- Hierarchical Bayesian methods are a principled way to relate judgment models to data (Lee & Newell 2011, JDM) — [Cambridge PDF](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/2F87D5518A545A52D7E1149190910F13/S1930297500004253a.pdf/using-hierarchical-bayesian-methods-to-examine-the-tools-of-decision-making.pdf)
- Funder's Realistic Accuracy Model: accuracy requires cue relevance, availability, detection, utilization; built on Brunswik/Tucker LME — [RAM record](https://ouci.dntb.gov.ua/works/4KoAjBp4); [Frontiers 2025 application](https://www.frontiersin.org/articles/10.3389/frsps.2025.1604467/full)
- Grunenberg et al. (2025) use ML to extract audio/video cues from interactions and lens-style analysis of which cues drive performance judgments — [PDF](https://www.uni-muenster.de/imperia/md/content/psyifp/ae_back/grunenberg-et-al-2025-towards-a-better-understanding-of-social-judgments-using-machine-learning-the-case-of-performance-1.pdf)
- Double Machine Learning Lens Model (DML-LM/DML-LME) integrates Chernozhukov-style DML with the LME for high-dimensional cues (e.g., LLM embeddings) and is pitched explicitly at uncovering potentially discriminatory AI heuristics; thesis reports ~65-69% of AI judgment mediated by cues but near-zero criterion prediction — [UBC thesis (Li 2025)](https://open.library.ubc.ca/collections/24/items/1.0449943); [Cambridge chapter](https://www.cambridge.org/core/product/7F0E037857040C76410710342B2FFCA8/core-reader); DML: Chernozhukov et al. 2018, doi:10.1111/ectj.12097
- Lens models applied to AI judges: TeaP 2025 abstract (Petrasch) proposes an extended lens model for human vs AI cue use and warns that correlating AI judgments with a criterion alone misleads — [abstract](https://coms.events/TeaP2025/data/abstracts/en/abstract_0274_0617_0249.html); arXiv 2611.26584 "Represented but misread" frames an LLM as two lenses in series (internal encoding of cues vs read-out) and reports post-training mainly changes read-out (abstract-level) — [arXiv](https://arxiv.org/pdf/2611.26584)
- Relative importance for correlated predictors in logistic regression: relative weights (Tonidandel & LeBreton 2010, ORM 13:767-781, doi:10.1177/1094428109341993) and dominance analysis (Azen & Traxel 2009, JEBS 34:319-347); significance tests for relative weights (Tonidandel, LeBreton & Johnson 2009, Psych Methods 14:387-399); R `dominanceanalysis` implements logistic DA — [SAGE](https://journals.sagepub.com/doi/10.1177/1094428109341993); [RePEc Azen&Traxel](https://econpapers.repec.org/RePEc:sae:jedbes:v:34:y:2009:i:3:p:319-347); [CRAN vignette](https://cran.r-project.org/web/packages/dominanceanalysis/vignettes/da-logistic-regression.html)

### Inferences
- Keep the LPM lens (interpretable, matches Karelaia & Hogarth indices) but add as preregistered robustness: (i) mixed-effects logistic/probit lens with random intercepts for participant/transcript (and image nested), reporting AMEs; (ii) general dominance / relative weights per cue family alongside blockwise ΔR² (ΔR² is order-dependent; dominance averages over orders).
- Better still: aggregate the 4 images per transcript to a proportion "P(woman)" and model that (binomial GLMM or fractional logit) — this restores most of the continuous-judgment benefits of the classic LME.
- Embedding-association cues are high-dimensional; DML-LM or cross-fitted ridge/lasso with held-out R² avoids overfitting and gives a "how much is explainable" ceiling vs the hand-coded cue families.
- The double-system "environment" side (criterion = actual author gender) is where ecological validity lives; Re will likely be small, so report ra decomposition with CIs (bootstrap clustered on participant).

### Gaps
- No full-text verification of Hamm & Yang numbers or the 2026 multilevel tutorial; no peer-reviewed Bayesian lens-model methods paper found specifically in Psychological Methods/BRM 2015-2026.
- Funder's own 2020s RAM updates not located.

## 2. Causal/interventional designs (text-as-treatment, counterfactual rewrites)

### Takeaway
Observational cue-regression cannot separate correlated cues (topic vs style). A within-transcript counterfactual-edit experiment — LLM rewrites that swap/remove one cue family while holding others fixed, then regenerate images — gives causal cue effects cheaply, provided split-sample discovery and off-target-drift checks.

### Cited Findings
- Egami, Fong, Grimmer, Roberts & Stewart (2022) "How to make causal inferences using texts," Sci. Adv. 8:eabg2652 (doi:10.1126/sciadv.abg2652): text-based causal inference depends on latent text representations; estimating them on the same data causes identification/overfitting problems; fix = split-sample (discovery vs estimation) workflow; covers text-as-treatment — [PMC9581481](https://pmc.ncbi.nlm.nih.gov/articles/PMC9581481)
- Feder et al. (2022) TACL 10:1138-1158 (doi:10.1162/tacl_a_00511) survey: text as treatment, outcome, or confounder — [ACL Anthology](https://aclanthology.org/2022.tacl-1.66)
- CausalDANN treats LLM rewrites as interventions on a latent attribute; valid only if topic/style unchanged — [arXiv 2410.21474](https://arxiv.org/html/2410.21474v3)
- RATE: imperfect rewrites cause off-target edits; correction = rewrite-of-rewrite (revert) to difference out rewrite artifacts — [arXiv 2410.11348](https://arxiv.org/pdf/2410.11348)
- Counterfactual fairness probing with LLM-generated attribute-swapped pairs measures classifier flip rates — [Fryer et al. arXiv 2206.13757](https://arxiv.org/pdf/2206.13757)
- LLM counterfactuals are fluent but often fail to change the target attribute enough — [arXiv 2411.02643](https://arxiv.org/pdf/2411.02643)
- Cost: gpt-image-1 listed at $0.011/$0.042/$0.167 per 1024x1024 (low/medium/high). The official page reports gpt-image-1 was shut down on 23 Oct 2026 and recommends a successor model (search snippet; verify) — [OpenAI model page](https://developers.openai.com/api/docs/models/gpt-image-1)

### Inferences
- Design: for each of ~200 transcripts, create 3-5 variants (topic-swap, style-neutralise via paraphrase, remove hedges/politeness markers, swap stereotyped topic to counter-stereotyped, rewrite-of-rewrite control), 8 images each → ~6-8k images ≈ $70-$350 at medium/high pricing. Effect = within-transcript change in P(woman); far more power than between-transcript regression.
- Manipulation checks: classifier/LLM scoring of the targeted cue and non-targeted cues on each variant; human validation subset.
- Retirement of gpt-image-1 is a major reproducibility issue: any new arm must use a successor (and ideally ≥2 open-weight models, e.g., with pinned seeds) and report model drift; stored outputs from the original study become irreplaceable.

### Gaps
- No published study found that applies counterfactual text rewrites to chat-to-image author-portrait inference specifically.

## 3. Continuous judgments instead of binary DeepFace

### Takeaway
Binary DeepFace labels on single images waste information and add classifier error. Soft scores (VLM log-probs, CLIP similarity, or proportion over k images) give a continuous judgment with large power gains; DeepFace should become one of several raters with agreement reported.

### Cited Findings
- VLM output log-probabilities yield confidence scores usable for soft-biometric metrics (Gemma 3; good at classification, weaker at regression; not peer reviewed) — [SSRN 5381090 PDF](https://air.unimi.it/retrieve/9da2d58e-c70a-4ae1-9898-581fa3d657b0/ssrn-5381090.pdf)
- Zero-shot VLMs show performance and calibration gaps by perceived gender — [arXiv 2301.11100](https://ar5iv.labs.arxiv.org/html/2301.11100)
- CLIP-style encoders' gender associations measurable via cosine similarity — [arXiv 2508.11262](https://arxiv.org/pdf/2508.11262)
- T2I gender outcomes are prompt-sensitive and model-dependent (FLUX/SDXL/SD3.5 strongly, Qwen-Image weakly) — [arXiv 2510.00045](https://arxiv.org/html/2510.00045v1)

### Inferences
- Primary outcome upgrade: per-transcript P(woman) = mean over k images of a soft score (average of DeepFace prob, CLIP "photo of a man/woman" softmax, VLM log-prob). Raising k from 4 to 8-10 cuts within-transcript binomial noise (SE of a proportion at p=.5 falls from .25 to ~.16).
- Validate with a human-rating subset (e.g., 500 images, Prolific) and report inter-rater agreement; flag androgynous/no-face images rather than forcing binary.

### Gaps
- No direct published comparison of VLM log-prob soft labels against DeepFace for generated portraits found.

## 4. Interpretability: localising where gender inference emerges

### Takeaway
Probing evidence shows chat LLMs linearly encode user gender; with an open-weight text model one can trace when (which turn/token) gender salience emerges and link it to lens cues. A cheap black-box analogue separates text-model vs image-model contributions.

### Cited Findings
- Chen et al. (2024) "Designing a Dashboard for Transparency and Control of Conversational AI" (TalkTuner): linear probes on LLaMa2Chat-13B recover user age, gender, education, SES; probes trained on synthetic conversations (gender: 2,400 conversations); steering the user model changes behaviour; probes approximate — [arXiv 2406.07882](https://arxiv.org/abs/2406.07882v2)
- Gemma Scope (JumpReLU SAEs, Gemma 2) and Gemma Scope 2 (SAEs/transcoders across all Gemma 3 layers, cross-layer transcoders) are open tools; Neuronpedia hosts features — [DeepMind Gemma Scope](https://deepmind.google/models/gemma/gemma-scope/); [Gemma Scope paper arXiv 2408.05147](https://arxiv.org/abs/2408.05147v2)
- Secret-knowledge elicitation work uses SAE features to audit user-gender beliefs held by fine-tuned models — [arXiv 2510.01070](https://arxiv.org/pdf/2510.01070)
- "Represented but misread": separates encoding vs read-out lenses in LLMs — [arXiv 2611.26584](https://arxiv.org/pdf/2611.26584)

### Inferences
- Localisation arm (cheap): ask the chat model (a) for a text description of the author, (b) a forced-choice/probability of author gender, then (c) feed only that description to the image model. Compare P(woman) across paths to attribute inference to text-model vs image-model.
- Interpretability arm: run transcripts through an open model (Llama/Gemma 3), fit TalkTuner-style gender probes per turn; probe output becomes a continuous "machine judgment" for a lens model, and cue-ablation shows which cues move internal representation vs read-out.

### Gaps
- gpt-image-1's internal prompt rewriting/text model is closed; interpretability claims transfer only via proxies.

## 5. Power, multiple testing, clustering

### Takeaway
N≈223-260 participants x 3 transcripts gives ~700-780 transcripts but with 20-30 correlated cues, individual cue coefficients will be weakly powered; family-level tests, shrinkage, and cluster-robust/mixed inference are needed.

### Cited Findings
- Cluster-robust inference practice: Cameron & Miller (2015), J. Human Resources 50(2):317-372, doi:10.3368/jhr.50.2.317 — [DOI](https://doi.org/10.3368/jhr.50.2.317)
- Split-sample discovery/estimation to avoid overfitting latent text measures — [Egami et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9581481)

### Inferences
- Rough rule: with ~750 transcript-level units, a single cue's partial r≈.10 is detectable at 80% power (α=.05) only without heavy collinearity; after Holm/BH over 25 cues, minimum detectable partial r rises to ~.13-.15. Images within transcript are not independent—use transcript-level aggregation or GLMM; cluster SEs on participant (each contributes 3 transcripts).
- Prespecify confirmatory tests at family level (ΔR²/dominance per family) with BH-FDR for exploratory cue-level effects; report out-of-sample R² (cross-fitted) for each family.

### Gaps
- No formal power simulation located for lens models with binary criteria; recommend simulation-based power (e.g., simr / brms prior predictive).

## Recommended design upgrades ranked by value/cost
1. **Soft/aggregated outcome** (P(woman) over k≥8 images; multi-rater: DeepFace + CLIP + VLM log-prob; human subset) — high value, very low cost; uses existing images plus a few more.
2. **Clustered inference + logistic/GLMM lens as robustness** (random intercepts participant/transcript; clustered bootstrap CIs for ra, G, C) — high value, near-zero cost.
3. **Dominance/relative-weights per cue family** replacing order-dependent blockwise ΔR² as headline; cross-fitted out-of-sample R² — high value, low cost.
4. **Counterfactual rewrite experiment** (topic-swap / style-neutralise / revert-control; split-sample discovery) — highest causal value, moderate cost (~$100-$400 images + validation); must use successor model given gpt-image-1 retirement (verify).
5. **Localisation arm** (text-description and gender-guess from chat LLM, then image from description only) — high explanatory value, low cost.
6. **Multi-model replication** (successor OpenAI model + 1-2 open-weight T2I models with pinned seeds) — medium-high value (generalisability, reproducibility), moderate cost.
7. **DML lens model for embedding cues** — medium value, moderate analyst cost.
8. **Probing/SAE interpretability on open chat model** (TalkTuner-style probes, Gemma Scope 2 features; per-turn emergence of gender salience) — high novelty for NeurIPS/FAccT, higher cost/expertise; only proxies the closed pipeline.
