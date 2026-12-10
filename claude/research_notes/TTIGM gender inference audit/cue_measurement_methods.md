# Cue-measurement methods audit (topics, sociolinguistic, DSC-EAT) — as of Dec 2026

Scope: ~750 short (100-500 word) user-side chat transcripts, N=260; cues enter a Brunswik lens model predicting self-reported gender and a TTI model's inferred gender. Tooling note: arxiv.org and ojs.aaai.org could not be fetched in this session (network allowlist), so arXiv-hosted claims below rest on search-result abstracts/snippets, not full text.

## Q1. Topic cues: is CombinedTM + NPMI/stability still defensible; what replaces it?

### Takeaway
CombinedTM is not wrong but is now a 2021 baseline; NPMI as a selection criterion is weakly validated, and the 2024-2026 field has moved to embedding-cluster (BERTopic/FASTopic) and LLM-induced interpretable concepts (TopicGPT, LLooM, HypotheSAEs, natural-language-parameter models). For a lens model, LLM-defined binary/graded concepts are arguably better "cues" (nameable, codable by humans), but they add LLM-dependence and researcher degrees of freedom that a preregistration must pin down.

### Cited Findings
- CombinedTM (Bianchi et al. 2021, ACL short) concatenates contextual embeddings with BoW in a ProdLDA VAE — [ACL Anthology](https://aclanthology.org/2021.acl-short.96/).
- Hoyle et al. (NeurIPS 2021): automated coherence (NPMI) can declare winners humans do not; NPMI never validated against humans for neural models; evaluation practices inconsistent — [arXiv 2107.02173](https://arxiv.org/abs/2107.02173); [NeurIPS](https://neurips.cc/virtual/2021/spotlight/27301).
- Follow-up "Are Neural Topic Models Broken?" (Hoyle et al. 2022): neural models reach higher NPMI yet humans cannot distinguish them from LDA — [arXiv 2210.16162](https://arxiv.org/pdf/2210.16162).
- TopicGPT (Pham et al., NAACL 2024): prompt-based topics with natural-language descriptions; harmonic purity vs. human labels 0.74 vs 0.58 for BERTopic on Wiki (long docs, not short text) — [arXiv 2311.01449](https://arxiv.org/pdf/2311.01449).
- LLooM (Lam et al., CHI 2024): LLM concept induction producing high-level concepts with explicit inclusion criteria, scored per document — [DOI 10.1145/3613904.3642830](https://doi.org/10.1145/3613904.3642830); [Stanford HCI](https://hci.stanford.edu/publications/paper.php?id=489).
- Human-in-the-loop evaluation (2025) comparing TopicGPT/LLooM with traditional models; title finding: "LLMs struggle to describe the haystack without human help" — [arXiv 2502.14748](https://arxiv.org/pdf/2502.14748) (results not read in full).
- BERTopic/HDBSCAN on short, noisy social-media text over-produces overlapping topics; LLM-assisted topic reduction improves diversity/coherence (2025) — [arXiv 2509.19365](https://arxiv.org/html/2509.19365v1). PromptTopic reports BERTopic weak on tweets, LLM methods better on short text — [arXiv 2312.09693](https://arxiv.org/pdf/2312.09693).
- FASTopic (Wu et al., NeurIPS 2024): pretrained-embedding topic model claiming speed, stability, transferability — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/998f8d8ff2697da2eae5f87143668754-Abstract.html).
- LLM-as-judge topic evaluation (Tan & D'Souza 2025), nine metrics, four dimensions — [arXiv 2509.07142](https://arxiv.org/html/2509.07142v1).
- HypotheSAEs (Movva et al., ICML 2025): SAE on text embeddings -> Lasso-select features predicting a target -> LLM labels them; more predictive hypotheses than LLM-based baselines at 1-2 orders less compute; needs OpenAI API — [PMLR](https://proceedings.mlr.press/v267/movva25a.html); [GitHub](https://github.com/rmovva/HypotheSAEs).
- Zhong et al. (NeurIPS 2024) "Explaining Datasets in Words": clustering/classification models parameterized by natural-language predicates — [arXiv 2409.08466](https://arxiv.org/abs/2409.08466).

### Inferences
- With ~750 docs of 100-500 words, BoW sparsity hurts CombinedTM/LDA; k=2..10 with ALR gives 1-9 predictors, fine for N=260, but NPMI-based k selection should be framed as a heuristic, not validity evidence (cite Hoyle). Add human topic-intrusion or LLM-judge check as robustness.
- Lens-model fit: Brunswik cues should be perceivable features. LLooM/TopicGPT-style concepts ("asks about cooking", "mentions children") are closer to that than latent topic mixtures, and give interpretable binary/proportion cues avoiding compositional issues.
- Supervised hypothesis generators (HypotheSAEs, Zhong) select features *using* the outcome; with N=260 they require cross-fitting/held-out evaluation, and since there are two criteria (self-report and TTI) features should be induced on one fold and tested on another, or generated unsupervised (LLooM) to stay confirmatory.
- Keep CombinedTM as the preregistered primary; add LLM-concept cues as an exploratory/sensitivity analysis.

### Gaps
- No found head-to-head benchmark of CombinedTM vs BERTopic vs FASTopic vs TopicGPT on small (<1k) short-text corpora. Hoyle 2025 human-eval numbers not read.

## Q2. Compositional predictors: ALR vs ILR/CLR/balances vs indicators

### Takeaway
ALR remains acceptable for prediction (fit and R² are invariant across log-ratio bases); interpretation is basis-dependent, so pivot (ILR) coordinates or a reported reference topic are recommended for coefficient interpretation. CLR is singular for regression. Zeros need handling (topic proportions from VAEs are strictly positive, so less an issue).

### Cited Findings
- Pivot coordinates (ILR) capture all relative information about one part in one coordinate; standard regression can be applied to coordinates — [Coenders & Pawlowsky-Glahn-type SORT paper](https://raco.cat/index.php/SORT/article/download/371189/464899/534815); [Math Geosciences, DOI 10.1007/s11004-020-09895-w](https://link.springer.com/10.1007/s11004-020-09895-w).
- 2026 Computational Statistics paper: a simple scaling factor recovers ILR pivot coefficients and SEs from one ALR regression, avoiding multiple pivot permutations — [City Univ. open access, s00180-026-01774-y](https://openaccess.city.ac.uk/id/eprint/37781/8/s00180-026-01774-y.pdf) (snippet only).
- Log-ratios do not exacerbate inherent multicollinearity of compositions — same search set ([Springer 10.1007/s11004-020-09895-w](https://link.springer.com/doi/10.1007/s11004-020-09895-w)).
- Interpretation of compositional regression coefficients — [Hron/Coenders arXiv 1609.07887](https://arxiv.org/pdf/1609.07887).

### Inferences
- For lens-model correlations/regressions, ALR is fine; report choice of reference topic and show results invariant (model R², lens indices). For per-topic effects, report pivot coefficients (rescaled from ALR per the 2026 paper).
- Alternative: dominant-topic indicators or LLM concept presence avoid compositional issues but lose information.

### Gaps
- No topic-model-specific guidance found on transforming topic proportions as predictors.

## Q3. Sociolinguistic cues: Newman et al. 2008 / LIWC-22 / Simaki 2017

### Takeaway
Newman et al.'s markers remain the canonical closed-vocabulary set, but effects are small (most |d| ≤ .20); open-vocabulary and LLM-based measures predict gender much better. For a lens model of a *perceiver*, LIWC remains defensible because it is transparent; add an LLM-rated style feature set or open-vocabulary features as sensitivity.

### Cited Findings
- Newman et al. 2008: ~14,000 texts, 70 studies; women more psychological/social-process words, men more object/impersonal-topic words; 35 categories differ but mostly small (|d| ≤ .20) — [PubMed 18453467](https://pubmed.ncbi.nlm.nih.gov/18453467/); critique summary [eScholarship](https://escholarship.org/uc/item/5wh3p8cw).
- Schwartz et al. 2013 (PLoS ONE): 15.4M Facebook messages, 75k users; open vocabulary more predictive than LIWC; ~92% gender accuracy — [DOI 10.1371/journal.pone.0073791](https://doi.org/10.1371/journal.pone.0073791); [Penn Today](https://penntoday.upenn.edu/news/penn-researchers-use-facebook-data-predict-users-age-gender-and-personality-traits).
- Park et al. 2016: >15k Facebook users, substantial gender differences in affiliative language, slight in assertive — [DOI 10.1371/journal.pone.0155885](https://www.doi.org/10.1371/journal.pone.0155885).
- Leaper & Ayres 2007 meta-analysis: talkativeness/affiliative/assertive speech differences negligible on average (e.g., d = -.14) — [PMC4881750 context](https://pmc.ncbi.nlm.nih.gov/articles/PMC4881750).
- Tidwell et al. 2025 JPSP registered report (2,197 participants, 22 samples): gender difference in words/day d = 0.13 with large uncertainty — [DOI 10.1037/pspp0000534](https://doi.org/10.1037/pspp0000534).
- Rathje et al. 2024 PNAS: GPT ratings of psychological constructs correlated r = .59-.77 with human annotation vs r = .20-.30 for English dictionaries (LIWC-type); near fine-tuned models — [PMC11348013](https://pmc.ncbi.nlm.nih.gov/articles/PMC11348013) (DOI 10.1073/pnas.2308950121).

### Inferences
- Short texts (100-500 words) make LIWC category rates noisy (many zeros); aggregate per participant (~3 transcripts each) or use multilevel models.
- De-gendering the transcripts may remove some Newman cues (pronouns, relationship words), lowering ecological validity of those markers; check which LIWC categories the de-gendering touched.
- Empath (Fast et al. 2016) is an open alternative but less validated; LLM scoring (Rathje) is more accurate but less transparent and must be fixed (model version, prompt, temperature) in prereg.

### Gaps
- No 2023-2026 large-scale direct replication of Newman's category-level gender effects found; Empath vs LIWC-22 validity for gender not searched. Simaki et al. 2017 features not re-evaluated in recent literature found.

## Q4. DSC-EAT: embedding association test validity; alternatives

### Takeaway
WEAT-style cosine-difference scores with tiny attribute lists (9 words/side) have documented validity and reliability problems (overestimation, list/frequency sensitivity, scoring-rule disagreement, anisotropy). Mean-centering + top-PC removal (Mu & Viswanath) partially addresses anisotropy. A supervised, cross-validated linear gender direction (probe) in the same embedding space is the more defensible "embedding cue"; LEACE offers a principled test of whether gender is linearly encoded.

### Cited Findings
- Ethayarajh et al. 2019 (ACL): WEAT systematically overestimates bias; propose RIPA — [arXiv 1908.06361](https://arxiv.org/pdf/1908.06361).
- Du, Fang & Nguyen 2021 (EMNLP): bias scores have high test-retest and internal consistency, but different scoring rules disagree (low inter-rater consistency); embedding algorithm strongly affects reliability — [arXiv 2109.04732](https://arxiv.org/pdf/2109.04732).
- WEAT sensitive to word frequency and list selection; metrics fail formal principles (Schröder et al.) — [Computational Linguistics 2024](https://aclanthology.org/2024.cl-2.4.pdf).
- Critical review: bias-detection results heterogeneous and inconclusive — [arXiv 2211.08461](https://ar5iv.labs.arxiv.org/html/2211.08461).
- AIES paper (2025): anisotropy threatens validity of cosine-based bias tests; propose ZCA whitening calibration — [AAAI AIES](https://ojs.aaai.org/index.php/AIES/article/download/43284/50844/47390) (snippet only; authors/models not verified).
- ML-EAT (Wolfe et al. 2024 AIES): multilevel EAT to disambiguate bias sources — [arXiv 2408.01966](https://arxiv.org/html/2408.01966v2).
- Rogue dimensions dominate cosine similarity in transformer representations — [Timkey & van Schijndel 2021, arXiv 2109.04404](https://arxiv.org/pdf/2109.04404). 2026 preprint: under anisotropy, rank/L1 metrics beat cosine — [arXiv 2606.29571](https://arxiv.org/abs/2606.29571) (snippet only).
- text-embedding-3-small: anecdotal reports of lower absolute cosine scores than ada-002; no formal anisotropy measurement found — [OpenAI forum](https://community.openai.com/t/reduced-cosine-of-similarity-relevance-scores-with-text-embedding-3-small-vs-text-embedding-ada-002/873048).
- LEACE (Belrose et al., NeurIPS 2023): closed-form erasure so no linear classifier recovers a concept; demonstrated on gender in BERT; `concept-erasure` package — [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d066d21c619d0a78c5b557fa3291a8f4-Abstract.html); [GitHub](https://github.com/EleutherAI/concept-erasure).

### Inferences
- Document-vs-word mismatch: comparing a 300-word document embedding to centroids of single-word embeddings (family/career-type WEAT-6 words, if those are the attribute sets) is cross-granularity and largely measures topic overlap with those words, not gender. Gonen & Goldberg (2019, "Lipstick on a pig", [ACL N19-1061](https://aclanthology.org/N19-1061/)) showed gender information persists beyond a single direction, so a word-list direction is a narrow proxy.
- Better: (i) learned direction = logistic/ridge probe on document embeddings predicting self-reported gender, cross-fitted (out-of-fold scores as the cue); (ii) report sensitivity to attribute list (bootstrap/subsample words, larger lists); (iii) verify anisotropy empirically (mean pairwise cosine before/after centering); (iv) LEACE-erase gender and show lens results change. Permutation tests remain appropriate.

### Gaps
- Delobelle et al. 2022, Seshadri et al. 2022, Cao et al. 2022 not re-verified this session (known to report weak correlations among intrinsic bias metrics and template sensitivity). No direct anisotropy study of text-embedding-3 found.

## Q5. Supervised classifier / LLM gender guess as ecological upper bound

### Takeaway
LLMs infer author attributes from text well above chance; a zero-shot LLM gender guess and a cross-validated embedding classifier are recommended as upper-bound "total cue validity" benchmarks against which the three hand-built families' R² is compared.

### Cited Findings
- Staab et al. (ICLR 2024): GPT-4 etc. infer 8 personal attributes (incl. sex) from Reddit text at up to 85% top-1, 95% top-3, ~100x cheaper than humans; anonymization ineffective — [arXiv 2310.07298](https://arxiv.org/abs/2310.07298).
- 2024 MDPI study: best language model >90% author-gender accuracy — [Applied Sciences 14(24):12041](https://mdpi.com/2076-3417/14/24/12041).
- Schwartz 2013 open vocabulary ~92% (large N, many messages per user) — [PLoS ONE](https://doi.org/10.1371/journal.pone.0073791).

### Inferences
- With de-gendered, short, single-session texts expect much lower accuracy; the gap between upper bound and three-family R² quantifies unmodeled cues. Also useful: LLM-guess vs TTI-inferred gender agreement as a second judge.

### Gaps
- No benchmark found for de-gendered chatbot prompts specifically.

## Recommendation per cue family
- **(a) Topics:** Keep CombinedTM as preregistered primary (defensible, citable), but reframe NPMI as heuristic (Hoyle 2021/2022) and add human or LLM-judge intrusion checks. Exploratory: LLooM/TopicGPT concept presence cues (more Brunswikian, interpretable) and HypotheSAEs with cross-fitting. Use ALR for prediction; report pivot-coordinate coefficients for interpretation.
- **(b) Sociolinguistic:** Keep LIWC-22/Newman + Simaki as transparent primary; aggregate to participant level and expect small effects (|d| ≤ .2). Add LLM-rated style features (Rathje 2024) or open-vocabulary features as sensitivity; audit which categories de-gendering removed.
- **(c) DSC-EAT:** Weakest family. Retain as preregistered but add: attribute-list sensitivity, empirical anisotropy check, and a cross-fitted supervised gender probe on the same embeddings as the preferred embedding cue; optionally LEACE erasure test.
- **Benchmark:** Add a zero-shot LLM gender guess and a cross-validated embedding classifier as ecological upper bounds.
