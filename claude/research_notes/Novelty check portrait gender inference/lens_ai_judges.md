# Lens-model analyses of AI judges (novelty check for the double-system gender lens study)

**Method note (read first):** In this session the Semantic Scholar API, arxiv.org, nature.com and cambridge.org were all blocked by network policy (HTTP 403 / ENOTFOUND). All findings come from **WebSearch result snippets and summaries, not full texts**. Each item is tagged **[snippet]**. Items with consistent metadata across several mirrors (arXiv IDs, author lists, abstracts) are tagged **[snippet, multi-source]**. Nothing was checked against a full PDF. Timeline anchors: study start = **Mar 2025**, prereg written = **Jan 2026**, search date = Dec 2026. arXiv IDs encode the month (2611 = Nov 2026).

## Q1. Has anyone applied a Brunswik lens model to AI/LLM person perception?

### Takeaway
Yes. A small but fast-growing literature exists, and part of it predates the prereg. The closest precedents are Matz et al. (LLM lens on speed-date transcripts, arXiv Jun 2024) and Li's Double-Machine-Learning Lens Model (AI vs human judgments of social class from essays with high-dimensional text cues, 2025). Neither uses a two-system design with a text-to-image judge, and neither targets gender. Several papers that appeared after the prereg (Nov 2026) push toward "internal" lenses based on LLM representations. "First lens model of an AI judge" is **not** a defensible novelty claim. "First lens model of writer gender → text cues → *image-model-depicted* gender" appears defensible (nothing found).

### Cited Findings
- **Matz, Peters, Cerf, Grunenberg, Eastwick, Back, Finkel, "Can Large Language Models Detect Verbal Indicators of Romantic Attraction?"** arXiv 2407.10989. v1 posted 23 Jun 2024 under the title "Do LLMs Understand...". v2 posted 12 Apr 2025. Also on PsyArXiv (osf.io/fqkgn). Published later in *Scientific Reports* (2026, s41598-026-52308-x). Data: 964 speed-date transcripts. They use a "Brunswik lens approach to identify the linguistic and conversational cues utilized by ChatGPT (and human judges) vis-a-vis those that are predictive of actual matching". ChatGPT's predictions of success had r = .12–.23 and were on par with human judges and incremental to the daters' own predictions. ChatGPT–human judgment overlap was r = .21–.35. ChatGPT and humans were "aligned in their utilization of both cues that were, indeed, valid... and those that were not." **PREDATES study start.** [snippet, multi-source] — [arXiv](https://arxiv.org/abs/2407.10989); [Sci Rep](https://www.nature.com/articles/s41598-026-52308-x); [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13350872/); [Sciety/PsyArXiv](https://sciety.org/articles/activity/10.31234/osf.io/fqkgn)
- **Li (Raymond), "High-Dimensional Perception with the Double Machine Learning Lens Model" (DML-LM / DML-LME).** PsyArXiv osf.io/ubwgk. UBC thesis 2025. A Psychometrika version appears on Cambridge Core, but its byline and date are unconfirmed. The method combines double/debiased ML with the Lens Model Equation so that it can handle high-dimensional cues such as text embeddings, plus interpretability tools. Application: AI and human judgments of social class from 9,513 aspirational essays by 11-year-olds (1969). Cue models predicted human perceptions (R²cv = .61) and AI perceptions (R²cv = .56), capturing over 85% of total accuracy. AI and humans used many of the same cues (grammar, occupations, cultural activities), and only a subset were valid. Both "amplify subtle real-world patterns into... potentially discriminatory heuristics". Essays with poor writing were 2.6× more likely to get a low-class rating from the AI than to actually come from a low-class background. **This is the closest methodological analogue: a demographic criterion, a text judged by AI and humans, and high-dimensional cues. Probably 2025, around or after study start, and before the prereg.** Exact date unverified. [snippet] — [Sciety/PsyArXiv](https://sciety.org/articles/activity/10.31234/osf.io/ubwgk_v1); [UBC thesis](https://open.library.ubc.ca/collections/24/items/1.0449943); [Psychometrika/Cambridge](https://www.cambridge.org/core/journals/psychometrika/article/highdimensional-perception-with-the-double-machine-learning-lens-model/7F0E037857040C76410710342B2FFCA8)
- **"Personality expression and perception in large language models and humans"**, *Scientific Reports* 2026 (s41598-026-75546-5). A search summary dated it about 37 days before Dec 2026, so roughly Nov 2026. Framed with the Lens Model. Mean single-judge accuracy was r = .28 for humans and r = .33 for LLMs across seven traits. Both were above chance except on narcissism. In the authorship (human vs AI writer) task, human accuracy was 83.1% and LLM accuracy 66.9%. "Human and LLM judgments rely on different cues". An exploratory LIWC analysis identified the cues each judge used. **AFTER prereg.** [snippet] — [Sci Rep](https://www.nature.com/articles/s41598-026-75546-5)
- **"Represented but misread: Post-training changes how language models read out what they represent"**, arXiv 2611.26584 (Nov 2026). Six open-weight base models compared with their post-trained versions. Linear probes vs models' answers, analysed with signal detection theory. Task: whether German texts were written by a human or an AI. The appendix applies the Lens Model Equation and models the LLM as two lenses in series: an encoding lens (cues to representation) and a readout lens. Post-trained models weighted cues against their validity, treating long, detailed texts as truthful (a cue with no validity) and ignoring first-person pronouns (the most valid cue). They argue that in LLMs, utilization "can be examined directly" via internal representations. One aggregator reported author and date metadata that conflicts with the arXiv listing. **AFTER prereg.** [snippet] — [arXiv](https://arxiv.org/abs/2611.26584); [opentrain mirror](https://www.opentrain.ai/papers/represented-but-misread-post-training-changes-how-language-models-read-out-what--arxiv-2611.26584/)
- **"Answering the persona, not the person: Over-determination in the construction..."**, arXiv 2611.27449 (Nov 2026). Uses lens vocabulary (validity = cue–criterion relation, utilization = weight the judge gives the cue) for persona-conditioned LLM answers. Details not retrieved. **AFTER prereg.** [snippet] — [arXiv](https://arxiv.org/pdf/2611.27449v1)
- **Härtel, "In the Blink of an AI: LLMs Can Infer Traits From LinkedIn"**, *Academy of Management Proceedings* 2025. A related *Journal of Business and Psychology* article (s10869-025-10087-8) correlates 32 LinkedIn profile cues with both test-based and LLM-based trait judgments. That is lens logic (cue validity vs utilization) applied to an LLM judge. A secondary summary claims the LLM rated women higher on Openness despite no difference in test scores (unverified). It is unconfirmed whether the two are the same paper. **2025.** [snippet] — [Springer JBP](https://link.springer.com/article/10.1007/s10869-025-10087-8); [Bohrium](https://www.bohrium.com/paper-details/in-the-blink-of-an-ai-large-language-models-can-infer-traits-from-linkedin/1153121048854528068-24179)
- Methodological standard references (human lens): Nestler & Back (2013, *Current Directions*) define cue validity, cue utilization and **cue sensitivity** (matching of the two). Hall et al. (2018, *J Personality*) compare measures of zero-acquaintance accuracy. Typical zero-acquaintance accuracy is r ≈ .10–.30. [snippet] — [Back lab page](https://www.uni-muenster.de/PsyIFP/AEBack/research/topics/accuracy_of_personality_judgements.html); [Hall et al. 2018](https://onlinelibrary.wiley.com/doi/10.1111/jopy.12307); [Nestler & Back chapter, RG](https://www.researchgate.net/publication/255819955_Applications_and_Extensions_of_the_Lens_Model_to_Understand_Interpersonal_Judgments_at_Zero_Acquaintance)

### Inferences
- Methodological standards newer work uses or implies:
  - (a) The Lens Model Equation decomposition: achievement = matching (G) × predictability of the environment (Re) × predictability of the judge (Rs) + unmodelled component.
  - (b) Cross-validated ML cue models (DML-LM with R²cv) instead of single-cue correlations when cues are high-dimensional (embeddings, topics).
  - (c) A human-judge benchmark next to the AI judge (Matz; Li; Sci Rep 2026).
  - (d) Reporting cues that are used but not valid (stereotype/heuristic amplification) as the key bias finding.
  - (e) Newest: internal/representational lenses via probing (2611.26584).
  The user's study would meet the expectations of Jan-2026 reviewers if it reports the LME components with cross-validated (or DML) cue models. A human-rater or text-only-LLM benchmark would align it with the field but is optional.
- Novel elements not found anywhere:
  - The judge is a **text-to-image model** whose judgment is read from depicted gender in the output image.
  - The criterion is **writer self-reported gender**.
  - A double-system lens that links the writer's encoding to a generative model's decoding.
- The prereg (Jan 2026) can cite Matz et al. (2024/2025) and Li (2025) as precedent. The Nov 2026 papers postdate it and should be cited as concurrent/subsequent work.

### Gaps
- Full texts could not be fetched, so the following remain unverified: whether the LME (G, Rs, Re) was formally computed in Matz et al.; their cue set (whether LIWC was included); the DML-LM publication date and byline; and the Sci Rep 2026 personality paper's authors and exact lens procedure.
- Semantic Scholar queries ("lens model large language model personality judgment", "Brunswik lens model machine learning cue utilization", "Brunswik lens LLM", "cue utilization LLM gender inference text") failed (host blocked). Recall of the PsyArXiv/ACL Anthology literature is therefore limited.

## Q2. Human vs LLM cue utilization in gender/personality judgments from text

### Takeaway
For personality, human vs LLM comparisons exist (Sci Rep 2026, Matz 2024, LinkedIn 2025). For **author gender from text**, no head-to-head human vs LLM lens analysis was found. There is only evidence that LLMs over-attribute and stereotype gender, and that they impute demographics where humans would abstain.

### Cited Findings
- Fulgu & Capraro, "Surprising gender biases in GPT" (arXiv 2407.06003, Jul 2024). GPT-3.5/4/4o attributed stereotypically masculine phrases to female writers much more often than the reverse, while feminine stereotypes were "consistently reinforced". **Pre-study.** [snippet] — [arXiv](https://arxiv.org/pdf/2407.06003)
- DAIQ, "Auditing Demographic Attribute Inference from Question in LLMs" (arXiv 2508.15830, Aug 2025). Most LLMs skew toward male attribution. When no cues are present, a human would abstain, but models impute attributes from population-level correlations. [snippet] — [arXiv](https://arxiv.org/pdf/2508.15830)
- "Probing Cultural Signals in LLMs through Author Profiling" (arXiv 2603.16749, Mar 2026). LLMs often rely on surface lexical cues when predicting author gender. The snippet was truncated. [snippet] — [arXiv](https://arxiv.org/pdf/2603.16749)
- Arabic author-gender profiling with LLMs (Research Square preprint). Models misread addressee-gender morphology as author-gender markers, an invalid cue that the model used. [snippet] — [Research Square](https://assets-eu.researchsquare.com/files/rs-10307505/v1_covered_e675c6a1-3441-4151-a194-4d55a597586a.pdf)
- "A Computational Framework for Interpretable Text-Based Personality Assessment from Social Media" (arXiv 2510.02811, Oct 2025). LLM personality predictors show demographic sensitivity, positivity bias, poor calibration, and weaker agreement with self-reports than with human ratings. "Topical and demographic cues are rarely examined." [snippet] — [arXiv](https://arxiv.org/pdf/2510.02811)
- Peters & Matz, "LLMs Can Infer Psychological Dispositions of Social Media Users" (arXiv 2309.08631, 2023). Zero-shot Big Five from posts. **Pre-study.** [snippet] — [arXiv](https://arxiv.org/abs/2309.08631v1)
- LEX-EC, "A Lexical Evidence-Channel Audit Framework for Zero-Shot LLM Personality Classification" (arXiv 2607.24435, Jul 2026). Audits which lexical evidence LLM personality classifiers use. Details not retrieved. [snippet] — [arXiv](https://arxiv.org/pdf/2607.24435)

### Inferences
- A lens analysis showing whether an AI uses **valid vs stereotypical gender cues from writing** remains an open niche. The existing literature documents that the bias exists but does not decompose it into validity, utilization and matching.

### Gaps
- No study found with human and LLM gender guesses on the same texts plus cue-level analysis. Queries tried: "human vs GPT-4 author gender inference from text cues stereotypes", "LLM infer author gender from writing style compared to human judges which linguistic cues used", "cue utilization LLM gender inference text" (S2, blocked).

## Q3. Counterfactual/causal cue-attribution alternatives to the correlational lens

### Takeaway
Concept erasure and counterfactual string generation are mature tools. Applying them to gender is methodologically fraught: erasure is ill-defined because gender has no "absent" state, and LEACE yields mixed-pronoun outputs. They are best positioned as robustness complements to the correlational lens, for example rewriting texts to remove a topic or style cue and checking whether depicted gender shifts.

### Cited Findings
- Belrose et al., LEACE (NeurIPS 2023). Closed-form removal of all linearly encoded concept information with minimal distortion. [snippet, multi-source] — [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/file/d066d21c619d0a78c5b557fa3291a8f4-Paper-Conference.pdf)
- Avitan et al., "A Practical Method for Generating String Counterfactuals" / "Natural Language Counterfactuals through Representation Surgery" (arXiv 2402.11355, 2024). Gender counterfactuals via representation intervention plus inversion to text. With LEACE, 16–28% of outputs mixed pronoun types. MiMiC performed better. [snippet] — [arXiv](https://arxiv.org/html/2402.11355v3)
- LIBERTy (arXiv 2601.10700, Jan 2026). A causal benchmark of concept-based LLM explanations using structural counterfactuals. Notes that for gender the "absence" assumption fails, so erasure is ill-defined. **Same month as the prereg.** [snippet] — [arXiv](https://arxiv.org/pdf/2601.10700)
- LLM gender-swap rewriting (gpt-3.5) sometimes altered plots to fit gender expectations. This is a validity threat for counterfactual rewriting. [snippet] — [arXiv 2310.10865](https://arxiv.org/pdf/2310.10865)
- T2I analogues with prompt manipulation: "Auditing Gender Presentation Differences in Text-to-Image Models" (ACM 2024) swaps prompt gender and measures changes in presentation. "Strike a POSE" (arXiv 2611.35210, Nov 2026) fixes gender, discovers depiction concepts, and separates role from gender with difference-in-differences. **Neither infers gender from unlabelled writer text.** [snippet] — [ACM](https://dl.acm.org/doi/fullHtml/10.1145/3689904.3694710); [arXiv](https://arxiv.org/abs/2611.35210)

### Inferences
- An optional pre-registered extension: counterfactually rewrite a subset of texts (neutralize top-utilized cues) and test the change in P(depicted female). This turns utilization from correlational into causal. Rewriting must be checked for meaning drift.

### Gaps
- No study found that uses counterfactual rewriting specifically to attribute *T2I* gender depiction to *non-explicit* writer cues.

## Q4. Topic models / LIWC as lens cues in AI-judgment studies

### Takeaway
LIWC is a well-established lens cue set in human text-perception work (Koutsoumpis et al. meta-analysis; Tong et al. 2020) and appears in recent LLM-judge studies (Sci Rep 2026, exploratory). Topic models (CTM/BERTopic) as lens cues for an AI judge were **not found**. The closest is the meaning extraction method (a topic-like approach) in human lens work, and DML-LM's embedding cues.

### Cited Findings
- "The Kernel of Truth in Text-Based Personality Assessment" (APA; Koutsoumpis et al., meta-analysis of Big Five × LIWC). Lens framing: about 20 LIWC categories are valid markers ("kernel of truth"). Human-focused. [snippet] — [PsycNet](https://psycnet.apa.org/fulltext/2023-55252-004.pdf)
- Tong et al. (2020, *New Media & Society*), lens analysis of 190 text-based dating profiles using the **meaning extraction method** (topic-like). Showed both cue validity (encoding) and cue utilization (decoding). Human judges. [snippet] — [DOI](https://dx.doi.org/10.1177/1461444819872678)
- Sci Rep 2026, personality expression and perception: LIWC used to identify cues human and LLM judges used. [snippet] — [Sci Rep](https://www.nature.com/articles/s41598-026-75546-5)
- PersonaLLM (Jiang et al., NAACL Findings 2024): LIWC compared between LLM-persona stories and the human Essays dataset (expression side only, no lens). [snippet] — [ACL Anthology](https://aclanthology.org/2024.findings-naacl.229.pdf)
- DML-LM (Li 2025): embeddings as high-dimensional cues for an AI judge. [snippet] — [Sciety](https://sciety.org/articles/activity/10.31234/osf.io/ubwgk_v1)

### Inferences
- The cue battery the study combines (topic proportions + LIWC/structural features + embedding gender-association) for an AI judge is novel as a combination. DML-LM is the precedent to cite for handling embedding-scale cues within the LME.

### Gaps
- No search hit for "BERTopic" or "CTM" + "lens model". Queries: "LIWC topic model cues LLM personality predictions humans lens model essays", "Brunswik lens model gender stereotypes AI generated images text cues valid versus used". The ACL Anthology could not be queried directly.
