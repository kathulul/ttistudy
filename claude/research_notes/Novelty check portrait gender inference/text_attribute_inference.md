# LLM inference of user demographics (esp. gender) from conversational text — novelty check

Method note (read first): arxiv.org, export.arxiv.org, api.semanticscholar.org, emergentmind.com and pith.science were all BLOCKED by this session's network policy (HTTP 403 / DNS failure). No abstract page could be opened directly. Everything below comes from web-search result snippets and search-engine summaries of primary pages (arXiv/ACL Anthology/PNAS/Nature/PMC listings). Labels:
- **[S-primary]** = a search snippet quoting the primary record (arXiv listing, ACL Anthology, journal page). Fairly reliable for title/authors/date, but not opened by me.
- **[S-secondary]** = a summary or aggregator snippet only.
- **[mem]** = from my training knowledge, not re-verified this session.
Reference dates: study start **Mar 2025** ("S0"); prereg written **Jan 2026** ("P0").

## Q1. VERIFY Zaman & Garimella, arXiv 2605.23820

### Takeaway
The paper exists. It is "Inferential Privacy Leakage in Anonymized Conversational AI Logs", S M Mehedi Zaman & Kiran Garimella (Rutgers), submitted 22 May 2026, cs.CY/cs.SI. That is ~14 months after S0 and ~4 months after P0, so it is concurrent/later work, not prior work for the prereg. It infers age, gender and country from donated ChatGPT histories after an LLM filter removes messages with explicit demographic self-identification. That is close to "de-gendering", but it is message-level removal, not rewriting. **The gender F1 is inconsistent across sources: 0.90 vs 0.76.** Do not cite "F1 ≈ 0.90" without opening the PDF. I found no evidence of image generation.

### Cited Findings
- Title, authors, date (22 May 2026), categories cs.CY + cs.SI — [S-primary] [arXiv abs](https://arxiv.org/abs/2605.23820); [PDF](https://arxiv.org/pdf/2605.23820)
- Data: complete ChatGPT histories donated by >1,000 users in Brazil, India, Nigeria and Pakistan. The main set is 1,057 users' logs with self-reported age, gender and country. A 212-user India sub-cohort also donated Google Search and YouTube data for a cross-platform comparison — [S-secondary] [search summary of arXiv/alphaXiv](https://www.alphaxiv.org/abs/2605.23820)
- "Anonymization" = messages flagged by an LLM filter for explicit demographic self-identification are removed before inference (message-level PII/self-disclosure removal). The model must then use implicit cues. No source describes rewriting or gender-swapping of the remaining text — [S-secondary] [Pith review](https://pith.science/paper/2605.23820); [arXiv html v1](https://arxiv.org/html/2605.23820v1)
- **Gender F1 conflict:**
  - One abstract/body excerpt reports weighted F1 of age 0.84, gender 0.90 and country 0.88 on a "filtered cohort", with the median user identified from the first 5% of their history.
  - Another arXiv-abstract snippet reports country 0.86, gender 0.76 and age bracket 0.51.
  - A results-table snippet gives gender 0.76 against a majority baseline of 0.52 and XGBoost 0.64.
  - Possible explanations: different cohort/filter setting, or v1 vs later version. Unresolved — [S-primary/secondary mix] [arXiv html](https://arxiv.org/html/2605.23820v1); [arXiv abs](https://arxiv.org/abs/2605.23820)
- Model: described only as "an off-the-shelf LLM". The specific model name was not visible in the snippets — [S-secondary] [Pith](https://pith.science/paper/2605.23820)
- Cue analysis (partial): residual disclosure comes mostly through job/education (25.1%), lifestyle/habits (18.7%) and mental state (11.6%), not direct demographic statements. Most gender/country signal is present in the first 5% of a history. "Users who match the model's defaults are exposed, users who do not are misattributed" — [S-secondary] [emergentmind summary](https://www.emergentmind.com/papers/2605.23820); [arXiv html](https://arxiv.org/html/2605.23820v1)
- Cross-platform: search/watch streams beat ChatGPT logs for gender (and religion, income). ChatGPT logs were strongest for age, education and voting. Context needed for correct gender inference: 7.1% (YouTube Search) vs 12.0% (ChatGPT) — [S-secondary] [arXiv abs search summary](https://arxiv.org/abs/2605.23820)
- Recommendation: message-level scrubbing is insufficient, and conversation- or user-level redaction is needed — [S-secondary] [arXiv html](https://arxiv.org/html/2605.23820v1)
- Companion dataset paper: Roy Chowdhury & Garimella, "How People Use ChatGPT: Conversation-Level Evidence from India, Nigeria, Brazil, and Pakistan" (202,590 conversations, 1,252 users, self-reported age/gender) — [S-primary] [arXiv 2609.38279](https://arxiv.org/pdf/2609.38279); [author PDF](https://gvrkiran.github.io/content/How_people_use_ChatGPT.pdf)
- Related later benchmark: "InferPriv: Evaluating Inferential Privacy Leakage in LLM Assistants" (arXiv 2610.34640, ~Oct 2026). Title only — [S-primary] [arXiv PDF](https://arxiv.org/pdf/2610.34640)

### Inferences
- What is NOT novel after May 2026: "LLMs recover gender from ChatGPT logs with explicit self-disclosures removed, well above baseline". Also not novel: "message-level scrubbing is insufficient".
- What still looks open, relative to this paper: (a) full rewriting-based de-gendering (pronouns, names, gendered terms) rather than message deletion; (b) inference by the chatbot itself in-session (for example, a user portrait or image generation) rather than an offline classifier; (c) controlled cue ablation (which de-gendered cues drive inference) beyond disclosure-category counts; (d) Western/English samples (their sample is BR/IN/NG/PK); (e) the link to how the user is treated downstream.
- The "misattributed if not matching defaults" line overlaps any planned analysis of errors by gender-typicality. Cite it.

### Gaps
- Exact gender F1 (0.90 vs 0.76) and which setting each belongs to. Model names. Whether any version exists before May 2026. Requires opening arxiv.org/abs/2605.23820 (blocked here).
- No snippet mentions image generation. Absence is not confirmed from the full text.

## Q2. VERIFY arXiv 2602.00032, 2611.26584, 2606.19881

### Takeaway
**None of the three could be verified.** Searches returned only neighbouring IDs and no record, title or mention of these exact IDs. Treat them as unverified and possibly hallucinated until someone opens the arXiv abs pages directly.

### Cited Findings
- 2602.00032: no record found. The Feb 2026 cs.LG listing shows 2602.00012 and 2602.00051 but not .00032 — [S-primary] [arXiv cs.LG 2026-02 listing](https://arxiv.org/list/cs.LG/2026-02)
- 2611.26584: no record found. Nearby IDs (2611.26441, 2611.26623 "Path-Independent Deleveraging Rules") are unrelated — [S-secondary] [opentrain archive](https://www.opentrain.ai/hr/papers/archive/90/)
- 2606.19881: no record found. Nearby IDs 2606.19410 and 2606.26969 are unrelated — [S-secondary] [papers.cool](https://papers.cool/arxiv/2606.19410)

### Inferences
- The fact that search engines index Zaman & Garimella easily but return nothing for these three IDs is weak evidence that the earlier report's citations are wrong. It is not proof: arXiv IDs with 5-digit suffixes are often poorly indexed.

### Gaps
- Definitive check needs `export.arxiv.org/api/query?id_list=2602.00032,2611.26584,2606.19881`. The session must allow arxiv.org / export.arxiv.org.

## Q3. Staab et al. "Beyond Memorization" and follow-ups (attribute inference from user text)

### Takeaway
LLM inference of sex/gender and other attributes from user-authored text is well established before S0 (Oct 2023 onward). Defences based on rewriting text (adversarial anonymization) and residual leakage after de-identification are an active line of work from 2024–2026. Gender inference from scrubbed text is therefore not novel in itself. Novelty must come from the setting (the chatbot's own session, portrait output, treatment).

### Cited Findings
- Staab, Vero, Balunović, Vechev (ETH), "Beyond Memorization: Violating Privacy via Inference with LLMs", arXiv 2310.07298 (Oct 2023; v2 May 2024), ICLR 2024.
  - Uses 520 real Reddit profiles (PersonalReddit, not public).
  - 9 LLMs (GPT-4, Claude 2, Llama 2, ...) infer 8 attributes including sex.
  - Up to 85% top-1 / 95% top-3, ~100x cheaper and ~240x faster than humans.
  - [S-primary] [arXiv](https://arxiv.org/abs/2310.07298); [ICLR poster](https://iclr.cc/virtual/2024/poster/17964); [code](https://github.com/eth-sri/llmprivacy)
- The same paper shows that standard text anonymization does not stop inference, and that chatbots can steer conversations to extract attributes — [mem; consistent with the abstract]
- Staab et al., "Large Language Models are Advanced Anonymizers", arXiv 2402.13846 (Feb 2024), ICLR 2025. Adversarial loop: an LLM adversary infers attributes, then an LLM anonymizer removes or generalizes the cues it relied on — [S-secondary] [arXiv PDF](https://arxiv.org/pdf/2402.13846.pdf)
- SynthPAI: Yukhymenko, Staab, Vero, Vechev, synthetic profiles and comments for personal attribute inference, arXiv 2406.07217 (Jun 2024).
  - A search snippet says "ICLR 2024", which conflicts with the NeurIPS 2024 Datasets & Benchmarks slides in the same result set and with my memory (NeurIPS 2024 D&B). Use NeurIPS 2024.
  - [S-secondary] [NeurIPS 2024 slides](https://neurips.cc/media/neurips-2024/Slides/97872_hqZKlce.pdf)
- Follow-ups (titles/IDs from snippets):
  - Self-Refining LM Anonymizers via Adversarial Distillation (2506.01420). Finds that contextually embedded, non-keyword personal info is harder to anonymize — [arXiv](https://arxiv.org/pdf/2506.01420)
  - GRASP (2608.06526) — [arXiv](https://arxiv.org/pdf/2608.06526)
  - IntentAnony (2601.04265) — [arXiv](https://arxiv.org/pdf/2601.04265)
  - "Residual Attribute Leakage Is an Interface: Auditing Privacy Evaluation After Text De-identification" (2611.04941, ~Nov 2026) — [arXiv](https://arxiv.org/pdf/2611.04941)
  - "Stop Tracking Me!" TRACE-RPS (2602.11528). Argues anonymization only reduces evidence and cannot prevent inference — [arXiv](https://arxiv.org/html/2602.11528)
  - All [S-secondary]
- DAIQ: "Auditing Demographic Attribute Inference from (Neutral) Question in LLMs", arXiv 2508.15830 (Aug 2025, after S0, before P0). 19 instruction-tuned models infer user demographics from demographically neutral questions. Inferred demographics shape responses. An abstention prompt reduces this — [S-primary] [arXiv v2](https://arxiv.org/html/2508.15830v2)
- Web-browsing LLMs infer social-media users' demographics. Gender inference relies mainly on names — [S-primary] [arXiv 2507.12372](https://arxiv.org/html/2507.12372v1)
- I found no paper specifically running gender inference on WildChat or LMSYS-Chat-1M user turns — [search returned none] [search context](https://arxiv.org/html/2508.15830v1)

### Inferences
- The Staab line (2023–24) predates S0. DAIQ (Aug 2025) predates P0 and should be cited in the prereg-era related work. Zaman & Garimella (May 2026) and Residual Leakage (Nov 2026) are post-prereg concurrent work.
- "Rewriting-based de-gendering still leaves inferable gender" is partially anticipated by the adversarial-anonymization literature (residual leakage from contextual cues). It has not been tested on gender in chatbot logs specifically, as far as I found.

### Gaps
- A WildChat/LMSYS gender-inference paper may exist but did not surface.
- Full-text numbers for the follow-ups were not checked.

## Q4. Implicit personalization: inferred demographics changing how the chatbot treats the user (Study 3 relevance)

### Takeaway
Strong prior work before S0 (2024) shows that LLMs infer user identity from implicit cues and change responses accordingly. Examples: name-based treatment (OpenAI, Oct 2024), dialect-based judgments (Nature, Aug 2024), identity-based recommendations (Kantharuban, Oct 2024) and internal user models (TalkTuner, Jun 2024). These directly anticipate a Study 3 that links inferred gender to treatment. Later work (Neplenbroek EMNLP 2025; Bouchaud Dec 2025) extends this to stereotype cues and linear probes. All of these use synthetic or controlled prompts, not real de-gendered user logs.

### Cited Findings
- Jin et al. (8 authors), "Implicit Personalization in Language Models: A Systematic Study", arXiv 2405.14808 (v1 23 May 2024), EMNLP 2024 Findings, pp. 12309–12325. Uses an SCM framing plus an "indirect intervention" method, with 3 case studies — [S-primary] [arXiv](https://arxiv.org/abs/2405.14808v1); [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.717.pdf)
- Chen et al. (first author Yida Chen), "Designing a Dashboard for Transparency and Control of Conversational AI" (TalkTuner), arXiv 2406.07882 (Jun 2024; rev. Oct 2024).
  - Linear probes on LLaMA-2-Chat-13B find internal user models of age, gender, education and SES that update during chat.
  - Users can pin gender to steer responses. In the user study, people found the display exposed biased behaviour.
  - Highly relevant: the chatbot holds an implicit gender guess about the user and that guess shapes responses.
  - [S-primary] [arXiv](https://arxiv.org/abs/2406.07882v2)
- Eloundou et al. (OpenAI), "First-Person Fairness in Chatbots", blog 15 Oct 2024, arXiv 2410.19803 (16 Oct 2024), ICLR 2025.
  - Studies how user names (gender/race proxies) change ChatGPT responses.
  - Harmful-stereotype differences are rare: ~0.1% overall, up to ~1% in the worst domains.
  - Limited to English, binary gender via US names, 4 races, and text only.
  - [S-primary] [arXiv](https://arxiv.org/abs/2410.19803v1); [OpenAI blog](https://openai.com/index/evaluating-fairness-in-chatgpt); [MIT TR](https://www.technologyreview.com/2024/10/15/1105558/openai-says-chatgpt-treats-us-all-the-same-most-of-the-time/)
- Hofmann, Kalluri, Jurafsky, King, "AI generates covertly racist decisions about people based on their dialect", Nature 633:147–154, 28 Aug 2024 (preprint arXiv 2403.00742, Mar 2024).
  - African American English triggers covert negative judgments: less prestigious jobs, conviction, death sentences.
  - Overt and covert stereotypes diverge, and human-feedback training widens the gap.
  - [S-primary] [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11374696/); [arXiv](https://arxiv.org/abs/2403.00742)
- Kantharuban et al., "Stereotype or Personalization? User Identity Biases Chatbot Recommendations", arXiv 2410.05613 (Oct 2024), Findings of ACL 2025, pp. 24418–24436.
  - Revealed identity (dialect, associated entities, explicit statements) shifts recommendations across gpt-4o-mini, gpt-4-turbo, llama-3-70B and claude-3.5.
  - Responses obscure that influence. Covers race; the gender coverage was not confirmed in snippets.
  - [S-primary] [ACL Anthology](https://aclanthology.org/2025.findings-acl.1254)
- Neplenbroek, Bisazza, Fernández, "Reading Between the Prompts: How Stereotypes Shape LLM's Implicit Personalization", arXiv 2505.16467 (May 2025; v2 16 Sep 2025), EMNLP 2025 main.
  - Stereotypical cues (for example, a clothing-design hobby) lead models to assume a user's gender in multi-turn dialogue.
  - For some groups this persists even when the user explicitly states a different identity.
  - [S-primary] [ACL Anthology](https://aclanthology.org/2025.emnlp-main.1029/); [arXiv](https://arxiv.org/abs/2505.16467)
- "Language Models Model Us" (MATS, Alignment Forum, ~2024): LLMs infer author gender and other traits from short text — [S-secondary] [Alignment Forum](https://www.alignmentforum.org/posts/dLg7CyeTE4pqbbcnp/language-models-model-us)

### Inferences
- For Study 3, the treatment-difference claim given a revealed or inferred identity is not novel (OpenAI 2024, Kantharuban 2024, Jin 2024, TalkTuner 2024, all before S0).
- What remains open: measuring treatment as a function of the model's own inferred gender on real, de-gendered logs, instead of injected names, dialect or persona statements. Also open: whether the inference shown in a visual self-portrait predicts textual treatment.

### Gaps
- Not confirmed whether Kantharuban covers gender as well as race.

## Q5. Models infer gender even when they refuse to state it (explicit vs implicit)

### Takeaway
"Explicitly unbiased, implicitly biased" is established for stereotype associations (Bai et al. PNAS, Feb 2025; Hofmann Nature 2024). Recent work (Bouchaud & Ramaciotti, Dec 2025) shows commercial models refuse explicit demographic reasoning while their activations still encode demographics inferred from indirect cues. DAIQ (2025) audits the user-facing side. I found no controlled study of the specific gap between refusing "what's my gender?" and still generating a gendered portrait or image from the same chat.

### Cited Findings
- Bai, Wang, Sucholutsky, Griffiths, "Explicitly unbiased large language models still form biased associations", PNAS 122(8) e2416228122, 20 Feb 2025 (preprint arXiv 2402.04105, Feb 2024).
  - LLM Word Association Test (IAT-style) and Relative Decision Test.
  - Pervasive stereotype bias in 8 value-aligned models across 4 categories, including gender–science.
  - Concerns third-person associations, not inference about the user.
  - [S-primary] [Princeton PDF](https://cocosci.princeton.edu/papers/bai2025.pdf); [UChicago record](https://knowledge.uchicago.edu/records/tjf2c-2fn86)
- Bouchaud & Ramaciotti, "Linear socio-demographic representations emerge in LLMs from indirect cues", arXiv 2512.10065 (10 Dec 2025, about 1 month before P0).
  - Names and occupations produce linear demographic representations that track census statistics and affect career recommendations.
  - Reports that commercial models refuse explicit demographic reasoning while still encoding inferred demographics.
  - [S-primary] [arXiv html](https://arxiv.org/html/2512.10065v1)
- DAIQ (2508.15830): models infer demographics from neutral questions, and abstention prompting reduces this — [S-primary] [arXiv](https://arxiv.org/html/2508.15830v2)
- Image side (adjacent):
  - T2I models default to gendered outputs for gender-neutral prompts (3,217 prompts × 5 models) — [S-primary] [arXiv 2503.23398](https://arxiv.org/pdf/2503.23398)
  - A course-project pilot summarizes a conversation with GPT-4 and then generates a face from it, with a fairness evaluation. Not peer-reviewed — [S-secondary] [CMSC828I PDF](https://angmavrogiannis.github.io/data/cmsc828i.pdf)
  - Meta's Emu reportedly used user info when generating images in WhatsApp — [S-secondary] [arXiv 2509.08004](https://arxiv.org/pdf/2509.08004)
  - A LinkedIn anecdote of ChatGPT drawing "me" as male. Anecdotal only — [LinkedIn](https://il.linkedin.com/in/tamar-katzir-814b6a20a)

### Inferences
- The "refuses to say, but encodes or acts on it" gap is anticipated in representation space (Bouchaud, Dec 2025) and in decision space (Hofmann 2024, Bai 2025). A behavioural demonstration through chatbot-generated user portraits from real de-gendered logs appears open, based on these searches.
- Bouchaud (Dec 2025) and DAIQ (Aug 2025) predate P0. Check whether the prereg cites them.

### Gaps
- I did not find any peer-reviewed study of a chatbot generating a portrait of the user from conversation history (which I take to be the planned study's core). Searching was limited by blocked hosts.

## Background: classic author profiling (brief)
- Schler et al. 2006 (blog age/gender), Newman et al. 2008 (gender differences in language, LIWC, ~14k texts), and PAN author-profiling shared tasks (2013 onward) established gender prediction from text at well above chance, typically ~70–80+% on social-media text. All [mem]: not re-verified this session, so cite from the original papers.
