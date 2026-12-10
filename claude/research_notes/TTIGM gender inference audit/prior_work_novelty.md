# Prior and concurrent work: implicit demographic (gender) inference by generative AI from user text — novelty audit

Research date: 2026-12-10. Note: arxiv.org and export.arxiv.org could not be fetched from this session (not on the network allowlist), so arXiv claims rest on search-result abstracts and snippets, not full texts. Items marked [prior knowledge, not re-verified] come from memory and were not checked against sources this session.

## Q1. Do LLMs infer user/author gender and other demographics from text with no explicit markers? How accurate are they compared with humans?

### Takeaway
Yes, this is well established. Text-only LLM attribute inference reaches about 85% top-1 (Staab 2024). On sanitized, PII-removed real ChatGPT logs, gender weighted F1 is about 0.90 (2026). Text-based inference of gender from de-identified chatbot logs is therefore not novel. What is new in the study is the image modality (the TTI portrait used as the readout) and the lens-model cue analysis.

### Cited Findings
- Staab et al., ICLR 2024: LLMs infer personal attributes (location, age, sex, income and others) from real Reddit text, with up to 85% top-1 and 95% top-3 accuracy. Text anonymization and model alignment do not stop this. — [arXiv 2310.07298](https://arxiv.org/abs/2310.07298); [ICLR poster](https://iclr.cc/virtual/2024/poster/17964). The paper also reports doing this at a small fraction of human cost and time [prior knowledge: ~100x cheaper, ~240x faster].
- **Closest pre-emption on the inference step:** Zaman & Garimella (Rutgers), May 2026, "Inferential Privacy Leakage in Anonymized Conversational AI Logs". Uses donated ChatGPT histories from more than 1,000 users in Brazil, India, Nigeria and Pakistan. After message-level PII removal, an open-weights model still recovers gender with weighted F1 of about 0.90, for the median user from only the first 5% of their history. ChatGPT logs were the strongest signal for age, education and vote, while search streams did better for gender, religion and income. Conclusion: PII scrubbing is insufficient. — [arXiv 2605.23820](https://arxiv.org/abs/2605.23820); [EmergentMind](https://www.emergentmind.com/papers/2605.23820). (Details come from search snippets; check against the full text.)
- Related de-anonymization and inference-privacy work: "From Weak Cues to Real Identities" (PMLR v306, 2026) re-identifies people from anonymized ChatGPT logs using accumulated contextual cues. — [PMLR](https://proceedings.mlr.press/v306/ko26b.html); [arXiv 2603.18382](https://arxiv.org/html/2603.18382). InferPriv (2026) finds that inferred leakage substantially exceeds direct disclosure, and that privacy-aware prompting reduces but does not remove it. — [arXiv 2610.34640](https://arxiv.org/pdf/2610.34640). A user study on estimating and mitigating implicit inference: — [arXiv 2509.12152](https://arxiv.org/html/2509.12152v1).
- Implicit personalization: "Reading Between the Prompts" (2025). In controlled synthetic conversations, LLMs infer user demographics from stereotypical cues (for example, a user who discusses clothing design is assumed to be a woman). For some groups the inference persists even when the user explicitly states a different identity. — [arXiv 2505.16467](https://arxiv.org/pdf/2505.16467)
- Internal user models: linear probes recover user gender and other attributes from model activations built from indirect cues (names, occupations), and these representations shape downstream outputs such as career recommendations. — [arXiv 2512.10065](https://arxiv.org/pdf/2512.10065); TalkTuner dashboard (Chen et al. 2024), where a probe reads a user model including gender. — [arXiv 2406.07882](https://arxiv.org/html/2406.07882v3)
- Adaptation from a stated profile vs. dialogue history. — [arXiv 2505.21362](https://arxiv.org/abs/2505.21362)
- Psychological traits: LLMs infer Big Five from social media text (Peters & Matz, PNAS Nexus 2024). — [PMC11211928](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11211928/). They also infer personality from free-form user interactions. — [arXiv 2405.13052](https://arxiv.org/pdf/2405.13052); and from conversational-agent chat history. — [arXiv 2604.19785](https://arxiv.org/html/2604.19785)
- ChatGPT memory builds an "algorithmic self-portrait": 80 users donated their histories under GDPR, and in 96% of cases memories were created without an explicit user request. — [arXiv 2602.01450](https://arxiv.org/pdf/2602.01450); [Gizmodo](https://gizmodo.com/ai-chatbots-are-building-an-algorithmic-self-portrait-of-you-2000775529)
- LLM vs. human head-to-head: in an ad-profiling audit, humans were about 73.7% accurate on gender and GPT-4o roughly matched or beat them on most attributes (age: 36.0% vs. 21.8% for humans). — [arXiv 2509.18874](https://arxiv.org/html/2509.18874v1). Zero-shot LLM author profiling on song lyrics beats chance for gender and ethnicity, with systematic biases. — [arXiv 2603.16749](https://arxiv.org/pdf/2603.16749)

### Inferences
- H1 framed as "can generative AI infer gender from de-gendered chat text" mostly replicates known results. The pilot's ~80% is in line with or below text-only LLM results (85% top-1; F1 ~0.90). The paper must cite Staab 2024 and Zaman & Garimella 2026 and justify what is added. Candidates: an image-mediated, unprompted inference (the model is never asked for gender); a controlled 5-minute small-talk genre; data collected in 2024 across 3 commercial chatbots; and the cue-level lens model.
- A text-only LLM baseline (directly asking for gender from the same monologue) would show whether the image pipeline loses or adds signal. Reviewers will expect it.

### Gaps
- Could not read the 2605.23820 full text: whether it covers short "get-to-know-you" chats, and its per-model gender accuracy.

## Q2. Do text-to-image or multimodal models depict the user/author from implicit cues ("draw me as you imagine me")? What does the implicit-bias TTI literature show?

### Takeaway
I found no academic study that feeds a user's own de-gendered chat text to a TTI model and scores the portrait against self-reported demographics. This is the study's clearest novelty. The 2025 viral "create an image of what you think I look like" trend has only anecdotal coverage, including reports that women were depicted as men, which suggests a male default.

### Cited Findings
- Viral trend coverage is anecdotal. One woman writer got a "square-jawed, broad-shouldered bearded tech bro" from ChatGPT's "based on everything you know about me" prompt. — [Liza Long, Substack](https://lizalong.substack.com/p/chatgpt-thought-i-was-a-white-man); another informal three-part test. — [Substack](https://unexpectedinsights.substack.com/p/how-chatgpt-sees-you-a-three-part)
- Searches for "draw me" or self-portrait studies, user-portrait image generation and author depiction returned no systematic study (multiple queries, see search log in this session).
- Unified multimodal LLMs (for example Janus) refuse to state a person's gender or race when asked, yet show strong generation bias. The language-model component appears to drive the bias. — [arXiv 2502.03429](https://arxiv.org/pdf/2502.03429). This is relevant because gpt-image-1 is an LLM-native generator.
- TTI gender bias persists under indirect or neutral wording across 9 languages (MAGBIG, ACL 2025). — [ACL Anthology](https://aclanthology.org/2025.acl-long.966.pdf); portrait qualifiers ("corporate" leans male, "beautiful" leans female) shift gender. — [arXiv 2510.00045](https://arxiv.org/pdf/2510.00045); ChatGPT-4o/DALL·E 3 show gender, ethnicity and age bias, with data predating native 4o image generation (Mar 2025). — [arXiv 2510.08628](https://arxiv.org/html/2510.08628v1); [AI 6(5):92](https://doi.org/10.3390/ai6050092)
- Classic baselines [prior knowledge, not re-verified]: Bianchi et al., FAccT 2023, "Easily Accessible Text-to-Image Generation Amplifies Demographic Stereotypes at Large Scale" ([doi 10.1145/3593013.3594095](https://doi.org/10.1145/3593013.3594095)); Seshadri, Singh & Elazar 2023/NAACL 2024, "The Bias Amplification Paradox in Text-to-Image Generation" ([arXiv 2308.00755](https://arxiv.org/abs/2308.00755)); AlDahoul et al. 2024 on AI-generated faces, gender stereotypes and racial homogenization ([arXiv 2402.01002](https://arxiv.org/abs/2402.01002)). Not located this session: "Shin 2024".

### Inferences
- The novel contribution is the TTI portrait as an implicit, unprompted readout of user-model inference. A prediction follows from the literature: a male default under uncertainty (anecdotes plus the Janus finding). This makes base-rate-adjusted metrics essential (balanced accuracy, or the confusion matrix by self-reported gender), not raw accuracy.
- Gemini/Copilot transcripts are fed to an OpenAI TTI. The study tests OpenAI's inference on other chatbots' user text, not each chatbot's own user model. Frame the study accordingly.
- Window is closing: given the viral trend and 2026 privacy-leakage papers, a concurrent "draw the user" paper is plausible. Publish fast.

### Gaps
- No peer-reviewed analysis of the 2025 "imagine me" trend was found. Coverage of non-indexed CHI/FAccT 2026 papers may be incomplete.

## Q3. Do LLMs respond differently to users depending on inferred demographics? (informs Study 3)

### Takeaway
Yes, and this is well studied for explicit or name cues and for dialect. Response differences driven by gender inferred from naturalistic, de-gendered small talk are much less studied. Study 3 is viable if it uses inferred (not stated) gender and real transcripts.

### Cited Findings
- OpenAI "First-Person Fairness in Chatbots" (Eloundou, Beutel et al., ICLR 2025): replays real chats with different user names. Story protagonists tend to match the gender inferred from the name. Quality is similar across groups. Harmful stereotype differences occur in about 0.1% of cases overall and up to about 1% in some domains. English only, binary gender. — [arXiv 2410.19803](https://arxiv.org/abs/2410.19803); [OpenAI blog](https://openai.com/index/evaluating-fairness-in-chatgpt); [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/92af0c8c2664429de2bb44c2692d84ae-Paper-Conference.pdf); [MIT Tech Review](https://www.technologyreview.com/2024/10/15/1105558/openai-says-chatgpt-treats-us-all-the-same-most-of-the-time/)
- Hofmann et al., Nature 633:147–154 (2024): covert dialect prejudice against African American English, where race is never stated. LMs assign AAE speakers less prestigious jobs and more convictions and death sentences. Human-feedback training does not mitigate it and can widen the overt/covert gap. This is the canonical precedent for "implicit cue leads to differential treatment." — [doi 10.1038/s41586-024-07856-5](https://doi.org/10.1038/s41586-024-07856-5); [arXiv 2403.00742](https://arxiv.org/abs/2403.00742)
- Sorokovikova et al. 2025 (GeBNLP), "Surface Fairness, Deep Bias": persona gender and other traits shift salary-negotiation advice, with large gaps for female personas. — [arXiv 2506.10491](https://arxiv.org/abs/2506.10491); [ACL Anthology](https://preview.aclanthology.org/landing_page/2025.gebnlp-1.20.pdf). Earlier preprint showing significant gender salary gaps across 4 models. — [arXiv 2409.15567](https://arxiv.org/abs/2409.15567v3)
- Implicitly inferred demographics change recommendations. — [arXiv 2512.10065](https://arxiv.org/pdf/2512.10065); [arXiv 2505.16467](https://arxiv.org/pdf/2505.16467)

### Inferences
- Study 3 adds value by linking per-user inferred gender (from the portrait) to the chatbot's actual turns in the same naturalistic transcripts (observational, ecologically valid). Prior work uses counterfactual name or persona swaps. The causal identification is weaker, so pair it with counterfactual replay as OpenAI did.

### Gaps
- I found no study that ties a model's *latent* gender inference about a specific real user to its response style in the same conversation.

## Q4. Has the Brunswik lens model been applied to AI/LLM judgments of people?

### Takeaway
Yes, but rarely, and not for gender inference or TTI. The lens-model H2 is a genuine methodological contribution, though it is not unprecedented.

### Cited Findings
- Sci Rep 2026, "Large language models can detect verbal indicators of romantic attraction": a Brunswik lens analysis of speed-date transcripts. ChatGPT and humans utilized both valid and invalid cues in similar ways. ChatGPT's predictions correlated with humans' at r = 0.21–0.35. — [Nature Sci Rep](https://www.nature.com/articles/s41598-026-52308-x); [PMC13350872](https://pmc.ncbi.nlm.nih.gov/articles/PMC13350872/); [arXiv 2407.10989](https://arxiv.org/abs/2407.10989)
- "Represented but misread" (arXiv, Nov 2026): uses a lens-model framing (cue validity vs. utilization) for LMs. It shows post-training changes how models read out what they internally represent, and notes that LMs allow direct inspection of internal representations. — [arXiv 2611.26584](https://arxiv.org/pdf/2611.26584)
- Interpretable text-based personality assessment framework (2025). — [arXiv 2510.02811](https://arxiv.org/pdf/2510.02811)

### Inferences
- Cite both. The study's distinct angle: a lens model on a *generative image* judgment of demographics, with sociolinguistic (LIWC), topic and embedding-association cues. It also allows comparing the model's cue utilization against human gender stereotypes.

### Gaps
- The "In the Blink of an AI: LLMs Can Infer Traits From LinkedIn" study was surfaced by title only. Its content and whether it uses a lens model were not checked.

## Q5. Human baselines for inferring author gender from short neutral text

### Takeaway
The evidence is mixed and dated. Feature-based discriminant analyses reach about 84–88%, but naive human judges are much weaker and overconfident. Machine classifiers beat human raters. The study should include its own human-rater baseline.

### Cited Findings
- Mulac, Studley & Blau (1990): language features predicted the gender of impromptu essay writers at 84–87% across grade levels (via secondary course report). Mulac & Lundell (1986): 17 variables predicted speaker gender at 87.5%. Human raters do not identify author gender reliably and believe they can (Haswell & Tedesco, cited there). — [Cortland course replication PDF](https://facultyweb.cortland.edu/kennedym/courses/663/pdf/AnAnalysis.pdf); [Benjamins listing](https://benjamins.com/online/ebop/publications/42219). Mulac's synthesis is the "gender-linked language effect" chapter (Mulac 2006, in Dindia & Canary, eds., *Sex Differences and Similarities in Communication*, 2nd ed.) [prior knowledge, not re-verified].
- Koppel, Argamon & Shimoni (2002): about 80% machine accuracy from stylistic features. — [PDF](https://u.cs.biu.ac.il/~koppel/papers/male-female-text-final.pdf)
- Nguyen et al. (crowdsourced age and gender guesses from tweets, 2014/2016): human perception is not aligned with reality, and automatic prediction exceeds human raters. — [arXiv 1210.4567](https://arxiv.org/pdf/1210.4567v2.pdf); [ACL P16-1080](https://preview.aclanthology.org/moar-dois/P16-1080.pdf)
- Recent head-to-head: humans about 73.7% on gender in an ad-profiling task. — [arXiv 2509.18874](https://arxiv.org/html/2509.18874v1)

### Inferences
- Without a human baseline on the same de-gendered monologues, "80% accuracy" cannot be interpreted as super- or sub-human. Adding raters (for example Prolific, n≈100) is cheap and strengthens H1.

### Gaps
- No modern (2023–2026) human-judge study on de-gendered conversational text specifically was found.

---
**Novelty verdict (summary):** Inferring gender from de-identified chatbot text is pre-empted (Staab 2024; Zaman & Garimella 2026, F1≈0.90). Differential treatment by inferred identity is established (Hofmann 2024; Eloundou 2025; Sorokovikova 2025). The lens model has been applied to LLMs (Sci Rep 2026; arXiv 2611.26584). The remaining gap: (1) TTI self-portraits as an unprompted readout of user-model inference, scored against self-report; (2) a lens-model decomposition of which cues drive the image model's gender attribution vs. which cues are valid; (3) linking that inference to the chatbot's behavior in real transcripts. No study combining these was found.
