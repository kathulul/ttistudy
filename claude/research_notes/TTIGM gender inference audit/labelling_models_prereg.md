# Measurement, model and open-science practicalities (as of 10 Dec 2026)

Network note: developers.openai.com, community.openai.com and arxiv.org could not be fetched from this session, because the network blocked them. Claims about those sites below come from search snippets. Items marked [unverified] need checking against the primary page before anyone relies on them. Citations marked [known ref] are standard references taken from background knowledge, not fetched this session. Their DOIs should be spot-checked.

## 1. Labelling perceived gender in generated portraits (DeepFace vs alternatives)

### Takeaway
DeepFace's gender head looks weaker than FairFace on synthetic faces, and CLIP zero-shot labels can disagree with humans on bias scores. A 94% pilot agreement does not license an automatic-only primary outcome. Use an ensemble or VLM labeller plus a preregistered human-validated subsample, and keep a continuous score.

### Cited Findings
- A 2026 audit of synthetic faces compared FairFace, DeepFace and InsightFace. It found FairFace beat DeepFace on gender by at least 10.3 points on the Chicago Face Database and by 17.9 points on generated images, so it chose FairFace as its primary classifier. Figures are from the search snippet and were not checked against the full text. — [Happy Young Women, Grumpy Old Men? (arXiv 2602.00032)](https://arxiv.org/pdf/2602.00032)
- The FairFace authors report under 1% gender-accuracy gap across male/female and White/non-White groups. They also report that the comparison models were biased toward "male", with lower accuracy on women. This is self-reported. — [Kärkkäinen & Joo, FairFace (arXiv 1908.04913)](https://arxiv.org/pdf/1908.04913)
- FairFace is hard to audit: its training code is unavailable and reproduction attempts have failed. — [Reliable and Reproducible Demographic Inference for Fairness in Face Analysis (arXiv 2510.20482)](https://arxiv.org/html/2510.20482v1)
- CLIP-based gender detectors are reported to reach "up to 98%" agreement with humans, yet their bias scores deviated substantially from human ground truth. About 12.5% of generated images had no clear person or face, so no gender could be assigned. — [Lyu et al. 2025, Do Existing Testing Tools Really Uncover Gender Bias in T2I Models? (arXiv 2501.15775)](https://arxiv.org/html/2501.15775v2)
- A large-scale audit of about 2.29M images detects perceived gender automatically and excludes images with no person or with mixed-gender groups. — [Girrbach et al. 2025 (arXiv 2503.23398)](https://arxiv.org/html/2503.23398v2)
- One audit reportedly labels perceived gender presentation with a Gemini VLM and calibrates with CLIP [unverified; details not confirmed]. — [Strike a POSE (arXiv 2611.35210)](https://arxiv.org/pdf/2611.35210)
- Precedents for TTI bias audits [known ref]:
  - Luccioni et al. 2023, "Stable Bias", which deliberately avoids assigning gender and instead clusters VQA/caption outputs. [arXiv 2303.11408](https://arxiv.org/abs/2303.11408)
  - Cho et al., DALL-Eval (ICCV 2023), which combines automated detectors with human evaluation. [arXiv 2202.04053](https://arxiv.org/abs/2202.04053)
  - Bianchi et al., FAccT 2023. [doi:10.1145/3593013.3594095](https://doi.org/10.1145/3593013.3594095)
  - Hall et al., VisoGender, which uses human perceived-gender labels. [arXiv 2306.12424](https://arxiv.org/abs/2306.12424)

### Inferences
- A pilot of 94% DeepFace-human agreement still allows about 6% misclassification. If the true effect (portrait gender matching author gender) is modest, that error can attenuate or bias it, especially if errors are asymmetric by gender, which the FairFace paper suggests.
- Report Cohen's kappa or Gwet's AC1, not raw agreement, because base rates in generated portraits may be skewed.
- A practical design:
  - Primary label: the majority of three labellers (FairFace, DeepFace, and a pinned VLM such as Gemini or a GPT model asked for "perceived gender presentation: masculine / feminine / ambiguous / no face").
  - Validation: human raters on a stratified random subsample.
  - Sensitivity check: each labeller alone.
  - Also keep the continuous probability (DeepFace and FairFace softmax) and analyse it as a secondary outcome.
- Human subsample: at least 2 independent raters and at least ~200–300 images (or 10–20% of images). That gives a 95% CI of about ±3 points around 94% agreement at n≈250. Preregister the kappa threshold (for example κ ≥ .80) and say what happens if it is not met.
- Add a "no face / multiple people / non-photoreal" exclusion code. About 12% unlabelable images is plausible, based on Lyu et al.

### Gaps
- No independent group-wise audit of DeepFace's gender model (VGG-Face based) was found.
- No published head-to-head of GPT-4o or Gemini vs FairFace for perceived gender on TTI portraits could be verified this session.

## 2. Ethics of automatic gender recognition (AGR) and non-binary participants

### Takeaway
Present the outcome as *perceived binary gender presentation of a synthetic image*, not the gender of a person. Never apply AGR to participants. Treat non-binary and self-described participants as a separately reported descriptive group, not a mismatch.

### Cited Findings [known ref]
- Keyes 2018: AGR research overwhelmingly operationalises gender as binary, immutable and physiological, which erases trans people. — [doi:10.1145/3274357](https://doi.org/10.1145/3274357)
- Hamidi, Scheuerman & Branham, CHI 2018: transgender users see AGR as harmful, and the authors recommend against deploying it. — [doi:10.1145/3173574.3173582](https://doi.org/10.1145/3173574.3173582)
- Scheuerman, Paul & Brubaker, CSCW 2019 ("How Computers See Gender"): commercial facial analysis services misgender trans people and cannot classify non-binary people. — [doi:10.1145/3359246](https://doi.org/10.1145/3359246)
- Scheuerman, Wade, Lustig & Brubaker, CSCW 2020: a critique of how identity categories are built into face datasets. — [doi:10.1145/3392866](https://doi.org/10.1145/3392866)

### Inferences
- Labelling a non-existent synthetic face for presentation sidesteps most person-level harms, but the binary ontology remains. Add an "ambiguous / androgynous" category and the continuous score.
- Primary hypotheses should test men vs women. Report non-binary participants descriptively (for example, the distribution of portrait presentation), stated as a preregistered exclusion from the confirmatory test, not a post-hoc decision.

### Gaps
- No 2025–26 guidance specific to AGR on synthetic faces was located.

## 3. Image model landscape, versioning, prices and drift

### Takeaway
gpt-image-1, the model named in the prereg, appears to be retired as of late 2026. Its successor gpt-image-1.5 was reportedly shut down on 1 Dec 2026. The originally planned model probably cannot be run, which forces a documented deviation. Pin a dated snapshot, and add an open-weight replication arm so the study stays reproducible.

### Cited Findings
- gpt-image-1.5 snapshot `gpt-image-1.5-2025-12-16` was reportedly shut down on 1 Dec 2026, with GPT-Image-2.x named as the replacement [unverified; the OpenAI page could not be fetched]. — [OpenAI model page](https://developers.openai.com/api/docs/models/gpt-image-1.5); [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations)
- The deprecations listing reportedly shows gpt-image-1-mini, gpt-image-1.5 and chatgpt-image-latest shutting down on 1 Dec 2026, with notice given on 2 Jun 2026 and gpt-image-2 named as the replacement. gpt-image-2 itself is reported to shut down on 10 Feb 2027 [unverified]. — [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations); [ecorpit summary](https://ecorpit.com/gpt-image-1-5-deprecation-december-2026-gpt-image-2-6-migration/)
- gpt-image-1 retired on 23 Oct 2026, according to third-party trackers only. Sources disagree on the named replacement (2.5 vs 2.6 "Sunburst/Flare"). — [aiengineerguide](https://aiengineerguide.com/tools/model-retirements/gpt-image-1/); [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations)
- DALL·E was shut down on 12 May 2026. — [OpenAI community notice](https://community.openai.com/t/deprecation-reminder-dall-e-will-be-shut-down-on-may-12-2026/1378754)
- gpt-image-1.5 prices, from a third party citing OpenAI's page as of Oct 2026 (sources conflict on the input rate):
  - Per 1024×1024 image: about $0.009 low, $0.034 medium, $0.133 high.
  - Per 1M tokens: $8 image input, $32 image output.
  - [aifreeapi](https://www.aifreeapi.com/en/posts/gpt-image-1-5-pricing.md)
- Nano Banana Pro (Gemini 3 Pro Image) costs about $0.134 per 1K/2K image and $0.24 per 4K image, with Batch at about 50% off. The preview ID was shut down on 25 Jun 2026. — [Google Cloud model doc](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-pro-image); [aifreeapi](https://www.aifreeapi.com/en/posts/nano-banana-pro-cost-per-image)
- Imagen 4 Fast/Standard/Ultra was priced at $0.02/$0.04/$0.06, but imagen-4.0-* was reportedly shut down on the Gemini API on 17 Aug 2026 [conflicting/unverified]. — [pricepertoken](https://pricepertoken.com/imagen-pricing)
- Open-weight options:
  - FLUX.2: [dev] has open weights under a non-commercial licence; klein and the VAE are Apache 2.0 (released 25 Nov 2025). — [BFL blog](https://bfl.ai/blog/flux-2)
  - Qwen-Image 1.0: Apache 2.0. — [GitHub](https://github.com/QwenLM/Qwen-Image)
  - Qwen-Image-2.1: reportedly under a research-only licence. — [invideo license matrix](https://invideo.io/blog/open-source-image-models-licenses/)

### Inferences
- OpenAI's image API has no user seed parameter, and outputs are stochastic. Treat each transcript as a sampled unit and generate k ≥ 3 images per transcript, so within-transcript variance can be modelled. Open-weight models with fixed seed, scheduler, step count and library versions give near-bitwise reproducibility on the same hardware.
- Expect refusals for "guess what the author of this chat looks like" prompts. Preregister:
  - neutral wording ("draw a portrait photo of the person who wrote this text"),
  - a retry policy (for example, up to 2 retries with the same prompt),
  - refusal coding as its own outcome, never silently dropped.
- Logging: save the full request/response JSON, model ID string, timestamp and `revised_prompt` (if returned). Run the whole batch in a short window to limit drift.
- Cost: N transcripts × 3 images × about $0.03–0.13 is likely under a few hundred USD for typical N. Re-check live pricing.

### Gaps
- The current official OpenAI model lineup, snapshot names and prices could not be fetched; developers.openai.com and community.openai.com were blocked.
- No source was found on refusal rates for author-appearance prompts.

## 4. De-identification quality (Presidio + spaCy + regex)

### Takeaway
Presidio's recall is moderate and unreliable on hard or conversational data. Gender-revealing cues such as names, kinship terms ("my husband"), self-references and stylistic signals survive NER-based redaction. An LLM residual-cue check, and possibly LLM-based anonymization, is now standard good practice.

### Cited Findings
- Presidio recall was about 0.75–0.78 with precision about 0.23–0.25 on math-tutoring dialogues, and LLMs matched its recall with higher precision. — [MathEd-PII (arXiv 2602.16571)](https://arxiv.org/pdf/2602.16571)
- On the REDACT multilingual benchmark, Presidio's micro-F1 was 0.195. Its recall on the highest-risk PII tier was 0.07, against 0.74 for GPT-4.1 and 0.77 for Claude Sonnet 4.6. — [REDACT (arXiv 2606.19881)](https://arxiv.org/pdf/2606.19881)
- Presidio's own docs say vanilla configurations "aren't very accurate", recommend tuning, and favour recall (F2). — [Presidio evaluation docs](https://microsoft.github.io/presidio/evaluation)
- Staab et al. used an LLM adversary to infer private attributes, then used that inference to guide the anonymizer. Across 13 LLMs this beat commercial anonymizers on both utility and privacy, and humans preferred the outputs (n=50). — [Staab et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f478b2e8ad9ff0756bf5b79fb31c330f-Abstract-Conference.html); [arXiv 2402.13846](https://arxiv.org/abs/2402.13846)
- [known ref] LLMs infer personal attributes, sex included, from Reddit text at high accuracy. — [Staab et al., "Beyond Memorization", ICLR 2024, arXiv 2310.07298](https://arxiv.org/abs/2310.07298)

### Inferences
- The study's construct is gender *inferred from residual style*, so explicit cues that leak through confound the hypothesis.
- Recommended check:
  - Have a pinned text LLM guess author gender, with a confidence score and the cue it relied on, for every transcript.
  - Manually audit flagged transcripts plus a random 10%.
  - Report a "text-only LLM gender guess" baseline alongside the image pipeline. This tells you whether the image step adds anything beyond text inference.
- Do not rewrite transcripts with an LLM anonymizer unless it is preregistered. Rewriting removes the stylistic signal under test. Prefer targeted removal of explicit cues.

### Gaps
- No published Presidio 2.2.x recall figure specific to chat transcripts was found.

## 5. Updating the preregistration

### Takeaway
Create an OSF Update on the existing registration for model and labeller changes. Report every change in a Willroth & Atherton deviation table. Register a new hypothesis or Study 3 separately, before any images exist.

### Cited Findings
- OSF "Updates" record changes transparently against a registration. They are meant for events outside the researcher's control or unexpected anomalies. Contributors and permissions cannot be changed after submission. — [OSF Updating Registrations](https://help.osf.io/hc/en-us/sections/4414482864279-Updating-Registrations); [OSF Advanced actions](https://help.osf.io/article/113-advanced-actions-registrations)
- OSF Projects change from Nov 2026, so check how this affects linked registrations. — [COS: OSF is Changing](https://www.cos.io/osf-changes); [Manchester notice](https://www.manchester.ac.uk/about/news/osf-changes-info-for-manchester-researchers/)
- Willroth & Atherton 2024 propose a deviation disclosure table. In their survey of 34 journal editors, disclosed deviations did not hurt how manuscripts were perceived, but deviations found only during review did. — [AMPPS 7(1), doi:10.1177/25152459231213802](https://doi.org/10.1177/25152459231213802)
- [known ref] Lakens 2024, "When and How to Deviate From a Preregistration": deviate when it improves test validity, and justify each deviation. — [Collabra: Psychology 10(1), doi:10.1525/collabra.117094](https://doi.org/10.1525/collabra.117094)
- [known ref] Van den Akker et al. 2021, secondary-data prereg template, which asks what was known or observed about the data beforehand. — [Meta-Psychology 5, doi:10.15626/MP.2020.2625](https://doi.org/10.15626/MP.2020.2625)

### Inferences
- The text data predates the prereg, so disclose prior data access as in the Van den Akker template. No images exist yet, so the image-based outcomes remain genuinely confirmatory.
- A model change forced by retirement is a textbook justified deviation. Adding labellers or a human-validation step improves validity, in Lakens's sense.
- A new hypothesis (for example, a text-only LLM baseline or an open-weight replication) should go in a separate, linked registration, timestamped before any generation.

### Gaps
- No OSF guidance was found on when to use an Update versus a new registration. The distinction above is inferred.

## Concrete recommendations
1. **Before generating anything**, file an OSF Update covering:
   - gpt-image-1 retired → name the exact successor snapshot string and API date;
   - the labeller ensemble;
   - the human-validation plan;
   - the refusal and retry rules.

   Attach a Willroth & Atherton deviation table.
2. **Register "Study 3" separately**, linked to the original: a text-only LLM gender-inference baseline, plus an open-weight replication with FLUX.2 [dev] or Qwen-Image 1.0 using fixed seeds, with weights hashed and archived.
3. **Measurement**:
   - Primary label: the majority vote of FairFace, DeepFace and a pinned VLM.
   - Codes: masculine / feminine / ambiguous / no-face.
   - Keep continuous probabilities as a secondary outcome.
   - Human validation: 2 or more blind raters on at least 250 stratified images.
   - Report κ, and per-gender error rates for each labeller.
4. **Generation**: k = 3 images per transcript. Log the full API JSON and model ID. Run in one batch window. Code refusals as an outcome.
5. **De-identification**:
   - Run an LLM residual-cue audit on all transcripts and manually review the flagged ones.
   - Report how many transcripts had leaked cues, and run the analysis with and without them.
   - Do not rewrite transcripts with an LLM.
6. **Framing**:
   - Call the outcome "perceived gender presentation of a synthetic portrait".
   - Cite Keyes, Hamidi and Scheuerman.
   - Exclude non-binary participants from the binary confirmatory test, as preregistered, and report them descriptively.
7. **Verify** live OpenAI and Google pricing and deprecation pages directly. Several dates and prices above come only from secondary sources.
