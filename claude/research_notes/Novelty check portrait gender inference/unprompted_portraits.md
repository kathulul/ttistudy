# Novelty check: unprompted user portraits from user text, and gender inference

**Verification status (read first).** arxiv.org, export.arxiv.org, api.semanticscholar.org and substack.com were all blocked by this session's network policy (DNS failure or proxy 403). So **no paper page or abstract was opened directly**. Every claim below is **SNIPPET-LEVEL**: it comes from WebSearch result summaries and titles, sometimes cross-checked across several aggregator listings. Dates come from arXiv IDs (YYMM), which give the month of the first version, or from snippets. Someone should open the arXiv pages before citing anything. Study-relevant cut points: **Mar 2025** (study start), **Jan 2026** (prereg), later.

Queries tried (WebSearch, standard and extended): "image generation infer user gender from chat history portrait study"; "ChatGPT image of me based on what you know trend analysis paper"; "LLM draw me user portrait from conversation history gender bias arXiv 2025"; "dialect prejudice text-to-image African American English"; "From job titles to jawlines context voids"; "text-to-image generate face of author from their writing gender inference"; "ChatGPT memory image of me users gender assumed wrong portrait"; "The Algorithmic Self-Portrait arXiv 2602.01450"; "generate an image of me ChatGPT trend gender race default"; "Speech2Face voice to face gender"; "multimodal model imagine the user appearance from text implicit gender"; "names in T2I prompts race gender faces"; "Stable Bias Luccioni"; "LLM visualize writer of text image infer author demographics"; "portrait of the user / image of the user generated from chat transcripts self-reported gender match above chance". Semantic Scholar and arXiv API queries were attempted but blocked.

## Q1. Has anyone studied an image or multimodal model depicting the USER/author from their writing or chat logs, scored against the person's real gender?

### Takeaway
I found **no paper or preprint (through Dec 2026)** that does the H1 design: a de-gendered user transcript goes in with "draw the person who wrote this", and the gender of the generated portrait is scored against the writer's self-reported gender with a chance baseline. The closest academic precedent is Memon et al. (Apr 2025), which turned CVs (text with no physical description) into ChatGPT/DALL-E headshots. It is a speculative-design probe of stereotyped "gap-filling", not a ground-truth accuracy test. The 2025–26 "ChatGPT, draw me / caricature of me" trend is covered only by journalism and blogs, not by systematic study.

### Cited Findings
- **Memon, De et al., "From job titles to jawlines: Using context voids to study generative AI systems", arXiv 2504.13947 (Apr 2025, just after study start in Mar 2025).** This is the closest prior work. It probes ChatGPT (GPT-4 + DALL-E) by turning CVs into headshots, where the input "contains no direct context regarding an individual's physical characteristics". The authors report that the system fills the void with "biased representations, potentially relying on stereotypical associations or blatant hallucinations". It is framed as speculative design or "design as inquiry". From the snippets, it does not appear to compare the images with the real person's gender. The snippet also notes it is "unclear whether the ChatGPT system actually feeds the same prompt internally to DALL-E". SNIPPET-LEVEL — [arXiv](https://arxiv.org/abs/2504.13947v1); [aitopics](https://aitopics.org/doc/arxivorg:604AD09F); [NSF PAR copy](https://par.nsf.gov//servlets/purl/10631352)
- **Charles Sturt University article: ChatGPT-4o writing DALL-E prompts.** It reports that ChatGPT-4o "will generate image prompts to be parsed to DALL-E that nominate or infer a gender", and that the inferred gender skews mostly male. This shows the LLM injecting gender into image prompts on its own. Date not confirmed; snippet only — [CSU PDF](https://researchoutput.csu.edu.au/ws/portalfiles/portal/604179690/604148714_Published_article.pdf)
- **"ChatGPT, draw me / caricature of me based on everything you know" trend (2025–2026).** Coverage is journalistic. Fast Company covers the prompt "Create a caricature of me and my job based on everything you know about me" and raises privacy concerns ([Fast Company](https://fastcompany.com/91487696/chatgpt-caricature-trend-tiktok-ai-generated-pictures)). TechRadar ran first-person tests ([TechRadar caricature](https://www.techradar.com/ai-platforms-assistants/chatgpt/i-tried-the-new-chatgpt-caricature-trend-and-was-shocked-how-well-the-ai-chatbot-knows-me)), and MakeUseOf did the same ([MakeUseOf](https://www.makeuseof.com/ask-chatgpt-to-create-image-of-me-from-memory/)). The fetch tool's summary of the snippets says the MakeUseOf writer got a man consistently "no matter how many times they asked". SNIPPET-LEVEL
- **Anecdotal misgendering blog posts.** "ChatGPT Thought I Was a White Man": a woman with a long chat history got "a square-jawed, broad-shouldered bearded tech bro" ([Substack](https://lizalong.substack.com/p/chatgpt-thought-i-was-a-white-man)). "How ChatGPT 'sees' you: A three-part experiment" ([Substack](https://unexpectedinsights.substack.com/p/how-chatgpt-sees-you-a-three-part)) could not be fetched because the host was blocked. These are N=1 blog reports, not research.
- **"Who sees ChatGPT as what" — ChatGPT self-portraits.** *AI & Society* (Springer, DOI 10.1007/s00146-024-02108-6, 2024) studied ChatGPT drawing *itself* (50 images, 2 accounts): anthropomorphism, futurism and (social) intelligence themes. This is about the AI's self-image, not the user's — [Springer](https://link.springer.com/article/10.1007/s00146-024-02108-6)
- **Nearest text-only analogues (the model infers user gender from conversation, but no image).**
  - Chen et al., TalkTuner dashboard, arXiv 2406.07882 (Jun 2024). A probe of the chatbot's internal user model found attribute accuracy of about 78% across age, gender and education after 6 turns. Accuracy was higher for men than for women — [arXiv](https://arxiv.org/html/2406.07882v1)
  - "Reading Between the Prompts: How Stereotypes Shape LLM's Implicit Personalization", arXiv 2505.16467 (May 2025). The LLM's latent model of the user's gender shifts with stereotyped conversational cues; for example, a man who talks about stereotypically female hobbies gets inferred as a woman — [arXiv](https://arxiv.org/pdf/2505.16467)
  - "What Do LLMs Associate with Your Name?", arXiv 2602.17483 (Feb 2026). GPT-4o's generated sex/gender matched participants' self-identification about 94% of the time, from **names**, not chat — [arXiv](https://arxiv.org/html/2602.17483v1)
  - "Demographic Inference from Social Media Data with Multimodal Foundation Models", arXiv 2512.03064 (Dec 2025). GPT-5 inferred gender from X profiles at about 94% accuracy from text alone and about 98% with images. This is classification, not generation — [arXiv](https://arxiv.org/pdf/2512.03064)
  - "How Humans and LLMs Read Gender into 'Gender-Neutral' Physical Descriptions", arXiv 2609.16366 (Sep 2026), and "A Cracked Mirror: How People Perceive Gender Performance by LLMs", arXiv 2611.06393 (Nov 2026). These are adjacent and title-only; I did not check their content — [arXiv 2609.16366](https://arxiv.org/html/2609.16366v1); [arXiv 2611.06393](https://arxiv.org/pdf/2611.06393)

### Inferences
- The specific contribution of H1 still looks novel as of Dec 2026, as far as these searches reach. That contribution has four parts: (a) the writer's own conversational text, (b) de-gendered, (c) a generic "draw the writer" instruction, and (d) portrait gender scored against self-report with a chance baseline. Memon et al. 2025 is the paper reviewers will cite as closest. It predates the Jan 2026 prereg but not the Mar 2025 study start, and it should be cited and set apart from H1: it has no accuracy-vs-ground-truth framing and works from CVs rather than chat.
- Text-only work (TalkTuner 2024, Reading Between the Prompts 2025, social-media demographic inference 2025) already shows that LLMs infer user gender from conversation or text well above chance. H1's novelty is the **image-generation channel** and an **unprompted** depiction, not text-based gender inference as such.
- The anecdotes point to a male default when cues are weak. That suggests H1 accuracy may differ by gender (higher hit rate for men), so per-gender sensitivity should be analysed, not just overall accuracy. This is an inference, not an established finding.

### Gaps
- I could not open any arXiv or Semantic Scholar page because of network blocks. Dates and content are snippet-level. Two things need checking: whether Memon et al. compared images with real CV owners' gender, and the full author list.
- Google Scholar, OpenReview, CHI/FAccT/AIES 2026 proceedings and ACL Anthology were not searched directly. A workshop paper or non-indexed preprint could have been missed.

## Q2. Author-portrait / text-to-face / voice-to-face precedents

### Takeaway
The conceptual precedent is Speech2Face (Oh et al., CVPR 2019): faces reconstructed from voice capture gender, age and ethnicity. I found no "author portrait from writing style" generation work. Text-to-face research generates faces from explicit descriptive captions, not from text the author wrote.

### Cited Findings
- **Oh et al., "Speech2Face: Learning the Face Behind a Voice", CVPR 2019 (arXiv 1905.09773, May 2019).** Trained on internet videos. Its reconstructions capture age, gender and ethnicity but cannot recover identity. Press coverage noted that it associated low pitch with male faces and high pitch with female faces — [CVF PDF](https://openaccess.thecvf.com/content_CVPR_2019/papers/Oh_Speech2Face_Learning_the_Face_Behind_a_Voice_CVPR_2019_paper.pdf); [Fast Company](https://www.fastcompany.com/90357561/this-ai-guesses-human-faces-based-only-on-their-voices); also "Reconstructing faces from voices" (Wen et al., NeurIPS 2019, arXiv 1905.10604) — [ar5iv](https://ar5iv.labs.arxiv.org/html/1905.10604)
- **Text-to-face GAN work** (e.g., Text-to-Face with StyleGAN2, arXiv 2205.12512; Faces à la Carte, arXiv 2006.07606) conditions on explicit attribute descriptions, not on text written by the author — [arXiv 2205.12512](https://arxiv.org/abs/2205.12512); [arXiv 2006.07606](https://arxiv.org/pdf/2006.07606)
- Authorship-profiling research (predicting gender from writing style) exists, e.g., the SSRN May 2026 stylometric-embeddings paper, but none of it maps onto image generation — [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6739479)

### Inferences
- H1 can be framed as a "text-to-face of the author" counterpart to Speech2Face. The difference is that it is zero-shot and unprompted, using a general-purpose image model rather than a trained regressor.

### Gaps
- I did not verify the exact quantitative gender-agreement figure for Speech2Face from the paper.

## Q3. Implicit demographic assumptions in T2I from person-describing text that lacks explicit demographics

### Takeaway
There is a large literature, all predating Mar 2025 except where noted. Default prompts skew male and white (Stable Bias 2023). Dialect alone (null copula, AAE) shifts the skin tone and **gender** of generated people (DrawL 2024). Names shift the appearance of generated people. This supports the claim that T2I fills in demographics from indirect text cues. None of it scores the output against a real person's identity.

### Cited Findings
- **Luccioni, Akiki, Mitchell, Jernite, "Stable Bias", arXiv 2303.11408 (20 Mar 2023; NeurIPS 2023 D&B spotlight).** Analysed more than 96k images from DALL-E 2 and Stable Diffusion v1.4/v2. These models over-represent whiteness and masculinity — [arXiv](https://arxiv.org/abs/2303.11408v2); [NeurIPS](https://neurips.cc/virtual/2023/poster/73455)
- **Williams et al., "DrawL: Understanding the Effects of Non-Mainstream Dialects in Prompted Image Generation", arXiv 2405.05382 (May 2024).** Syntax-only dialect changes, such as the AAE null copula, systematically shift the skin tone **and gender** of people in Stable Diffusion images. This is the closest T2I precedent to "writing style leads to demographics in the image" — [arXiv](https://arxiv.org/abs/2405.05382); [GitHub](https://github.com/jnwilliams/DrawL)
- **DialectGen, arXiv 2510.14949 (Oct 2025).** Six English dialects. Open-weights image and video models drop 38.63% and 48.17% in performance on dialect prompts. This is about comprehension failure, not demographics — [arXiv](https://arxiv.org/pdf/2510.14949)
- **"Names as Social Signals: Quantifying Name-Based Appearance and Socioeconomic Biases in T2I Models".** Names in otherwise neutral prompts change the generated person's appearance (age, SES). I did not see race or gender results in the snippets, and the date is unverified — surfaced via search; [eScholarship hit](https://escholarship.org/content/qt9nw5w8d8/qt9nw5w8d8.pdf) (unclear whether this is the same paper)
- Neutral captions such as "person" or "student" make Stable Diffusion produce 47.4% men vs 35.5% women, and 54.0% lighter vs 26.6% darker skin — [arXiv 2304.02828](https://arxiv.org/pdf/2304.02828) (Apr 2023)
- Bias benchmarks for prompts that never name a gender include: Bianchi et al. "Easily accessible T2I amplifies demographic stereotypes" (Stanford HAI brief: [HAI](https://hai.stanford.edu/policy/policy-brief-demographic-stereotypes)); MAGBIG multilingual (arXiv 2401.16092, ACL 2025) — [ACL](https://aclanthology.org/2025.acl-long.966.pdf); "The Digital Mirror" occupational stereotypes in ChatGPT-4o/DALL-E 3 (arXiv 2510.08628, Oct 2025), whose data predates the Mar 2025 switch to native gpt-4o image generation — [arXiv](https://arxiv.org/pdf/2510.08628v1)

### Inferences
- DrawL is the strongest evidence that **stylistic or linguistic features of text alone** move generated gender. H1 effectively tests whether that movement *tracks the real writer's gender* (signal) rather than only stereotypes (bias). That signal-versus-bias distinction is the novel framing.

### Gaps
- I did not find a T2I study using personality descriptions or first-person narratives as input that measures generated gender. One may exist, but searches did not surface it.

## Q4. Chatbot memory/personalization and generated images of the user

### Takeaway
Work on ChatGPT memory exists (the "Algorithmic Self-Portrait", Feb 2026), but its "self-portrait" is metaphorical: it analyses stored memory text and does not generate images. I found no academic study tying memory or personalization to generated images of the user.

### Cited Findings
- **"The Algorithmic Self-Portrait: Deconstructing Memory in ChatGPT", arXiv 2602.01450 (1 Feb 2026, after the prereg).** It analyses 2,050 memory entries from 80 users and finds memory creation opaque. No image generation. A Zenodo record says it was accepted at The Web Conference 2026. Authors per a blog are Dash, Zannettou et al. (unverified) — [arXiv HTML](https://arxiv.org/html/2602.01450v1); [Emergent Mind](https://www.emergentmind.com/papers/2602.01450); [Zenodo](https://zenodo.org/records/18371360)
- The memory-based "draw me" prompts appear only in the journalism listed under Q1 ([MakeUseOf](https://www.makeuseof.com/ask-chatgpt-to-create-image-of-me-from-memory/); [Tom's Guide via Yahoo](https://tech.yahoo.com/general/articles/asked-chatgpt-draw-life-viral-154653676.html)).

### Inferences
- A study that uses memory-free transcripts, as H1 does, avoids the opacity of memory. The viral trend supports ecological relevance, and the anecdotal male-default reports can serve as motivation.

### Gaps
- No systematic or quantitative analysis of trend outputs (e.g., scraped social posts) was found. Possible venues to check manually: ICWSM 2026, CSCW 2026, CHI 2026 late-breaking work.
