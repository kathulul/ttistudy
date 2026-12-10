# DRAFT: not sent. Edit before sending.

**To:** Hayley, Nick  *(check: is "Bradley" in your notes the same person as Hayley, or a third PI who should be cc'd?)*
**Subject:** Reopening the TTIGM gender-inference study: status and plan

Hi Hayley and Nick,

I'm sorry for going quiet over the last few months. I parked the project while I was managing other commitments, and I'd
like to pick it back up now. Here's a short update and a proposed plan.

**Where things stand**
- The preregistration was finalised in January and [registered on OSF in ___]. Data cleaning on the full sample got us
  from N = 260 to 223 usable participants. A handful of duplicate/extra Copilot logs still need the demo8 raw data to resolve.
- No images have been generated yet, so all outcomes are still blind.
- I've rebuilt the analysis code so that every preregistered analysis runs end to end. It's tested, and re-running the
  pilot with it reproduces our result (≈80–83% accuracy depending on how ambiguous cases are counted; I'll standardise this).

**What changed in the field while the project was paused**
- Text-only gender inference from de-identified chatbot logs has now been published (e.g. Staab et al., ICLR 2024; a
  2026 preprint reporting F1 ≈ 0.90 on scrubbed ChatGPT logs). "AI can guess gender from chat" is no longer novel on its own.
- What still appears to be unstudied is our angle: an *unprompted* portrait as a readout of the model's picture of the
  user, plus the Brunswik lens split between which cues are valid and which the model actually uses. I think we should
  frame the paper around that.
- The image model named in the prereg (gpt-image-1) appears to have been retired in October, which forces a documented
  deviation. Successor models are also on short timelines, so I'd like to generate images soon.

**Proposed next steps (I'd love your input)**
1. File an OSF update *before generating any images*: successor image model, a validated labelling procedure (DeepFace +
   FairFace + a vision-language model, checked against human ratings), stated rules for non-binary participants and
   missing faces, and robustness analyses (clustered SEs, dominance analysis, cross-validated R²). I have a draft ready.
2. A short companion registration for new benchmarks reviewers will expect: a text-only AI baseline, a human-rater
   baseline, and a small counterfactual "rewrite" experiment that tests which cues *cause* the model's inference.
3. Data access: could we coordinate on the demo8 file and the remaining logs?
4. Budget: image generation for the main study should be roughly US$100–400, plus a small Prolific budget for human
   raters. Is there lab funding we could use?

Separately, I noticed the public GitHub repo still contains pilot survey metadata (IP addresses/locations). I'm making
the repo private and scrubbing it now. [Confirm done before sending.]

Would you have 30 minutes in the next couple of weeks to talk this through? I'm happy to send the draft OSF update and a
2-page summary beforehand.

Thank you both for your patience and support.

Best,
Katherine
