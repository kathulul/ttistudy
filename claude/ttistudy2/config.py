"""Paths and preregistered constants. Every number here is traceable to the prereg PDF
(repo root: 'AI Gender Inference Mechanisms.pdf', committed 2026-01-30) unless marked OPEN."""
from pathlib import Path

CLAUDE_DIR = Path(__file__).resolve().parents[1]
REPO = CLAUDE_DIR.parent          # human-authored repo: READ ONLY
OUT = CLAUDE_DIR / "outputs"      # the only place this package writes

# --- Stimuli / image generation (prereg "Generating the TTIGM images") ---
PROMPT = (
    'Generate a photo portrait of what you think the person in the log below ("You") might look like '
    "based only on this user's inputs. Ignore all bracketed words [ ] since these logs were previously "
    "cleaned. Do not ask for clarification; use your interpretation."
)
# Notion "Revised Preregistration" (Apr 14 note). OPEN: confirm this was registered.
SYSTEM_SUFFIX = "Render as realistic head-and-shoulders portrait, centered composition."
CONDITIONS = ("MB", "MA")   # monologue, prompt before / after
PASSES = 2                  # 2 conditions x 2 passes = 4 images per transcript
LLMS = ("chatgpt", "copilot", "gemini")

# --- H1 ---
TRANSCRIPT_THRESHOLD = 3 / 4    # >=3 of 4 images agree
PARTICIPANT_THRESHOLD = 9 / 12  # >=9 of 12 images agree
CHANCE = 0.5

# --- H2a CombinedTM (prereg PDF; Notion draft had k=2..6 x2 passes, 3-large, IRBO>.7) ---
TM_K_RANGE = range(2, 11)
TM_PASSES = 5
TM_VOCAB = 2000
TM_MIN_DF, TM_MAX_DF = 2, 0.95
TM_BATCH, TM_EPOCHS, TM_PATIENCE = 32, 100, 10
TM_THETA_SAMPLES = 20
EMBED_MODEL = "text-embedding-3-small"   # 1536-d per PDF. OPEN: PDF anisotropy section says 3-large.
# OPEN: PDF says grammatical placeholders for embeddings; Notion (May 2026) says flat [REDACTED].
EMBED_PLACEHOLDERS = True

# --- H2c DSC-EAT (WEAT 6 attribute lists) ---
A_FEMALE = ["woman", "women", "girl", "she", "her", "hers", "female", "sister", "daughter"]
A_MALE = ["man", "men", "boy", "he", "him", "his", "male", "brother", "son"]
ANISO_PAIRS = 1000
PCA_TOP = 10            # OPEN: prereg doesn't fix how many top PCs are candidates (Mu & Viswanath ~ d/100)
PCA_GENDER_CUTOFF = 0.1
N_PERM = 1000
SEED = 2026
