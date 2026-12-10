"""H2a: CombinedTM (Bianchi et al. 2021) with the prereg PDF's model selection.

Not run tonight: needs `pip install contextualized-topic-models` (pulls in torch) plus real embeddings.
BoW preprocessing reuses the human-authored src/topicmodel/contexttm.py logic (same stopwords, spaCy lemmas,
min_df/max_df) - imported read-only rather than copied.
"""
from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd

from . import config, providers


def _human_preprocessing():
    sys.path.insert(0, str(config.REPO / "src"))
    sys.path.insert(0, str(config.REPO / "src/topicmodel"))
    from topicmodel.contexttm import preprocessing  # noqa: E402  (read-only reuse)
    return preprocessing


def stability(topic_lists_a, topic_lists_b, top=10) -> float:
    """Greene et al. (2014)-style agreement: best-match mean Jaccard of top-word sets between two runs."""
    A = [set(t[:top]) for t in topic_lists_a]
    B = [set(t[:top]) for t in topic_lists_b]
    best = 0.0
    for perm in itertools.permutations(range(len(B))) if len(B) <= 7 else [range(len(B))]:
        best = max(best, np.mean([len(a & B[j]) / len(a | B[j]) for a, j in zip(A, perm)]))
    return float(best)


def select_k(df: pd.DataFrame, text_col="text"):
    """Train k in TM_K_RANGE x TM_PASSES; log NPMI + stability per k. Choice is then made by a human (interpretability)."""
    from contextualized_topic_models.evaluation.measures import CoherenceNPMI
    from contextualized_topic_models.models.ctm import CombinedTM
    from contextualized_topic_models.utils.data_preparation import TopicModelDataPreparation

    preprocessed, unpre, vocab, kept = _human_preprocessing()(df[[text_col]].rename(columns={text_col: "text"}),
                                                              config.TM_MIN_DF, config.TM_MAX_DF)
    emb = providers.embed(list(unpre))
    qt = TopicModelDataPreparation(contextualized_model=None)
    ds = qt.fit(text_for_contextual=unpre, text_for_bow=preprocessed, custom_embeddings=emb)
    texts = [d.split() for d in preprocessed]
    log, models = [], {}
    for k in config.TM_K_RANGE:
        runs = []
        for p in range(config.TM_PASSES):
            m = CombinedTM(bow_size=len(qt.vocab), contextual_size=emb.shape[1], n_components=k,
                           batch_size=config.TM_BATCH, num_epochs=config.TM_EPOCHS)
            m.fit(ds, patience=config.TM_PATIENCE)
            tl = m.get_topic_lists(10)
            runs.append((m, tl))
            log.append({"k": k, "pass": p, "npmi": CoherenceNPMI(texts=texts, topics=tl).score()})
        stab = np.mean([stability(a[1], b[1]) for a, b in itertools.combinations(runs, 2)])
        for row in log[-config.TM_PASSES:]:
            row["stability"] = stab
        models[k] = runs
    return pd.DataFrame(log), models, ds, kept


def thetas(model, ds) -> np.ndarray:
    return model.get_thetas(ds, n_samples=config.TM_THETA_SAMPLES)  # averaged over 20 samples internally
