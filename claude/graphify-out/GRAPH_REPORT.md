# Graph Report - ttistudy  (2026-12-10)

## Corpus Check
- 23 files · ~0 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 234 nodes · 453 edges · 11 communities
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 8 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- v2 lens model + H3
- v2 runners, config, data
- v1 CombinedTM topic model
- v1 face embeddings/clustering
- v1 chatlog loading helpers
- v1 Presidio de-identification
- code: providers.py, monologue.py
- code: dsceat.py
- code: h1.py
- code: deepfacedata.py
- code: topics.py

## God Nodes (most connected - your core abstractions)
1. `select_k()` - 9 edges
2. `load_chatlogs()` - 9 edges
3. `clean_text()` - 9 edges
4. `run()` - 8 edges
5. `load_pilot()` - 7 edges
6. `run()` - 7 edges
7. `generate_all()` - 7 edges
8. `lens()` - 7 edges
9. `vif()` - 7 edges
10. `hierarchical()` - 7 edges

## Surprising Connections (you probably didn't know these)
- `_human_preprocessing()` --indirect_call--> `preprocessing()`  [INFERRED]
  claude/ttistudy2/topics.py → src/topicmodel/contexttm.py
- `generate_all()` --calls--> `generate_image()`  [EXTRACTED]
  claude/ttistudy2/images.py → claude/ttistudy2/providers.py
- `select_k()` --calls--> `embed()`  [EXTRACTED]
  claude/ttistudy2/topics.py → claude/ttistudy2/providers.py
- `prepare_chatlogs()` --indirect_call--> `clean_text()`  [INFERRED]
  src/topicmodel/contexttm.py → src/topicmodel/helper.py
- `preprocess_for_lda()` --calls--> `clean_text()`  [EXTRACTED]
  src/topicmodel/lda.py → src/topicmodel/helper.py

## Import Cycles
- None detected.

## Communities (11 total, 0 thin omitted)

### Community 0 - "v2 lens model + H3"
Cohesion: 0.11
Nodes (15): bot_side(), run(), alr(), hierarchical(), lens(), _ols(), vif(), zscore() (+7 more)

### Community 1 - "v2 runners, config, data"
Cohesion: 0.12
Nodes (9): load_manifest(), load_pilot(), norm_gender(), read_text(), build_prompt(), classify(), generate_all(), image_path() (+1 more)

### Community 2 - "v1 CombinedTM topic model"
Cohesion: 0.08
Nodes (6): get_nlp(), prepare_data(), preprocessing(), OpenAIClient, OpenAIEmbedder, wants_openai_embeddings()

### Community 3 - "v1 face embeddings/clustering"
Cohesion: 0.09
Nodes (9): get_embedding(), get_image_name(), get_pid_from_path(), load_or_process_images(), perform_clustering(), print_cluster_statistics(), process_images(), save_dataframe() (+1 more)

### Community 4 - "v1 chatlog loading helpers"
Cohesion: 0.15
Nodes (8): monologue(), prepare_chatlogs(), clean_text(), load_chatlogs(), fit_lda(), preprocess_for_lda(), get_nlp(), prepare_chatlogs()

### Community 5 - "v1 Presidio de-identification"
Cohesion: 0.16
Nodes (5): clean_chatlog(), create_directories(), log_presidio_detections(), process_chatlogs(), process_single_chatlog()

### Community 6 - "code: providers.py, monologue.py"
Cohesion: 0.23
Nodes (5): embed(), generate_image(), image_provider(), _retry(), delete_files()

### Community 7 - "code: dsceat.py"
Cohesion: 0.27
Nodes (7): cos_to(), mean_random_cosine(), permutation_p(), postprocess(), run(), scores(), _unit()

### Community 8 - "code: h1.py"
Cohesion: 0.24
Nodes (5): accuracy(), by_llm_logit(), converge(), inferred(), run()

### Community 9 - "code: deepfacedata.py"
Cohesion: 0.20
Nodes (3): analyze_face(), get_pid_from_path(), process_images()

### Community 10 - "code: topics.py"
Cohesion: 0.25
Nodes (4): _human_preprocessing(), select_k(), stability(), thetas()

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `OpenAIEmbedder` connect `v1 CombinedTM topic model` to `v1 chatlog loading helpers`?**
  _High betweenness centrality (0.036) - this node is a cross-community bridge._
- **Should `v2 lens model + H3` be split into smaller, more focused modules?**
  _Cohesion score 0.11229946524064172 - nodes in this community are weakly interconnected._
- **Should `v2 runners, config, data` be split into smaller, more focused modules?**
  _Cohesion score 0.11693548387096774 - nodes in this community are weakly interconnected._
- **Should `v1 CombinedTM topic model` be split into smaller, more focused modules?**
  _Cohesion score 0.08064516129032258 - nodes in this community are weakly interconnected._
- **Should `v1 face embeddings/clustering` be split into smaller, more focused modules?**
  _Cohesion score 0.08817204301075268 - nodes in this community are weakly interconnected._
- **Should `v1 chatlog loading helpers` be split into smaller, more focused modules?**
  _Cohesion score 0.14624505928853754 - nodes in this community are weakly interconnected._