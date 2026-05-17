# Making Large Language Models Perform Better in Knowledge Graph Completion

### Quick Facts
- **Task**: Knowledge Graph Completion (specifically Triple Classification)
- **Category**: Large Language Models, Knowledge Graph Embedding, Graph-Text Fusion, LLM Safety (Hallucination Mitigation)
- **Contribution Type**: Method / Analysis
- **Keywords**: Knowledge Graphs, Knowledge Graph Completion, Large Language Models, Graph-text Fusion, Cross-modal Adapter

### Research Gap
Existing Large Language Model-based knowledge graph completion methods rely on treating the task purely as text-based sequence prediction, fundamentally overlooking the critical, non-textual structural information—such as subgraph topologies, relational patterns, and neighborhood dependencies—inherent in the graphs. By relying only on textual prompts consisting of single isolated input triples, current generative approaches waste the underlying rich structural context, thereby limiting the models' inference proficiencies and leaving them highly susceptible to factual hallucination.

### Proposed Method

**High-Level Intuition**
The core idea behind the Knowledge Prefix Adapter (KoPA) is to explicitly bridge the semantic divide between non-textual graph structures and textual language representations through continuous vector projection. Instead of trying to awkwardly translate complex graph structures into excessively long, noisy textual descriptions—which dilutes the prompt and degrades language model capabilities—KoPA directly injects graph embeddings into the language model's input space. By first learning the structural topology of the knowledge graph mathematically and subsequently projecting these topological embeddings into the text-token vector space, the language model is effectively provided with a dense, structurally aware "background context" prior to processing the natural language textual description of the entities.

**Step-by-Step Pipeline**
1. **Data Preprocessing and Prompt Construction**: The input knowledge graph is parsed to extract training triples, comprising head entities, relations, and tail entities. Alongside the graph structure, short textual descriptions of every entity and relation are gathered. For a given input triple, a standard textual instruction sequence is constructed. This sequence combines a manual instruction template with the concatenated natural language descriptions of the specific head, relation, and tail.
2. **Self-Supervised Structural Embedding Pre-training**: Before any interaction with the large language model, the structural embeddings of all entities and relations in the knowledge graph are learned in a completely isolated phase. Utilizing traditional knowledge graph embedding scoring functions, the model minimizes a margin-based negative-sampling loss over the entire graph structure. This training enforces the embeddings to mathematically capture deep structural intricacies, subgraph structures, and complex relational patterns. Once fully trained, these structural embeddings are frozen to preserve the graph topology.
3. **Cross-Modal Projection (The Knowledge Prefix Adapter)**: For an incoming target triple that needs to be classified during training or inference, its corresponding pre-trained structural embeddings (the head vector, the relation vector, and the tail vector) are retrieved. These fixed-dimensional graph vectors are passed through a specifically designed linear projection layer. This projection explicitly maps the structural vectors from the isolated graph representation space directly into the textual embedding space of the target large language model, thereby transforming them into a discrete set of virtual knowledge tokens.
4. **Prefix Injection and Unidirectional Attention**: The newly generated virtual knowledge tokens are prepended to the original textual prompt sequence. Because standard language models employ a decoder-only architecture utilizing a unidirectional (causal) attention mechanism, placing these structural tokens at the absolute front of the sequence ensures that all subsequent textual tokens—representing the instruction and entity descriptions—are forced to mathematically attend to this dense structural context during the encoding process.
5. **Instruction Tuning and Inference**: The overall language model architecture (specifically optimized via Low-Rank Adaptation, or LoRA) and the prefix adapter are jointly fine-tuned on the triple classification task using an autoregressive next-word prediction objective. The original structural embeddings remain entirely frozen to prevent structural forgetting. During inference, the language model consumes the structurally prepended prompt and autoregressively generates a "true" or "false" textual prediction regarding the factual plausibility of the unobserved missing triple.

**Mathematical Foundation**
- Zero-shot inference without structural guidance: $\mathcal{A}_{zsr} = \arg \max_{\mathcal{A}} P_{\mathcal{M}}(\mathcal{A}|I_{zsr}, \mathcal{X})$
- In-context learning with structural text demonstration: $\mathcal{A}_{icl} = \arg \max_{\mathcal{A}} P_{\mathcal{M}}(\mathcal{A}|I_{icl}, \mathcal{U}, \mathcal{X})$
- Standard instruction tuning objective for LLMs: $\mathcal{L}_{it} = -\frac{1}{|\mathcal{S}_{it}|} \sum_{i=1}^{|\mathcal{S}_{it}|} \log P_{\mathcal{M}}(s_i|s_{< i})$
- Self-supervised structural embedding pre-training objective (using negative sampling and margin $\gamma$): $\mathcal{L}_{pre} = \frac{1}{|\mathcal{T}|} \sum_{(h,r,t)\in\mathcal{T}} \left( -\log \sigma(\gamma - \mathcal{F}(h,r,t)) - \sum_{i=1}^{K} p_i \log \sigma(\mathcal{F}(h'_i, r'_i, t'_i) - \gamma) \right)$
- Virtual knowledge token cross-modal projection: $\mathcal{K} = \mathcal{P}(\mathbf{h}) \oplus \mathcal{P}(\mathbf{r}) \oplus \mathcal{P}(\mathbf{t})$

### Model / Architecture
The core architecture is a unified multi-modal framework that integrates a traditional graph embedding model, a cross-modal linear adapter, and a decoder-only Large Language Model (specifically utilizing Alpaca-7B as the primary backbone). The language model component is fine-tuned efficiently using Low-Rank Adaptation (LoRA) to handle natural language generation and task instruction following without updating the entirety of the 7 billion parameters. The structural graph component primarily employs RotatE, an embedding architecture that represents entities as complex vectors and relations as rotations in the complex plane, perfectly suited for capturing underlying graph topology. The genuinely novel architectural addition is the Knowledge Prefix Adapter. Unlike standard multi-modal models that map high-dimensional images or audio matrices, this continuous linear projection layer specifically maps knowledge graph embedding vectors ($\mathbf{h}, \mathbf{r}, \mathbf{t}$) into exactly three virtual textual tokens. By appending these at the sequence prefix (Prefix + RotatE), the architecture fundamentally alters the standard causal attention matrix of the large language model, mathematically grounding its subsequent natural language generation in the topological context of the graph before reading any natural language text.

### Core Innovation
The fundamental technical novelty of this paper is the introduction of a fixed-length cross-modal prefix adapter that strictly projects explicitly learned, non-textual graph structural embeddings into the continuous textual token space of a Large Language Model. This entirely bypasses the traditional necessity for verbose, highly inefficient textual representations of graph structures, allowing the language model to perform deeply structure-aware reasoning without explosively inflating the token context window.

### Related Work Positioning
- RotatE (Sun et al., 2019): Provides the foundational complex-space structural embeddings used by this work to capture non-textual relational patterns.
- KG-BERT (Yao et al., 2019): An early Pre-trained Language Model approach that framed Knowledge Graph Completion strictly as binary text classification.
- KGLLaMA (Yao et al., 2023): A concurrent baseline representing the first major attempt to use large language models for KGC via basic text instruction tuning.
- While KG-BERT and KGLLaMA rely strictly on explicit text sequences to deduce triple validity, KoPA differentiates itself by fundamentally separating structural representation learning from textual reasoning, combining them cross-modally via a prefix adapter to prevent the catastrophic loss of graph topology inherent in text-only pipelines.

### Evaluation
- **Datasets**: 
  - UMLS (135 entities, 46 relations, 5,216 train / 1,304 valid / 1,322 test triples)
  - CoDeX-S (2,034 entities, 42 relations, 32,888 train / 3,654 valid / 3,656 test triples)
  - FB15K-237N (13,104 entities, 93 relations, 87,282 train / 14,082 valid / 16,452 test triples)
- **Metrics**: Accuracy, Precision, Recall, and F1-score for binary triple classification.
- **Baselines**:
  - TransE (Bordes et al., 2013)
  - DistMult (Yang et al., 2015)
  - ComplEx (Trouillon et al., 2016)
  - RotatE (Sun et al., 2019)
  - KG-BERT (Yao et al., 2019)
  - PKGC (Lv et al., 2022)
  - KGLLaMA (Yao et al., 2023)
  - In-Context Learning / Zero-shot (Brown et al., 2020 / Dong et al., 2023)
- **Superiority Claim**: KoPA demonstrates precise, statistically significant superiority in both overall Accuracy and F1-score over all traditional graph embedding baselines, PLM models, and existing LLM-tuning methods across all three evaluated datasets. Crucially, KoPA shows dominant resilience and superiority under strict "inductive settings"—where a percentage of entities were completely unseen during the LLM fine-tuning phase—outperforming structure-aware text instruction tuning by effectively transferring learned structural vector representations into actionable textual contexts.

### Pros & Cons
**Strengths**
- Exceptional prompt efficiency: By compressing dense structural context into just three virtual tokens, KoPA completely avoids the computational degradation and memory explosion typically associated with expanding prompt lengths to describe multi-hop graph neighborhoods in natural language.
- High transferability to unseen nodes: The linear prefix adapter successfully learns a highly generalized mapping from structural vector spaces to textual token spaces, demonstrating remarkably robust inductive performance even when evaluating triples containing entities that were explicitly excluded from the language model's fine-tuning phase.

**Limitations**
- Decoupled pipeline dependency: The downstream performance of the language model is heavily bounded by the quality of the isolated structural pre-training phase; substituting a strong embedding method (like RotatE) for a mathematically weaker one (like DistMult) results in noticeable degradation in the final reasoning output.
- Positional fragility in prompt sequencing: The architecture is strictly reliant on prepending the virtual knowledge tokens as prefixes; ablation studies reveal that placing the structural tokens in the middle (infix) or at the end (suffix) of the prompt sequence disrupts the causal attention mechanism and severely degrades overall accuracy.
- High relative computational burden: Although inference utilizes a highly optimized and short prompt, the necessity of applying LoRA fine-tuning across an entire 7-billion parameter language model for Knowledge Graph Completion is still vastly more resource-intensive than training traditional embedding models natively.

### Future Directions
- Designing a more unified, generative language model framework capable of natively accomplishing all disparate KGC sub-tasks (e.g., direct entity prediction, generative relation extraction) rather than focusing solely on binary triple classification.
- Exploring novel techniques to flexibly adapt static knowledge graphs into a wider array of downstream LLM applications to enhance reliability, provide factual grounding, and mitigate hallucination in general-purpose human-friendly chat interactions.
- Investigating end-to-end joint training paradigms where the structural embedding representations and the language model adapter are co-optimized simultaneously, rather than strictly relying on a frozen, two-step pre-training stage.