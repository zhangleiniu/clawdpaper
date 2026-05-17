# MKGL: Mastery of a Three-Word Language

### Quick Facts
- **Task**: Knowledge Graph Completion (and Knowledge Graph Language Modeling)
- **Category**: Large Language Models, Knowledge Graph Representation Learning
- **Contribution Type**: Method
- **Keywords**: Large Language Models, Knowledge Graphs, Context Retrieval, Low-Rank Adaptation, Contrastive Learning

### Research Gap
Existing methods integrating Large Language Models (LLMs) with Knowledge Graphs (KGs) typically treat KG entities and relations merely as sequences of standard text tokens, which fragments indivisible atomic concepts and triggers hallucinated outputs. Consequently, prior approaches are largely confined to simple validation tasks or multiple-choice questions relying on computationally inefficient prompt engineering, failing to effectively tackle large-scale, open-vocabulary Knowledge Graph completion tasks where a model must predict a missing entity from tens of thousands of candidates in an end-to-end manner.

### Proposed Method

**High-Level Intuition**
To bridge the comprehension gap between natural language and structured graph data, the authors conceptualize Knowledge Graph facts as a highly specialized, esoteric "Knowledge Graph Language" (KGL). In this language, every valid sentence is exactly three words long, strictly following an entity-relation-entity syntax. Because the vocabulary of KGL (the distinct entities and relations) is completely alien to an off-the-shelf LLM, the model must be explicitly taught this language. Instead of relying on excessively long in-context text prompts that describe an entity's neighborhood, the method dynamically synthesizes dense vector embeddings for these alien KGL tokens. It achieves this by aggregating the embeddings of their constituent natural language sub-tokens and their structural graph neighbors, seamlessly injecting localized semantic and topological knowledge directly into the LLM’s input space. 

**Step-by-Step Pipeline**
1. **Instruction Formulation and Vocabulary Expansion**: The pipeline begins by formatting a specific instructional prompt that introduces the LLM to the KGL. A localized dictionary is provided, demonstrating how a KGL token (e.g., `<kgl: Wendee Lee>`) translates into English text. These specialized KGL tokens are dynamically added to the LLM's tokenizer, effectively extending the original vocabulary to encapsulate indivisible graph entities and relations.
2. **Context Retrieval via Down-Scaling**: Because optimizing high-dimensional embeddings for tens of thousands of new KG tokens from scratch is computationally prohibitive, the system employs a LoRA-based KGL Context Retriever. The standard LLM token embeddings are first projected down to a low-dimensional bottleneck space using a projection matrix, drastically reducing the computational footprint of subsequent aggregation operations.
3. **Text Information Aggregation**: For each newly introduced KGL token, the system retrieves the embeddings of its constituent natural language sub-tokens (e.g., the embeddings for "Wendee", " ", "Lee"). A Principal Neighborhood Aggregation (PNA) encoder combines these sequential text token embeddings into a unified, single-vector textual representation for the KGL token. 
4. **Knowledge Graph Information Aggregation**: To capture structural topology, the context retriever employs a multi-layered PNA encoder. This encoder takes the text-aggregated vector of the target entity and aggregates the textual representations of its immediate neighboring entities in the Knowledge Graph. This fundamentally contextualizes the entity within its local graph structure.
5. **Up-Scaling and LLM Processing**: The aggregated low-dimensional context vectors are scaled back up to match the LLM's required hidden dimension size. These newly synthesized KGL token embeddings are then fed into the frozen transformer layers of the base LLM, alongside standard text embeddings, to produce enriched hidden states.
6. **Score Retrieval and Probability Estimation**: Instead of forcing the LLM to autoregressively decode text tokens to guess the missing entity (which is notoriously slow and unreliable for large candidate sets), MKGL introduces a LoRA-based KGL Score Retriever. The retriever scales down both the LLM's final hidden state and the LLM's score matrix. It then aggregates textual and neighboring structural features for target candidate entities, concatenates this with the LLM's output state, and projects the result to a precise 1-D probability distribution over the entire entity candidate space simultaneously.
7. **End-to-End Optimization**: The entire pipeline (excluding the frozen LLM base parameters) is fine-tuned using a margin-based binary cross-entropy contrastive loss. The network learns to maximize the predicted probability of the true target entity while simultaneously minimizing the probability of a randomly sampled set of negative entities.

**Mathematical Foundation**
- LLM Transformer hidden state computation: 
  $\mathbf{h}_0, \mathbf{h}_1, ..., \mathbf{h}_n = \mathcal{M}(\mathbf{t}_0, \mathbf{t}_1, ..., \mathbf{t}_n)$
- Standard LLM score layer mapping (predicting next token): 
  $\mathbf{p}_{n+1} = \mathbf{h}_n \mathbf{S}$
- Context Retriever down-scaling of original embeddings: 
  $\mathbf{T}_r = \mathbf{T}W_T$
- Context Retriever text information aggregation (via PNA): 
  $\mathbf{t}_{e_i} = \mathcal{E}_{\text{text}}(\mathbf{t}_{e_i,0}, \mathbf{t}_{e_i,1}, ..., \mathbf{t}_{e_i,n})$
- Context Retriever KG topology aggregation (via multi-layer PNA): 
  $\mathbf{t}'_{e_i} = \mathcal{E}_{kg}(\mathbf{t}_{e_i}, \mathcal{N}(e_i))$
- Context Retriever up-scaling to LLM hidden dimension: 
  $\mathbf{t}_{e_i}^{\prime\prime} = \mathbf{t}_{e_i}^{\prime} \mathbf{W}_B$
- Score Retriever down-scaling of score matrix and hidden state: 
  $\mathbf{S}' = \mathbf{S}W_S, \quad \mathbf{h}'_n = \mathbf{h}_n \mathbf{W}_H$
- Score Retriever text information aggregation for candidate $e_j$: 
  $\mathbf{s}'_{j} = \mathcal{S}_{\text{text}}(\mathbf{s}'_{j,0}, \mathbf{s}'_{j,1}, ..., \mathbf{s}_{j,n})$
- Score Retriever conditioned KG retrieval combining hidden state and candidate features: 
  $\mathbf{s}_{e_{j}|e_{i},r_{k}}^{\prime\prime} = \mathcal{S}_{kg}([\mathbf{h}_{n}^{\prime},\mathbf{s}_{j}^{\prime}],\mathcal{N}(e_{j}))$
- Score Retriever probability distribution output mapping: 
  $p_{e_j|e_i,r_k} = \mathbf{s}''_{e_j|e_i,r_k} \mathbf{W}_O$
- Contrastive Training Objective with negative sampling: 
  $\mathcal{L} = \sum_{(e_i, r_k, e_j) \in \mathcal{T}_{train}} \left[ -\log(p_{e_j|e_i, r_k}) + \frac{1}{|\mathcal{N}_{neg}(e_j)|} \sum_{e_{neg} \in \mathcal{N}_{neg}(e_j)} \log(1 - p_{e_{neg}|e_i, r_k}) \right]$

### Model / Architecture
The core architecture leverages a pre-trained **Llama-2-7b-chat** model as its foundational backbone. To maintain computational efficiency, the fundamental weights of the LLM (including its massive token embedding matrix and transformer blocks) remain entirely frozen during training. The standard architecture is modified primarily through standard Low-Rank Adaptation (LoRA) injected into the query and value attention layers. 

Crucially, the authors discard the standard input embedding lookup and autoregressive generation head for KG tokens, replacing them with two entirely novel, parameter-efficient neural components: the **KGL Context Retriever** and the **KGL Score Retriever**. These modules act as specialized adapters flanking the LLM. Both retrievers utilize Principal Neighborhood Aggregation (PNA) architectures to fuse multi-modal signals (sequential semantic tokens and non-sequential graph neighbors). The Context Retriever sits directly before the frozen transformer to augment input embeddings, while the Score Retriever replaces the traditional output linear layer, acting as a custom classification head designed explicitly to evaluate relational triplets and output exact one-shot probabilistic scores across a massive entity vocabulary.

### Core Innovation
Unlike conventional prompt-based models that force LLMs to generate graph entities as sequential text strings, MKGL innovates by dynamically encoding out-of-vocabulary graph entities into atomic, continuous representations prior to the LLM's forward pass, and subsequently scoring them via a custom regression head. This allows a massive LLM to natively rank tens of thousands of candidate graph nodes in a single forward pass—integrating both natural language semantics and graph topology—without hitting context length limits or resorting to unreliable text generation techniques.

### Related Work Positioning
MKGL operates at the intersection of conventional Knowledge Graph Representation Learning and LLM instruction fine-tuning. 
- It builds fundamentally upon foundational KG embedding strategies like TransE (Bordes et al., 2013), CompGCN (Vashishth et al., 2020), and KG-BERT (Yao et al., 2019), which sought to merge text and topology.
- It directly competes with concurrent prompt-driven and LLM-based reasoning models such as KICGPT (Wei et al., 2024), KoPA (Zhang et al., 2023), and KG-Llama (Yao et al., 2023).
- MKGL sets itself apart from these competing approaches by avoiding dependence on multi-round prompting, commercial APIs, or secondary pre-sorting algorithms; it instead embeds the structural and textual retrieval natively into parameter-efficient continuous space layers attached to a completely offline, frozen LLM. 

### Evaluation
- **Datasets**: 
  - FB15k-237 (14,541 entities, 237 relations)
  - WN18RR (40,943 entities, 11 relations)
  - Inductive benchmarks: FB15k-237-ind (v1-v4) and WN18RR-ind (v1-v4)
- **Metrics**: Mean Reciprocal Rank (MRR), Hits@1, Hits@3, Hits@10.
- **Baselines**:
  - TransE (Bordes et al., 2013)
  - RotatE (Sun et al., 2019)
  - TuckER (Balazevic et al., 2019)
  - CompGCN (Vashishth et al., 2020)
  - DAN (Guo et al., 2024)
  - CoKE (Wang et al., 2019)
  - KG-BERT (Yao et al., 2019)
  - StAR (Wang et al., 2021)
  - KGLM (Youn & Tagkopoulos, 2022)
  - FTL-LM (Lin et al., 2023)
  - DET (Guo et al., 2022)
  - KG-Llama-7b (Yao et al., 2023)
  - GPT 3.5 Turbo (Zhu et al., 2023)
  - KICGPT (Wei et al., 2024)
  - RuleN (Meilicke et al., 2018)
  - NeuralLP (Yang et al., 2017)
  - DRUM (Sadeghian et al., 2019)
  - GraIL (Teru et al., 2020)
  - RED-GNN (Zhang & Yao, 2022)
- **Superiority Claim**: MKGL drastically outperforms all conventional KG embeddings and existing LLM-based prompt methods under both standard (transductive) and inductive Knowledge Graph completion settings. It shows distinct superiority when inferring relations for completely unseen test entities (inductive setting), primarily because it dynamically constructs embeddings from constituent text tokens, a capacity standard KG models lack.

### Pros & Cons
**Strengths**
- The method bypasses the crippling context-window limitations typical of In-Context Learning (ICL) by implicitly compressing lengthy multi-hop neighborhood information into low-dimensional tokens via the PNA architecture.
- It exhibits exceptional parameter efficiency; the custom retrievers and LoRA weights require training fewer than 20 million parameters (less than 0.3% of the Llama-2-7b model), allowing for relatively accessible fine-tuning on consumer-grade high-end hardware.

**Limitations**
- Despite the parameter efficiency of LoRA, fine-tuning an LLM inherently demands drastically more absolute computational power, memory overhead, and inference time when directly compared to pure graph-based models like TransE or CompGCN.
- The system employs a complex, multi-stage retrieval architecture (text down-scaling, PNA aggregations, up-scaling, hidden state combinations). This multi-layered complexity risks accumulating optimization errors during backpropagation, making the hyperparameter tuning of the retrievers highly sensitive to dataset specifics.

### Future Directions
- Pre-training foundational LLMs using a mixture of raw natural language corpora and structural Knowledge Graph instances to inherently hardcode semantic linked data into the base model's internal representations.
- Expanding the KGL retrieval framework (Context and Score Retrievers) to modalities beyond pure text and standard knowledge graphs, such as integrating node classification on massive property graphs or learning continuous protein representations.
- Refining the vocabulary and syntax of the Knowledge Graph Language to support broader, more complex generative reasoning applications, such as dynamic multi-hop question answering and robust entity linking systems.