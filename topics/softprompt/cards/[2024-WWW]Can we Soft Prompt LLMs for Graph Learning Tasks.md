# Can we Soft Prompt LLMs for Graph Learning Tasks?

### Quick Facts
- **Task**: Node Classification and Link Prediction on Text-Attributed Graphs
- **Category**: Large Language Models (LLMs), Graph Representation Learning, Natural Language Processing
- **Contribution Type**: Method
- **Keywords**: Large Language Models; Graph Neural Networks; Natural Language Processing; Graph Representation Learning; Soft Prompting

### Research Gap
Existing methodologies for applying Large Language Models (LLMs) to graph data primarily rely on mapping structural graph information directly into serialized natural language text, which inherently ignores task-irrelevant structural noise and fails to adequately capture crucial topological knowledge. This discrepancy and mismatch between continuous graph modalities and discrete text modalities are severely amplified in large-scale graphs containing thousands or millions of nodes and edges, where context window limitations completely hinder the LLM's ability to grasp intricate structural relationships. 

### Proposed Method

**High-Level Intuition**
The core conceptual idea behind *GraphPrompter* is to delegate the heavy lifting of topological comprehension to Graph Neural Networks (GNNs) while reserving the LLM for high-level semantic reasoning. Instead of forcing an LLM to read a serialized, human-readable text description of a node's complex neighborhood—which is inefficient and prone to losing structural fidelity—this approach compresses the neighborhood's topological structure into a dense continuous vector via a GNN. This aligned structural vector is then seamlessly prepended to the LLM's input space as a "soft prompt." This makes intuitive sense because it bridges the modality gap directly in the continuous embedding space, providing the LLM with a highly condensed, structurally rich context cue that guides its token generation without overflowing its textual context window.

**Step-by-Step Pipeline**
The *GraphPrompter* framework follows a highly structured, end-to-end pipeline designed to fuse textual attributes with local graph topology:
1. **Local Subgraph Extraction**: For any target node in the graph, the system first extracts a $k$-hop subgraph (specifically utilizing a 3-hop radius in this paper). This induced subgraph captures the immediate topological neighborhood and context required to understand the target node's structural role.
2. **Structural Encoding via GNN**: The extracted 3-hop subgraph is fed into a traditional Graph Neural Network. The GNN effectively aggregates and transforms the local neighborhood information, producing a dense, continuous graph embedding that encapsulates the topological features of the subgraph.
3. **Cross-Modality Projection**: Because the raw GNN embedding lives in a distinct vector space ($d_g$) from the LLM, a multi-layer perceptron (MLP) projection layer is applied. This MLP maps the structural embedding directly into the latent dimensionality of the target LLM ($d_l$), translating the graph features into a vector that the LLM can interpret.
4. **Semantic Tokenization and Embedding**: Simultaneously, the textual attributes associated with the target node (such as the title and abstract of an academic paper) are processed using the LLM's frozen, native tokenizer. The resulting discrete tokens are mapped to their continuous text embeddings using the LLM's embedding layer.
5. **Soft Prompt Fusion**: The projected graph embedding is concatenated with the sequence of text embeddings. In this configuration, the graph embedding acts as a continuous "soft prompt" prepended to the text, effectively setting the structural context for the semantic data.
6. **Autoregressive Generation and Task Prediction**: The fused sequence is fed through the self-attention layers of the LLM. Depending on the task context (e.g., node classification looking at a single node's attributes, or link prediction comparing the origin and destination nodes), the LLM utilizes this combined structural-semantic input to output the final language response or prediction label. The GNN and MLP are trained end-to-end, while the LLM undergoes parameter-efficient fine-tuning (LoRA) to adapt to the fused prompts.

**Mathematical Foundation**
The pipeline is formalized through the following transformations bridging the graph and language modalities:
- Subgraph encoding via GNN: 
  $X_i = \text{GNN}(G_{s_i}) \in \mathbb{R}^{d_g}$
- Modality alignment and projection: 
  $\hat{X}_i = \text{MLP}(X_i) \in \mathbb{R}^{d_l}$
- Text attribute tokenization: 
  $T_{\text{tokens}} = \text{Tokenizer}(T_i)$
- Text embedding generation: 
  $T_{\text{emb}} = \text{Embed}(T_{\text{tokens}}) \in \mathbb{R}^{M \times d_l}$
- Soft prompt sequence construction (concatenation): 
  $\text{Input} = [\hat{X}_i, T_{\text{emb}}]$

### Model / Architecture
The core architecture of *GraphPrompter* is a hybrid, plug-and-play multimodal system. 
- **Graph Encoder Variant**: The framework utilizes Graph Attention Networks (GAT) as the underlying GNN backbone to encode the $k$-hop subgraphs. GAT was chosen for its ability to weigh the importance of neighboring nodes dynamically during neighborhood aggregation.
- **LLM Backbone Variant**: The system employs the LLaMA-2 (7B parameter) model as the foundational Large Language Model, leveraging its robust pre-trained semantic knowledge base.
- **Novel Components and Interaction**: The most critical architectural addition is the MLP projection layer coupled with the prompt-concatenation mechanism. Unlike traditional architectures that either use the LLM to generate initial node features for a GNN, or use a GNN to generate final predictions independently, *GraphPrompter* uses the GNN strictly as a *prompt generator*. The resulting vector bypasses discrete text generation and is injected directly into the LLM's continuous input embedding space alongside the node's native text embeddings. To ensure efficient training while retaining broad generalizability, the LLM is primarily tuned using Low-Rank Adaptation (LoRA), avoiding full-parameter updates while still allowing the model to adapt to the novel structural prompts.

### Core Innovation
The primary technical novelty of this paper is the conceptualization and successful implementation of graph topologies as continuous "soft prompts" for autoregressive Language Models. By projecting a GNN-derived neighborhood representation directly into an LLM's input embedding space, the authors provide a scalable, token-efficient mechanism to align complex graph structures with natural language reasoning, bypassing the severe limitations of purely text-based graph serialization.

### Related Work Positioning
This work intersects two primary, rapidly evolving lines of research in graph-language multimodal learning:
- **LLMs as GNN Feature Encoders**: It builds upon works like Chai et al. (2023, *Graphllm*) and He et al. (2023, *Explanations as Features*), which utilize LLMs to process textual node attributes before passing them into GNNs.
- **Graph-Text Alignment**: It is closely related to works like Brannon et al. (2023, *ConGraT*) and Zhao et al. (2022), which attempt to align or jointly train graph and text modalities for downstream performance enhancement.
- **Differentiation**: Unlike prior methods that treat the LLM merely as an upstream text feature extractor for a dominant GNN, or systems that force LLMs to read graphs by turning edges into literal text sentences, *GraphPrompter* uniquely treats the GNN's continuous output as a prefix soft-prompt, establishing the LLM as the final predictive authority guided by topological vectors.

### Evaluation
- **Datasets**: 
  - Cora (Citation network)
  - Citeseer (Citation network)
  - Pubmed (Citation network)
  - Ogbn-arxiv (Citation network)
  - Ogbn-products (E-commerce co-purchasing network, rigorously down-sampled from 2M nodes / 61M edges to a tractable subgraph of 54k nodes and 74k edges).
- **Metrics**: Accuracy (%).
- **Baselines**:
  - GAT (Veličković et al., 2017)
  - Zero-Shot (Frozen LLM directly processing textual attributes)
  - Soft Prompt Tuning (LLM with tunable standard soft prompts, no graph topology)
  - Fine-tuning + LoRA (Pure text-based LLM fine-tuned via LoRA)
  - Subgraph Prompt Tuning (Ablation/variant using structural prompts without full architecture alignment)
- **Superiority Claim**: *GraphPrompter* combined with LoRA strictly outperforms pure GNNs, pure zero-shot LLMs, and text-only LoRA fine-tuning across all tested benchmark datasets for both Node Classification and Link Prediction. It demonstrates particular superiority in dense semantic settings (where both Title and Abstract text are provided) as well as sparse settings (Title only), achieving peak performances like 94.80% accuracy on PubMed (Node Classification) and 91.67% on Citeseer (Link Prediction). 

### Pros & Cons
**Strengths**
- **Token Efficiency and Scalability**: By compressing multi-hop graph structures into dense vector representations rather than serialized text, the method neatly sidesteps the context-window bottlenecks that usually plague LLM-based graph reasoning. 
- **Modular Plug-and-Play Design**: The architecture is highly agnostic; the specific GNN (GAT) or the specific LLM (LLaMA-2) can easily be swapped out for more advanced or domain-specific models as the field evolves, without fundamentally changing the projection and soft-prompting pipeline.

**Limitations**
- **Heavy Computational Overhead for Subgraph Extraction**: Extracting and processing discrete 3-hop subgraphs for every single node introduces substantial memory and computational bottlenecks, which is explicitly evidenced by the authors' need to drastically down-sample the Ogbn-products dataset (from 2 million nodes to just 54k) to make the experiments feasible.
- **Inability to Generalize Zero-Shot**: The paper's own analysis reveals that a purely zero-shot LLM performs abysmally on graph tasks (scoring as low as 7.47% on Link Prediction for Ogbn-products). This indicates that the LLM fundamentally relies on task-specific LoRA fine-tuning and the explicit GNN prompt to function; it does not organically "understand" the graph structure off-the-shelf.

### Future Directions
- **Extension to Graph-Level Tasks**: The authors explicitly state the need to expand this framework beyond localized tasks (Node Classification, Link Prediction) to more complex, global graph-level tasks (e.g., Graph Classification, Graph Generation).
- **Scalability to Massive Networks**: Inferring from the forced sampling of the Ogbn-products dataset, a necessary future direction involves optimizing the subgraph extraction and memory allocation pipeline to allow soft-prompting on massive, multi-million node graphs without aggressive down-sampling.
- **Exploration of Alternative Prompt Fusions**: Future work could investigate deeper integration mechanisms beyond simple concatenation, such as cross-attention injection of graph vectors into intermediate LLM layers.