# Let's Ask GNN: Empowering Large Language Model for Graph In-Context Learning

### Quick Facts
- **Task**: Graph In-Context Learning (Node Classification, Link Prediction, Conditional Text Generation)
- **Category**: Graph Neural Networks (GNNs) / Large Language Models (LLMs)
- **Contribution Type**: Method
- **Keywords**: Textual Attributed Graphs (TAGs), Large Language Models (LLMs), Graph Neural Networks (GNNs), In-Context Learning (ICL), Node Classification

### Research Gap
Prior approaches to integrating Textual Attributed Graphs (TAGs) with Large Language Models (LLMs) either rely on simple text-based serialization of k-hop neighbors—which misses broader network signals and introduces noise—or use Graph Neural Networks (GNNs) to create dense graph tokens, which creates a severe modality misalignment between graph structural representations and pre-trained text spaces. A method is needed that effectively injects both complex graph structural information and task supervision signals into LLMs, leveraging context efficiently without requiring extensive fine-tuning or struggling with token-space misalignment.

### Proposed Method

**High-Level Intuition**
AskGNN bridges the gap between sequential text processing and graph-structured data by utilizing In-Context Learning (ICL) enhanced by a structure-aware GNN. Instead of transforming the graph topology into raw text or forcing the LLM to process non-text structural tokens, this approach employs a GNN to score and retrieve the most structurally and semantically relevant labeled nodes to serve as few-shot in-context examples. This strategy leverages the LLM's natural strength in few-shot reasoning while offloading complex topological pattern recognition to a specialized GNN retriever, which is explicitly optimized using the LLM's own generative feedback.

**Step-by-Step Pipeline**
1. **Node Representation Extraction:** The process begins with a Textual Attributed Graph (TAG), where each node contains a text document and edges represent relationships. A GNN encodes both the structural information (derived from the adjacency matrix) and the initial textual features of all nodes to generate rich structural embeddings for both a target query node and all candidate labeled nodes.
2. **Initial Candidate Retrieval:** For a given query node, the system uses the GNN embeddings to calculate cosine similarity across the graph. It retrieves an initial candidate pool consisting of the top-K most similar labeled document node-label pairs.
3. **LLM Feedback Quantification:** To evaluate the actual usefulness of these retrieved examples, the framework queries an LLM individually for each candidate. It calculates a distinct "utility score" for each candidate example. This score is derived from the inverse of the LLM's predictive perplexity when the LLM is tasked with predicting the correct label for the query node using only that specific candidate as context.
4. **Learning-to-Retrieve (L2R) Optimization:** The candidate examples are ranked in descending order based on their perplexity-derived utility scores. This ranked list serves as a direct supervision signal to fine-tune the GNN retriever. A contrastive feedback loss function is computed to pull the GNN representations of highly useful, low-perplexity examples closer to the query node representation, pushing away less useful ones. This is combined with a standard node classification cross-entropy loss to ensure the GNN retains broad global structural awareness.
5. **Inference via ICL Prompting:** During the final inference phase, the fully optimized structure-enhanced GNN retriever selects the optimal subset of labeled examples from the graph. These examples are mapped into a predefined textual prompt template alongside the text of the query node. 
6. **Final Prediction:** The LLM reads the constructed prompt and generates the final prediction (such as the node class or link existence) using standard In-Context Learning, requiring zero parameter updates to the LLM itself.

**Mathematical Foundation**
- Retrieval function: $\mathcal{D}_q = R(x_q, \mathcal{D}, \mathcal{G})$
- LLM inference generation: $\hat{y}_q = \text{LLM}(T(\mathcal{D}_q, x_q))$
- Top-K Selection based on embedding similarity: $\{(x_k, y_k)\}_{k=1}^K = \text{TopK}_{i \in [M]} \operatorname{sim}(\mathbf{h}_q, \mathbf{h}_i)$
- Utility score derived from LLM feedback: $s(e) = \frac{\frac{1}{\text{PPL}(y_q)}}{\sum_{y_c \in \mathcal{Y}} \frac{1}{\text{PPL}(y_c)}}$
- Perplexity of the target class prediction: $\text{PPL}(y_c) = \exp \left\{ -\frac{1}{|y_c|} \sum_{v \in [|y_c|]} \log p(w_v \mid w_{< v}, x_q, e) \right\}$
- Feedback loss for retriever optimization: $\mathcal{L}_{\text{feedback}} = -\sum_{q \in [M]} \sum_{k \in [K]} \log \frac{e^{\operatorname{sim}(\mathbf{h}_q, \mathbf{h}_k)}}{\sum_{j=0}^{K} e^{\operatorname{sim}(\mathbf{h}_q, \mathbf{h}_j)}}$
- Standard graph node classification loss: $\mathcal{L}_{\text{clf}} = -\sum_{i \in [N]} \text{Cross-Entropy}(x_i, y_i)$
- Joint Training Objective: $\mathcal{L} = \beta \times \mathcal{L}_{\text{feedback}} + (1 - \beta) \times \mathcal{L}_{\text{clf}}$

### Model / Architecture
The core architecture of AskGNN is decoupled, consisting of a trainable Structure-Enhanced Retriever (SE-Retriever) and a completely frozen inference LLM. 
- **Model Type and Variant:** The framework is model-agnostic regarding the LLM, tested extensively with Qwen1.5 (7B to 72B), Llama3-70B, and Mistral-8x7B (MoE). For the GNN retriever backbone, GraphSAGE is primarily utilized due to its inductive capabilities.
- **Key Components:** The GNN processes the graph adjacency matrix and tokenized textual features to output latent node embeddings. These embeddings inform a K-Nearest Neighbors (k-NN) similarity search to fetch prompt contexts.
- **Novel Components:** The primary architectural innovation is the dynamic Learning-to-Retrieve (L2R) loop bridging the LLM and the GNN. The system introduces a perplexity-based utility scoring module that quantifies how helpful an ICL example actually is to the LLM. This score provides a continuous, differentiable training signal (via a feedback loss mechanism) back to the GNN retriever. Consequently, the GNN is optimized not merely for traditional topological node classification, but explicitly for selecting contextual nodes that maximize the frozen LLM's downstream reasoning success.

### Core Innovation
AskGNN introduces a Learning-to-Retrieve (L2R) algorithm driven by generative LLM feedback to train a GNN retriever for graph In-Context Learning. By ranking candidate nodes based on how much they reduce the LLM's target prediction perplexity, and subsequently fine-tuning the GNN to retrieve these high-utility nodes, it successfully circumvents both the token-misalignment issue of graph-encoders and the topological blindness of pure-text serializers.

### Related Work Positioning
This paper belongs to the intersection of Graph Representation Learning and LLM In-Context Learning.
- **Preceding Work:** Builds upon fundamental GNN research (Kipf & Welling, 2017; Hamilton et al., 2017) and text-serialization approaches for graphs like *K-Hop* (Chen et al., 2024b) and *Graph-CoT* (Jin et al., 2024a).
- **Concurrent/Competing Approaches:** Competes directly with graph projection and instruction-tuning methods like *InstructGLM* (Ye et al., 2024) and *InstructGraph* (Wang et al., 2024), which attempt to align GNN tokens directly into the LLM latent space.
- **Differentiation:** Unlike projection methods that require computationally expensive modality alignment and extensive fine-tuning of language model parameters, AskGNN keeps the LLM completely frozen; it instead translates structural knowledge into strategically retrieved, purely textual ICL examples using a uniquely optimized GNN retriever.

### Evaluation
- **Datasets**: 
  - ogbn-arxiv (169,343 nodes, 1,166,243 edges; Citation network)
  - ogbn-products (2,449,029 nodes, 61,859,140 edges; Amazon co-purchasing network)
  - arxiv2023 (46,198 nodes, 78,548 edges; Recent citation network)
- **Metrics**: 
  - Accuracy (for node classification and link prediction tasks)
  - ROUGE-L (for conditional text generation tasks)
  - Perplexity (PPL) (utilized internally for utility scoring)
- **Baselines**: 
  - GCN (Kipf and Welling, 2017)
  - GraphSAGE (Hamilton et al., 2017)
  - GraphSAINT (Zeng et al., 2020)
  - K-Hop (Chen et al., 2024b)
  - Graph-CoT (Jin et al., 2024a)
  - InstructGLM (Ye et al., 2024)
  - InstructTuning (Zheng et al., 2024)
  - Zero-Shot (Chen et al., 2024c)
  - Few-Shot (Rand.) (Chen et al., 2024c)
  - Few-Shot (k-NN) (Lewis et al., 2020)
- **Superiority Claim**: AskGNN consistently outperforms all baseline methods (including bare GNNs, text-serialization, graph projection, and standard semantic ICL methods) on node classification tasks across low-data regimes where only 1%, 5%, or 10% of nodes are labeled. It proves exceptionally dominant when paired with highly capable foundational LLMs (e.g., Llama3-70B), achieving state-of-the-art accuracy without requiring the heavy computational burden of instruction tuning.

### Pros & Cons
**Strengths**
- Solves the modality alignment problem elegantly by utilizing the GNN strictly as a sophisticated data retriever, allowing the LLM to process pure natural language text while still mathematically benefiting from complex, multi-hop graph topology.
- The perplexity-based utility scoring provides a brilliant self-supervised signal from the LLM back to the GNN, creating a dynamic feedback loop between two fundamentally disparate model architectures without requiring end-to-end differentiable backpropagation through the LLM.

**Limitations**
- High sensitivity to underlying raw data quality; noisy or low-quality text attributes (such as uninformative product descriptions in ogbn-products) can severely distort the LLM's feedback mechanism, subsequently degrading the retriever's training phase.
- Constrained by the context window limits of current open-source LLMs, artificially restricting the maximum number of ICL examples that can be retrieved and injected into the prompt (capped at 45 examples in the authors' experiments), limiting scalability for dense neighborhoods.
- Heavily dependent on the quality of the initial GNN representations; if the underlying structure encoder is inherently poor or untuned, it will fail to retrieve useful examples, acting as a bottleneck for the entire text-generation pipeline.

### Future Directions
- Extending the AskGNN framework to handle dynamic graph analysis, where the network structure and textual attributes evolve over time, requiring temporal GNN integration.
- Exploring the integration of LLMs with ultra-long context windows to drastically scale up the number of ICL examples retrieved, potentially capturing much larger subgraphs without truncation.
- Applying the L2R methodology to a broader range of complex, non-classification graph-based applications, such as knowledge graph reasoning or complex logical query answering.