# Language is All a Graph Needs

### Quick Facts
- **Task**: Node classification and link prediction on graphs.
- **Category**: Generative Graph Learning, Large Language Models (LLMs), Graph Machine Learning.
- **Contribution Type**: Method
- **Keywords**: Graph Language Model, Instruction Tuning, Natural Language Prompts, Generative Graph Learning, Multi-Task Learning.

### Research Gap
Prior works attempting to apply Large Language Models to graph data either rely on complex multi-model pipelines where LLMs serve merely as feature extractors for downstream Graph Neural Networks (GNNs), causing them to inherit inherent GNN limitations like over-smoothing, or they modify Transformer architectures with computationally heavy, graph-specific attention mechanisms and spatial embeddings. These architectural modifications prevent models from directly observing multi-hop structural topology, forcing indirect representation of graph structures and artificially restricting context to local 1-hop neighborhoods due to immense computational costs. 

### Proposed Method

**High-Level Intuition**
Natural language is an exceptionally expressive medium inherently capable of describing highly complex, multi-relational geometric structures without requiring mathematical adjacency matrices. By verbally translating a node's topological context (such as intermediate connecting paths and multi-hop neighbors) into localized textual sentences, generative LLMs can directly interpret graph connections as a standard reading comprehension task. This paradigm avoids iterative message-passing bottlenecks and specialized architectural modifications, thereby establishing vanilla generative language models as unified foundation models capable of reasoning over graph networks.

**Step-by-Step Pipeline**
1. **Vocabulary Expansion and Feature Alignment**: The initial raw graph data consists of nodes, edges, adjacency matrices, and multi-modal features. The pipeline extracts default numerical node representations (such as Bag of Words for Cora, or Skip-gram for ogbn-arxiv). A Multi-Layer Perceptron (MLP) is used to project these continuous feature vectors into the exact dimensionality of the LLM's pre-trained token embeddings. A unique token is instantiated for each discrete node in the graph, and its projected vector is added into the LLM's vocabulary. This merges the graph's continuous structural attributes with the LLM's linguistic embedding space.
2. **Instruction Prompt Generation**: To present the structure to the LLM, the model systematically generates natural language descriptions centered around specific target nodes (central nodes). The prompt engineering considers three elements: the maximum hop level (up to 3 hops), the inclusion of meta-node or edge text features, and the inclusion of intermediate path nodes. 
3. **Neighbor Sampling**: Because LLMs possess strict context window limits (e.g., 512 tokens for Flan-T5), it is impossible to enumerate every high-order neighbor in densely connected graphs. InstructGLM applies localized random neighbor sampling to truncate the neighbor lists, ensuring the final text string remains within the maximum input length while maintaining representative topological awareness. 
4. **Input Assembly**: For each training step, the LLM receives an assembled prompt consisting of three distinct segments: a task-specific instruction prefix that outlines the goal, the structural description prompt containing the sampled multi-hop neighbors, and a targeted query asking for a class prediction.
5. **Generative Instruction Tuning**: The LLM is trained to output the exact natural language name of the category label rather than a one-hot classification vector. The model uses a standard language modeling objective (Negative Log-Likelihood) to update its weights across all concatenated multi-hop prompt variations.
6. **Auxiliary Self-Supervised Link Prediction**: To prevent the model from only learning structural representations for labeled nodes, an auxiliary self-supervised link prediction task is introduced. In a multi-task learning configuration, the LLM is prompted to determine whether a randomly selected candidate node is connected to a central node within a specific hop distance. This forces the model to learn generalized topological representations for the entire graph.

**Mathematical Foundation**
- General graph definition: $\mathcal{G} = (\mathcal{V}, \mathcal{A}, \mathcal{E}, \{\mathcal{N}_v\}_{v \in \mathcal{V}}, \{\mathcal{E}_e\}_{e \in \mathcal{E}})$
- Textual graph prompt for central node $v$: $\mathcal{I} = \mathcal{T}(v, \mathcal{A}, \{\mathcal{N}_v\}_{v \in \mathcal{V}}, \{\mathcal{E}_e\}_{e \in \mathcal{E}})$
- Complete concatenated input string: $\mathbf{x} = \text{Concatenate}(\mathcal{P}; \mathcal{I}; \mathcal{Q})$
- Generative output sequence: $P_{\theta}(\mathbf{y}_{j} \mid \mathbf{x}, \mathbf{y}_{< j}) = \text{LLM}_{\theta}(\mathbf{x}, \mathbf{y}_{< j})$
- Training objective (Negative Log-Likelihood Loss): $\mathcal{L}_{\theta} = -\sum_{j=1}^{|\mathbf{y}|} \log P_{\theta}(\mathbf{y}_{j} \mid \mathbf{x}, \mathbf{y}_{< j})$

### Model / Architecture
The framework is built entirely upon un-modified, pre-trained generative Large Language Models. Two specific model variants are evaluated: an encoder-decoder architecture (Flan-T5, in both base and large sizes) and a decoder-only architecture (Llama-v1-7b, utilizing Low-Rank Adaptation (LoRA) for parameter-efficient fine-tuning). The central architectural trait is that no novel graph-specific attention layers, message-passing layers, or positional graph embeddings are added. The interaction between nodes is resolved strictly via the standard self-attention mechanisms operating over the newly injected node tokens and standard natural language text tokens. The only structural modification to the architecture is the expansion of the token embedding matrix to accommodate the dataset-specific numerical node vectors, allowing the language model to natively digest graph features as text.

### Core Innovation
InstructGLM demonstrates that the structural topology of graphs can be completely subsumed by textual description, eliminating the need for complex, domain-specific graph neural network architectures. By translating localized multi-hop subgraphs into natural language instruction prompts, the model allows vanilla LLMs to perform generative graph learning that matches or exceeds specialized message-passing algorithms.

### Related Work Positioning
This paper positions itself at the intersection of Instruction Tuning for LLMs and Graph Representation Learning.
- It builds fundamentally upon foundational generative language models like T5 (Raffel et al., 2020) and Llama (Touvron et al., 2023), as well as multi-modal prompt reformulations such as P5 in recommender systems (Geng et al., 2022).
- It competes against concurrent LLM-graph hybrids such as GNN-LLM distillation methods (Mavromatis et al., 2023) and zero-shot structural text prompting like GPT4Graph (Guo et al., 2023). 
- InstructGLM differentiates itself by refusing to rely on frozen zero-shot capabilities or multi-stage GNN distillation. Instead, it proves that explicit instruction-tuning of a solitary generative LLM over structurally descriptive multi-scale prompts allows the language model to implicitly learn graph topologies and establish itself as a standalone graph foundational model.

### Evaluation
- **Datasets**: 
  - ogbn-arxiv (169,343 nodes, 1,166,243 edges, OGB Citation network)
  - Cora (2,708 nodes, 5,429 edges, Citation network)
  - PubMed (19,717 nodes, 44,338 edges, Citation network)
- **Metrics**: Accuracy
- **Baselines**: 
  - DRGAT (Zhang et al., 2022a)
  - RevGAT (Li et al., 2021)
  - GraphSAGE (Hamilton et al., 2017)
  - Graphormer (Ying et al., 2021)
  - SGFormer (Wu et al., 2023)
  - GCN (Kipf and Welling, 2016)
- **Superiority Claim**: InstructGLM systematically outperforms all top-ranked single-model GNN baselines and Graph Transformers on the ogbn-arxiv, Cora, and PubMed datasets in standard data splits. Furthermore, it explicitly exhibits data efficiency superiority, outperforming all baselines (achieving state-of-the-art results) on the PubMed dataset in an extreme low-label-ratio setting where only 60 labeled training nodes (0.3%) are provided.

### Pros & Cons
**Strengths**
- Substantially reduces the architectural complexity of graph learning by providing a pure NLP interface; modifying a model's structural receptive field simply requires updating the textual instruction prompt rather than designing complex new jumping-knowledge networks or altering the underlying neural architecture.
- Enjoys extremely high scalability compared to message-passing paradigms. Because structurally complete subgraphs are localized into discrete text strings, InstructGLM allows for truly independent gradient propagation and standard mini-batch training, sidestepping the massive communication overheads and recursive "neighborhood explosion" bottlenecks that plague large-scale GNN training.

**Limitations**
- Inherently bounded by the fixed maximum token input lengths of the chosen foundational LLMs (e.g., 512 tokens for Flan-T5). Accommodating densely connected high-order multi-hop subgraphs within a single text sentence forces aggressive and potentially lossy random neighbor sampling.
- Explicitly translating topological matrices into exhaustive text strings severely bloats the raw size of the dataset. Consequently, this leads to exceptionally high inference latency—for instance, inference on a single instruction prompt requires 450 milliseconds using Llama-7B, rendering it highly inefficient for real-time inference on massive graph structures compared to optimized numerical matrix multiplications.

### Future Directions
- Exploring advanced Chain-of-Thought (CoT) prompting techniques wherein the LLM is instructed to explicitly summarize graph structural information and generate logically reasoned intermediate steps for graph tasks.
- Integrating InstructGLM into iterative multi-model training pipelines (such as GLEM) or utilizing the model to distill rich textual structural knowledge into faster, lightweight off-the-shelf GNNs for production-grade inference speed.
- Extending the methodology beyond citation networks to tackle more complex structural tasks, such as logical relation-based question answering on multi-relational Knowledge Graphs.
- Evolving the NLP interface into a fully multi-modal environment by inserting visual, acoustic, or domain-specific tokens (e.g., chemical formulation languages) as meta-node features directly into the text instructions.