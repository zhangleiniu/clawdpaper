# Graph Neural Prompting with Large Language Models

### Quick Facts
- **Task**: Multiple Choice Question Answering (Commonsense and Biomedical Reasoning)
- **Category**: Retrieval-Augmented Generation (RAG) / Prompt Engineering / LLM Optimization / Graph Neural Networks
- **Contribution Type**: Method
- **Keywords**: Large Language Models, Knowledge Graphs, Prompt Tuning, Graph Neural Networks, Question Answering

### Research Gap
Existing methodologies that utilize Knowledge Graphs (KGs) to enhance language models typically require designing customized, fused model architectures followed by highly expensive joint pre-training over both text and graph modalities. When attempting to apply this paradigm to modern pre-trained Large Language Models (LLMs), it becomes highly problematic and computationally intractable due to the massive parameter scales involved; conversely, naïve direct-injection alternatives—such as flattening KG triples into the text context window—introduce significant noise and degrade performance. Thus, how to effectively and efficiently integrate grounded structural knowledge into off-the-shelf, frozen LLMs without resorting to architectural overhauls remains a critical open challenge.

### Proposed Method

**High-Level Intuition**
The core intuition behind Graph Neural Prompting (GNP) is to dynamically encode the rich structural and factual information of a Knowledge Graph into a continuous "soft prompt" vector that can simply be prepended to an LLM’s input sequence. By using a Graph Neural Network combined with a text-guided filtering mechanism to distill a retrieved subgraph into a single dense embedding, this approach allows the language model to implicitly "read" the topology of the KG without ever needing to parse raw, noisy triple text or undergo expensive parameter fine-tuning. This elegantly solves the dual problem of structural noise and computational bottleneck.

**Step-by-Step Pipeline**
The proposed Graph Neural Prompting framework operates through a meticulously designed multi-stage pipeline designed to bridge the gap between discrete graph structures and continuous textual representation spaces:

1. **Subgraph Retrieval and Entity Linking:** Given a multiple-choice reasoning instance (containing a question, answer options, and an optional context), the pipeline first executes an entity linking procedure. The textual tokens are mapped to corresponding entities within a massive knowledge graph (e.g., ConceptNet or UMLS). From these seed entities, a localized subgraph is extracted by retrieving the entities, their one-hop and two-hop neighbors, and the semantic relations connecting them. 
2. **Graph Neural Network Encoding:** The extracted subgraph is then processed by a standard Graph Attention Network (GNN). The node embeddings are initialized utilizing pre-trained semantic entity embeddings. The GNN recursively aggregates neighborhood features to produce updated node embeddings that successfully capture both the localized textual context and the broader complex relational topology of the subgraph.
3. **Internal Node Self-Attention:** Because the retrieved sub-graph inherently contains nodes that are functionally irrelevant to the specific reasoning task, the pipeline applies a self-attention mechanism over the GNN outputs. This layer identifies the relative significance of each node strictly using internal graph characteristics and implicit structural interactions.
4. **Cross-Modality Pooling Mechanism:** To further filter out graph noise specifically relative to the language task at hand, the method queries the frozen LLM's underlying dictionary to obtain representations for the input text tokens. These text embeddings are passed through a feed-forward neural network to align their dimensionality with the graph nodes. A cross-modality attention mechanism is then deployed, utilizing the internal graph node embeddings as the query and the transformed text embeddings as both the key and value. This precisely weights the graph nodes according to their semantic relevance to the current question. The weighted node embeddings are subsequently aggregated via average pooling to generate a single, holistic graph-level embedding.
5. **Domain Projection and Prompt Formulation:** The pooled graph-level embedding resides in a representational space distinct from the LLM’s expected input manifold. A Domain Projector—consisting of a non-linear multi-layer perceptron—maps this graph embedding into the exact dimensionality and semantic domain of the LLM's textual embedding space. This final vector output is the "Graph Neural Prompt."
6. **Task Inference and Self-Supervised Link Prediction:** The Graph Neural Prompt is concatenated as a soft prefix to the sequence of textual input token embeddings. This combined sequence is fed into the LLM (which remains frozen or is updated via parameter-efficient methods like LoRA) to generate the final answer probability distribution. Concurrently, to ensure the GNN does not lose its structural awareness during downstream QA fine-tuning, a self-supervised link prediction objective is calculated by masking edges in the subgraph and forcing the model to reconstruct them using a DistMult scoring formulation.

**Mathematical Foundation**
The methodology is formally grounded in a dual-objective optimization strategy and cross-modality attention mechanics:
- Standard LLM cross-entropy task objective: $\mathcal{L}_{llm} = -\log p(y|X,\Theta)$
- Graph Neural Network encoding phase: $H_1 = f_{GNN}(\mathcal{G}')$
- Graph internal self-attention representation: $H_2 = \text{Self-Attn}(H_1)$
- Text embedding dimension transformation: $\mathcal{T}' = \text{FFN}_1(\sigma(\text{FFN}_2(\mathcal{T})))$
- Cross-modality attention state calculation: $H_3 = \text{softmax}[H_2 \cdot (\mathcal{T}')^T / \sqrt{d_g}] \cdot \mathcal{T}'$
- Graph-level average pooling summarization: $H_4 = \text{POOL}(H_3)$
- Domain projector mapping output (Final Prompt): $Z = \text{FFN}_3(\sigma(\text{FFN}_4(H_4)))$
- Self-supervised link prediction objective: $\mathcal{L}_{lp} = \sum_{(e_h, r, e_t) \in \mathcal{E}_{mask}} (S_{pos} + S_{neg})$
- Joint unified loss function: $\mathcal{L} = \mathcal{L}_{llm} + \lambda \mathcal{L}_{lp}$

### Model / Architecture
The core architecture is fundamentally an asymmetric dual-encoder system bridging a lightweight Graph Neural Network and a massive, pre-trained transformer-based Large Language Model. The LLM backbone utilized in the experiments leverages the FLAN-T5 model variants (specifically the xlarge 3B parameter model and the xxlarge 11B parameter model). The graph encoder relies on a standard multi-layer Graph Attention Network (GAT). The critical novel architectural component is the interstitial "adapter" mechanism connecting the two: the cross-modality pooling module and the domain projector MLP. Instead of structurally altering the transformer's self-attention blocks to accommodate graph data (as seen in prior joint architectures), the GNN and Domain Projector act entirely as a prepended embedding generator. The generated continuous prompt interacts with the LLM solely through the standard input embedding layer, preserving the integrity and frozen parameters of the LLM architecture.

### Core Innovation
The primary technical innovation is the formulation of a plug-and-play, instance-level "soft prompt" generator that condenses complex Knowledge Graph subgraphs into text-aligned continuous vectors via cross-modality attention. By moving graph-text alignment out of the transformer's internal layers and into an external, text-guided pooling and projection mechanism, this work successfully mitigates the heavy computational burden of multi-modal LLM pre-training and completely bypasses the semantic noise introduced by raw text-based KG triplet injection.

### Related Work Positioning
This research directly positions itself at the intersection of Parameter-Efficient Fine-Tuning (PEFT) and Knowledge-Augmented Generation. 
- It fundamentally builds upon the continuous soft-prompting techniques introduced in *Prompt Tuning* (Lester et al., 2021) and *Prefix-Tuning* (Li & Liang, 2021). 
- It extends the reasoning scaffolding architectures established by *QAGNN* (Yasunaga et al., 2021) and *GreaseLM* (Zhang et al., 2022).
- It competes with concurrent direct-injection knowledge retrieval strategies like *KAPING* (Baek et al., 2023) and traditional KG Flattening approaches.
- GNP distinctly differentiates itself from all these works by proving that instance-specific graph topology can be highly compressed into parameter-efficient soft prompts via cross-modality pooling, yielding superior grounded reasoning without requiring joint structural pre-training or flattened text injection.

### Evaluation
- **Datasets**: 
  - Commonsense Reasoning domain (backed by ConceptNet): OpenBookQA (OBQA), AI2 Reasoning Challenge (ARC), Physical Interaction Question Answering (PIQA), RiddleSense (Riddle).
  - Biomedical Reasoning domain (backed by UMLS): PubMedQA (PQA), BioASQ.
- **Metrics**: Accuracy.
- **Baselines**: 
  - LLM-only (Zero-shot without prompts)
  - Prompt Designs (Hard manual prompts)
  - KG Flattening REL (Yasunaga et al., 2022)
  - KG Flattening BFS 
  - KAPING OH & TH (Baek et al., 2023)
  - Prompt Tuning (Lester et al., 2021)
  - LoRA (Hu et al., 2022)
  - Full Fine-Tuning (Upper bound reference)
- **Superiority Claim**: GNP demonstrates rigorous and comprehensive superiority across all tested datasets. Under the strict "LLM Frozen" setting, GNP dramatically outperforms both traditional Prompt Tuning and direct KG injection baselines (KAPING/Flattening), achieving an average relative improvement of +13.54% on the 11B model. More impressively, under the "LLM Tuned" setting, the combination of GNP with LoRA exceeds the performance of traditional, computationally exorbitant Full Fine-Tuning on 10 out of the 12 task-scale combinations evaluated.

### Pros & Cons
**Strengths**
- The framework is exceptionally modular and parameter-efficient. It enables billion-parameter models to leverage structured relational data via a highly lightweight domain projection, entirely removing the necessity for joint multi-modal pre-training.
- The dual-layered noise filtration system—utilizing internal graph self-attention followed by text-guided cross-modality attention—demonstrates remarkable effectiveness at preventing retrieved knowledge graphs from confusing the LLM, a severe limitation that actively degraded performance in the baseline injection methods.

**Limitations**
- The pipeline's success is heavily bottlenecked by the initial retrieval phase; it relies on external, static entity linking and rigid hop-based subgraph extraction. If the initial entity linker fails to resolve text to the correct KG nodes, the downstream GNN cannot recover the missing context.
- The architecture introduces complex hyperparameter sensitivity. The ablation studies reveal that optimal configurations for GNN depth and cross-modality pooling layers vary drastically from dataset to dataset (e.g., optimal GNN layers ranging unpredictably from 3 to 5 depending on the domain and model size).
- The methodology still mandates supervised downstream training to align the soft prompt space via the cross-entropy objective, thereby restricting its zero-shot out-of-the-box utility compared to purely natural-language instruction prompting frameworks.

### Future Directions
- Developing an end-to-end differentiable retrieval mechanism to replace the current heuristic, hop-based subgraph extraction, potentially minimizing cascading errors from faulty entity linking.
- Exploring mechanisms to stabilize the framework's hyperparameter sensitivity to create a more universal, dataset-agnostic domain projector.
- Expanding the Graph Neural Prompting evaluation beyond strict multiple-choice question answering to open-ended generative tasks, such as long-form summarization, dialogue generation, and multi-step mathematical reasoning.
- Investigating the efficacy of the GNP framework dynamically applied to temporal knowledge graphs to mitigate LLM hallucination regarding recent real-world events not present in their pre-training corpus.