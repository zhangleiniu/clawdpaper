# LLMs as Zero-shot Graph Learners: Alignment of GNN Representations with LLM Token Embeddings

### Quick Facts
- **Task**: Zero-shot graph machine learning (Node Classification, Link Prediction)
- **Category**: Graph Neural Networks, Large Language Models, Contrastive Learning, Representation Alignment
- **Contribution Type**: Method
- **Keywords**: Zero-shot Learning, Graph Neural Networks, Large Language Models, Representation Alignment, Contrastive Learning

### Research Gap
Existing graph machine learning techniques, including self-supervised pre-training and graph prompt learning, suffer from weak transferability and still heavily depend on fine-tuning with task-specific labels, thereby limiting their effectiveness in zero-shot cross-task and cross-dataset scenarios. Furthermore, recent attempts to use Large Language Models (LLMs) as zero-shot graph predictors struggle with instability because they fail to produce transferable graph representations that natively align with the disparate textual semantic spaces of the LLMs.

### Proposed Method

**High-Level Intuition**
The core idea is to explicitly bridge the semantic discrepancy between structural graph representations and the innate textual vocabulary of Large Language Models to enable genuinely zero-shot graph reasoning. Rather than fine-tuning the LLM or relying on complex textual descriptions of graph topologies, this method forces the Graph Neural Network (GNN) to learn an embedding space mathematically constrained by the principal components of the LLM's token embeddings. By achieving this alignment during pre-training, a simple linear layer can accurately project novel graph structures into token-like prompts, allowing the frozen LLM to naturally "read" unseen graphs and execute novel tasks without task-specific fine-tuning.

**Step-by-Step Pipeline**
1. **Node Feature Initialization**: Raw textual data associated with graph nodes (e.g., paper titles or product names) is encoded into a continuous vector space using a pre-trained BERT model to establish initial textual node features.
2. **Structural View Generation**: To encourage robust topological learning, two varied structural views of the input graph are generated via data augmentation. This is achieved using a Removing Edges (RE) strategy, which applies a random masking matrix to the adjacency matrix, and a Masking Node Features (MF) strategy, which applies a random mask vector to the BERT-encoded features.
3. **Graph Neural Network Encoding**: A GNN processes both augmented views to aggregate local neighborhood data, outputting initial structural representations for every node across both views.
4. **Instance-Wise Contrastive Learning**: An instance-level contrastive loss pushes the embeddings of the same node from different views closer together (positive pairs) while pushing apart embeddings of differing nodes (negative pairs), allowing the network to capture resilient graph topologies.
5. **Feature-Wise Contrastive Alignment**: To bridge the graph-to-text gap, Principal Component Analysis (PCA) is performed on the target LLM's predefined token embedding matrix. The GNN node representations are then mapped onto these principal components. A feature-wise contrastive loss is applied to the columns of this mapped matrix to break instance independence and explicitly align the graph representation distribution with the LLM's native semantic coordinate space.
6. **Token Projection**: A lightweight linear projector transforms the aligned node representations into a fixed number ($K$) of "graph token embeddings." For edge-level tasks, the representations of the connecting nodes are pooled prior to projection.
7. **Instruction Formatting and LLM Inference**: The generated graph tokens are inserted into a unified natural language instruction template as a soft prompt (e.g., `<Token 1> ... <Token K>`). Combining these tokens with sparse node text and a list of candidate answers, the frozen LLM performs zero-shot reasoning to predict node classes or missing links.

**Mathematical Foundation**
- Graph augmentation (Removing Edges): $\widetilde{\mathbf{A}} = \mathbf{A} \circ \widetilde{\mathbf{R}}$
- Graph augmentation (Masking Features): $\widetilde{\mathbf{X}} = [x_1 \circ \widetilde{m}; x_2 \circ \widetilde{m}; \dots; x_N \circ \widetilde{m}]$
- Node encoding: $\mathbf{U}_* = f_{\text{GNN}}\left(\widetilde{\mathbf{X}}_*, \widetilde{\mathbf{A}}_*\right)$
- Instance-wise contrastive loss: $\mathcal{L}_{ins} = \frac{1}{2N} \sum_{i=1}^{N} \left[ \ell \left( \boldsymbol{u_i}, \boldsymbol{u_i}' \right) + \ell \left( \boldsymbol{u_i}', \boldsymbol{u_i} \right) \right]$
- PCA mapping of representations: $\widetilde{\mathbf{U}}_* = \mathbf{U}_* \times \mathbf{C}^\top$
- Feature-wise alignment loss: $\mathcal{L}_{fea} = \frac{1}{F_U} \sum_{i=1}^{F_U} \log \frac{e^{\theta(\boldsymbol{m_i}, \boldsymbol{n_i})/\tau}}{\sum_{j=1}^{F_U} \left[ e^{\theta(\boldsymbol{m_i}, \boldsymbol{m_j})/\tau} + e^{\theta(\boldsymbol{m_i}, \boldsymbol{n_j})/\tau} \right]}$
- Total training objective: $\mathcal{L} = \frac{1}{2} \left( \mathcal{L}_{ins} + \mathcal{L}_{fea} \right)$
- Linear projection to tokens: $\mathbf{H}_{token} = f_{\text{Linear}} \left( \mathbf{u_i} \right)$

### Model / Architecture
The framework, dubbed Token Embedding-Aligned Graph Language Model (TEA-GLM), integrates three primary components in a modular sequence. The base graph encoder is GraphSAGE, configured with two message-passing layers to extract structural patterns from subgraphs. The foundational language model is Vicuna-7B-v1.5, representing a standard instruction-tuned decoder-only LLM. Crucially, the parameters of the LLM are entirely frozen. The novel architectural component bridging these models is a task-agnostic linear projector that transforms continuous, high-dimensional GraphSAGE vectors into a small, discrete set of $K$ dimensional vectors matching the LLM's exact token embedding size. This bypasses the need for complex multi-layer perceptron adapters or graph-to-text sequence generators found in competing architectures.

### Core Innovation
TEA-GLM's primary innovation is its feature-wise contrastive learning objective that explicitly restricts the GNN's latent representation space using the principal components derived from an LLM’s token embeddings. By mathematically enforcing that graph structures map directly into the pre-existing textual coordinate axes of the LLM prior to any instruction tuning, the model achieves unprecedented cross-task and cross-dataset zero-shot generalizability without requiring task-specific fine-tuning or modifying the LLM's weights.

### Related Work Positioning
- This paper builds upon previous self-supervised GNN methods like GraphSAGE (Hamilton et al., 2017) and deep graph contrastive learning frameworks such as DGI (Velickovic et al., 2019) and GraphCL (Ying et al., 2021).
- It concurrently competes with recent efforts to unify graphs and LLMs, primarily GraphGPT (Tang et al., 2023) and LLaGA (Chen et al., 2024), as well as generalist graph transformers like OFA (Liu et al., 2024).
- TEA-GLM differentiates itself from these approaches by eliminating the need for expensive LLM instruction fine-tuning on graph datasets (unlike GraphGPT) and avoiding sequence-only representations that bypass GNN aggregation (unlike LLaGA), relying instead on an elegant geometric alignment of the latent spaces.

### Evaluation
- **Datasets**: Eight distinct datasets split across two domains. Citation Networks: Arxiv (169,343 nodes), Pubmed (19,717 nodes), Cora extended (25,120 nodes). E-commerce Networks (TAG benchmark): Book-Children (76,875 nodes), Book-History (41,551 nodes), Ele-Computer (87,229 nodes), Ele-Photo (48,362 nodes), Sports-Fitness (173,055 nodes).
- **Metrics**: Accuracy and Macro F1 for node classification; AUC (Area Under the Receiver Operating Characteristic Curve) for link prediction; Legality rate (percentage of LLM responses matching a valid candidate answer).
- **Baselines**:
  - GCN (Kipf and Welling, 2017)
  - GraphSAGE (Hamilton et al., 2017)
  - GAT (Velickovic et al., 2018)
  - DGI (Velickovic et al., 2019)
  - GKD (Yang et al., 2022)
  - GLNN (Zhang et al., 2022)
  - NodeFormer (Wu et al., 2022)
  - DIFFormer (Wu et al., 2023)
  - OFA (Liu et al., 2024)
  - Vicuna-7B-v1.5 (Chiang et al., 2023)
  - Vicuna-7B-SPT (Soft Prompt Tuning implementation)
  - GraphGPT (Tang et al., 2023)
  - LLaGA (Chen et al., 2024)
- **Superiority Claim**: TEA-GLM demonstrates dominant zero-shot superiority (tested purely on unseen target data without retraining) over all baseline models on entirely unseen datasets, excelling particularly when transferring across widely disparate topics (e.g., from citation graphs to completely unrelated e-commerce product graphs). It additionally outperforms competitors in cross-task capabilities, handling unseen link prediction tasks after being trained exclusively on node classification. 

### Pros & Cons
**Strengths**
- The feature-wise contrastive alignment strategy computationally elegantly solves the semantic mismatch between graph topologies and textual LLMs, generating a parameter-efficient soft prompt without computationally exorbitant fine-tuning.
- By limiting text inputs to bare essentials (e.g., node titles) and explicitly providing answer candidate sets within a unified template, the framework strongly mitigates LLM hallucinations, consistently achieving near-100% legality rates in its outputs across highly unfamiliar domains.

**Limitations**
- The methodology heavily relies on textually attributed graphs (requiring BERT pre-processing); its viability on strictly topological, text-less graph networks is neither established nor tested.
- As explicitly acknowledged by the authors, the methodology has strictly been evaluated on node-level and edge-level tasks; its efficacy and computational feasibility on broader, graph-level reasoning tasks (e.g., molecular property prediction) remain unverified.
- The success of the feature-wise contrastive alignment is somewhat sensitive to hyperparameter tuning, specifically the number of PCA principal components selected from the LLM, requiring careful calibration to capture sufficient embedding variance without introducing noise.

### Future Directions
- Formally designing instructions, implementing pooling methodologies, and executing empirical evaluations to validate TEA-GLM’s performance on complex graph-level tasks.
- Exploring the model's scalability and alignment stability when paired with significantly larger or structurally different foundational LLMs beyond the Vicuna-7B architecture.
- Investigating mechanisms to ingest richer, longer textual data (like full document texts) without causing the LLM to over-rely on textual semantics and ignore the carefully aligned graph structural tokens.