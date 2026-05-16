# GraphWiz: An Instruction-Following Language Model for Graph Computational Problems

### Quick Facts
- **Task**: Graph computational problems (e.g., cycle detection, shortest path, subgraph matching, topological sort) via natural language explicit reasoning.
- **Category**: Large Language Models (LLMs), Graph Machine Learning, Instruction Tuning, Alignment.
- **Contribution Type**: Method / Dataset / Benchmark
- **Keywords**: Graph Algorithms, Large Language Models, Instruction Tuning, Direct Preference Optimization, Explicit Reasoning

### Research Gap
Current approaches for solving graph computational tasks with Large Language Models predominantly rely on prompt engineering applied to closed-source systems like GPT-4 or PaLM 2, which struggle to comprehend entire graph structures beyond superficial local subgraphs. Furthermore, existing methods either limit graphs to trivial sizes due to context length constraints or completely lack the capability to output, control, and verify an explicit, transparent reasoning process. This makes it impossible to determine whether the model is logically deducing answers via valid algorithmic paths or simply making lucky guesses, highlighting the absence of a capable open-source language model specialized in accurate, interpretable graph problem-solving.

### Proposed Method

**High-Level Intuition**
To bridge the gap between natural language understanding and algorithmic graph theory, language models must be taught the sequential logic of graph algorithms rather than just being penalized for incorrect final answers. The core idea behind GraphWiz is to generate a comprehensive corpus of graph problems paired with explicit step-by-step reasoning paths, allowing the model to internalize the structural traversal of graphs (such as tracking visited nodes or accumulating edge weights). By first instruction-tuning the model to mimic diverse, correct reasoning traces and then applying preference optimization to explicitly penalize logically flawed or hallucinated paths, the model learns a robust, algorithmic "chain of thought" that effectively mirrors human or algorithmic graph problem-solving.

**Step-by-Step Pipeline**
1. **Graph Problem Generation**: The pipeline begins by generating a diverse set of synthetic graph problems across nine distinct tasks (e.g., Cycle Detection, Connectivity, Maximum Flow) using the Erdős-Rényi (ER) random graph model. Constraints are applied to vary node counts (ranging from 2 to 100) and edge densities to ensure a spectrum of difficulty. Graphs are textually encoded into prompts by specifying the number of nodes and listing the edges as tuples (e.g., `(u, v)`).
2. **Initial Reasoning Path Bootstrapping**: Due to the lack of existing datasets with explicit reasoning for graph algorithms, the authors utilize a 2-shot Chain-of-Thought (CoT) prompting strategy on GPT-4 to generate initial step-by-step reasoning paths for these problems. Responses are sampled multiple times at a high temperature to encourage diversity. Only the paths leading to the correct final algorithmic answer are retained.
3. **Self-Augmentation and Rejection Sampling**: Because GPT-4 performs poorly on more complex tasks (like Maximum Flow), yielding very few correct samples, a smaller LLM ($M^1$, based on LLaMA 2-13B) is fine-tuned on the initial GPT-4 dataset. This model is then used to augment the corpus via rejection sampling—generating up to 30 varied reasoning paths per problem and retaining the correct ones to heavily boost both volume and diversity.
4. **Diverse Reasoning Path Selection**: To prevent redundancy, string-based strategies (Edit distance, TF-IDF, Jaccard similarity) and semantic-based strategies (Sentence-BERT cosine similarity, K-means clustering) are applied to filter the generated paths. The longest correct reasoning path is designated as the "anchor," and maximally diverse valid paths are selected to form the final `GraphInstruct` dataset, containing over 72,000 reasoning paths.
5. **Phase 1: Mixed-Task Instruction Tuning (SFT)**: Open-source foundational models (LLaMA 2 or Mistral) undergo Supervised Fine-Tuning on all nine tasks simultaneously. The model learns to map the textual graph representation and task prompt to the step-by-step reasoning paths.
6. **Phase 2: DPO Alignment**: To refine the model's logic, Direct Preference Optimization (DPO) is applied. For a newly generated set of graph problems, the SFT model infers multiple paths. The longest correct path is chosen as the preferred sample ($\mathcal{R}_w$). To select a challenging dispreferred sample ($\mathcal{R}_l$), the system identifies the incorrect paths closest to the preferred path using the earlier similarity metrics, utilizing majority voting to select the most common logical fallacy. The model is then trained to maximize the margin between these preferred and dispreferred paths.

**Mathematical Foundation**
- Supervised Fine-Tuning Objective: 
$\mathcal{L}_{LM} = -\sum_{i=1}^{N} \sum_{j=1}^{M} \log P(\mathcal{R}_{i,j} | \mathcal{G}_i, Q_i; \theta)$
- Direct Preference Optimization (DPO) Objective: 
$\mathcal{L}_{DPO}(\mathcal{M}(\theta); \mathcal{M}(\theta)_{sft}) = -\mathbb{E}_{(x, \mathcal{R}_{w}, \mathcal{R}_{l}) \sim D} \left[ \log \sigma \left( \beta \log \frac{\mathcal{M}(\theta)(\mathcal{R}_{w}|x)}{\mathcal{M}(\theta)(\mathcal{R}_{l}|x)} - \beta \log \frac{\mathcal{M}(\theta)_{sft}(\mathcal{R}_{w}|x)}{\mathcal{M}(\theta)_{sft}(\mathcal{R}_{l}|x)} \right) \right]$

### Model / Architecture
- **Model type and variant**: The core models are decoder-only Large Language Models based on the LLaMA 2 (7B and 13B parameters) and Mistral (7B parameters) architectures. 
- **Key components and how they interact**: The architecture relies on standard autoregressive transformer blocks. The model takes a concatenated input of the instruction, a text-based serialized graph representation, and the query, then autoregressively generates a continuous sequence of tokens that represent the step-by-step reasoning path culminating in the final answer.
- **Novel components**: The underlying transformer architecture is not fundamentally altered. The novelty lies entirely in the specialized, two-phase training regime (Mixed-Task SFT combined with rigorous, hard-negative mined DPO for structural algorithms) and the textual prompt formulation that bounds graph representations within the strict token limits of current open-source models.

### Core Innovation
GraphWiz pioneers the combination of data-augmented instruction tuning and Direct Preference Optimization (DPO) specifically tailored for deterministic graph algorithmic reasoning. By generating a specialized dataset (GraphInstruct) that maps textual graphs to explicit step-by-step logical traces, and subsequently aligning the model against its own closest algorithmic errors, this approach allows 7B-parameter open-source models to significantly outperform GPT-4 on complex NP-complete and polynomial graph tasks.

### Related Work Positioning
- This paper builds upon prior attempts to integrate graphs with language models, directly following works like "Talk like a Graph" (Fatemi et al., 2023) and "Can Language Models Solve Graph Problems in Natural Language?" (Wang et al., 2023, NLGraph).
- It also operates concurrently with representation-alignment approaches such as GraphLLM (Chai et al., 2023) and GraphGPT (Tang et al., 2023).
- GraphWiz differentiates itself from all of them by eschewing heavy reliance on closed-source model prompt engineering or opaque embedding alignment, instead offering a fully open-source framework trained explicitly to articulate verifiable, step-by-step algorithmic reasoning paths for graph tasks of varying complexities.

### Evaluation
- **Datasets**: 
  - GraphInstruct (Introduced in this paper: 17,158 graph-question training pairs, 72,785 reasoning paths, 3,600 test pairs across 9 tasks, sourced via ER random graphs and GPT-4/LLaMA-2 augmentation).
  - NLGraph (Wang et al., 2023; subset used for zero-shot transfer testing on Cycle, Flow, and Shortest Path).
  - Additional out-of-distribution graphs: Barabási–Albert, Path, Star, and Complete graphs (200 examples each).
- **Metrics**: Task Accuracy (exact match of the final derived answer after the reasoning process is completed).
- **Baselines**:
  - GPT-4 (OpenAI, 2023)
  - GPT-3.5 (OpenAI, 2023)
  - Graph Convolutional Network - GCN (Kipf and Welling, 2017)
  - Graph Isomorphism Network - GIN (Xu et al., 2019)
  - Graph Attention Network - GAT (Veličković et al., 2017)
  - Naive SFT (The same baseline LLMs trained only on direct answers without reasoning paths).
- **Superiority Claim**: GraphWiz (especially the Mistral-7B and LLaMA-2 13B DPO variants) significantly outperforms GPT-4, GPT-3.5, and task-specific GNNs in zero-shot settings across linear, polynomial, and NP-complete graph tasks on textually serialized graphs, excelling particularly when full explicit reasoning and interpretability are required.

### Pros & Cons
**Strengths**
- The integration of Direct Preference Optimization (DPO) using algorithmically-mined hard-negative paths represents a highly effective way to penalize hallucinated reasoning in LLMs, allowing relatively small 7B parameter models to exceed state-of-the-art 1T+ parameter models.
- The framework demonstrates robust zero-shot cross-task and cross-dataset generalization; models trained exclusively on NP-complete tasks (Hamilton Path, Subgraph Matching) successfully transferred strong baseline reasoning capabilities to lower-complexity, unseen tasks like Cycle Detection.

**Limitations**
- The model exhibits a strict upper bound regarding context length and complexity scaling; performance drastically plummets on mathematically intensive tasks like Shortest Path when the graph exceeds 60 nodes, as the model defaults to exhaustive enumeration rather than efficient algorithmic heuristics.
- The model suffers from severe overfitting risks tied to data volume; on specific tasks like Maximum Triangle Sum and Hamilton Path, increasing the ratio of reasoning paths to graphs actually degraded accuracy, suggesting that the model rote-memorized specific traversal patterns at the expense of generalized reasoning.
- Textual serialization of edges via tuples is highly token-inefficient, inherently preventing this framework from scaling to massive real-world graphs containing thousands of nodes.

### Future Directions
- Developing novel, token-efficient model architectures or graph serialization methods that can bypass the strict context-window limitations, allowing reasoning over massive real-world graph structures.
- Exploring joint-training paradigms that seamlessly fuse Graph Neural Networks (GNNs) with LLMs to offload intensive numerical and spatial computations to the GNN, leaving high-level logical reasoning to the language model.
- Investigating the underlying causes of task-specific performance degradation during DPO alignment, and refining preference optimization hyper-parameters to ensure reasoning improvements are monotonically positive across all graph algorithms.
- Expanding on cross-task transferability to map out how learning complex NP-complete structural reasoning can systematically bootstrap performance on simpler polynomial routing tasks.