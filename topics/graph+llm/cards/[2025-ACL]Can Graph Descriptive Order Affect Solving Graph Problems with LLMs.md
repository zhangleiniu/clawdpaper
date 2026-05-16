# Can Graph Descriptive Order Affect Solving Graph Problems with LLMs?

### Quick Facts
- **Task**: Graph Reasoning (Connectivity, Cycle Detection, Hamilton Path, Shortest Path, Topological Sort, Node Classification)
- **Category**: Large Language Models, Prompt Engineering, Graph Representation Learning
- **Contribution Type**: Analysis / Method / Dataset
- **Keywords**: Large Language Models, Graph Reasoning, Prompt Engineering, Graph Description Order, Attention Bias

### Research Gap
Previous studies have extensively explored the graph reasoning capabilities of Large Language Models (LLMs) by experimenting with various structural encoding methods (e.g., edge lists versus adjacency matrices) and carefully designed prompting techniques (e.g., Chain-of-Thought). However, a critical confounding factor has been entirely overlooked: the sequential textual order in which graph descriptions (the lists of nodes and edges) are presented to the model. Prior work almost universally defaults to randomly arranged graph descriptions, failing to recognize that the order in which graph components are expressed dictates the sequential input to the LLM's transformer attention mechanism, fundamentally altering the model's spatial and structural perspective of the graph.

### Proposed Method

**High-Level Intuition**
Large Language Models process text linearly, relying heavily on positional encodings and self-attention mechanisms to map dependencies between tokens. Because graphs are fundamentally non-sequential, non-Euclidean data structures, flattening them into natural language introduces an artificial sequence. When this sequence is randomly ordered, the LLM suffers from "attention bias," struggling to connect relevant local sub-structures that are scattered arbitrarily across the input context. By deliberately ordering the textual description of the graph using algorithmic traversal strategies (like Breadth-First Search) or probability distributions (like PageRank), this method explicitly aligns the text sequence with the graph's underlying topological structure. This pre-computation reduces the cognitive load on the LLM, guiding its attention naturally along hierarchical paths, deep branches, or clusters of structural importance, thereby significantly enhancing its deductive reasoning capabilities.

**Step-by-Step Pipeline**
1. **Task Formulation and Data Generation**: The framework defines six distinct graph reasoning tasks varying in complexity: Connectivity Detection, Cycle Detection, Hamilton Path, Shortest Path, Topological Sort, and Node Classification. For traditional structural tasks, synthetic unweighted and weighted graphs are generated using the Erdos-Rényi algorithm (nodes between 5 and 15, connection probability of 0.3) and strictly filtered to ensure valid solutions exist. For node classification, real-world citation networks (CORA, Citeseer, Pubmed) are utilized, with subgraphs constrained to 50 nodes via Ego-graph (3-hop distance) and Forest Fire sampling techniques.
2. **Algorithmic Graph Ordering**: Instead of randomly shuffling edges, the system applies four distinct ordering algorithms to the graph components. The traversal-based orders include Breadth-First Search (BFS) starting from a random root node to provide a level-by-level hierarchical sequence, and Depth-First Search (DFS) for recursive, deep exploration. To prevent disjointed coverage, BFS and DFS are executed on the dual graph, ensuring every edge is accounted for. The probability-based orders include PageRank (PR), which sorts nodes by global structural importance, and Personalized PageRank (PPR), which utilizes task-specific personalization vectors to prioritize nodes relevant to the specific query (e.g., targeting nodes on a specific path).
3. **Textual Template Encoding**: The ordered sequence of edges or nodes is mapped into a natural language string using an adjacency format template. For pure unweighted graphs, the template lists tuples of connected nodes. For weighted graphs, it outputs triplets including the edge weight. For node classification, the ordered adjacency list is concatenated with a node-to-label mapping dictionary containing the masked target node.
4. **Prompt Engineering and Integration**: The ordered natural language graph description is combined with the task question. To ensure robust evaluation, this combined text is wrapped in five different prompting paradigms: Zero-shot, Zero-shot Chain-of-Thought (CoT), Few-shot, standard CoT, and CoT-BAG (which specifically prompts the model to conceptually "build a graph" before answering).
5. **Inference and Answer Parsing**: The finalized prompt is fed into an LLM with the decoding temperature set strictly to zero to ensure deterministic evaluation. For GPT-class models, responses are parsed using tailored keyword and numerical string matching to verify binary classifications or validate predicted node paths. For open-source models with highly variable output formats, a secondary GPT-based judge evaluates whether the generated reasoning correctly matches the ground truth.

**Mathematical Foundation**
- Graph Prompting Optimization Objective: $\max_{o \in \mathcal{O}} \mathbb{E}_{\mathcal{G}, T, Y \in D} \mathcal{S}(\mathcal{M}(p, g(\mathcal{G}, o), q(T)), Y)$
- Graph Encoding Function: $g(\mathcal{G}, o) = \mathcal{T}(\mathcal{G}, \mathcal{L}_o)$
- Accuracy Metric: $Acc = \frac{\#correct\ answers}{\#total\ questions}$
- PageRank Node Importance Score: $PR(v) = \alpha \sum_{u \in \mathcal{N}^{-1}(v)} \frac{PR(u)}{|\mathcal{N}(u)|} + (1 - \alpha)$
- Personalized PageRank Score: $PRS(v) = \alpha \sum_{u \in \mathcal{N}^{-1}(v)} \frac{PRS(u)}{|\mathcal{N}(u)|} + (1 - \alpha) \cdot e_v$
- Example PPR Personalization Vector (Shortest Path Task): $e_v = \frac{1}{|\mathcal{P}_{uv}|} \quad \forall v \in \mathcal{P}_{uv}, \quad e_w = 0 \quad \forall w \in \mathcal{V} \setminus \mathcal{P}_{uv}$

### Model / Architecture
- **Model Type**: Evaluated primarily on GPT-3.5-TURBO-0613, with generalization tests across LLAMA2-7B-CHAT, LLAMA2-13B-CHAT, QWEN2-7B, MISTRAL-7B, and VICUNA-7B-V1.5. 
- **Key Components**: The models function as standard autoregressive causal language models. They utilize standard self-attention mechanisms and positional embeddings.
- **Novel Components**: No architectural weights, parameters, or objective functions of the LLMs are altered. The novelty is purely situated in the pre-processing data pipeline—specifically, the algorithmic serialization of the graph's adjacency list into a structured sequence before it enters the model's context window. This manipulation acts as a structural inductive bias, overriding the LLM's default, arbitrary sequential attention.

### Core Innovation
This paper is the first to empirically prove that the textual sequence (the descriptive order) of graph components significantly governs an LLM's graph reasoning accuracy. By proving that algorithmic orderings (like BFS and PageRank) systematically mitigate sequence-based attention biases, the authors provide a zero-cost, model-agnostic technique to improve reasoning without requiring parameter fine-tuning or complex multi-agent prompt chaining.

### Related Work Positioning
This work belongs to the rapidly expanding intersection of Large Language Models and Graph Representation Learning.
- It builds directly upon foundational works like *Talk like a graph* (Fatemi et al., 2023) and *NLGraph* (Wang et al., 2023a), which established the benchmarks for textualizing graphs and evaluating LLM graph reasoning but implicitly treated the sequence of edges as an arbitrary, random variable.
- It operates concurrently with approaches like *GraphText* (Zhao et al., 2023), which translates graphs into text spaces via syntax trees, and pseudo-code prompting paradigms (Skianis et al., 2024).
- This paper uniquely differentiates itself from all preceding graph-LLM literature by treating the textual sequence order of the graph not as a random byproduct of serialization, but as an independent, highly tunable hyperparameter that directly dictates model comprehension.

### Evaluation
- **Datasets**: 
  - GraphDO (Introduced in this paper, 8,500 synthetic cases based on Erdos-Rényi graphs).
  - CORA, Citeseer, Pubmed (Real-world citation networks, sampled via Ego and Forest Fire techniques).
- **Metrics**: Accuracy (Exact match for binary tasks; exact path validity for generative traversal tasks).
- **Baselines**: 
  - Random Order Graph Description (Fatemi et al., 2023; Wang et al., 2023a)
- **Superiority Claim**: The proposed ordered descriptions systematically outperform random order baselines across all six tasks and five prompt configurations. Specifically, BFS order is superior for tasks requiring local connectivity understanding (e.g., Cycle Detection, Shortest Path), DFS excels in tasks demanding deep global exploration (e.g., Topological Sort, Hamilton Path), and PageRank/Personalized PageRank dominate on node attribute classification tasks by preventing local overfitting.

### Pros & Cons
**Strengths**
- The paper features a highly robust and expansive evaluation matrix, cross-verifying four distinct ordering algorithms against a random baseline across six varying graph tasks, five prompt styles, and six different foundation models, ensuring the findings are genuinely generalizable.
- The inclusion of a targeted ablation study—testing an extreme "Shortest Path Order" versus a "Longest Path Order"—elegantly isolates variables, proving that performance gains stem from genuine improvements in the LLM's structural comprehension rather than mere token-overlap shortcuts between the prompt and the ground truth.

**Limitations**
- The study relies entirely on empirical observation and intuitive hypothesis to explain the "attention bias" phenomenon, failing to provide rigorous mathematical proof or mechanistic interpretability layer analysis of the transformer attention heads to confirm exactly how positional encodings fail on random graph text.
- Smaller open-source models (like Llama-2-7B) showed markedly less improvement from ordered descriptions compared to GPT-3.5, indicating that this technique is bottlenecked by the base model's inherent semantic capacity to map textual representations to abstract mathematical spaces.
- The experiments are restricted to relatively small synthetic graphs (5-15 nodes) or heavily truncated subgraphs (50 nodes), leaving the efficacy of descriptive ordering on massive, dense, or highly heterogeneous real-world networks untested.

### Future Directions
- Developing rigorous mathematical and theoretical frameworks, potentially leveraging mechanistic interpretability, to trace exactly how transformer attention weights interact with specific algorithmic graph orderings.
- Expanding the scope of evaluation to assess how graph description order impacts LLMs on vastly different graph topologies, such as dense cliques, scale-free networks, or highly interconnected multi-relational knowledge graphs.
- Designing dynamic, adaptive graph ordering methodologies where the LLM iteratively updates and re-orders the graph description during intermediate reasoning steps based on its current context or sub-goals.