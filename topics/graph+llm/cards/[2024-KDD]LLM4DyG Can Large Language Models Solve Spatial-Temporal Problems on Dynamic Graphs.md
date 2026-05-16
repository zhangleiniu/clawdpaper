# LLM4DyG: Can Large Language Models Solve Spatial-Temporal Problems on Dynamic Graphs?

### Quick Facts
- **Task**: Spatial-temporal understanding and structural reasoning on dynamic graphs in natural language.
- **Category**: Large Language Models (LLMs), Dynamic Graph Learning, Prompt Engineering.
- **Contribution Type**: Benchmark / Analysis / Method 
- **Keywords**: Dynamic Graph, Large Language Model, Spatial-Temporal, Benchmark, Disentanglement

### Research Gap
While recent pioneer studies have demonstrated the strong potential of Large Language Models to comprehend and reason over static network structures using in-context learning, their capability to process and understand spatial-temporal information on *dynamic graphs* remains entirely unexplored. Because real-world web data (e.g., social network interactions, evolving knowledge graphs) is heavily characterized by continuous temporal evolution, there is a critical missing evaluation framework to assess how well LLMs can interpret the complex, intertwined interactions between changing structural topologies and temporal dynamics.

### Proposed Method

**High-Level Intuition**
The core conceptual idea is to systematically isolate the cognitive load required to understand dynamic networks by evaluating LLMs across distinct, carefully controlled dimensions: pure temporal queries, pure spatial queries, and complex spatial-temporal queries. Because structural connectivity and time are deeply entangled in network data, standard prompting often confuses the language model. To address this, the authors conceptualize a "disentangled" prompting intervention—borrowing intuition from representation learning—which semantically forces the LLM to process spatial topologies and temporal sequences independently and sequentially, thereby breaking down the complex reasoning requirements into manageable, step-by-step cognitive anchors.

**Step-by-Step Pipeline**
1. **Dynamic Graph Generation and Sampling**: The pipeline begins by generating synthetic dynamic networks to allow strict experimental control over graph statistics. Using an Erdős-Rényi (ER) generator, stochastic block (SB) model, or forest fire (FF) model, the system generates undirected base graphs defined by a specific node count and edge density. Each edge is then randomly assigned a discrete timestamp bounded by a predefined time span parameter. For real-world scale evaluation, the pipeline also samples time-bounded ego-graphs from large-world datasets like Enron, DBLP, and an aviation Flights network.
2. **Graph Serialization**: The generated multi-dimensional graph is translated into a natural language representation. The structural and temporal states are flattened into a textual sequence of tuples, where each tuple contains the source node, target node, and the discrete timestamp of their connection.
3. **Task Query Formulation**: The pipeline routes the serialized graph through a suite of nine specially designed evaluation tasks. These are categorized into Temporal Tasks (e.g., identifying when two nodes first connect, or when a triadic closure occurs), Spatial Tasks (e.g., identifying what neighbors a node has during a specific time period), and Spatial-Temporal Tasks (e.g., tracing a chronological path where edge timestamps must strictly monotonically increase, or sorting unordered edges chronologically).
4. **Prompt Construction**: A modular prompt is constructed for inference. The prompt concatenates a system instruction defining the dynamic graph format, a specific task instruction detailing the spatial-temporal rule, a formatting instruction for the evaluator, an optional exemplar for few-shot learning, and the actual query graph instance. 
5. **Disentangled Spatial-Temporal Thoughts (DST2) Prompting**: To artificially boost reasoning without parameter updates, the pipeline injects a novel semantic instruction directly following the task definition. DST2 explicitly guides the LLM to disentangle its reasoning process. Depending on the task, the pipeline appends instructions such as "Pick time and then nodes" or "Pick nodes and then time," structurally forcing the LLM's self-attention to resolve one dimension of the dynamic graph before evaluating the other.
6. **Inference and Automated Parsing**: The final prompts are fed into the frozen LLMs with a temperature setting of zero for deterministic, reproducible generation. An automated evaluator program extracts the final integer, boolean, or list answers and calculates accuracy against the mathematically derived ground truth and uniform random baselines.

**Mathematical Foundation**
- Dynamic graph representation: $G = (V, E)$
- Node set: $V = \{1, 2, \dots, N\}$
- Edge set with timestamps: $E = \{(u, v, t)\}$
- Erdős-Rényi edge probability: $P(E_{u,v}) = p$
- Timestamp allocation: $t \sim \{0, 1, \dots, T-1\}$
- Random baseline accuracy (e.g., spatial tasks with combinatorial solution spaces): $\text{Acc}_{\text{rand}} = \frac{1}{\sum C(N, 2)}$

### Model / Architecture
The framework does not introduce a novel pre-trained neural network architecture; rather, it operates as an evaluation and prompt-architecture wrapper for existing open-source and proprietary Large Language Models. 
- **Model type and variant**: The primary LLM utilized as the baseline standard is GPT-3.5-turbo-instruct. The framework also heavily evaluates open-source decoder-only architectures, specifically Llama-2-13B, CodeLlama-2-13B, Vicuna-7B, and Vicuna-13B.
- **Key components and how they interact**: The "architecture" resides in the prompt engineering module, which bridges the gap between discrete mathematical graph theories and the continuous embedding spaces of language models. The prompt template acts as an encoder, translating nodes, edges, and timestamps into textual tokens, while the LLM acts as the zero-shot or few-shot inference engine.
- **Novel components**: The most significant architectural novelty introduced is the Disentangled Spatial-Temporal Thoughts (DST2) text injection. Unlike standard Chain-of-Thought (CoT) prompting—which merely asks the model to "think step-by-step"—DST2 provides an explicit, sequential cognitive routing mechanism (e.g., prioritizing temporal filtering over spatial topology, or vice versa) which fundamentally alters how the model's self-attention heads aggregate context over the serialized graph string.

### Core Innovation
The paper establishes the first comprehensive benchmark capable of quantifying an LLM's ability to reason over continuously evolving network structures. Furthermore, it introduces Disentangled Spatial-Temporal Thoughts (DST2), a zero-parameter prompting mechanism that substantially improves LLM accuracy on complex dynamic graphs by explicitly forcing the model to uncouple and sequence its processing of temporal boundaries and spatial connectivities.

### Related Work Positioning
This work resides at the intersection of Large Language Models and Graph Representation Learning.
- It directly builds upon recent static graph benchmarking frameworks, primarily NLGraph (Wang et al., 2023) and GPT4Graph (Guo et al., 2023).
- It runs concurrent to domain-specific LLM sequential reasoning investigations, such as LLM4TS (Chang et al., 2023) for time-series forecasting, and structural reasoning wrappers like StructGPT (Jiang et al., 2023).
- **Differentiation**: This paper distinguishes itself from all prior works by being the first to evaluate the *intersection* of structural network topology and temporal dynamics in natural language, proving that dynamic graphs present unique reasoning challenges that standard static-graph prompts and standard temporal prompts fail to solve.

### Evaluation
- **Datasets**: 
  - Synthetic Data: Graphs generated via Erdős-Rényi, Stochastic Block, and Forest Fire models (parameterized with node counts $N \in \{5, 10, 20\}$, densities $p \in \{0.3, 0.5, 0.7\}$, and time spans $T \in \{10, 20, 30\}$; 100 instances per setting).
  - Real-World Data: Enron (Email dataset, 50K edges), DBLP (Academic citations, 100K edges), and Flights (Aviation traffic, 2M edges).
- **Metrics**: 
  - Accuracy (ACC%)
  - Valid Rate (%)
  - F1 Score and Recall (for real-world link prediction evaluation)
- **Baselines**:
  - Random Guessing Baseline 
  - NLGraph (Wang et al., 2023)
  - GPT4Graph (Guo et al., 2023)
  - General Prompting Methods (Zero-shot, One-shot, Zero-shot CoT, One-shot CoT)
- **Superiority Claim**: The proposed DST2 method significantly outperforms standard static baselines and vanilla one-shot CoT prompting under conditions where spatial and temporal parameters are heavily entangled. Specifically, it drastically improves accuracy across most tasks (e.g., improving 'when link' accuracy from 33.7% to 76.7%) when instructing models to process time before nodes, and similarly achieves state-of-the-art predictive performance on real-world datasets like DBLP and Enron over previous static LLM graph methods. 

### Pros & Cons
**Strengths**
- The benchmark design allows for highly granular ablation of failure points; by strictly controlling graph density, time spans, and node counts independently, the authors definitively isolate which geometric or temporal properties confuse LLMs the most.
- The proposed DST2 intervention is computationally free and theoretically grounded in dynamic graph learning literature, offering a highly practical and accessible way to boost out-of-the-box model performance on complex spatial-temporal reasoning without requiring expensive fine-tuning.

**Limitations**
- The performance of all tested LLMs degraded aggressively as graph size and network density scaled up, indicating that the token-based serialization of edges scales poorly for realistically large or dense historical network contexts.
- Smaller open-source models (like Llama-2-13B) exhibited severe struggles with fundamental instruction-following on these complex tasks, dropping to valid formatting rates as low as 21% on specific spatial queries, which limits the reproducibility of dynamic graph reasoning on local or edge hardware.
- The DST2 prompting method requires manual, task-specific tuning; some tasks benefit heavily from "time-first" instructions, while others require "node-first" instructions, meaning it is not yet a unified, generalized solution.

### Future Directions
- Designing automated prompt generation techniques (such as Automated CoT) specifically tailored for dynamic graphs, allowing the LLM to autonomously determine the optimal disentanglement routing strategy without manual intervention.
- Investigating methodologies to handle drastically larger dynamic graph contexts, potentially bypassing the token limits of serialized text via retrieval-augmented generation (RAG) or hybrid graph-encoder architectures.
- Exploring why pre-training on code datasets (e.g., CodeLlama) transfers so effectively to dynamic graph comprehension, and subsequently developing specialized graph-code pre-training corpora to inherently boost LLM spatial-temporal reasoning capabilities.
- Extending the benchmark framework to evaluate the reasoning limits of the newest iterations of foundation models (e.g., Mistral, Qwen, Baichuan).