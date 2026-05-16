# ChatGraph: Chat with Your Graphs

### Quick Facts
- **Task**: Graph Analysis via Natural Language (API Chain Generation)
- **Category**: Large Language Models (LLM Agents) / Graph Foundation Models
- **Contribution Type**: Method / System Demonstration
- **Keywords**: Graph analysis, Large language models, API chain generation, Approximate Nearest Neighbor (ANN) search, Graph-aware LLM

### Research Gap
Traditional methods for interacting with graph data either require users to possess advanced programming skills to write declarative queries (e.g., SPARQL, GraphQL) or restrict users to limited, inflexible clicking-and-dragging graphical interfaces. While recent LLM-based agent frameworks (such as Gorilla or Semantic Kernel) successfully integrate third-party APIs to process text, image, and audio inputs via natural language, they completely lack the mechanisms to comprehend, serialize, and process complex topological graph data within user prompts.

### Proposed Method

**High-Level Intuition**
Because standard Large Language Models natively process one-dimensional token sequences, they cannot directly ingest or reason over complex, multi-dimensional topological graph structures. ChatGraph bridges this modality gap by treating graph analysis as a sequential API tool-use problem. The core intuition is to mathematically flatten hierarchical graph structures into representative sequential text paths, and then rely on heavily fine-tuned, search-guided LLM inference to map the user's natural language intent to a rigorous, executable chain of third-party graph analysis APIs. 

**Step-by-Step Pipeline**
The ChatGraph workflow operates through a multi-modal input processing pipeline and a constrained generative loop:
1. **User Input & Multimodal Prompting:** The user submits a natural language question alongside a graph data file $G = (V, E)$ via the front-end user interface.
2. **High-Dimensional API Retrieval:** The textual prompt is transformed into a dense vector embedding. To identify which analytical tools are necessary, the system searches an extensive database of API descriptions using an Approximate Nearest Neighbor (ANN) search. To ensure scalability, ChatGraph utilizes a state-of-the-art $\tau$-Monotonic Graph ($\tau$-MG) index, which relies on an edge occlusion rule and greedy routing to rapidly retrieve a highly relevant candidate set of APIs.
3. **Graph Sequentialization:** To make the topological graph digestible for the language model, the Graph Sequentializer module decomposes the raw graph $G$ into sequences. It employs a length-constrained path cover strategy: starting from every node $u \in V$, the system enumerates sequence paths up to a maximum length $l$. This guarantees the $l$-hop local neighborhood of every node is linearly represented.
4. **Hierarchical Motif Extraction:** Because real-world graphs (like molecular structures or social networks) contain multi-level topologies, the system simultaneously computes a super-graph where individual super-nodes represent extracted graph motifs. Both the base graph paths and the super-graph paths are fed into the LLM context to ensure macro and micro structures are preserved.
5. **Search-Based API Chain Prediction:** The LLM receives the text query, the sequentialized graph paths, and the retrieved candidate APIs. Instead of utilizing standard single-shot autoregressive generation—which is prone to hallucination—the system constructs the API chain iteratively. For a partial API chain generated thus far, the system conducts $r$ random rollouts for each candidate API. Each rollout extends the partial chain to a full hypothetical chain.
6. **Loss-Evaluated Chain Extension:** Each fully rolled-out candidate chain is evaluated against ground-truth API chains using a specialized node matching-based loss function. The API extension that yields the smallest structural deviation (graph edit distance) from the ground truth is permanently appended to the ongoing chain. 
7. **Execution & Feedback:** The final generated sequence of APIs is presented to the user for validation and monitoring. Upon user confirmation, the framework executes the API chain and returns the final graph analysis result (e.g., community detection visualizations, knowledge graph edits, or molecular property reports).

**Mathematical Foundation**
- Node matching-based loss function objective: $\mathcal{L} = \min_{M} X + \alpha Y$
- Graph edit distance metric: $X = \text{graph edit distance between generated chain } C \text{ and ground-truth } C'$
- One-to-one matching regularizer: $Y = \sum_{u_i \in C} (1 - \sum_{v_k \in C'} M_{i,k})^2 + \sum_{v_k \in C'} (1 - \sum_{u_i \in C} M_{i,k})^2$
- Matching matrix definition: $M_{i,j} = 1 \text{ if node } u^i \text{ of } C \text{ matches node } v^j \text{ of } C', \text{ else } 0$
- Approximate Nearest Neighbor (ANN) search boundary condition: $d(h', h) < (1 + \epsilon)d(h^*, h)$
- Edge occlusion rule condition for $\tau$-MG index: $\text{Exclude edge } (u, v) \text{ if } \exists u' \in \text{ball}(u, \delta(u, v)) \cap \text{ball}(v, \delta(u, v) - 3\tau)$
- Length-constrained path cover upper bound: $O(|G|^2 l)$
- Greedy routing time complexity on $\tau$-MG index: $O(n^{\frac{1}{m}} (\ln n)^2)$

### Model / Architecture
The ChatGraph architecture is designed as a modular, agentic wrapper around existing foundational language models. 
- **Model Type and Variant:** The framework is model-agnostic but is primarily implemented using instruction-tuned generative LLMs, specifically downloading and configuring ChatGLM, MOSS, and Vicuna from HuggingFace.
- **Key Components:** The architecture is built on a Gradio interface containing three interaction panels (dialog history, query suggestions, and multimodal input). The backend orchestrates three interconnected modules: the API Retrieval Module (handling embeddings and $\tau$-MG index queries), the Graph-Aware LLM Module (handling topological serialization), and the API Chain-Oriented Finetuning Module (handling the inference and rollout logic).
- **Novel Components:** The architecture fundamentally alters standard LLM tool-use pipelines by introducing two novel elements: the **Graph Sequentializer**, which acts as a pre-processing topological-to-text modality bridge, and the **Node Matching-based Loss Evaluator**, which intervenes during the autoregressive generation process. Rather than relying purely on token probabilities, the architecture forces the LLM to select subsequent tokens (APIs) based on graph-edit-distance rollouts against verified structural workflows.

### Core Innovation
ChatGraph represents the first chat-based LLM agent framework explicitly designed to interact with and analyze generic topological graph data. Its primary technical innovation is completely bypassing the need for an inherently multi-modal visual/graph model by mathematically linearizing graph motifs into text sequences, and strictly enforcing logical API tool-use generation through a graph matching-based loss function embedded in a random rollout search mechanism.

### Related Work Positioning
- **Directly preceding papers:** React (Yao et al., 2023), Gorilla (Patil et al., 2023), $\tau$-MG Index (Peng et al., 2023), Length-constrained path cover optimization (Xu et al., 2023).
- **Concurrent or competing approaches:** Multi-modal LLMs natively supporting images (GPT-4V, Next-GPT); imperative and declarative graph query languages (SPARQL, GraphQL).
- **Differentiation:** Unlike Gorilla or React, which primarily link LLMs to standard REST APIs for basic text or software functions, ChatGraph specifically bridges the structural modality gap for topological graphs by coupling path-cover graph serialization with a mathematically rigorous graph-edit-distance inference mechanism.

### Evaluation
*Note: As a system demonstration paper, ChatGraph evaluates its framework qualitatively across four distinct application scenarios rather than through quantitative empirical benchmarking.*
- **Datasets:** N/A for benchmarking. For finetuning data preparation, a custom dataset was curated by recruiting chemistry students to manually solve molecular questions using APIs and logging their resultant execution chains. 
- **Metrics:** N/A (The paper relies on qualitative demonstrations rather than statistical metrics like Accuracy, F1, or BLEU).
- **Baselines:** N/A (No formal experimental baselines are provided for comparative analysis).
- **Superiority Claim:** ChatGraph demonstrates successful operational capabilities in four distinct qualitative scenarios where standard LLMs fail:
  1. *Chat-based Graph Understanding:* Accurately summarizing molecular properties and social network topologies.
  2. *Chat-based Graph Comparison:* Executing similarity searches for virtual filtering in drug development.
  3. *Chat-based Graph Cleaning:* Detecting and rectifying missing or anomalous edges within knowledge graphs.
  4. *Chat-based API Chain Monitoring:* Allowing human-in-the-loop verification of generated analytical pipelines prior to execution.

### Pros & Cons
**Strengths**
- The system cleverly sidesteps the massive computational overhead of training a natively multi-modal graph LLM by applying a length-constrained path cover algorithm that translates graphs into a format existing open-source text models can easily process.
- The integration of the edge occlusion rule and the $\tau$-MG index within the API retrieval module ensures that the semantic search step remains exceptionally fast and scalable, even as the registry of available graph analysis tools grows to an enterprise scale.

**Limitations**
- The $O(|G|^2 l)$ bound for the length-constrained path cover dictates that for massive, highly dense graphs, the resulting path sequences may easily exceed the context window limitations of standard LLMs, leading to truncation or memory failure.
- The framework currently relies heavily on manual human annotation (e.g., university students manually logging API usage) to create the ground-truth API chains necessary for the API Chain-oriented finetuning module, severely limiting its scalability to entirely new, specialized domains.
- As a demonstration paper, it completely lacks a rigorous quantitative evaluation against standard LLM baselines (such as zero-shot GPT-4) or other tool-use frameworks to prove its empirical superiority in generating correct execution chains.

### Future Directions
- Developing an automated, self-instruct pipeline to generate large-scale ground-truth API chains, bypassing the bottleneck of manual human-in-the-loop data curation.
- Optimizing the graph sequentializer to selectively sample paths or compress token representations, ensuring that highly dense or massively scaled graphs do not exceed strict LLM context window limits.
- Establishing a comprehensive, standardized quantitative benchmark tailored specifically for graph-based API chain generation to empirically measure model accuracy, precision, and hallucination rates.
- Extending the sequentialization and retrieval architecture to support dynamic, temporal, or heterogeneous information networks rather than static, homogenous graphs.