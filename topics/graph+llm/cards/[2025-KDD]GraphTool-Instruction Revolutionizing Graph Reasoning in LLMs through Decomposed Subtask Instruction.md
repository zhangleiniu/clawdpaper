# GraphTool-Instruction: Revolutionizing Graph Reasoning in LLMs through Decomposed Subtask Instruction

### Quick Facts
- **Task**: Graph Reasoning (e.g., Cycle Detection, Shortest Path, Maximum Flow, Topological Sorting)
- **Category**: Tool Learning / Instruction Tuning / Graph Neural Networks / LLM Reasoning
- **Contribution Type**: Method / Dataset
- **Keywords**: Large Language Model, Graph Reasoning, Tool Learning, Instruction-tuning

### Research Gap
Previous efforts to solve graph reasoning tasks use Text-Instruction (which suffers from limited Graph Understanding) or Tool-Instruction (which ignores topological structure and performs poorly on small-scale LLMs under 13B). Specifically, current models rely on monolithic Function Calling mechanisms that frequently fail to parse dense graph structures, resulting in severe information omission, syntax errors, and failed tool invocations when confronted with raw topological data.

### Proposed Method

**High-Level Intuition**
Standard LLMs struggle with Graph Understanding (GU) and Graph Processing (GP) simultaneously because monolithic function calling confounds structural parsing with logical instruction following. By explicitly breaking down graph reasoning into three isolated, sequential subtasks—extracting the graph, identifying the tool, and extracting the parameters—the cognitive load on the LLM is drastically reduced. This approach isolates the dense structural text parsing from the algorithmic tool selection, enabling smaller models to leverage specialized algorithmic tools with high precision while completely bypassing context window limits for massive graphs.

**Step-by-Step Pipeline**
1. **Task Categorization and Graph Generation**: The pipeline begins by categorizing 20 graph reasoning tasks into Basic Graph Analysis Tasks (BGA-Task, requiring only graph info and tool name) and Parametric Graph Query Tasks (PGQ-Task, requiring additional parameters like source and target nodes). Graphs are divided by size into Within Limit Graphs (WL-Graph, $<4096$ tokens) and Exceeds Limit Graphs (EL-Graph, up to 100 nodes/1000 edges).
2. **Graph-Instruction (Addressing GU)**: To isolate graph structure processing, the LLM is prompted strictly to extract graph data. For WL-Graphs, a two-shot prompt guides the LLM to extract graph structures into a NetworkX edge list format (handling both weighted and unweighted graphs). For EL-Graphs (which exceed context windows), a one-shot prompt directs the LLM to identify and output only the local file path containing the graph data, bypassing the need for the LLM to read the entire topology.
3. **Task-Instruction (Addressing GP)**: The LLM is provided a predefined toolset containing Tool Names, Tool Descriptions, Tool Parameters, and Return Types. Guided by formatting constraints, the LLM parses the natural language question to identify the appropriate tool to execute, outputting only a brief thought and the chosen tool name.
4. **Parameter-Instruction (Addressing GP for PGQ-Tasks)**: To ensure parameters align with API requirements, a Tool Template Retriever intercepts the selected tool name from the Task-Instruction phase and retrieves a strict parameter template. The LLM is then reprompted with this explicit template to extract standardized, accurately ordered tool parameters (e.g., `path_source`, `path_target`).
5. **Automated Extraction and Tool Execution**: The textual outputs for the three subtasks are parsed using predefined regular expressions to format the inputs. External algorithmic tools (e.g., Dijkstra's algorithm, Edmonds-Karp) ingest these parsed inputs to calculate the final answer.
6. **GTools Dataset Construction**: To create high-quality fine-tuning data, the method applies a strict logical matching function to the generation pipeline. Only if the LLM-extracted graph, tool name, parameters, and final executed answer perfectly match the algorithmic ground truth is the triplet saved. This results in the GTools dataset containing 40,000 pristine instruction-tuning instances.

**Mathematical Foundation**
- Subtask generation via specific instructions: $g^{(s)} = LLM(I^{(s)}, x^{(s)}), s \in \{\mathcal{G}, \mathcal{N}, \mathcal{P}\}$
- Formatting textual outputs via regular expressions: $\bar{g}^{(s)} = R^{(s)}(g^{(s)}), s \in \{\mathcal{G}, \mathcal{N}, \mathcal{P}\}$
- External tool execution label generation: $\hat{g} = Tool(\bar{g}^{(\mathcal{G})}, \bar{g}^{(\mathcal{N})}, \bar{g}^{(\mathcal{P})})$
- Strict dataset matching condition: $M(\bar{g}^{(\mathcal{G})}, \bar{g}^{(\mathcal{N})}, \bar{g}^{(\mathcal{P})}, \hat{g}) = \bigwedge_{s \in S} (\bar{g}^{(s)} = g^{*(s)}) \wedge (\hat{g} = g^{*})$
- LoRA low-rank weight matrix update: $h_i^{(s)} = \mathbf{W}\tilde{x}_i^{(s)} + \Delta \mathbf{W}\tilde{x}_i^{(s)} = \mathbf{W}\tilde{x}_i^{(s)} + \frac{\alpha}{r}BA\tilde{x}_i^{(s)}$
- Instruction-tuning objective: $\mathcal{L}(\mathcal{D}) = \frac{1}{|\mathcal{D}|} \sum_{(I^{(s)}, x_i^{(s)}, y_i^{(s)}) \in \mathcal{D}} \text{cross-entropy}(h_i^{(s)}, y_i^{(s)})$

### Model / Architecture
- **Base Model and Variant**: The base model is Llama3-8B. The fine-tuned variant, specialized for graph tool calling, is introduced as GraphForge. (The method is also tested on GLM4-9B and Llama3.1-8B in a zero-shot plug-and-play setting).
- **Key Components**: The architecture operates as an agentic pipeline governed by three distinct prompt wrappers rather than architectural changes to the transformer blocks. The LLM is forced to output intermediate task states (Graph Extraction, Tool Identification, Parameter Extraction) that are intercepted by a deterministic regex parser and a Tool Template Retriever. 
- **Training Paradigm**: The model utilizes Low-Rank Adaptation (LoRA) for parameter-efficient fine-tuning on the GTools dataset. The fine-tuning updates only the low-rank matrices $A$ and $B$, trained over 3 epochs with a cosine learning rate scheduler, batch size of 4, and a warmup ratio of 0.1, specifically teaching the model to adhere to the decomposed subtask formats.

### Core Innovation
GraphTool-Instruction introduces a tri-partite prompting mechanism that completely decouples standard LLM function calling into isolated graph structure extraction, tool identification, and parameter formatting stages. This decomposition allows models under 10B parameters to effectively bypass context limits using file path pointers, achieving graph reasoning parity with state-of-the-art closed-source models like GPT-4o.

### Related Work Positioning
- **Builds Upon**: Chain-of-Thought prompting (Wei et al., 2022) and the foundational tool learning framework Toolformer (Schick et al., 2023).
- **Preceding Works**: GraphWiz (Chen et al., 2024) and GraphInstruct (Luo et al., 2024), which focus heavily on Text-Instruction and step-by-step unassisted graph reasoning.
- **Competing Approaches**: Graph-ToolFormer (Zhang, 2023) and native monolithic Function Calling mechanisms implemented in commercial models (e.g., GPT-4o, GLM4-0520-FC).
- **Differentiation**: Unlike Graph-ToolFormer (which forces direct execution and suffers from low parameter accuracy) and standard Function Calling (which collapses under syntax errors when parsing dense topological strings), GraphTool-Instruction explicitly isolates graph ingestion from parameter binding via intermediate template retrievers.

### Evaluation
- **Datasets**: 
  - GTools (Proposed): 20 graph reasoning tasks, 40,000 instances. Evaluated under Within Limit (WL-Graph, 2 to 40 nodes) and Exceeds Limit (EL-Graph, 41 to 100 nodes, up to 1000 edges) conditions.
  - NLGraph (Wang et al., 2023): Used to test in-domain and out-of-domain (OOD) task generalization (e.g., Bipartite Graph Matching, GNN operations).
- **Metrics**: 
  - Answer Accuracy (primary metric)
  - Graph Accuracy, Name Accuracy, Parameter Accuracy
  - Qualitative Error Analysis (Syntax Error, Graph Mismatch, Name Mismatch, Parameter Mismatch)
- **Baselines**:
  - Claude-3 Series (Anthropic, 2024)
  - GPT-3.5-turbo / GPT-4-turbo / GPT-4o (OpenAI, 2023)
  - GraphWiz (Chen et al., 2024)
  - NLGraph (Wang et al., 2023)
  - GLM4-0520-FC (Team GLM, 2024)
  - Graph-ToolFormer (Zhang, 2023)
- **Superiority Claim**: GraphForge outperforms all Text-Instruction baselines by an average of over 40% and beats GPT-3.5-turbo-FC / GLM4-0520-FC by over 30% across 20 graph tasks on small graphs (WL-Graph). Furthermore, on massive graphs (EL-Graph), it maintains a near-perfect $>98\%$ accuracy, matching the high-cost GPT-4o model where traditional tool-augmented models fail to parse topologies.

### Pros & Cons
**Strengths**
- Effectively circumvents context window limitations for massive graph data structures by intelligently routing file paths (EL-Graph) instead of forcing full textual representation in the prompt.
- The rigorous, logic-gated dataset creation pipeline (relying on perfect exact-match of intermediate states and programmatic verification) yields a highly pristine training corpus that strictly enforces formatting and minimizes tool hallucination.

**Limitations**
- The method remains vulnerable to "Graph Mismatch" on extremely long sequence inputs (graphs with $>100$ edges in text format), where the regex extraction still occasionally drops or misreads specific edges.
- Strict evaluation frameworks unfairly penalize valid multi-step reasoning. If the model rationally decides to decompose a task (e.g., checking if a path exists before running a shortest-path algorithm), it is marked as incorrect because the framework expects a single, direct tool execution.
- High dependency on precise regular expression parsing ($R(g)$) can cause brittle execution failures if the LLM output deviates even slightly from the expected format, despite the structural prompts.

### Future Directions
- Design a dynamic framework that can accommodate a greater, unbounded variety of graph tools, moving beyond predefined deterministic toolsets.
- Enhance the capabilities of LLMs to tackle complex, real-world graph reasoning challenges, specifically targeting Recommendation Systems and Knowledge Graphs.
- Develop execution environments and evaluation mechanisms that successfully support multi-step graph reasoning (e.g., allowing an LLM to chain multiple graph algorithms sequentially).