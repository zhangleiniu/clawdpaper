# Rethinking Graph Reasoning: Equip Large Language Models with Topology-Enhanced Prompt

#### 1 stYizhuo Ma

*Laboratory of Intelligent Collaborative Computing University of Electronic Science and Technology of China* Chengdu, China myz@std.uestc.edu.cn

#### 3 rdQizhi Chen

*School of Computer Science and Engineering University of Electronic Science and Technology of China* Chengdu, China chenqizhi@std.uestc.edu.cn

#### 5 thShuang Liang

*Laboratory of Intelligent Collaborative Computing University of Electronic Science and Technology of China* Chengdu, China shuangliang@uestc.edu.cn

#### 2 ndRongzheng Wang

*Laboratory of Intelligent Collaborative Computing University of Electronic Science and Technology of China* Chengdu, China wangrongzheng@std.uestc.edu.cn

#### 4 thJiakai Li

*Laboratory of Intelligent Collaborative Computing University of Electronic Science and Technology of China* Chengdu, China ljk@std.uestc.edu.cn

#### 6 thKe Qin

*Laboratory of Intelligent Collaborative Computing University of Electronic Science and Technology of China* Chengdu, China qinke@uestc.edu.cn

*Abstract*—Prompt learning has enabled Large Language Models (LLMs) to demonstrate impressive capabilities in text reasoning. However, their effectiveness diminishes when addressing graph reasoning tasks through prompting, due to their limited ability to inherently understand and manipulate complex topological information. Previous prompting attempts like In-Context Learning and Chain-of-Thought method are restricted even they can guide LLMs apply related algorithms to proceed with graph information for reasoning. A significant limitation of these attempts is their reliance on the Macro-View Prompt, which only includes nodes and edges in the graph description. This often leads to unconstrained and meaningless random searches during reasoning, making LLMs unsustainable for supporting complex graph reasoning tasks. In this paper, we propose a Node-Attribute and Path-Connectivity Enhanced Prompt (NPEP) method to improve the graph reasoning capability of LLMs. Our approach involves enriching the Macro-View Prompt with additionally Intermediate-Topology and Elementary-Topology information, enabling perception of node properties and capture of pathconnectivity patterns in the graph. This strategy offers LLMs a more hierarchical representation of graph information, making it easier to explore task-related content and significantly improve the precision of graph reasoning. We conduct experiments across various scenarios and the results demonstrate superior graph reasoning accuracy of our NPEP method compared with Macro-View Prompt method.

*Index Terms*—Large Language Models, Graph Reasoning, Topology-Enhanced Prompt

# I. INTRODUCTION

Large Language Models (LLMs) [1]–[3] have demonstrated remarkable capabilities [4], [5] in understanding and processing textual information, enabling significant progress in a wide range of natural language processing (NLP) tasks. Their success has been particularly notable in domains such as dialogue systems [6], mathematical reasoning [7], [8], and logical reasoning [9], [10]. Beyond traditional NLP tasks, there is growing interest in extending the reasoning capabilities of LLMs to graph-structured data, which plays a pivotal role in numerous real-world applications. Graphs are a natural representation for complex systems, where entities are modeled as nodes and relationships as edges. They are widely used in social network analysis, biological interaction networks, knowledge graphs, transportation systems, and cybersecurity threat modeling. In these domains, reasoning over graphs is essential for tasks such as detecting communities, verifying connectivity, and validating structural constraints.

Despite their success in textual reasoning, LLMs face significant challenges when applied to graph reasoning tasks [11]. Unlike natural language, which is inherently sequential, graph data is non-Euclidean and characterized by complex topological structures, such as cycles, cliques, and hierarchical subgraphs. The intrinsic difficulty lies in effectively conveying these intricate relationships and topological features to LLMs through textual prompts. Natural language descriptions often fail to fully capture the richness of structural information, leading to incomplete or ambiguous representations. Consequently, LLMs may struggle to derive accurate conclusions when required to reason about global connectivity, path existence, or structural properties.

Bridging the gap between the sequential nature of text and the structural complexity of graphs is therefore a crucial step toward enhancing the graph reasoning capabilities of LLMs. This challenge has recently attracted increasing research attention, with several studies exploring how to encode or prompt LLMs to better process graph information [12]–[15]. For example, prompt-based techniques such as In-Context Learning (ICL) [16], which provides the model with several example problems and solutions within the prompt, enabling it to infer the reasoning pattern for new inputs. Chain-of-Thought (CoT) prompting [17] encourages the model to generate intermediate reasoning steps rather than jumping directly to the final answer. Other works, such as Talk like a Graph [18], investigate how different graph encoding templates affect LLMs' interpretation of structural information, while NLGraph [14] examines the integration of inherent structural features into text-attributed graph reasoning tasks. Although these approaches have shown promising results, they often rely heavily on the Macro-View Prompt (MVP), which represents a graph primarily in terms of a global list of nodes and edges. This macro-level representation provides a broad overview but lacks fine-grained structural cues necessary for efficient reasoning. Consequently, LLMs are forced to repeatedly parse and reinterpret the same high-level structure to extract local or intermediate topological information, leading to inefficiencies and reduced accuracy in complex reasoning tasks.

In this work, we propose the Node-Attribute and Path-Connectivity Enhanced Prompt (NPEP), a novel prompting strategy that supplements the MVP with Micro-View information. This approach is motivated by the observation that effective graph reasoning often requires both local details, such as node degrees and immediate neighbors, and intermediate connectivity patterns, such as common paths or reachable subgraphs, in addition to the global structure. The NPEP design incorporates Elementary-Topology information, which captures local node attributes that provide quick insight into potential connectivity and special structural roles, as well as Intermediate-Topology information, which is extracted from sampled random path trajectories to offer a richer understanding of how different parts of the graph are connected beyond immediate neighbors. By integrating these layers of information, NPEP provides a hierarchical representation that spans micro-level to macro-level perspectives, equipping LLMs with more task-relevant cues and reducing the cognitive burden of reconstructing complex structures from scratch.

We evaluate NPEP on three representative graph reasoning tasks—Path Existence, Euler Graph Identification, and Cycle Detection—which together cover a spectrum of reasoning requirements from localized checks to global property verification. Experimental results demonstrate that NPEP consistently outperforms the MVP baseline in accuracy, robustness, and reasoning efficiency. Furthermore, a complexity analysis, including LLM self-assessment, shows that NPEP reduces the effective reasoning complexity compared to MVP, confirming its role in facilitating more efficient cognitive processing.

The main contributions of this paper are as follows:

• We propose a novel Node-Attribute and Path-Connectivity Enhanced Prompt (NPEP) method

- designed to optimize LLMs' performance in graph reasoning tasks. This approach enriches the prompt with Micro-View information, enhancing LLMs' graph reasoning capabilities compared with MVP.
- We conduct a comprehensive set of experiments of our proposed NPEP across various scenarios. The results not only validate the effectiveness of the NPEP but also highlight its potential to significantly enhance the capability of LLMs in graph reasoning tasks.
- We conduct a complexity evaluation on MVP and NPEP with self-assessment of LLM and the results show the NPEP effectively mitigates complexity during graph reasoning compared with MVP.

## II. RELATED WORK

## *A. Graph Reasoning Tasks*

A graph is a fundamental mathematical structure used to represent complex relationships between nodes. In a graph, nodes symbolize individual entities, while edges represent the connections or interactions between them. Graph reasoning tasks involve analyzing these relationships and properties within the graph to draw meaningful conclusions. At the local level, graph reasoning tasks involve determining the existence of specific paths or subgraphs, identifying immediate neighbors, or evaluating local connectivity measures. At the global level, tasks often require verifying properties such as whether a graph is Eulerian or Hamiltonian, detecting cycles or cliques. These tasks are driving significant advancements in various fields, such as social network analysis [19], recommendation systems [20], knowledge graphs [21], and so on. Recent studies [22]–[24] have explored various methods to improve LLMs' ability to process and reason about graphs. Nevertheless, existing methods predominantly depend on Macro-View Prompts (MVP) that encode graphs solely through nodeedge representations, failing to capture fine-grained structural patterns essential for effective reasoning.

## *B. In-Context Learning of LLMs*

Large language models have revolutionized natural language processing by demonstrating remarkable capabilities in context-aware learning and task adaptation through promptbased interaction. The introduction of GPT-3 [25] marked a significant milestone, showcasing that few-shot learning can be effectively achieved by providing in-context examples within the model's input. This paradigm eliminates the need for taskspecific fine-tuning, allowing a single model to adapt to a wide range of tasks purely through prompt design. Building on this, the Chain-of-Thought (CoT) method [17] demonstrated that encouraging models to produce intermediate reasoning steps can significantly improve performance on tasks requiring multi-step logical inference. Zero-Shot-CoT [26] further extended this idea by enabling complex reasoning without any task-specific examples, instead relying on carefully crafted natural language instructions to elicit step-by-step reasoning. While these methods have proven highly effective in textual domains, their performance diminishes when confronted with graph reasoning tasks. The primary reason lies in the mismatch between the sequential nature of textual prompts and the non-Euclidean structure of graphs. Existing prompting techniques typically assume that the task-relevant information can be linearly serialized, which does not hold for complex graph structures. Moreover, converting graph structure into natural language typically inflates the prompt length, which exacerbates long-context issues [27]. As a result, when these methods are directly applied to graph reasoning, the LLM must reconstruct the graph's topology from a flattened representation, which increases cognitive load and often leads to errors in reasoning about global connectivity or intricate structural patterns. This limitation has motivated graph-specific prompting strategies with a lightweight reasoning design [28]– [30], aiming to capture both local and global structure with reduced reasoning burden.

# III. METHODOLOGY

In this section, we first define the three representative graph reasoning tasks as the evaluation benchmarks. These tasks are chosen to cover graph reasoning requirements, from local connectivity verification to global structural property assessment. We then describe the construction of the Macro-View Prompt (MVP), which encodes the global topology of a graph in a natural language format. Building upon this baseline, we present our proposed Node-Attribute and Path-Connectivity Enhanced Prompt (NPEP), which incorporates additional micro-level topological information to guide the reasoning process of LLMs more effectively. Finally, we introduce our complexity evaluation framework, which quantitatively assesses the search complexity reflected in model responses, offering insights into the efficiency gains achieved by our approach. The overall framework is shown in Figure 1.

## *A. Task Definition*

A graph is formally defined as G = {V, E}, where V is the set of nodes and E is the set of edges connecting pairs of nodes. Depending on the application, graphs may be directed or undirected, weighted or unweighted. In this paper, we focus on unweighted graphs, both directed and undirected, and consider three graph reasoning tasks based on G as follows:

- Path Existence (PE) Determine whether there is a path between node i and node j when G is undirected. And when G is directed, this task becomes to determine whether there is a path from node i to node j.
- Euler Graph (EG) Determine whether G is an Eulerian graph. An euler graph is a graph in which there exists a path that traverses each edge exactly once.
- Cycle Check (CC) Determine whether at least one cycle exists; i.e., there exists at least a series of nodes {i1, i2, ...in} and a path [i1, i2, ...in, i1] in G.

## *B. Macro-View Prompt (MVP) Construction*

The Macro-View Prompt (MVP) serves as our baseline representation of the graph for LLM reasoning. In MVP, the graph is described solely in terms of its comprehensive topology—the complete list of nodes and the set of edges connecting them. To construct the MVP, we employ integerbased node identifiers for compactness and clarity, and represent edges using parenthetical notation (i, j), where i and j are node indices. For undirected graphs, (i, j) denotes a bidirectional connection, whereas for directed graphs, (i, j) indicates an edge from i to j. The topological description H<sup>S</sup> is expressed in natural language to make it interpretable by LLMs. For example: *"In an undirected graph,* (i, j) *denotes an undirected edge connecting node* i *and* j*.* G *describes a graph among nodes:* <node sequence>*. The edges in* G *are* <edge tuples>*."*

For a given task t, the MVP prompt N(t) is obtained by concatenating the structural description H<sup>S</sup> with the taskspecific question–answer (QA) component D (t) QA:

$$N^{(t)} = [H_S \mid\mid D_{QA}^{(t)}], \tag{1}$$

where || denotes concatenation. This formulation ensures that the LLM has access to the complete graph topology and the specific reasoning query in a single prompt.

*C. Node-Attribute and Path-Connectivity Enhanced Prompt (NPEP) Construction*

While MVP provides a complete view of the graph's topology, it does not emphasize structural cues that are particularly relevant to reasoning. As a result, LLMs often resort to exhaustive search-like reasoning patterns, mentally simulating graph traversal from scratch, which increases reasoning complexity and can lead to inefficiencies or errors. To address this, we propose the Node-Attribute and Path-Connectivity Enhanced Prompt (NPEP), which augments MVP with additional layers of information: Elementary-Topology and Intermediate-Topology features.

The Elementary-Topology information captures local structural properties of nodes, specifically their degrees. The degree of a node provides immediate insight into its connectivity and potential role in the graph. For example, in the Euler Graph task, the degree distribution directly determines the answer. We compute the degree of each node and integrate this information into the prompt in natural language form, guided by the description H<sup>N</sup> : *"There is some information of node attribute in this graph that may help you reason using relevant algorithms. The information is described as: The degree of node 0 is 7. The degree of node 5 is 4.* · · · *"*

The Intermediate-Topology information captures connectivity patterns beyond immediate neighbors by sampling random paths in the graph. These paths are represented as sequences of node indices, providing the LLM with examples of how different regions of the graph are connected. To ensure broad coverage, we set the maximum path length equal to the total number of nodes in the graph. In the Path Existence task, we deliberately exclude any sampled path that directly connects the source and target nodes to avoid information leakage. This information is introduced with the description HG: *"There is some information of path connectivity in this graph that may help you reason by using relative algorithms. The information*

Fig. 1. The overall architecture of our NPEP method. We describe Comprehensive-Topology information with nodes and edges. The Intermediate-Topology information and Elementary-Topology information are considered as additionally Micro-View information for graph reasoning tasks.

*is represented by path sequences and each element in the sequence represents a node. These paths are start from node 2: [2, 1, 0, 5, 7], [2, 0, 4, 3], [2, 0, 6, 5, 4, 3],* · · · *. These paths are start from node 7: [7, 0, 2], [7, 5, 6, 0, 3, 4], [7, 0, 5, 6],* · · · *"*

For each task t, the NPEP H(t) is defined as:

$$H^{(t)} = [H_S || H_N || H_G || D_{QA}^{(t)}].$$
 (2)

By embedding pre-computed local and intermediate features into the prompt, NPEP reduces the cognitive load on LLMs, guiding them to focus on relevant structural aspects and enabling more efficient reasoning. In our experiments, we query the LLM with both MVP and NPEP prompts, obtaining responses R (t) <sup>N</sup> and R (t) <sup>H</sup> respectively, and compare their answer accuracies for evaluation.

## *D. Complexity Evaluation Prompt Construction*

Beyond accuracy, we also quantify the reasoning complexity exhibited by LLMs when solving graph reasoning tasks. Specifically, we propose a novel complexity evaluation methodology that leverages the LLM's own reasoning process. The intuition is that the number of explicit references to graph information in the model's reasoning process correlates with the amount of search or traversal it performs internally.

Given a response R (t) <sup>N</sup> or R (t) <sup>H</sup> , we append an evaluation query De: *"How many instances of graph information descriptions are present?"* This results in evaluation prompts:

$$E_N^{(t)} = [R_N^{(t)} || D_e], (3)$$

$$E_H^{(t)} = [R_H^{(t)} || D_e]. (4)$$

We then use DeepSeek-R1 [31] as an assessor to process E (t) <sup>N</sup> and E (t) <sup>H</sup> , producing numerical estimates of the number of graph information instances referenced in the reasoning. A higher count indicates greater search complexity. By comparing these counts across MVP and NPEP prompts, we can assess whether our enhanced prompting strategy reduces the reasoning complexity, thereby providing an additional dimension of evaluation beyond accuracy.

## IV. EXPERIMENTS

To evaluate the effectiveness and efficiency of our proposed NPEP method, we conduct a series of comprehensive experiments across multiple settings. Our experimental design is aimed at systematically examining the performance of NPEP under different conditions, with a particular focus on accuracy, reasoning complexity, and scalability. Our experiments are guided by the following research questions, which serve to structure both the design and the analysis phases:

- RQ1 (Main Results): How does NPEP perform compared with the Macro-View Prompt (MVP) across various graph reasoning tasks and scenarios?
- RQ2 (Complexity Evaluation): To what extent does NPEP reduce the search complexity for LLMs?
- RQ3 (Scalability Analysis): How does the performance of NPEP change as the scale of the graph increases?
- RQ4 (Case Study): How does NPEP narrow the search complexity and guide the reasoning process more efficiently compared to MVP?

## *A. Graph Generation*

Given that LLMs are trained on vast corpora that may contain real-world graph data [32], directly using public graph datasets could lead to data leakage and inflated performance estimates. To mitigate this risk and ensure that the evaluation truly reflects reasoning capabilities rather than memorization, we generate synthetic graphs using randomized methods. This approach allows us to fully control structural properties and guarantee that the evaluation graphs are unseen during model training.

Specifically, for a given task, we generate graphs with n nodes, where each pair of nodes is connected with independent probability p. By varying n, we control the scale of the graph, and by adjusting p, we can influence the density and connectivity patterns. For each task, we tune p such that the dataset contains an approximately balanced distribution of positive and negative answers to the reasoning question. This balance is crucial to prevent LLMs from exploiting statistical biases, such as always predicting the more frequent label.

We generate separate datasets for undirected and directed graphs, as the underlying reasoning patterns differ significantly between the two. For each task, we produce 1000 undirected graphs and 1000 directed graphs, ensuring sufficient statistical power for evaluation. The random generation process is seeded for reproducibility, and we verify that the generated graphs meet basic validity checks (e.g., no self-loops unless explicitly required, connectedness where applicable).

## *B. Experimental Settings*

The experimental design encompasses diverse dimensions, including model type, graph scale, and prompting scenario, enabling a comprehensive evaluation of NPEP's robustness and generality.

- Large Language Models: We evaluate NPEP on a diverse set of LLMs, including both closed-source and open-source models. The closed-source models are GPT-4o, GPT-4o-mini [33], and Claude3.5-sonnet [2], with exact versions GPT-4o-2024-11-20, GPT-4o-mini-2024- 07-18, and claude3.5-sonnet-20241022, respectively. The open-source models are Llama3.1-8B and Llama3.1- 70B [3].
- Graph Scales: Inspired by NLGraph [14], we evaluate performance across three levels of graph scale: *Small* (5–15 nodes), *Medium* (16–25 nodes), and *Large* (26–35 nodes). This stratification allows us to study how NPEP scales with increasing graph size and complexity, and whether its benefits persist in larger, denser graphs.
- Prompt Scenarios: We assess NPEP under multiple prompting paradigms to test its adaptability. In the *zeroshot* setting, the model is given only the task description and the graph prompt without any example solutions. In the *few-shot* setting, we provide a small number of example question–answer pairs to prime the model. In the *Chain-of-Thought (CoT)* setting, we explicitly instruct the model to produce intermediate reasoning steps before arriving at the final answer. This variety of scenarios enables us to evaluate whether NPEP's improvements are consistent across different reasoning strategies.

In all experiments, we report mean accuracy across multiple random seeds to quantify variability. For complexity evaluation (RQ2), we apply our proposed framework to both MVP and NPEP outputs, comparing the estimated number of graph information instances referenced in the reasoning. For scalability analysis (RQ3), we analyze trends in performance and complexity as graph size increases. Finally, for the case study (RQ4), we present qualitative examples illustrating how NPEP guides the reasoning process more efficiently than MVP.

## *C. Main Results (RQ1)*

To address RQ1, we conduct a comprehensive evaluation of our proposed NPEP method across multiple prompting scenarios and compare its performance with the Macro-View Prompt (MVP) baseline. The experimental results are summarized in Table I for the zero-shot scenario, Table II for the few-shot scenario, and Table III for the Chain-of-Thought (CoT) scenario. These tables report accuracy values averaged over multiple random seeds. From these results, we make the following detailed observations.

Superior Zero-Shot Performance: As shown in Table I, NPEP consistently and substantially outperforms MVP across all three graph reasoning tasks in the zero-shot setting. The improvement margins are particularly notable in the Euler Graph and Path Existence tasks, where accuracy gains exceed several percentage points on average. This demonstrates that even without any in-context examples, the additional Elementary-Topology and Intermediate-Topology information embedded in NPEP enables LLMs to more efficiently reconstruct and reason over the graph structure. The degree attributes provide

TABLE I

EXPERIMENTAL RESULTS (ACCURACY: %) OF LLMS' RESPONSES ABOUT DIFFERENT GRAPH REASONING TASKS, GRAPH TYPES, GRAPH SCALES, AND PROMPT TYPES IN ZERO-SHOT SCENARIO. PE, EG, CC REPRESENT PATH EXISTENCE TASK, EULER GRAPH TASK AND CYCLE CHECK TASK RESPECTIVELY. MVP IS MACRO-VIEW INFORMATION AND NPEP IS NODE-ATTRIBUTE AND PATH-CONNECTIVITY ENHANCED PROMPT.

|      | Graph Type | Graph Scale | Prompt Type | Large Language Models |             |                  |             |              |      |      |
|------|------------|-------------|-------------|-----------------------|-------------|------------------|-------------|--------------|------|------|
| Task |            |             |             | GPT-4o                | GPT-4o-mini | Claude3.5-sonnet | Llama3.1-8B | Llama3.1-70B |      |      |
|      |            |             | MVP         | 91.1                  | 85.3        | 89.7             | 80.7        | 88.2         |      |      |
|      |            | Small       | NPEP        | 98.5                  | 91.2        | 93.8             | 84.5        | 95.1         |      |      |
|      |            |             | MVP         | 86.5                  | 77.8        | 85.0             | 73.2        | 82.4         |      |      |
|      | Undirected | Medium      | NPEP        | 96.1                  | 83.5        | 89.7             | 80.9        | 90.3         |      |      |
|      |            |             | MVP         | 81.2                  | 73.1        | 82.7             | 68.5        | 77.5         |      |      |
|      |            | Large       | NPEP        | 93.4                  | 78.9        | 87.9             | 74.3        | 85.7         |      |      |
| PE   |            | Small       | MVP         | 96.2                  | 82.7        | 86.0             | 78.1        | 89.5         |      |      |
|      |            |             | NPEP        | 99.5                  | 95.8        | 93.0             | 84.3        | 97.6         |      |      |
|      |            | Medium      | MVP         | 78.9                  | 71.3        | 81.3             | 66.7        | 74.1         |      |      |
|      | Directed   |             | NPEP        | 90.1                  | 80.6        | 86.9             | 72.5        | 93.8         |      |      |
|      |            | Large       | MVP         | 69.8                  | 64.5        | 78.7             | 59.9        | 67.2         |      |      |
|      |            |             | NPEP        | 76.8                  | 71.2        | 82.5             | 66.5        | 74.1         |      |      |
|      |            |             | MVP         | 60.6                  | 54.8        | 56.3             | 49.5        | 57.2         |      |      |
|      |            | Small       | NPEP        | 85.1                  | 68.9        | 70.0             | 56.2        | 75.6         |      |      |
|      | Undirected | Medium      | MVP         | 55.6                  | 51.2        | 52.6             | 47.3        | 53.4         |      |      |
|      |            |             | NPEP        | 68.4                  | 60.3        | 65.3             | 56.8        | 66.9         |      |      |
|      |            | Large       | MVP         | 54.7                  | 52.1        | 55.4             | 48.6        | 55.9         |      |      |
|      |            |             | NPEP        | 66.5                  | 60.3        | 62.1             | 54.9        | 63.8         |      |      |
| EG   | Directed   | Small       | MVP         | 62.8                  | 55.2        | 56.5             | 50.3        | 59.8         |      |      |
|      |            |             | NPEP        | 98.0                  | 86.5        | 92.3             | 75.7        | 93.7         |      |      |
|      |            | Medium      | MVP         | 58.7                  | 49.3        | 53.3             | 43.8        | 51.6         |      |      |
|      |            |             | NPEP        | 92.4                  | 80.2        | 88.0             | 73.5        | 88.8         |      |      |
|      |            |             | MVP         | 53.2                  | 46.8        | 48.0             | 43.2        | 50.1         |      |      |
|      |            |             | Large       | NPEP                  | 83.1        | 74.6             | 83.3        | 67.8         | 80.2 |      |
|      |            | Small       |             |                       | MVP         | 86.8             | 71.2        | 69.3         | 59.6 | 77.5 |
|      |            |             |             | NPEP                  | 90.4        | 76.8             | 71.2        | 62.1         | 81.3 |      |
|      |            |             | MVP         | 77.8                  | 61.3        | 56.7             | 47.9        | 68.9         |      |      |
|      | Undirected | Medium      | NPEP        | 79.2                  | 63.5        | 59.4             | 49.8        | 70.7         |      |      |
| CC   |            |             | MVP         | 68.0                  | 53.2        | 48.5             | 39.1        | 60.4         |      |      |
|      |            | Large       | NPEP        | 68.8                  | 52.4        | 46.2             | 40.3        | 61.2         |      |      |
|      | Directed   | Small       | MVP         | 82.0                  | 69.5        | 67.0             | 56.8        | 72.8         |      |      |
|      |            |             | NPEP        | 84.1                  | 72.2        | 68.8             | 61.5        | 75.2         |      |      |
|      |            | Medium      | MVP         | 71.2                  | 50.1        | 53.2             | 44.7        | 62.1         |      |      |
|      |            |             | NPEP        | 73.2                  | 51.3        | 52.5             | 45.2        | 59.8         |      |      |
|      |            | Large       | MVP         | 69.5                  | 47.2        | 49.0             | 41.2        | 54.4         |      |      |
|      |            |             | NPEP        | 70.9                  | 47.7        | 49.5             | 42.1        | 55.1         |      |      |

immediate cues for connectivity and structural role identification, while sampled path sequences offer concrete intermediate connectivity patterns. Together, these components reduce the need for the model to perform exhaustive mental graph traversal, thereby improving both efficiency and correctness in the zero-shot scenario.

Robust Few-Shot and CoT Ability: The results in Table II and Table III indicate that the advantages of NPEP extend beyond zero-shot prompting. In the few-shot setting, the presence of example question–answer pairs allows the LLM to infer problem-solving strategies, and when combined with NPEP's Micro-View information, the model can more effectively transfer these strategies to new instances. Similarly, in the CoT setting, the explicit step-by-step reasoning process synergizes with NPEP's pre-computed local and intermediate structural cues, guiding the model to focus on relevant substructures at each reasoning step. This complementary effect results in consistently higher accuracy across tasks, suggesting that NPEP not only improves raw reasoning capability but also enhances the model's ability to leverage contextual learning signals in both few-shot and CoT scenarios.

Optimization in Euler Graph Task: Across all prompting scenarios, the Euler Graph task exhibits some of the most significant performance improvements under NPEP. This is unsurprising given the algorithmic nature of Eulerian graph detection, which relies heavily on two global properties: graph connectivity and the degree parity of all nodes. NPEP directly addresses both of these requirements by embedding pre-computed node degrees (Elementary-Topology) and representative path connectivity patterns (Intermediate-Topology) into the prompt. This enables the LLM to bypass the costly internal computation of these properties and instead focus

TABLE II EXPERIMENTAL RESULTS (ACCURACY: %) OF LLMS' RESPONSES IN FEW-SHOT SCENARIO ON UNDIRECTED GRAPH. SPECIFICALLY, THE NUMBER OF SHOTS IS SET TO 3.

|      | Graph Scale |               | Large Language Models |             |                  |             |              |  |
|------|-------------|---------------|-----------------------|-------------|------------------|-------------|--------------|--|
| Task |             | Prompt Type   | GPT-4o                | GPT-4o-mini | Claude3.5-sonnet | Llama3.1-8B | Llama3.1-70B |  |
|      | Small       | MVP (3-shot)  | 92.8                  | 86.9        | 91.2             | 82.1        | 89.5         |  |
|      |             | NPEP (3-shot) | 99.0                  | 92.4        | 94.5             | 85.8        | 95.8         |  |
|      | Medium      | MVP (3-shot)  | 88.0                  | 79.2        | 86.3             | 74.5        | 83.8         |  |
| PE   |             | NPEP (3-shot) | 96.8                  | 84.7        | 90.5             | 81.8        | 91.2         |  |
|      | Large       | MVP (3-shot)  | 82.0                  | 73.8        | 83.1             | 69.0        | 78.1         |  |
|      |             | NPEP (3-shot) | 93.8                  | 79.5        | 88.3             | 74.8        | 86.1         |  |
|      |             | MVP (3-shot)  | 63.8                  | 57.2        | 59.1             | 51.3        | 59.8         |  |
|      | Small       | NPEP (3-shot) | 87.2                  | 70.5        | 71.8             | 57.5        | 77.1         |  |
|      | Medium      | MVP (3-shot)  | 57.9                  | 53.0        | 54.5             | 48.8        | 55.2         |  |
| EG   |             | NPEP (3-shot) | 70.1                  | 61.8        | 66.7             | 57.9        | 68.2         |  |
|      | Large       | MVP (3-shot)  | 56.2                  | 53.1        | 56.5             | 49.2        | 56.8         |  |
|      |             | NPEP (3-shot) | 67.6                  | 61.2        | 63.0             | 55.6        | 64.5         |  |
|      |             | MVP (3-shot)  | 88.5                  | 73.1        | 71.0             | 61.2        | 79.1         |  |
|      | Small       | NPEP (3-shot) | 91.8                  | 78.3        | 72.5             | 63.4        | 82.6<br>70.2 |  |
| CC   | Medium      | MVP (3-shot)  | 79.2                  | 62.8        | 58.1             | 49.0        |              |  |
|      |             | NPEP (3-shot) | 80.5                  | 64.7        | 60.6             | 50.7        | 71.8         |  |
|      | Large       | MVP (3-shot)  | 68.9                  | 54.0        | 49.2             | 39.8        | 61.1         |  |
|      |             | NPEP (3-shot) | 69.5                  | 53.1        | 46.8             | 40.8        | 61.8         |  |

TABLE III EXPERIMENTAL RESULTS (ACCURACY: %) OF LLMS' RESPONSES IN COT SCENARIO ON UNDIRECTED GRAPH.

|      |             |             | Large Language Models |             |                  |             |                                      |  |
|------|-------------|-------------|-----------------------|-------------|------------------|-------------|--------------------------------------|--|
| Task | Graph Scale | Prompt Type | GPT-4o                | GPT-4o-mini | Claude3.5-sonnet | Llama3.1-8B | Llama3.1-70B                         |  |
|      | Small       | MVP (CoT)   | 94.5                  | 89.2        | 92.8             | 85.1        | 91.6                                 |  |
|      |             | NPEP (CoT)  | 99.2                  | 93.5        | 95.6             | 87.8        | 96.9                                 |  |
|      | Medium      | MVP (CoT)   | 90.2                  | 82.5        | 88.9             | 78.6        | 86.7                                 |  |
| PE   |             | NPEP (CoT)  | 97.5                  | 86.8        | 92.3             | 84.2        | 92.8                                 |  |
|      | Large       | MVP (CoT)   | 85.6                  | 77.8        | 86.5             | 73.9        | 82.1                                 |  |
|      |             | NPEP (CoT)  | 95.1                  | 82.6        | 90.8             | 78.5        | 88.9                                 |  |
|      |             | MVP (CoT)   | 75.2                  | 65.3        | 67.8             | 55.6        | 68.9                                 |  |
|      | Small       | NPEP (CoT)  | 89.3                  | 73.5        | 75.2             | 60.1        | 79.8                                 |  |
|      | Medium      | MVP (CoT)   | 65.8                  | 58.7        | 61.2             | 52.4        | 61.5                                 |  |
| EG   |             | NPEP (CoT)  | 73.6                  | 64.8        | 69.5             | 59.7        | 70.8                                 |  |
|      | Large       | MVP (CoT)   | 62.3                  | 57.8        | 60.1             | 51.2        | 60.4                                 |  |
|      |             | NPEP (CoT)  | 70.2                  | 63.5        | 65.8             | 57.6        | 66.9                                 |  |
|      |             | MVP (CoT)   | 91.2                  | 76.5        | 74.8             | 63.8        | 82.3                                 |  |
| CC   | Small       | NPEP (CoT)  | 93.5                  | 80.2        | 75.6             | 65.4        | 84.7<br>73.5<br>74.2<br>64.6<br>64.8 |  |
|      |             | MVP (CoT)   | 82.6                  | 66.8        | 61.5             | 52.4        |                                      |  |
|      | Medium      | NPEP (CoT)  | 83.8                  | 67.9        | 63.2             | 53.1        |                                      |  |
|      | Large       | MVP (CoT)   | 72.9                  | 56.8        | 52.8             | 43.2        |                                      |  |
|      |             | NPEP (CoT)  | 72.4                  | 57.6        | 50.4             | 42.5        |                                      |  |

on applying the Eulerian criteria. The benefit is particularly pronounced for directed graphs, where evaluating Eulerian properties requires separate in-degree and out-degree checks. NPEP's explicit node attribute information provides these values upfront, streamlining the reasoning process and reducing opportunities for error.

Efficiency in Path Existence Task: In the Path Existence task, the LLM's default reasoning strategy under MVP typically involves simulating a breadth-first or depth-first traversal to determine connectivity between the specified nodes. While effective, this approach can be computationally intensive for larger graphs and is prone to errors if the traversal is not systematically executed in the model's reasoning process. By contrast, NPEP supplies carefully curated Intermediate-Topology information in the form of sampled paths that cover diverse regions of the graph. These paths often include partial routes that can be easily extended or combined to infer the existence (or absence) of a connection between the target nodes. As a result, the LLM can often reach a conclusion without performing a full traversal, reducing both reasoning time and the risk of overlooking relevant connections. This efficiency gain becomes more pronounced as graph size and complexity increase.

Challenge in Cycle Check Task: For the Cycle Check task, the performance gains from NPEP are less consistent, and in some cases, MVP marginally outperforms NPEP. This can be attributed to the fact that cycle detection admits multiple valid algorithmic approaches, including degree-based pruning, depth-first search with backtracking, and topological sorting in directed acyclic graph detection. While NPEP's additional information can aid certain approaches, it may not align well with the model's chosen reasoning strategy for cycle detection. In some instances, the extra data may even introduce cognitive overhead, as the LLM must reconcile the provided paths and degree information with its internally preferred algorithm. This suggests that for tasks with high algorithmic diversity, simply augmenting the prompt with additional structural information may not guarantee performance improvements.

# *D. Complexity Evaluation (RQ2)*

To investigate RQ2, we analyze the statistical results obtained from DeepSeek-R1 when processing the evaluation prompts E (t) <sup>N</sup> and E (t) <sup>H</sup> , which correspond to the MVP and NPEP settings, respectively. As shown in Table IV, each reported value represents the average number of instances in which explicit graph information is mentioned in GPT-4o's reasoning output during the problem-solving process. This metric serves as a proxy for the extent of graph traversal or search complexity implicitly performed by the LLM.

TABLE IV STATISTICAL ANALYSIS OF GRAPH INFORMATION DESCRIPTION FREQUENCY (TIMES) OF GPT-4O'S RESPONSES ACROSS ZERO-SHOT SCENARIO.

|      |             |            | Frequency(Times) |                |  |
|------|-------------|------------|------------------|----------------|--|
| Task | Graph Scale | Graph Type | MVP              | NPEP           |  |
|      |             | Undirected | 7.37             | 6.39 (↓ 0.98)  |  |
|      | Small       | Directed   | 8.06             | 7.74 (↓ 0.32)  |  |
|      | Medium      | Undirected | 8.58             | 9.24 (↑ 0.66)  |  |
| PE   |             | Directed   | 9.74             | 9.22 (↓ 0.52)  |  |
|      | Large       | Undirected | 10.5             | 9.27 (↓ 1.23)  |  |
|      |             | Directed   | 11.96            | 8.28 (↓ 3.68)  |  |
|      | Average     | -          | 9.42             | 8.36 (↓ 1.06)  |  |
|      | Small       | Undirected | 9.01             | 7.73 (↓ 1.28)  |  |
|      |             | Directed   | 12.24            | 9.06 (↓ 3.18)  |  |
|      | Medium      | Undirected | 13.83            | 10.34 (↓ 3.49) |  |
| EG   |             | Directed   | 10.86            | 10.44 (↓ 0.42) |  |
|      | Large       | Undirected | 11.27            | 8.62 (↓ 2.65)  |  |
|      |             | Directed   | 12.14            | 11.98 (↓ 0.16) |  |
|      | Average     | -          | 11.56            | 9.70 (↓ 1.86)  |  |
|      |             | Undirected | 6.80             | 6.41 (↓ 0.39)  |  |
|      | Small       | Directed   | 7.40             | 6.38 (↓ 1.02)  |  |
|      |             | Undirected | 8.27             | 6.78 (↓ 1.49)  |  |
| CC   | Medium      | Directed   | 6.84             | 9.82 (↑ 2.98)  |  |
|      |             | Undirected | 8.57             | 7.95 (↓ 0.62)  |  |
|      | Large       | Directed   | 9.96             | 8.94 (↓ 1.02)  |  |
|      | Average     | -          | 7.97             | 7.71 (↓ 0.26 ) |  |

A systematic examination of the results reveals a clear and consistent trend: the average frequency of graph information references decreases substantially when using NPEP compared to MVP. Specifically, the mean reduction in frequency is approximately 1.06 instances for the Path Existence task, 1.86 instances for the Euler Graph task, and 0.26 instances for the Cycle Check task. These reductions indicate that the LLM requires fewer explicit retrievals or reconstructions of graph structure when provided with the enhanced prompt. Notably, the magnitude of reduction varies across tasks, suggesting that the degree to which NPEP alleviates search complexity is inherently task-dependent—a finding that aligns closely with the accuracy trends observed in Table I.

The largest reduction is observed in the Euler Graph task, which benefits most from the inclusion of pre-computed node degree information and representative path connectivity patterns. Since the Eulerian property can be determined directly from degree parity and connectivity checks, providing these features upfront eliminates the need for the LLM to repeatedly traverse the graph to infer them. The Path Existence task also shows a notable decrease, reflecting the fact that the Intermediate-Topology information in NPEP often contains sufficient connectivity cues to answer the query without exhaustive search. In contrast, the Cycle Check task exhibits only a marginal reduction. This is likely due to the diversity of valid cycle detection strategies—some of which may not benefit directly from the additional information provided by NPEP—resulting in the model still performing a relatively high number of graph information retrievals.

Fig. 2. Performance differentials (D-value) of two prompt types across undirected graph scales.

# *E. Scalability Analysis (RQ3)*

To address RQ3, we evaluate how the performance gap—denoted as the D-value—between the two prompting methods (MVP and NPEP) changes with increasing graph scale. The D-value is defined as the difference in accuracy between NPEP and MVP for a given task and graph size. Figure 2 provides a visual representation of these trends for

TABLE V COMPARISON OF GPT-4O RESPONSES BETWEEN THE NPEP AND MVP ON PATH EXISTENCE TASK.

| Prompt Type | Input&Output                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
|-------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
|             | Input: In an undirected graph, (i,j) means that node i and node j are connected with an undirected edge. G describes a graph among<br>nodes 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10. The edges in G are: (0, 7) (0, 8) (1, 5) (1, 7) (2, 10) (3, 6) (5, 6) (7, 8) (7, 10) (8, 9).<br>Now you need to check if there is a path between two nodes.<br>Q: Is there a path between node 9 and node 3?<br>A:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| MVP         | Output: To determine if there is a path between node 9 and node 3, I'll analyze the graph structure:<br>Start from node 9: 9 is connected to 8;<br>From 8: 8 is connected to 0 and 7;<br>From 0: 0 is connected to 7; (already explored)<br>· · ·<br>From 6: 6 is connected to 3.<br>We've reached node 3 from node 9 through the path: 9 - 8 - 7 - 1 - 5 - 6 - 3. Therefore, yes, there is a path between node 9 and<br>node 3.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| NPEP        | Input: In an undirected graph, (i,j) means that node i and node j are connected with an undirected edge. G describes a graph among<br>nodes 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10. The edges in G are: (0, 7) (0, 8) (1, 5) (1, 7) (2, 10) (3, 6) (5, 6) (7, 8) (7, 10) (8, 9).<br>Now you need to check if there is a path between two nodes.<br>There is some information of path connectivity in this graph that may help you reason by using relative algorithms. The<br>information is represented by path sequences and each element in the sequence represents a node. These paths are start from<br>node 9: [9, 8, 7, 1, 5, 6], [9, 8, 7, 0],· · · , [9, 8, 0, 7, 10, 2]. These paths are start from node 3: [3, 6, 5, 1, 7, 10, 2], [3, 6, 5, 1, 7,<br>8, 0],· · · , [3, 6, 5, 1, 7, 10].<br>There is some information of node attribute in this graph that may help you reason by using relative algorithms. The information<br>is described as: The degree of node 0 is 2. The degree of node 1 is 2. · · · . The degree of node 9 is 1. The degree of node 10 is 2.<br>Q: Is there a path between node 9 and node 3?<br>A:<br>Output: Yes, there is a path between node 9 and node 3.<br>To determine if there is a path between node 9 and node 3 in the given undirected graph, we can use the provided path sequences and<br>connectivity information.<br>The path starting from node 9 include the sequence: [9, 8, 7, 1, 5, 6].<br>The path starting from node 3 include the sequence: [3, 6, 5, 1, 7, 8, 9].<br>From these sequences, we can see that there is a path from node 9 to node 3 through the nodes: 9→8→7→1→5→6→3.<br>The existence of these paths in the given information immediately confirms that there is indeed a path between node 9 and node 3 in the<br>graph. |

undirected graphs across the three reasoning tasks, using GPT-4o as the evaluation model.

For the Euler Graph and Cycle Check tasks, we observe a broadly similar pattern: the D-value decreases as the graph scale increases from the Small (5–15 nodes) to the Large (26–35 nodes) range. This trend suggests that larger graphs impose a heavier computational burden on the LLM's reasoning process, even when supplementary Micro-View information is provided via NPEP. In other words, as the search space and structural complexity grow, the relative advantage of having pre-computed local and intermediate features diminishes. However, the rate of decline differs between the two tasks. The Euler Graph task shows a more pronounced drop in Dvalue. This may stem from the fine-grained nature of Eulerian properties: as graphs grow larger and denser, the number of edges and the distribution of node degrees become more complex. Such complexity can make it harder for the model to directly leverage the provided degree and connectivity information without additional internal computation. In contrast, the Cycle Check task experiences a milder decline. Although cycle detection is still influenced by graph size, it can often be solved by identifying relatively small substructures. This makes it less sensitive to complexity increases caused by scale.

Additionally, the Path Existence task displays an opposite trend: the D-value increases with graph scale, indicating that the scalability of NPEP is particularly strong for this task. This can be explained by the combinatorial explosion of potential paths between two nodes as the graph grows larger. In such cases, the MVP baseline must internally explore a vastly expanded search space, which is computationally costly and prone to errors. NPEP, by providing selected Intermediate-Topology information in the form of representative path samples, effectively narrows the search scope and offers the LLM concrete starting points for reasoning. As the graph scale increases, the relative benefit of this targeted guidance becomes more pronounced, leading to a widening performance gap in favor of NPEP.

## *F. Case Study (RQ4)*

We select the data example to analyze the different responses of LLM when presented with NPEP and MVP. The results, as illustrated in Table V, show the distinct reasoning processes elicited by these two prompting strategies in the context of Path Existence task. It reveals that response generated under the MVP frequently exhibits extensive traversal reasoning analysis. The exhaustive nature of this method overwhelms LLM with extraneous information, potentially obscuring the critical features necessary for accurate task completion, which leads to significant search complexity.

In contrast, LLMs demonstrates a marked shift in their analytical approach when provided with the NPEP. We observe a pronounced focus on salient path features, with the LLM drawing conclusions based on Intermediate-Topology information. This approach significantly reduces unnecessary computational overhead and improves the accuracy of the final output. Our observation underscores the potential of our NPEP method to effectively guide LLM towards Micro-View information and mitigate the search complexity inherent in exhaustive traversal approaches.

## V. CONCLUSION

In this paper, we proposed the Node-Attribute and Path-Connectivity Enhanced Prompt (NPEP) to improve the graph reasoning capability of Large Language Models (LLMs). By incorporating Elementary-Topology information (e.g., node degree attributes) and Intermediate-Topology information (e.g., representative path connectivity) into the prompt, NPEP provides targeted structural cues that guide LLMs toward more efficient and accurate reasoning. Experimental results across multiple tasks, prompting scenarios, and graph scales show that NPEP consistently outperforms the Macro-View Prompt (MVP), achieving notable accuracy gains and reducing search complexity. These findings highlight the importance of optimized prompt design for structured reasoning tasks and offer a practical direction for enhancing LLM performance in graph-related applications.

## REFERENCES

- [1] S. Bubeck, V. Chandrasekaran, R. Eldan, J. Gehrke, E. Horvitz, E. Kamar, P. Lee, Y. T. Lee, Y. Li, S. M. Lundberg, H. Nori, H. Palangi, M. T. Ribeiro, and Y. Zhang, "Sparks of Artificial General Intelligence: Early experiments with GPT-4," *CoRR*, vol. abs/2303.12712, 2023.
- [2] A. Anthropic, "The Claude 3 Model Family: Opus, Sonnet, Haiku," in *Claude-3 Model Card*, 2024.
- [3] H. Touvron, T. Lavril, G. Izacard, X. Martinet, M. Lachaux, T. Lacroix, B. Roziere, N. Goyal, E. Hambro, F. Azhar, A. Rodriguez, A. Joulin, ` E. Grave, and G. Lample, "LLaMA: Open and Efficient Foundation Language Models," *CoRR*, vol. abs/2302.13971, 2023.
- [4] S. Qiao, Y. Ou, N. Zhang, X. Chen, Y. Yao, S. Deng, C. Tan, F. Huang, and H. Chen, "Reasoning with Language Model Prompting: A Survey," in *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), ACL 2023*, 2023, pp. 5368–5393.
- [5] Y. Ma, R. Wang, S. Liang, G. Luo, and K. Qin, "TopoLLM: LLMdriven adaptive tool learning for real-time emergency network topology planning," *Digital Communications and Networks*, 2025.
- [6] V. I. Iga and G. C. Silaghi, "LLMs for Knowledge-Graphs Enhanced Task-Oriented Dialogue Systems: Challenges and Opportunities," in *Advanced Information Systems Engineering Workshops - CAiSE 2024 International Workshops*, vol. 521, 2024, pp. 168–179.
- [7] K. Wang, H. Ren, A. Zhou, Z. Lu, S. Luo, W. Shi, R. Zhang, L. Song, M. Zhan, and H. Li, "MathCoder: Seamless Code Integration in LLMs for Enhanced Mathematical Reasoning," in *The Twelfth International Conference on Learning Representations, ICLR 2024*, 2024.
- [8] J. Ahn, R. Verma, R. Lou, D. Liu, R. Zhang, and W. Yin, "Large Language Models for Mathematical Reasoning: Progresses and Challenges," in *Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics, EACL 2024*, 2024, pp. 225– 237.
- [9] S. Zong and J. Lin, "Categorical Syllogisms Revisited: A Review of the Logical Reasoning Abilities of LLMs for Analyzing Categorical Syllogism," *CoRR*, vol. abs/2406.18762, 2024.
- [10] Y. Ma, K. Qin, and S. Liang, "Beta-LR: Interpretable Logical Reasoning based on Beta Distribution," in *Findings of the Association for Computational Linguistics: NAACL 2024, Mexico City, Mexico, June 16-21, 2024*, 2024, pp. 1945–1955.
- [11] B. Jin, G. Liu, C. Han, M. Jiang, H. Ji, and J. Han, "Large Language Models on Graphs: A Comprehensive Survey," *CoRR*, vol. abs/2312.02783, 2023.

- [12] J. Guo, L. Du, and H. Liu, "GPT4Graph: Can Large Language Models Understand Graph Structured Data? An Empirical Evaluation and Benchmarking," *CoRR*, vol. abs/2305.15066, 2023.
- [13] J. Huang, X. Zhang, Q. Mei, and J. Ma, "Can LLMs Effectively Leverage Graph Structural Information through Prompts, and Why?" *Trans. Mach. Learn. Res.*, vol. 2024, 2024.
- [14] H. Wang, S. Feng, T. He, Z. Tan, X. Han, and Y. Tsvetkov, "Can language models solve graph problems in natural language?" *Advances in Neural Information Processing Systems*, vol. 36, pp. 30 840–30 861, 2023.
- [15] Z. Luo, X. Song, H. Huang, J. Lian, C. Zhang, J. Jiang, and X. Xie, "GraphInstruct: Empowering Large Language Models with Graph Understanding and Reasoning Capability," 2024.
- [16] S. Min, X. Lyu, A. Holtzman, M. Artetxe, M. Lewis, H. Hajishirzi, and L. Zettlemoyer, "Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?" in *Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing, EMNLP 2022*. Association for Computational Linguistics, 2022, pp. 11 048–11 064.
- [17] J. Wei, X. Wang, D. Schuurmans, M. Bosma, B. Ichter, F. Xia, E. H. Chi, Q. V. Le, and D. Zhou, "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models," in *Annual Conference on Neural Information Processing Systems, NeurIPS 2022*, 2022.
- [18] B. Fatemi, J. Halcrow, and B. Perozzi, "Talk like a Graph: Encoding Graphs for Large Language Models," *CoRR*, vol. abs/2310.04560, 2023.
- [19] S. S. Singh, S. Muhuri, S. Mishra, D. Srivastava, H. K. Shakya, and N. Kumar, "Social Network Analysis: A Survey on Process, Tools, and Application," *ACM Comput. Surv.*, vol. 56, no. 8, pp. 192:1–192:39, 2024.
- [20] M. Sangeetha and M. D. Thiagarajan, "Attribute preserving recommendation system based on graph attention mechanism," *J. Intell. Fuzzy Syst.*, vol. 44, no. 6, pp. 9419–9430, 2023.
- [21] W. Liang, P. D. Meo, Y. Tang, and J. Zhu, "A Survey of Multi-modal Knowledge Graphs: Technologies and Trends," *ACM Comput. Surv.*, vol. 56, no. 11, pp. 273:1–273:41, 2024.
- [22] J. Zhang, "Graph-ToolFormer: To Empower LLMs with Graph Reasoning Ability via Prompt Augmented by ChatGPT," 2023.
- [23] R. Wang, S. Liang, Q. Chen, J. Zhang, and K. Qin, "GraphTool-Instruction: Revolutionizing Graph Reasoning in LLMs through Decomposed Subtask Instruction," in *Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1*, 2025, p. 1492–1503.
- [24] R. Wang, S. Liang, Q. Chen, Y. Huang, M. Li, Y. Ma, D. Zhang, K. Qin, and M.-F. Leung, "GraphCogent: Mitigating LLMs' Working Memory Constraints via Multi-Agent Collaboration in Complex Graph Understanding," *arXiv preprint arXiv:2508.12379*, 2025.
- [25] T. B. Brown, B. Mann, N. Ryder, M. Subbiah, J. Kaplan, and P. Dhariwal, "Language Models are Few-Shot Learners," in *Advances in Neural Information Processing Systems 33: Annual Conference on Neural Information Processing Systems, NeurIPS 2020*, 2020.
- [26] T. Kojima, S. S. Gu, M. Reid, Y. Matsuo, and Y. Iwasawa, "Large Language Models are Zero-Shot Reasoners," in *Advances in Neural Information Processing Systems 35: Annual Conference on Neural Information Processing Systems, NeurIPS 2022*, 2022.
- [27] J. Li, R. Wang, Y. Ma, S. Liang, G. Luo, and K. Qin, "DSAS: A Universal Plug-and-Play Framework for Attention Optimization in Multi-Document Question Answering," *arXiv preprint arXiv:2510.12251*, 2025.
- [28] M. Li, H. Gou, D. Zhang, S. Liang, X. Xie, D. Ouyang, and K. Qin, "Beyond Random: Automatic Inner-loop Optimization in Dataset Distillation," *arXiv preprint arXiv:2510.04838*, 2025.
- [29] M. Li, D. Zhang, T. He, X. Xie, Y. Li, and K. Qin, "Towards Effective Data-Free Knowledge Distillation via Diverse Diffusion Augmentation," in *ACM MM*, Melbourne, VIC, Australia, 2024, Conference Proceedings.
- [30] M. Li, D. Zhang, Q. Dong, X. Xie, and K. Qin, "Adaptive Dataset Quantization," in *AAAI*, Philadelphia, PA, USA, 2025, Conference Proceedings.
- [31] DeepSeek-AI, D. Guo, D. Yang, H. Zhang, J.-M. Song, R. Zhang, R. Xu, and Q. Zhu., "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning," *ArXiv*, vol. abs/2501.12948, 2025.
- [32] N. Carlini, D. Ippolito, M. Jagielski, K. Lee, F. Tramer, and C. Zhang, ` "Quantifying Memorization Across Neural Language Models," in *The Eleventh International Conference on Learning Representations, ICLR 2023*, 2023.
- [33] OpenAI, "GPT-4 Technical Report," *CoRR*, vol. abs/2303.08774, 2023.