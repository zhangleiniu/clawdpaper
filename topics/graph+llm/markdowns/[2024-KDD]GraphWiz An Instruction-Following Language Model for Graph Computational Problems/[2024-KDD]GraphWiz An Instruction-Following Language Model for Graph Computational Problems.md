# GraphWiz: An Instruction-Following Language Model for Graph Computational Problems

## Nuo Chen<sup>∗</sup>

Data Science and Analytics Thrust, The Hong Kong University of Science and Technology (Guangzhou) Guangzhou, China chennuo26@gmail.com

## Jianheng Tang<sup>∗</sup>

The Hong Kong University of Science and Technology Data Science and Analytics Thrust, The Hong Kong University of Science and Technology (Guangzhou) Hong Kong SAR, China jtangbf@connect.ust.hk

#### ABSTRACT

Large language models (LLMs) have achieved impressive success across various domains, but their capability in understanding and resolving complex graph problems is less explored. To bridge this gap, we introduce GraphInstruct, a novel instruction-tuning dataset aimed at enabling language models to tackle a broad spectrum of graph problems through explicit reasoning paths. Utilizing GraphInstruct, we build GraphWiz, an open-source language model capable of solving various graph computational problems while generating clear reasoning processes. To further enhance the model's performance and reliability, we integrate the Direct Preference Optimization (DPO) framework within the graph problem-solving context. The improved model, GraphWiz-DPO, achieves an average accuracy of 65% across nine tasks with different complexity levels, surpassing GPT-4 which has an average accuracy of 43.8%. Our study also investigates the relationship between training data volume and model performance, emphasizing the risk of overfitting as data volume increases. Additionally, we explore the transferability of the proposed model across different tasks and datasets, demonstrating its robust zero-shot generalization capability. GraphWiz offers a new blueprint and valuable insights for developing LLMs specialized in graph reasoning and problem-solving.[1](#page-0-0)

Permission to make digital or hard copies of all or part of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for components of this work owned by others than the author(s) must be honored. Abstracting with credit is permitted. To copy otherwise, or republish, to post on servers or to redistribute to lists, requires prior specific permission and/or a fee. Request permissions from permissions@acm.org.

KDD '24, August 25–29, 2024, Barcelona, Spain

© 2024 Copyright held by the owner/author(s). Publication rights licensed to ACM. ACM ISBN 979-8-4007-0490-1/24/08

<https://doi.org/10.1145/3637528.3672010>

## Yuhan Li<sup>∗</sup>

Data Science and Analytics Thrust, The Hong Kong University of Science and Technology (Guangzhou) Guangzhou, China yuhanli98@gmail.com

## Jia Li†

Data Science and Analytics Thrust, The Hong Kong University of Science and Technology (Guangzhou) Guangzhou, China jialee@ust.hk

#### CCS CONCEPTS

• Computing methodologies → Artificial intelligence; • Mathematics of computing → Graph algorithms.

#### KEYWORDS

graph algorithms, large language models, instruction tuning

#### ACM Reference Format:

Nuo Chen, Yuhan Li, Jianheng Tang, and Jia Li. 2024. GraphWiz: An Instruction-Following Language Model for Graph Computational Problems. In Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '24), August 25–29, 2024, Barcelona, Spain. ACM, New York, NY, USA, [12](#page-11-0) pages.<https://doi.org/10.1145/3637528.3672010>

### 1 INTRODUCTION

After witnessing the remarkable capabilities of Large Language Models (LLMs) in text processing, the research community is now exploring their applicability across diverse modalities such as vision, audio, tabular, and spatio-temporal data [\[8,](#page-9-0) [19,](#page-9-1) [27,](#page-9-2) [40,](#page-9-3) [42,](#page-9-4) [51\]](#page-9-5). Graphs, with their non-Euclidean nature and relationship-centric characteristics, present a particularly challenging yet promising frontier for LLM exploration. The synergy between graphs and LLMs has sparked considerable interest due to their potential for bi-directional benefits: integrating graph-based approaches can advance the reasoning abilities of LLMs, enabling them to tackle complex logical tasks such as mathematical problem-solving [\[5,](#page-9-6) [48\]](#page-9-7) and commonsense reasoning [\[44\]](#page-9-8). Conversely, LLMs offer powerful capabilities to augment graph analysis, particularly in the realm of semantically-rich, text-attributed networks [\[10,](#page-9-9) [31,](#page-9-10) [37\]](#page-9-11).

While the intersection of graphs and LLMs is an emerging field, it remains uncertain to what extent LLMs can comprehend a graph merely from the context. Current graph machine learning tasks, such as node classification and link prediction, primarily require LLMs to focus on the semantic aspects of graphs [\[6,](#page-9-12) [7,](#page-9-13) [13,](#page-9-14) [14,](#page-9-15) [29,](#page-9-16) [30,](#page-9-17) [38,](#page-9-18) [45,](#page-9-19) [49\]](#page-9-20). This often entails a basic understanding of local subgraph structures. Although benchmarks like mathematical problem-solving [\[5,](#page-9-6) [35,](#page-9-21) [48\]](#page-9-7) and knowledge-oriented question-answering [\[4,](#page-9-22) [45–](#page-9-19)[47\]](#page-9-23) necessitate multi-hop reasoning within a graph, they do not always demand an in-depth understanding of the entire graph's structure.

<sup>∗</sup>Authors contributed equally to this research.

<sup>†</sup>Corresponding author.

<span id="page-0-0"></span><sup>1</sup>Codes and data are available at [https://github.com/nuochenpku/Graph-Reasoning-](https://github.com/nuochenpku/Graph-Reasoning-LLM)[LLM](https://github.com/nuochenpku/Graph-Reasoning-LLM)

<span id="page-1-0"></span>Figure 1: An example of solving the Connectivity task explicitly within natural language via LLMs.

9 To address this, newer benchmarks like GraphQA [\[10,](#page-9-9) [24\]](#page-9-24) and NLGraph [\[37\]](#page-9-11) introduce more diverse and complex graph computational problems to LLMs, demanding a more profound grasp of graph structures—challenges typically addressed by specific computational algorithms. Figure [1](#page-1-0) showcases giving an undirected graph and two nodes in this graph, the LLM needs to answer whether these two nodes are connected through a path. Other similar problems include finding the shortest path and subgraph isomorphism, etc.

Current methodologies for tackling graph problems with language models largely rely on the art of prompt design, seeking to enhance the performance of LLMs through well-crafted prompts [\[10,](#page-9-9) [37\]](#page-9-11). Notably, this strategy has shown more effectiveness in closed-source LLMs, such as GPT-4 [\[22\]](#page-9-25) and PaLM 2 [\[1\]](#page-9-26). In contrast, open-source LLMs like LLaMA [\[34\]](#page-9-27) demonstrate considerably weaker results using the same methods. Additionally, complex prompts that transform edges into sentences can lengthen the context, restricting model's scalability for larger graphs. Indeed, previous studies [\[3,](#page-9-28) [10,](#page-9-9) [24,](#page-9-24) [37\]](#page-9-11) have limited graph sizes to very small scales (e.g., fewer than 20 nodes and 100 edges). Existing methods also lack the capability to control or understand the output reasoning process. This raises concerns about whether the model is accurately deducing answers through logical reasoning or simply making correct guesses. Significantly, there is a noticeable gap in the availability of an open-source language model proficient in explicitly and accurately solving these graph problems.

In this paper, we aspire to enhance the graph problem-solving abilities of current open-source LLMs and finetune a single model that can solve various types of graph problems and meanwhile output explicit reasoning paths, as the example of connectivity shown in Figure [1.](#page-1-0) However, developing instruction-following models for graph problems is challenging due to the absence of a robust training corpus equipped to aid models in producing explicit reasoning paths. Such paths are critical for understanding and evaluating the model's reasoning process. To tackle this challenge, we introduce a novel instruction-tuning dataset named GraphInstruct, which is designed to serve as a foundational corpus, enabling language models to not only comprehend graph problems but also articulate clear and logical reasoning paths. GraphInstruct is constructed with the "self-augment" idea: we first sample multiple explicit predictions for each graph problem sample using few-shot Chain-of-Thought (CoT) [\[42\]](#page-9-4) prompting method based on GPT-4, and then finetune a smaller LLM on these predictions. Given a graph problem, the finetuned model is used to augment the original corpus by generating diverse reasoning paths. This self-augmentation process is crucial in enhancing the diversity and complexity of the reasoning paths, thereby enriching the dataset and making it more representative of various graph problems. GraphInstruct offers 72,785 training samples across nine graph problem tasks, ranging from linear and polynomial complexity to NP-complete, extending the scope and scale of previous benchmarks.

Upon constructing a corpus specialized for explicit reasoning in graph problems, we fine-tuned current open-source LLMs, including the LLaMA 2 families [\[33,](#page-9-29) [34\]](#page-9-27) and Mistral [\[15,](#page-9-30) [16\]](#page-9-31). The resulting model, GraphWiz, achieves superior performances in solving various graph computational problems. Our training strategy involves mixed-task instruction tuning and directly preference optimization (DPO) alignment. This dual-focused approach ensures the model not only imitates the best examples but also actively avoids common errors. As a result, the most advanced version of GraphWiz-DPO achieves an average accuracy of 65% across all tasks, significantly outperforming GPT-4, which has an average accuracy of 43.8%. Finally, we delve into the nuanced relationship between training volume, model performance, and overfitting risks. We find that while increasing training data volume generally leads to improved model performance, there is a threshold beyond which the benefits diminish and the risk of overfitting becomes pronounced. Additionally, we explore the potential of transferring the model's reasoning ability across different graph computational problems.

The contributions of this paper are summarized as follows:

- We collect the first large-scale instruction-tuning dataset named GraphInstruct specifically designed for training LLMs on a variety of graph computational tasks. This dataset enables the trained models to output explicit reasoning paths and arrive at final answers, significantly enhancing the models' interpretability.
- We introduce GraphWiz, the first open-source LLM specialized for solving graph problems of various types and scales through explicit reasoning. This model markedly outperforms the current best closed-source model, GPT-4, demonstrating superior capability in understanding complex graph structures and addressing related tasks.
- We analyze potential factors that impact model performance in detail, such as the volume of training data and the sampling strategy for dispreferred samples within the DPO framework. This analysis provides valuable insights into model optimization and performance enhancement across diverse graph tasks.

### 2 PRELIMINARY AND RELATED WORKS

Instruction Tuning Instruction Tuning [\[5,](#page-9-6) [21,](#page-9-32) [23,](#page-9-33) [32,](#page-9-34) [41\]](#page-9-35) is a process where LLMs are explicitly trained to understand and execute instructions provided in natural language. This approach leverages

the models' inherent ability to process and generate language, refining it to follow specified tasks more accurately. Concretely, it involves providing a model with a set of instructions or prompts that define specific tasks it should perform. These instructions are formulated in natural language and are designed to guide the model in understanding and executing various tasks. The process then involves adjusting the model's parameters to optimize its performance on these tasks. To date, it's recognized as an essential approach to enhance the LLMs' ability to understand and execute a broad range of tasks based on natural language instructions. In this work:

We aim at leveraging instruction-tuning to build a powerful instruction-following LLM that can understand textural descriptions of graph structures and solve various graph problems explicitly in natural language.

In a general scenario, consider an undirected or directed graph G = {V, E}, where V and E represent the set of nodes and edges, respectively. Each graph is paired with a task-specific instruction or prompt question . Let M denote the current generative LLM, which takes each G- pair as inputs and returns the step-by-step textual reasoning path R, as illustrated in Figure [1.](#page-1-0) Formally, R = M(G,), where R consists of multiple tokens or sentences, commonly referred to as the Chain-of-Thought (CoT) in natural language processing. For certain graph problem tasks, additional information is included in G, such as the edge weight in identifying shortest paths.

Directly Prefered Optimization Although current LLMs demonstrate remarkable capabilities across a diverse set of tasks due to extensive training datasets and instruction tuning strategies, they are not immune to issuessuch as generating misleading information and producing offensive content. Reinforcement Learning from Human Feedback (RLHF) [\[23,](#page-9-33) [28,](#page-9-36) [50\]](#page-9-37), aims to mitigate these issues by leveraging human feedback to guide the model's learning process. Despite the efficacy of RLHF with PPO [\[28\]](#page-9-36) in aligning LLMs with diverse human preferences, this approach necessitates the use of four distinct sub-models, which complicates and increases the cost of training. As an alternative, DPO [\[25\]](#page-9-38) suggests distilling a referential SFT policy, ref, by accentuating preference differences, which is a simple approach for policy optimization. The DPO method optimizes the policy <sup>0</sup> using a contrasting pair of outputs (, ), as described in the equation below:

$$\mathcal{L}_{DPO}(\pi_0; r_{\text{ref}}) = -\mathbb{E}_{(x, y_u, y_l) \sim D} \left[ \log \sigma \left( \beta \log \frac{\pi_0(y_u | x)}{\pi_0(y_l | x)} - \beta \log \frac{r_{\text{ref}}(y_u | x)}{r_{\text{ref}}(y_l | x)} \right) \right], \tag{1}$$

where is favored over , and is a hyperparameter. Of note, DPO requires a separate training corpus that belongs to a similar domain with ref.

### 3 METHODOLOGY

#### 3.1 GraphInstruct Collection

In the pursuit of enhancing LLMs' capabilities to tackle graph computational problems with explicit reasoning paths, we develop a new dataset named GraphInstruct. Thissection outlinesthe detailed

<span id="page-2-0"></span>Figure 2: The overview of GraphInstruct collection process.

procedures followed to compile and enhance this dataset, including graph task selection, graph problem generation, and subsequent data augmentation. An overview of our dataset collection process is illustrated in Figure [2.](#page-2-0)

3.1.1 Graph Task Selection. In this work, we meticulously choose a diverse set of nine graph computational tasks that encompass different levels of computational complexity. We include four linear complexity tasks: Connectivity, Cycle Detection, Bipartite Graph Checking, and Topological Sort; three polynomial complexity tasks: Shortest Path, Maximum Triangle Sum, and Maximum Flow; and two NP-Complete tasks: Hamilton Path and Subgraph Matching. These tasks are defined in Table [1,](#page-3-0) with detailed explanations provided in Appendix [A.](#page-10-0) These nine graph tasks provide a comprehensive exploration of algorithmic graph theory, allowing us to enhance the theoretical understanding of graph algorithms and address a broad range of practical applications.

3.1.2 Graph Problem Generation. To create a diverse and challenging suite of graph problemsfor model training and testing, we adopt a programming-aid approach inspired by [\[11\]](#page-9-39) that generates random graph problems for each predefined task. Each task is paired with a unique template designed to capture the distinct characteristics of the graphs, such as being directed or undirected and whether the edges contain weights. We employ the Erdős-Rényi (ER) model [\[9\]](#page-9-40) to generate random graphs. Specifically, the ER model accepts two parameters: the number of nodes and the probability of an edge existing between any two nodes. For each pair of nodes, the generator randomly decides whether to create an edge between them with probability , resulting in a graph with an average edge density of . We utilize the NetworkX library [\[12\]](#page-9-41) to generate the random graphs and determine the solutions to the graph tasks.

To enhance the quality and diversity of generated problems, we implement specific constraints during the problem generation phase. (1) Diverse Distributions. Each task is crafted to include graph problems with varied distributions. We specify five combinations of node counts and edge densities for each task to introduce varying difficulty levels. The node ranges for each task are detailed in Table [2.](#page-3-1) It is observed that edge density impacts tasks differently. For example, increasing the edge density in Shortest Path problems generally raises the difficulty by adding more potential routes. Conversely, in Cycle Detection, a higher density may lead to more prevalent cycles, thus simplifying detection. (2) Length Constraints. Considering the token limitations of most current

<span id="page-3-0"></span>Table 1: Overview of nine tasks in our GraphInstruct benchmark with problem definition, time complexity of representative algorithms, graph type (weighted/directed), node size range, and task difficulty. |V | and |E | indicate the number of nodes and edges in the graph.

| Problem                  | Definition                                                                                    | Time Complexity        | Weighted? | Directed? | Node Range | Difficulty |
|--------------------------|-----------------------------------------------------------------------------------------------|------------------------|-----------|-----------|------------|------------|
| Cycle Detection          | Detect if a given graph G contains any cycles.                                                | 𝑂( V   +  E  )         | ✗         | ✗         | [2, 100]   | Easy       |
| Connectivity             | Assess if two nodes 𝑢 and 𝑣 in a given graph G<br>are connected via a path.                   | 𝑂( V   +  E  )         | ✗         | ✗         | [2, 100]   | Easy       |
| Bipartite Graph<br>Check | Judge if a given graph G is bipartite.                                                        | 𝑂( V   +  E  )         | ✗         | ✓         | [2, 100]   | Easy       |
| Topological Sort         | Find a topological ordering of vertices in a di<br>rected acyclic graph G.                    | 𝑂( V   +  E  )         | ✗         | ✓         | [2, 50]    | Easy       |
| Shortest Path            | Compute the shortest path between two specific<br>nodes 𝑢 and 𝑣 in a given graph G.           | 𝑂( E   +  V  log V  )  | ✓         | ✗         | [2, 100]   | Medium     |
| Maximum Trian<br>gle Sum | Find the maximum sum of weights for any con<br>nected triplet of vertices in a given graph G. | 𝑂( V  3<br>)           | ✓         | ✗         | [2, 25]    | Medium     |
| Maximum Flow             | Calculate the maximum flow from a source node<br>𝑠 to a sink node 𝑡 in a directed graph G.    | 𝑂( V  2<br>√︁<br> E  ) | ✓         | ✓         | [2, 50]    | Medium     |
| Hamilton Path            | Determine if a given graph G has a Hamiltonian<br>path that visits each vertex exactly once.  | NP-Complete            | ✗         | ✗         | [2, 50]    | Hard       |
| Subgraph Match<br>ing    | Verify if there exists a subgraph in G that is iso<br>′<br>morphic to a given graph G         | NP-Complete            | ✗         | ✓         | [2, 30]    | Hard       |

<span id="page-3-1"></span>Table 2: Statistics of our GraphInstruct corpus, including total samples (G-), nodes (V) and reasoning paths R.

|       | Easy                 |               |               | Medium        |              |               | Hard         |               |              |              |                  |
|-------|----------------------|---------------|---------------|---------------|--------------|---------------|--------------|---------------|--------------|--------------|------------------|
|       | Tasks                | cycle         | connect       | bipartite     | topology     | shortest      | triangle     | flow          | hamilton     | Subgraph     | Sum.             |
|       | Total G-𝑄            | 3,717         | 2,687         | 2,013         | 902          | 1,392         | 2,756        | 405           | 2,097        | 1,435        | 17,158           |
| Train | Total V              | 84,980        | 79,853        | 58,860        | 10,146       | 23,204        | 14,714       | 4,333         | 33,284       | 7,847        | 315,051          |
|       | Total R              | 13,122        | 10,001        | 9,324         | 4,481        | 5,859         | 13,483       | 747           | 8,454        | 6,274        | 72,785           |
| Test  | Total G-𝑄<br>Total V | 400<br>19,570 | 400<br>19,500 | 400<br>19,515 | 400<br>9,449 | 400<br>19,449 | 400<br>4,990 | 400<br>10,024 | 400<br>9,732 | 400<br>6,594 | 3,600<br>118,823 |

<span id="page-3-2"></span>Table 3: Comparison between ours and other typical datasets.

| Datasets      | Include<br>Training Set? | Include<br>CoTs? | Tasks | Node<br>Scale | Edge<br>Scale |
|---------------|--------------------------|------------------|-------|---------------|---------------|
| NLGGraph      | No                       | No               | 8     | 9-35          | 10-30         |
| GraphQA       | No                       | No               | 12    | 5-20          | 1-100         |
| GraphInstruct | Yes                      | Yes              | 9     | 2-100         | 5-500         |

open-source LLMs (e.g., 4096 tokens), we eliminate excessively long graph problems to maintain compatibility, ensuring no graph exceeds 100 nodes. (3) Unique Instances. To build a robust dataset, it is crucial that each problem within the training and testing sets is unique. (4) Efficient Graph Description. In the textual descriptions of each problem, we only specify the total number of nodes and depict edges using tuples (, ), where and represent the connected nodes. As illustrated in Figures [1,](#page-1-0) [8](#page-8-0) and Table ??, this graph description language maximize graph sizes within the limits of input length constraints.

We curate an initial set of 27,000 graph problems (G-) for training, distributed across nine tasks, with 3,000 pairs allocated to each. Furthermore, we prepare 3,600 graph problems (G-) for testing, also divided among nine tasks, with each task receiving 400 pairs. Notably, we only annotate R for the training problems.

<span id="page-3-3"></span>3.1.3 Generation of Explicit Reasoning Paths. The most distinctive aspect of GraphInstruct is that each G- pair is coupled with an explicit reasoning path, R. Given the intensive effort required to manually annotate these paths for graph tasks, we utilize GPT-4 to generate preliminary reasoning paths. Each G- is fed into GPT-4 with a CoT prompt designed to draw out an explicit reasoning path, concluding with "The answer is," to direct the model towards a definitive solution. To promote diversity in responses, we employ a sampling strategy with a temperature setting of 0.9, repeating the procedure three times for each problem. We then select only those G- pairs that demonstrate accurate reasoning paths—those leading to the correct answer—to form our initial dataset, 1, which includes fewer than 8,000 samples.

Data Augmentation with Rejection Sampling. Observations indicate that GPT-4 struggles with numerous graph tasks, such as yielding fewer than 100 correct samples for the Maximum Flow task in 1. To enrich the dataset with a broader range of reasoning paths, we implement a rejection sampling strategy [\[5\]](#page-9-6). Using 1, we develop a specialized data augmentation model, designated as M1, serving two primary functions: (1) Increasing G- quantity: M<sup>1</sup> is aimed at correctly answering questions that GPT-4 previously mishandled, thus increasing the number of viable G pairs. (2) Generating diverse paths: M<sup>1</sup> is also designed to generate multiple diverse reasoning paths for the same G-, thereby enhancing the diversity of our dataset. Specifically, Specifically, M<sup>1</sup> processes the initial 27,000 graph problems, with the goal of producing multiple reasoning paths per problem through repeated sampling, aiming to significantly broaden the dataset's diversity.

Diverse Reasoning Path Selection. A pivotal aspect of rejection sampling involves selecting correct and diverse reasoning paths to ensure the dataset's quality and utility. Balancing accuracy with diversity presents significant challenges in this phase. To tackle these, we employ refined strategies divided into string-based and semantic-based approaches for selecting distinct generated reasoning paths:

- String-based strategies: These include using edit distance, TF-IDF [\[2\]](#page-9-42), and Jaccard similarity to evaluate the uniqueness and relevance of the reasoning paths, ensuring a broad representation of problem-solving techniques.
- Semantic-based strategies: We utilize Sentence-BERT [\[26\]](#page-9-43) to encode the reasoning paths and apply cosine similarity and Kmeans clustering [\[20\]](#page-9-44) to assess their semantic coherence and diversity, encouraging distinct and logically coherent paths.

In our string-based and semantic-based selection strategies, except for K-means clustering, the methodology necessitates a reference or anchor sample to effectively measure the diversity of reasoning paths. This anchor acts as the pivot for assessing the diversity of other paths. We select the longest correct reasoning path generated for each problem as the anchor, based on the assumption that it is likely to encompass a comprehensive and detailed reasoning process [\[17\]](#page-9-45), thus serving as an ideal reference for evaluating the diversity of other paths.

After applying each selection strategy, we compile the final GraphInstruct, , by incorporating the reasoning paths that exhibit the greatest diversity compared to the anchor path, as determined by each strategy. In contrast, K-means clustering groups the generated reasoning paths based on their semantic similarity, from which we identify and select a representative path from each cluster, filtering out repetitive reasoning paths and ensuring the left paths remain diverse and distinct. This approach guarantees that GraphInstruct contains not only correct solutions to graph problems but also a broad spectrum of reasoning styles and methodologies. GraphInstruct fosters the development of LLMs capable of generating explicit and interpretable reasoning paths, significantly enhancing their problem-solving proficiency across a diverse array of graph computational problems. Through this endeavor, we aim to bridge the gap between the current capabilities of LLMs and the complex demands of graph problem-solving.

3.1.4 GraphInstruct Statistics. GraphInstruct encompasses 17,158 graph-question (G-) pairs, 313,051 nodes (V), and 72,785 reasoning paths (R), with each graph problem potentially linked to multiple paths. Easy tasks are more prevalent, while tasks like Maximum Flow and Topology Sort are less common. This imbalance is primarily due to the difficulty of generating correct reasoning paths, even with advanced models such as GPT-4. Reasoning paths are pivotal in our dataset, as a single G- pair may correspond to multiple unique paths, thereby enriching the diversity of GraphInstruct. Additionally, the test set introduces more complex challenges, where an increased number of nodes generally indicates greater difficulty in graph-related problems. This comprehensive dataset forms a robust foundation for training and testing models across a range of graph computational challenges, from basic to advanced levels, as the comparison in Table [3.](#page-3-2)

#### 3.2 **GraphWiz**

Based on the GraphInstruct dataset, we develop GraphWiz, which is designed to enhance the capabilities of current LLMs in solving graph computational problems with explicit reasoning paths. The training methodology for GraphWizinvolves a novel two-phase process. Initially, we employ Mixed-Task Instruction Tuning to refine the model's ability to interpret and solve a diverse array of graph problems. The subsequent phase, DPO Alignment, further sharpens the model's reasoning by training it to differentiate between more and less effective problem-solving paths. This approach, especially the application of DPO in the realm of graph problems, marks a significant advancement in teaching LLMs not only to generate explicit answers but also to develop and adhere to a logical reasoning process that mimics expert problem-solving behavior.

3.2.1 Phase 1: Mixed-Task Instruction Tuning. The initial phase of our training, called Mixed-Task Instruction Tuning, involves training the model simultaneously on all nine graph tasks from the GraphInstruct dataset. This strategy is designed to provide the model with comprehensive capabilities to solve a diverse array of graph problems by adhering to task-specific instructions. Additionally, it leverages the synergies among different tasks to enhance overall model performance.

During this phase, we employ Supervised Fine-Tuning (SFT) with a conventional language modeling loss. The model is trained to process both the graph G and its corresponding prompt question as inputs and to generate textual reasoning paths R as outputs. The SFT loss is computed based on the discrepancy between the model's predicted reasoning paths and the actual reasoning paths in the dataset, formally defined as follows:

$$\mathcal{L}_{LM} = -\sum_{i=1}^{N} \sum_{j=1}^{M} \log P(\mathcal{R}_{i,j} | \mathcal{G}_i, Q_i; \theta)$$
 (2)

where represents the number of examples, is the total number of reasoning paths for G- , and are the parameters of the model.

This optimization process trains the model to map graph structures and textual prompts to their corresponding reasoning paths, thereby fostering a deep understanding of how to navigate and solve graph problems using explicit reasoning. The model developed in Phase 1 is named M ()sft.

Figure 3: Training pipelines of **GraphWiz**.

3.2.2 Phase 2: DPO Alignment of Reasoning Abilities. The second phase of training incorporates Direct Preference Optimization (DPO) to enhance the model's reasoning capabilities. DPO refines the learned SFT model, M ()sft, by aligning it more closely with preferred outcomes using a training corpus similar to the SFT data domain. Specifically, DPO employs input pairs labeled (R, R ), where R and R denote the preferred and less preferred reasoning paths, respectively. In the context of graph problem-solving, the challenge is: how do we obtain R and R for each G- pair?

To generate these pairs for each G-, we start by generating a new set of 9,000 graph problems. Using the SFT model M ()sft, we infer outcomes 20 times for each problem. Consistent with the approach in Section [3.1.3,](#page-3-3) we select the longest correct path as the preferred reasoning path (R). For less preferred paths (R ), the selection process includes: (1) Using the preferred sample as an anchor, we employ the string-based and semantic-based selection methods (excluding K-means) described in Section [3.1.3](#page-3-3) to identify the closest incorrect path to the preferred one. (2) We then use Majority Voting [\[39\]](#page-9-46) to determine the most frequently occurring incorrect path across these strategies, which serves as our dispreferred sample.

This methodology not only ensures the identification of reasoning paths that align with the model's understanding but also targets hard-negative examples similar to the preferred paths but are fundamentally incorrect. This approach significantly enhances the effectiveness of the DPO stage by rigorously challenging the model to distinguish and preferentially align its reasoning capabilities toward more accurate and logical problem-solving strategies. Finally, we collect 6,166 G--R-R samples for our DPO training corpus, with detailed statistics available in the Appendix, Table [7.](#page-11-1) The formal training objective for DPO is defined as follows:

$$\mathcal{L}_{DPO}(\mathcal{M}(\theta); \mathcal{M}(\theta)_{sft}) = -\mathbb{E}_{(x, \mathcal{R}_{w}, \mathcal{R}_{l}) \sim D} \left[ \log \sigma \left( \beta \log \frac{\mathcal{M}(\theta)(\mathcal{R}_{w}|x)}{\mathcal{M}(\theta)(\mathcal{R}_{l}|x)} - \beta \log \frac{\mathcal{M}(\theta)_{sft}(\mathcal{R}_{w}|x)}{\mathcal{M}(\theta)_{sft}(\mathcal{R}_{l}|x)} \right) \right],$$
(3)

where represents the concatenation of G and .

#### 4 EXPERIMENTS

In this section, we evaluate the proposed GraphWiz by addressing the following research questions: RQ1: How does GraphWiz perform on these graph tasks, particularly in comparison to the most powerful closed-source model, such as GPT-4? RQ2: What is the

impact of training data volume variations on GraphWiz's performance? RQ3: How transferable is GraphWiz across different graph tasks? RQ4: How do changes in the number of nodes in a graph affect GraphWiz's performance, and what is the maximum complexity of graphs it can effectively handle? RQ5: How does hyperparameter influence model performance.

#### 4.1 Experimental Settings

Experimentally, we define baselines across two principal settings: (1) In-Context Learning, where the model parameters remain fixed. We utilize state-of-the-art closed-source LLMs as robust baselines, including GPT-3.5 (turbo-0613) and GPT-4 (2023-03-14-preview). Their effectiveness is evaluated using Chain-of-Thought (CoT) prompting, which provides the model with a sequence of examples that sequentially address task solutions. These models are then tasked to replicate this reasoning in their outputs for new problems. We assess their performance under zero-shot and 2-shot scenarios. For zero-shot prompts, the phrase "Let's think step by step" is included to stimulate the generation of autonomous CoTs. (2) Training with Naive Labels: Our focus here is on training smaller-scale LLMs with simplified labels—direct answers like 'yes' or 'no', without detailed reasoning paths. This approach is termed Naive-SFT. Additionally, we test three Graph Neural Network (GNN) models—Graph Convolutional Network (GCN) [\[18\]](#page-9-47), Graph Isomorphism Network (GIN) [\[43\]](#page-9-48), and Graph Attention Network (GAT) [\[36\]](#page-9-49)—on seven of the nine tasks using identical training and test sets as GraphWiz. Topology and Hamilton are excluded as they require path-based reasoning, which GNNs are not originally support.

4.1.1 Implementation. In this work, we use open-source LLaMA 2-7B/13B and Mistral-7B as backbone models, allowing us to build GraphWiz in multiple scales and architectures. Our codebase is built on DeepSpeed and Huggingface Library. For all models, we set the learning rate, epochs, and max length as 2e-5, 3, and 2048, running on NVIDIA 8\*A800 GPUs. The batch size is set to 16 or 32. We use the alpaca-instruction format during training. For the GraphInstruct generation in Section [3.1.3,](#page-3-3) we use 2-shot CoT prompting for GPT-4. For rejection sampling to augment the data, we train LLaMA 2-13B model for this purpose. Specifically, we sample 30 times with a temperature of 0.9 for each sample, pursuing a high diversity of reasoning paths. For testing, we set temperature as 0 and maximum output tokens as 1024, ensuring the stable and reasonable generation. All GNNs use a hidden dimension size of 16,

<span id="page-6-0"></span>

|                       |                   |       |         | Easy      |          |          | Medium   |       |          | Hard     |         |
|-----------------------|-------------------|-------|---------|-----------|----------|----------|----------|-------|----------|----------|---------|
| Categories            | Algorithms        | cycle | connect | bipartite | topology | shortest | triangle | flow  | hamilton | subgraph | Average |
|                       | GPT-4 (zero-shot) | 38.75 | 17.00   | 65.25     | 5.00     | 9.25     | 5.75     | 3.25  | 59.25    | 45.50    | 27.67   |
| Closed-Source         | GPT-3.5 (2-shot)  | 51.25 | 43.75   | 70.75     | 4.50     | 3.50     | 17.25    | 8.50  | 54.25    | 43.00    | 32.97   |
|                       | GPT-4 (2-shot)    | 52.50 | 62.75   | 74.25     | 25.25    | 18.25    | 31.00    | 7.75  | 75.75    | 46.75    | 43.81   |
|                       | GCN               | 84.00 | 74.00   | 82.00     | -        | 5.75     | 6.75     | 9.25  | -        | 68.00    | -       |
| Graph Neural Networks | GIN               | 87.50 | 73.00   | 85.25     | -        | 7.25     | 7.30     | 12.00 | -        | 66.50    | -       |
|                       | GAT               | 87.50 | 79.25   | 85.25     | -        | 7.25     | 7.50     | 12.50 | -        | 66.25    | -       |
|                       | Naive SFT         | 73.75 | 83.50   | 78.50     | 1.00     | 23.00    | 47.00    | 28.75 | 31.75    | 41.25    | 46.56   |
| Mistral-7B            | GraphWiz          | 92.00 | 89.50   | 72.00     | 19.00    | 31.25    | 38.75    | 29.25 | 26.50    | 85.50    | 53.75   |
|                       | GraphWiz-DPO      | 85.50 | 79.50   | 85.50     | 85.25    | 12.50    | 29.00    | 35.50 | 62.75    | 48.50    | 58.22   |
|                       | Naive SFT         | 73.75 | 83.50   | 41.25     | 4.00     | 9.50     | 30.00    | 16.50 | 69.00    | 75.45    | 44.81   |
| LLaMA 2-7B            | GraphWiz          | 91.50 | 87.00   | 74.00     | 18.00    | 28.00    | 38.25    | 24.50 | 52.25    | 82.25    | 55.08   |
|                       | GraphWiz-DPO      | 89.00 | 82.50   | 84.75     | 46.75    | 24.00    | 52.75    | 43.50 | 81.50    | 77.25    | 65.00   |
|                       | Naive SFT         | 73.75 | 83.75   | 59.00     | 0.50     | 11.75    | 34.75    | 24.25 | 59.75    | 54.75    | 44.69   |
| LLaMA 2-13B           | GraphWiz          | 94.75 | 87.00   | 78.00     | 28.00    | 27.75    | 36.00    | 24.50 | 59.00    | 81.50    | 57.39   |
|                       | GraphWiz-DPO      | 87.50 | 88.50   | 88.25     | 72.75    | 22.00    | 48.75    | 43.75 | 46.50    | 77.00    | 63.89   |

Table 4: Performances of **GraphWiz** and other baselines on GraphInstruct test set.

<span id="page-6-2"></span>Table 5: **GraphWiz** performances with increasing ratios of the graph to reasoning path (G:R), which is indicative of the data volume and diversity of reasoning paths available for training. G:R=1:5 means the whole corpus of GraphInstruct.

| Backbone   | G:R | Easy  | Medium | Hard  | Average |
|------------|-----|-------|--------|-------|---------|
|            | 1:1 | 61.81 | 32.92  | 36.50 | 46.56   |
|            | 1:2 | 68.00 | 33.17  | 38.50 | 49.83   |
| Mistral-7B | 1:3 | 65.88 | 34.25  | 57.50 | 53.47   |
|            | 1:4 | 68.75 | 31.92  | 55.75 | 53.58   |
|            | 1:5 | 68.13 | 31.50  | 56.00 | 53.75   |
|            | 1:1 | 58.63 | 28.92  | 38.13 | 44.17   |
|            | 1:2 | 68.00 | 26.25  | 61.75 | 53.00   |
| LLaMA 2-7B | 1:3 | 69.56 | 31.92  | 60.50 | 54.00   |
|            | 1:4 | 68.00 | 29.25  | 64.00 | 54.36   |
|            | 1:5 | 67.63 | 30.00  | 67.25 | 55.08   |

2 layers, and 1-dimensional random input features from a Normal distribution.

#### 4.2 Performance of **GraphWiz** (RQ1)

We repeat our evaluation three times and report the average results in Table [4](#page-6-0) and Figure [4.](#page-6-1) Notably, our models exhibit exceptional results across various backbones, significantly surpassing GPT-4's performance.This consistency is maintained across a range of tasks, from easy to difficult. DPO further enhances the average performance across tasks. However, DPO might adversely affect specific tasks, indicating that while DPO generally improves model reasoning, it may require further tuning to avoid negative impacts on certain problem types. Although Naive SFT shows commendable

<span id="page-6-1"></span>Figure 4: Performance of **GraphWiz** (Mistral) on NLGraph test set. The results for GPT-3.5 were obtained from its original paper [\[37\]](#page-9-11). In the CoT setting, the cycle task uses 4 exemples, while the shortest and flow tasks use 5 exemples.

performance, even slightly better than GPT-4, it is unclear if the outcomes are from random guessing or actual task understanding.

Dataset Transfer. In addition to our constructed test set, we also utilize NLGraph [\[37\]](#page-9-11) as part of our testing suite. Given the imbalanced distribution of graph task samples within NLGraph, we select three tasks for evaluation: Cycle Detection, Maximum Flow, and Shortest Path. We directly test our models without any example prompts or further training. Our approach also demonstrates robust cross-dataset transfer capabilities. Figure [4](#page-6-1) illustrates that both GraphWiz maintains a higher level of accuracy compared with GPT-3.5, underscoring the effectiveness of our methodology across datasets with varying distributions.

Comparison with GNNs. GNNs have competitive results on simple graph binary classification tasks like Cycle, Bipartite, and Connectivity. However, as task complexity increases, requiring

<span id="page-7-0"></span>Figure 5: (a) Model performance in two high-complexity tasks; (b) Average model performance of in easy and medium graph tasks. The backbone of **GraphWiz** is Mistral.

multi-step numerical reasoning, GNNs' performance markedly declines compared to GraphWiz. Beyond the results, we highlight three fundamental differences between GNNs and GraphWiz: (1) Unification: GNNs require separate training for each task, often necessitating distinct model structures to accommodate different task inputs. In contrast, a single GraphWiz model is capable of handling all tasks effectively. (2) Generalization. GraphWiz has the potential to perform zero-shot task transfer: train on some tasks and test on other tasks, a capability absent in GNNs. (3) Explainability. Although both models perform similarly on simple tasks such as cycle detection, GraphWiz offers added value by providing step-by-step solutions and identifying specific locations of the cycle, thereby enhancing its explainability. While combining GNNs and LLMs may offer mutual benefits, it also introduces new challenges in model design and joint training. Addressing these challenges in solving graph computational problems remains an area for future work.

#### 4.3 Results of **GraphWiz** with Reasoning Path Increasing (RQ2)

Table [5](#page-6-2) illustrates the average performance of two variants of GraphWiz, Mistral 7B and LLaMA 2-7B, across various task categories. Detailed task results are provided in the Appendix, Table [8.](#page-11-2) The performance metrics consider varying ratios of graph to reasoning path (G:R), which represent the data volume and diversity of reasoning paths employed during training. Across all tasks, both models exhibit consistent performance enhancements in correlation with an expanded training corpus. This trend suggests that a greater variety of reasoning paths typically boosts model efficacy across graph-based problems.

Nevertheless, specific tasks such as Triangle Sum and Hamilton Path display negligible or even reduced accuracy improvements with larger data volumes. For instance, the accuracy for GraphWiz (Mistral-7B) in the Triangle Sum task declines from 47.00% at a 1:1 ratio to 38.75% at a 1:5 ratio, potentially indicating issues such as overfitting where the model excessively learns specific training data patterns at the expense of generalization to new problems. This observation underscores the importance of careful monitoring and validation during model training to ensure broad applicability and effectiveness.

<span id="page-7-1"></span>Figure 6: Performance of GPT-4 (2 shot) and **GraphWiz** based on Mistral 7B with different graph sizes (nodes range) on two tasks. In this work, we use the number of nodes as an indicator of graph complexity.

Furthermore, the G:R ratios in tasks such as Maximum Flow do not strictly conform to anticipated increments like 1:2 or 1:3. Specifically, in the Maximum Flow task, the GraphInstruct dataset records a G:R ratio below 1:2 (see Table [2\)](#page-3-1). Despite these deviations, both models can exhibit improved performance in this task, indicating that data volume increases in certain tasks might impact results in others. This suggests the potential for cross-task learning, where models apply reasoning paths learned from one task to enhance performance on another, even without a proportional increase in the data volume for the latter.

#### 4.4 Transferability of **GraphWiz** (RQ3)

To explore the transferability of GraphWiz, we establish an additional model variant to explore this aspect: GraphWiz-High. This model is trained exclusively on two high-complexity (NP-Complete) graph tasks: Hamilton Path and Subgraph Matching. To investigate its transferability, we conduct two comparative experiments:

Comparison on High-Complexity Tasks. We first compare GraphWiz-High with the regular GraphWiz on high-complexity tasks. Figure [5](#page-7-0) (a) indicates that GraphWiz performs better, validating the effectiveness of mixed-task training. This outcome also suggests that the model is capable of transferring skills learned from other tasks to specific high-complexity tasks.

Zero-Shot Transfer Capability. We further test the zero-shot transfer capability of GraphWiz-High on low and medium-complexity tasks it has never been trained on. As can be seen from Figure [5](#page-7-0) (b), GraphWiz-High shows a significant performance improvement compared to the Mistral-7B backbone. Even when compared to GPT-3.5, our model managed to maintain comparable performance. Considering the vast difference in the number of parameters between GPT-3.5 and GraphWiz-High, this indicates that ours possesses a commendable ability to generalize across tasks.

### 4.5 Results of **GraphWiz** with Increasing Problem Complexity (RQ4)

To address the questions regarding how the model's performance varies with different graph sizes and to figure out the largest graph size the model can effectively solve, we present Figure [6](#page-7-1) showcasing the performance of the GraphWiz model on the best-performing

<span id="page-8-1"></span>Figure 7: Hyperparameter study of .

task (a) Cycle Detection, and the most challenging tasks (b) Shortest Path. From the figure, we draw the following conclusions: (1) Both GraphWiz and GPT-4 exhibit a decrease in performance as the size of the graph increases. However, our model consistently outperforms GPT-4 across most graph sizes, indicating a more robust understanding and processing of graph structures. (2) We observe that the performance on the latter task, Shortest Path, needs improvement, with a notable decline as the number of nodes increases. This decline can likely be attributed to two main factors: The latter tasks demand high reasoning and memory capabilities as higher time complexity, as well as strong computational skills, which may pose an additional challenge to the models' capacities; Experimentally, we find that both models primarily rely on enumeration to arrive at solutions. Consequently, as the graph size enlarges, the required enumerative reasoning grows exponentially, leading to a significant drop in accuracy when the number of nodes exceeds 60, after which they exhibit almost no accuracy.

These observations suggest that while GraphWiz shows a clear advantage over GPT-4 in handling graph-related tasks, there is a upper bound of complexity—particularly evident in tasks that require numerical computation—at which the performance of even the most advanced models starts to diminish significantly.

#### 4.6 Sensitivity Analysis (RQ5)

We perform sensitivity analysis to understand the influence of hyperparameter on GraphWiz. Figure [7](#page-8-1) present the average performance of our models based on LLaMA 2-7B and 13B versions in easy, medium and hard tasks. The results indicate that the optimal value of varies depending on the task difficulty and the model size. A higher seems to favor performance on Hard tasks to some extent, but this is not a strictly linear relationship and does not hold consistently across different model sizes. This study highlights the importance of hyperparameter tuning in achieving the best possible model performance across a range of tasks. The analysis suggests that careful tuning of is necessary to achieve the best trade-off performances.

#### 4.7 Case Study

In this subsection, we present a case study of a complex cycle detection problem that involves an undirected graph with 89 nodes in Figure [8,](#page-8-0) a scale that poses substantial challenges even for human solvers. For a human to detect a cycle in such an extensive graph would require external aids or substantial time, as it is impractical

<span id="page-8-0"></span>**G-Q**: Determine whether or not there is a cycle in an undirected graph. In an undirected graph..,the nodes are numbered from **0 to 88**, and the edges are: (**0, 73**) (0, 51) (0, 10) (0, 63) (**0, 28**) (1, 62) (1, 57) (1, 84) (1, 61) (1, 5) (1, 24) (2, 84) (2, 3) (2, 66) (2, 68) (2, 17) (2, 35) (2, 34) (2, 15) (3, 39) (3, 52) (3, 16) (3, 15) (3, 8) (4, 69) (4, 85) (4, 36) (4, 72) (5, 44) (6, 77) (6, 7) (7, 85) (8, 64) (8, 23) (8, 28) (9, 34) (9, 31) (9, 61) (9, 28) (10, 26) (11, 37) (11, 39) (11, 19) (11, 64) (13, 73) (13, 61) (13, 80) (13, 85) (14, 86) (14, 59) (14, 32) (14, 58) (14, 85) (14, 66) (15, 43) (15, 48) (15, 73) (15, 19) (15, 47) (15, 68) (16, 46) (16, 60) (16, 84) (**17, 44**) (17, 72) (17, 36) (17, 37) (17, 61) (18, 20) (18, 24) (18, 22) (18, 41) (19, 45) (19, 83) (20, 25) (20, 29) (21, 38) (21, 64) (21, 24) (21, 22) (21, 34) (22, 23) (23, 34) (23, 30) (23, 83) (24, 47) (24, 50) (25, 59) (25, 42) (25, 70) (25, 72) (26, 45) (26, 30) (26, 87) (26, 80) (26, 50) (27, 77) (27, 58) (27, 60) (27, 29) (**28, 36**) (28, 59) (28, 88) (29, 31) (29, 33) (29, 56) (29, 55) (29, 78) (29, 73) (29, 82) (30, 34) (31, 58) (31, 70) (32, 78) (33, 73) (33, 68) (34, 48) (34, 88) (34, 51) (34, 66) (34, 54) (35, 43) (35, 56) **(36, 44**) (36, 39) (37, 57) (37, 71) (38, 47) (38, 58) (38, 88) (39, 74) (39, 48) (39, 45) (39, 42) (40, 60) (40, 59) (40, 71) (40, 76) (41, 79) (42, 60) (42, 62) (42, 72) (43, 57) (44, 47) (44, 74) (44, 75) (**44, 82**) (44, 70) (45, 68) (45, 67) (45, 71) (46, 84) (47, 56) (48, 75) (49, 71) (49, 58) (50, 76) (51, 55) (51, 87) (51, 79) (52, 78) (56, 69) (56, 83) (56, 79) (57, 76) (57, 70) (57, 72) (57, 78) (59, 70) (60, 80) (60, 76) (60, 77) (60, 75) (61, 74) (61, 77) (62, 84) (62, 66) (66, 69) (68, 88) (70, 88) (70, 76) (71, 81) (71, 72) (71, 86) (72, 75) (**73, 82**) (73, 83) (74, 85). *Is there a cycle in this graph? --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- GPT-4:* No, there is no cycle in this graph. **×** *GraphWiz:* There are many possible ways to find a cycle in this graph, but one example is: Starting from node 0, we can go to node 73 (via edge 0-73), then to node 82 (via edge 73-82), then to node 44 (via edge 82-44), then to node 17 (via edge 44-17), then to node 36 (via edge 17-36), then to node 28 (via edge 36-28), and back to node 0 (via edge 28-0). This forms a cycle [**0-73-82-44-17-36-28-0**]

Figure 8: A typical case of **GraphWiz** and GPT-4.

without revisiting any edge. So, there is a cycle in this graph. **√**

to resolve purely through mental computation. We could observe that GPT-4 outputs a very short incorrect answer, which could arise from the model's constraints in processing long inputs or from an erroneous interpretation of the graph's intricate structure. This limitation reflects the challenges that conventional LLMs encounter when adapting to graph-theoretic problems. In contrast, GraphWiz correctly detects a cycle, providing a clear and detailed reasoning path. This demonstration of GraphWiz's spatial reasoning and memory retention capabilities is significant. It indicates that the model has effectively internalized the principles of graph theory to the extent that it can autonomously navigate through and reason about large-scale and complex graph structures. This case study is a testament to the feasibility of employing GraphWiz for sophisticated graph problems. The model's ability to accurately resolve such complex tasks suggests it has substantial practical applications, offering a robust tool for researchers and practitioners.

#### 5 CONCLUSION

This paper tackles the challenge of equipping LLMs not only to process but to reason explicitly on a variety of graph computational problems. We introduce GraphInstruct, a novel instruction-tuning dataset encompassing a broad spectrum of graph problems, designed to enhance the interpretability and reasoning capabilities of LLMs. We subsequently fine-tune open-source LLMs on this dataset, notably from the LLaMA 2 and Mistral series, leading to the creation of GraphWiz. This model not only surpasses GPT-4 in performance but also showcases the potential for cross-task transferability of reasoning skills. Our experimental analysis highlights the critical balance needed in training volume to maximize model effectiveness and proposes a promising direction on cross-task transfer learning. Future endeavors will focus on devising more efficient model architectures and training methods to further improve GraphWiz's performance and generalization capabilities.

#### ACKNOWLEDGMENTS

This work was supported by NSFC Grant No. 62206067, HKUST-HKUST(GZ) 20 for 20 Cross-campus Collaborative Research Scheme C019 and Guangzhou-HKUST (GZ) Joint Funding Scheme 2023A03J0673.

#### REFERENCES

- <span id="page-9-26"></span>[1] Rohan Anil, Andrew M Dai, Orhan Firat, Melvin Johnson, Dmitry Lepikhin, Alexandre Passos, Siamak Shakeri, Emanuel Taropa, Paige Bailey, Zhifeng Chen, et al. 2023. Palm 2 technical report. arXiv:2305.10403 (2023).
- <span id="page-9-42"></span>[2] Prafulla Bafna, Dhanya Pramod, and Anagha Vaidya. 2016. Document clustering: TF-IDF approach. In ICEEOT. 61–66.
- <span id="page-9-28"></span>[3] Ziwei Chai, Tianjie Zhang, Liang Wu, Kaiqiao Han, Xiaohai Hu, Xuanwen Huang, and Yang Yang. 2023. Graphllm: Boosting graph reasoning ability of large language model. arXiv:2310.05845 (2023).
- <span id="page-9-22"></span>[4] Nuo Chen, Hongguang Li, Junqing He, Yinan Bao, Xinshi Lin, Qi Yang, Jianfeng Liu, Ruyi Gan, Jiaxing Zhang, Baoyuan Wang, and Jia Li. 2023. Orca: A Few-shot Benchmark for Chinese Conversational Machine Reading Comprehension. In Findings of EMNLP. 15685–15699.
- <span id="page-9-6"></span>[5] Nuo Chen, Zinan Zheng, Ning Wu, Linjun Shou, Ming Gong, Yangqiu Song, Dongmei Zhang, and Jia Li. 2023. Breaking language barriers in multilingual mathematical reasoning: Insights and observations. arXiv:2310.20246 (2023).
- <span id="page-9-12"></span>[6] Zhikai Chen, Haitao Mao, Hang Li, Wei Jin, Hongzhi Wen, Xiaochi Wei, Shuaiqiang Wang, Dawei Yin, Wenqi Fan, Hui Liu, et al. 2023. Exploring the potential of large language models (llms) in learning on graphs. arXiv:2307.03393 (2023).
- <span id="page-9-13"></span>[7] Zhikai Chen, Haitao Mao, Hongzhi Wen, Haoyu Han, Wei Jin, Haiyang Zhang, Hui Liu, and Jiliang Tang. 2023. Label-free node classification on graphs with large language models (llms). arXiv:2310.04668 (2023).
- <span id="page-9-0"></span>[8] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. 2021. Training Verifiers to Solve Math Word Problems. CoRR abs/2110.14168 (2021).
- <span id="page-9-40"></span>[9] Paul Erdős, Alfréd Rényi, et al. 1960. On the evolution of random graphs. Publ. math. inst. hung. acad. sci 5, 1 (1960), 17–60.
- <span id="page-9-9"></span>[10] Bahare Fatemi, Jonathan Halcrow, and Bryan Perozzi. 2023. Talk like a Graph: Encoding Graphs for Large Language Models. In NeurIPS 2023 Workshop.
- <span id="page-9-39"></span>[11] Luyu Gao, Aman Madaan, Shuyan Zhou, Uri Alon, Pengfei Liu, Yiming Yang, Jamie Callan, and Graham Neubig. 2023. Pal: Program-aided language models. In ICML. 10764–10799.
- <span id="page-9-41"></span>[12] Aric Hagberg, Pieter Swart, and Daniel S Chult. 2008. Exploring network structure, dynamics, and function using NetworkX. Technical Report. Los Alamos National Lab.(LANL), Los Alamos, NM (United States).
- <span id="page-9-14"></span>[13] Xiaoxin He, Xavier Bresson, Thomas Laurent, Adam Perold, Yann LeCun, and Bryan Hooi. 2023. Harnessing Explanations: LLM-to-LM Interpreter for Enhanced Text-Attributed Graph Representation Learning. arXiv:2305.19523 (2023).
- <span id="page-9-15"></span>[14] Jin Huang, Xingjian Zhang, Qiaozhu Mei, and Jiaqi Ma. 2023. Can llms effectively leverage graph structural information: When and why. arXiv:2309.16595 (2023).
- <span id="page-9-30"></span>[15] Albert Q Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, et al. 2023. Mistral 7B. arXiv:2310.06825 (2023).
- <span id="page-9-31"></span>[16] Albert Q Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Emma Bou Hanna, Florian Bressand, et al. 2024. Mixtral of experts. arXiv:2401.04088 (2024).
- <span id="page-9-45"></span>[17] Mingyu Jin, Qinkai Yu, Haiyan Zhao, Wenyue Hua, Yanda Meng, Yongfeng Zhang, Mengnan Du, et al. 2024. The Impact of Reasoning Step Length on Large Language Models. arXiv:2401.04925 (2024).
- <span id="page-9-47"></span>[18] Thomas N. Kipf and Max Welling. 2017. Semi-Supervised Classification with Graph Convolutional Networks. In ICLR.
- <span id="page-9-1"></span>[19] Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura Gustafson, Tete Xiao, Spencer Whitehead, Alexander C Berg, Wan-Yen Lo, et al. 2023. Segment anything. arXiv:2304.02643 (2023).
- <span id="page-9-44"></span>[20] Trupti M Kodinariya, Prashant R Makwana, et al. 2013. Review on determining number of Cluster in K-Means Clustering. International Journal 1, 6 (2013), 90–95.
- <span id="page-9-32"></span>[21] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. 2023. Visual instruction tuning. arXiv:2304.08485 (2023).
- <span id="page-9-25"></span>[22] OpenAI. 2023. GPT-4 Technical Report. Arxiv (2023). [https://doi.org/10.48550/](https://doi.org/10.48550/arXiv.2303.08774) [arXiv.2303.08774](https://doi.org/10.48550/arXiv.2303.08774)
- <span id="page-9-33"></span>[23] Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida, Carroll Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, et al. 2022. Training language models to follow instructions with human feedback. NeurIPS 35 (2022), 27730–27744.
- <span id="page-9-24"></span>[24] Bryan Perozzi, Bahare Fatemi, Dustin Zelle, Anton Tsitsulin, Mehran Kazemi, Rami Al-Rfou, and Jonathan Halcrow. 2024. Let Your Graph Do the Talking: Encoding Structured Data for LLMs. arXiv:2402.05862 (2024).
- <span id="page-9-38"></span>[25] Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D Manning, and Chelsea Finn. 2023. Direct preference optimization: Your language model is secretly a reward model. arXiv:2305.18290 (2023).
- <span id="page-9-43"></span>[26] Nils Reimers and Iryna Gurevych. 2019. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. In EMNLP-IJCNLP. 3982–3992.

- <span id="page-9-2"></span>[27] Teven Le Scao, Angela Fan, Christopher Akiki, Ellie Pavlick, Suzana Ilić, Daniel Hesslow, Roman Castagné, Alexandra Sasha Luccioni, François Yvon, Matthias Gallé, et al. 2022. Bloom: A 176b-parameter open-access multilingual language model. arXiv:2211.05100 (2022).
- <span id="page-9-36"></span>[28] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. 2017. Proximal policy optimization algorithms. arXiv:1707.06347 (2017).
- <span id="page-9-16"></span>[29] Yanchao Tan, Hang Lv, Xinyi Huang, Jiawei Zhang, Shiping Wang, and Carl Yang. 2024. MuseGraph: Graph-oriented Instruction Tuning of Large Language Models for Generic Graph Mining. arXiv:2403.04780 (2024).
- <span id="page-9-17"></span>[30] Jiabin Tang, Yuhao Yang, Wei Wei, Lei Shi, Lixin Su, Suqi Cheng, Dawei Yin, and Chao Huang. 2023. Graphgpt: Graph instruction tuning for large language models. arXiv:2310.13023 (2023).
- <span id="page-9-10"></span>[31] Jianheng Tang, Kangfei Zhao, and Jia Li. 2023. A Fused Gromov-Wasserstein Framework for Unsupervised Knowledge Graph Entity Alignment. In Findings of ACL. 3320–3334.
- <span id="page-9-34"></span>[32] Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li, Carlos Guestrin, Percy Liang, and Tatsunori B. Hashimoto. 2023. Stanford Alpaca: An Instruction-following LLaMA model.
- <span id="page-9-29"></span>[33] Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, et al. 2023. Llama: Open and efficient foundation language models. arXiv:2302.13971 (2023).
- <span id="page-9-27"></span>[34] Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, et al. 2023. Llama 2: Open foundation and fine-tuned chat models. arXiv:2307.09288 (2023).
- <span id="page-9-21"></span>[35] Trieu H Trinh, Yuhuai Wu, Quoc V Le, He He, and Thang Luong. 2024. Solving olympiad geometry without human demonstrations. Nature 625, 7995 (2024), 476–482.
- <span id="page-9-49"></span>[36] Petar Veličković, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Lio, and Yoshua Bengio. 2017. Graph attention networks. In ICLR.
- <span id="page-9-11"></span>[37] Heng Wang, Shangbin Feng, Tianxing He, Zhaoxuan Tan, Xiaochuang Han, and Yulia Tsvetkov. 2023. Can Language Models Solve Graph Problems in Natural Language?. In NeurIPS.
- <span id="page-9-18"></span>[38] Jianing Wang, Junda Wu, Yupeng Hou, Yao Liu, Ming Gao, and Julian McAuley. 2024. InstructGraph: Boosting Large Language Models via Graph-centric Instruction Tuning and Preference Alignment. arXiv:2402.08785 (2024).
- <span id="page-9-46"></span>[39] Xuezhi Wang, Jason Wei, Dale Schuurmans, Quoc Le, Ed Chi, Sharan Narang, Aakanksha Chowdhery, and Denny Zhou. 2022. Self-consistency improves chain of thought reasoning in language models. arXiv:2203.11171 (2022).
- <span id="page-9-3"></span>[40] Yizhong Wang, Yeganeh Kordi, Swaroop Mishra, Alisa Liu, Noah A. Smith, Daniel Khashabi, and Hannaneh Hajishirzi. 2022. Self-Instruct: Aligning Language Model with Self Generated Instructions.
- <span id="page-9-35"></span>[41] Jason Wei, Maarten Bosma, Vincent Zhao, Kelvin Guu, Adams Wei Yu, Brian Lester, Nan Du, Andrew M. Dai, and Quoc V Le. 2022. Finetuned Language Models are Zero-Shot Learners. In ICLR.
- <span id="page-9-4"></span>[42] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. 2022. Chain-of-thought prompting elicits reasoning in large language models. NeurIPS 35 (2022), 24824–24837.
- <span id="page-9-48"></span>[43] Keyulu Xu, Weihua Hu, Jure Leskovec, and Stefanie Jegelka. 2019. How powerful are graph neural networks? ICLR (2019).
- <span id="page-9-8"></span>[44] Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. 2022. React: Synergizing reasoning and acting in language models. arXiv:2210.03629 (2022).
- <span id="page-9-19"></span>[45] Ruosong Ye, Caiqi Zhang, Runhui Wang, Shuyuan Xu, and Yongfeng Zhang. 2023. Natural language is all a graph needs. arXiv:2308.07134 (2023).
- [46] Chenyu You, Nuo Chen, Fenglin Liu, Shen Ge, Xian Wu, and Yuexian Zou. 2022. End-to-end Spoken Conversational Question Answering: Task, Dataset and Model. In Findings of NAACL. 1219–1232.
- <span id="page-9-23"></span>[47] Chenyu You, Nuo Chen, and Yuexian Zou. 2021. Self-supervised Contrastive Cross-Modality Representation Learning for Spoken Question Answering. In Findings of EMNLP. 28–39.
- <span id="page-9-7"></span>[48] Xiang Yue, Xingwei Qu, Ge Zhang, Yao Fu, Wenhao Huang, Huan Sun, Yu Su, and Wenhu Chen. 2023. Mammoth: Building math generalist models through hybrid instruction tuning. arXiv:2309.05653 (2023).
- <span id="page-9-20"></span>[49] Jianan Zhao, Le Zhuo, Yikang Shen, Meng Qu, Kai Liu, Michael Bronstein, Zhaocheng Zhu, and Jian Tang. 2023. Graphtext: Graph reasoning in text space. arXiv:2310.01089 (2023).
- <span id="page-9-37"></span>[50] Rui Zheng, Shihan Dou, Songyang Gao, Yuan Hua, Wei Shen, Binghai Wang, Yan Liu, Senjie Jin, Qin Liu, Yuhao Zhou, et al. 2023. Secrets of rlhf in large language models part i: Ppo. arXiv:2307.04964 (2023).
- <span id="page-9-5"></span>[51] Denny Zhou, Nathanael Schärli, Le Hou, Jason Wei, Nathan Scales, Xuezhi Wang, Dale Schuurmans, Claire Cui, Olivier Bousquet, Quoc Le, et al. 2022. Least-to-most prompting enables complex reasoning in large language models. arXiv:2205.10625 (2022).

#### <span id="page-10-0"></span>A TASK DEFINITION

In this section, we provide a detailed definition of each task in our GraphInstruct benchmark. For binary classification tasks, we filter the data to create a balanced set of graphs with both positive and negative labels.

- Task 1: Cycle Detection. In an undirected graph G = {V, E}, the task is to detect the existence of a cycle. A cycle can be defined as a sequence of vertices 1, 2, . . . , with ≥ 3, that forms a closed loop, meaning <sup>1</sup> = . Additionally, for all 1 ≤ < , each vertex must be distinct from the others, and there must be an edge connecting to +1.
- Task 2: Connectivity. Given an undirected graph G = {V, E}, the task is to assess if two randomly chosen nodes and are connected through a sequence of edges.
- Task 3: Bipartite Graph Check. This task is to determine if a directed graph G = {V, E} is bipartite. A graph is considered bipartite if its nodes can be split into two distinct sets U and V such that no two nodes within the same set are adjacent.
- Task 4: Topological Sort. The task entails finding a valid topological sort of a directed graph G = {V, E}. In a topological sort, nodes are linearly ordered such that for each directed edge (, ) from node to node , the node is positioned before in the sequence.
- Task 5: Shortest Path. The task requires identifying the shortest path between two nodes in an undirected, weighted graph G = {V, E,}, where : E → R + assigns a positive weight to each edge. The goal is to find a path connecting the two nodes such that the total sum of the edge weights along this path is minimized.
- Task 6: Maximum Triangle Sum. Given an undirected, weighted graph G = {V, E, }, where : V → R + is a function assigning a positive weight to each node, the task involves finding a triangle, a cycle of three connected vertices (1, 2, 3), that maximizes the weight sum (1) + (2) + (3).
- Task 7: Maximum Flow. Consider a directed, weighted graph G = {V, E, }, where : E → R + is a function assigning a positive capacity to each edge, representing the maximum flow

- that the edge can support. Given a source node and a sink node in G, the task is to devise a plan to maximize the flow from the source to the sink .
- Task 8: Hamilton Path. This task is to determine whether there is a Hamilton path in an undirected graph G = {V, E}. A Hamilton path is defined as a path that traverses each node in the graph exactly once.
- Task 9: Substructure Matching. Given two graphs, G and G ′ , where G = {V, E} and G ′ = {V′ , E ′ }, the task is to determine whether there exists a subgraph within G that is isomorphic to G ′ .

#### B ADDITIONAL DATASET INFORMATION

Table [7](#page-11-1) shows the detailed statistics of our DPO training corpus. Table [6](#page-11-3) shows the training and testing instruction of our model. Due to the space limit, we only keep all task prompts used for testing GPT-4 and ChatGPT in our GitHub Repository.

#### C ADDITIONAL EXPERIMENTS

Results on other graph types. GraphWiz is primarily trained on Erdős-Rényi (ER) graphs due to their representation as general random graphs. To evaluate the generalization ability of GraphWiz, we tested it on the Barabási–Albert (BA) model, Path graph, Star graph, and Complete graph. Each graph type included 200 examples for each of the six tasks (Cycle, Connectivity, Bipartite, Hamilton, Shortest, and Flow). The results demonstrate that GraphWiz-Mistral-7B achieves an average accuracy of 68.12% on BA graphs, 54.48% on Path graphs, 63.17% on Star graphs, and 83.33% on Complete graphs, all of which outperform the 47.93% accuracy on ER graphs. These findings indicate that GraphWiz trained on ER graphs can effectively generalize to other graph types. Notably, GraphWiz achieves 100% accuracy on the Cycle, Connectivity, and Bipartite tasks for Complete graphs.

Effect on the number of reasoning paths. As shown in Table [5,](#page-6-2) Table [8](#page-11-2) provides detailed results of our model's performance on each task as the ratio of the graph to reasoning paths increases.

Table 6: Training and testing prompts of **GraphWiz** in our experiments.

<span id="page-11-3"></span><span id="page-11-0"></span>

|               | Below is an instruction that describes a task. \n Write a response that appropriately completes the request. \n \n ### Instruction: |
|---------------|-------------------------------------------------------------------------------------------------------------------------------------|
| Input Prompts | \n {Graph-Prompt Question}\n\n ### Response:                                                                                        |

Table 7: Statistics of our DPO corpus, including total samples (G-), nodes (V) and reasoning paths R.

<span id="page-11-1"></span>

| Tasks           |        |         | Easy      |          | Medium   |          |        | Hard     |          |         |
|-----------------|--------|---------|-----------|----------|----------|----------|--------|----------|----------|---------|
|                 | cycle  | connect | bipartite | topology | shortest | triangle | flow   | hamilton | Subgraph | Sum.    |
| Total G-𝑄-R𝑤-R𝑙 | 982    | 972     | 689       | 490      | 551      | 545      | 405    | 962      | 570      | 6,166   |
| Total V         | 22,132 | 20,705  | 11,546    | 12,802   | 21,670   | 5,842    | 12,863 | 24,846   | 10,050   | 142,456 |

<span id="page-11-2"></span>Table 8: **GraphWiz** performances with increasing ratios of the graph to reasoning path (G:R), which is indicative of the data volume and diversity of reasoning paths available for training. G:R=1:5 means the whole corpus of GraphInstruct.

|     |       |         | Easy      |          |                       | Medium   |       | Hard     |              |       |
|-----|-------|---------|-----------|----------|-----------------------|----------|-------|----------|--------------|-------|
| G:R | cycle | connect | bipartite | topology | shortest              | triangle | flow  | hamilton | substructure | Avg.  |
|     |       |         |           |          | GraphWiz (Mistral-7B) |          |       |          |              |       |
| 1:1 | 80.25 | 87.50   | 78.50     | 1.00     | 23.00                 | 47.00    | 28.75 | 31.75    | 41.25        | 46.56 |
| 1:2 | 78.25 | 85.00   | 81.75     | 27.00    | 28.00                 | 47.00    | 24.50 | 34.25    | 42.75        | 49.83 |
| 1:3 | 90.75 | 88.25   | 62.75     | 21.75    | 30.75                 | 39.75    | 32.25 | 30.75    | 84.25        | 53.47 |
| 1:4 | 90.25 | 87.00   | 78.00     | 19.75    | 26.00                 | 43.25    | 26.50 | 26.50    | 85.00        | 53.58 |
| 1:5 | 92.00 | 89.50   | 72.00     | 19.00    | 31.25                 | 38.75    | 29.25 | 26.50    | 85.50        | 53.75 |
|     |       |         |           |          | GraphWiz (LLaMA 2-7B) |          |       |          |              |       |
| 1:1 | 77.75 | 84.00   | 71.75     | 1.00     | 18.50                 | 46.25    | 22.00 | 31.25    | 45.00        | 44.17 |
| 1:2 | 94.00 | 85.25   | 76.25     | 17.25    | 23.50                 | 35.75    | 19.50 | 40.50    | 83.00        | 53.00 |
| 1:3 | 93.00 | 89.00   | 72.50     | 18.25    | 24.75                 | 40.50    | 22.50 | 45.00    | 83.25        | 54.00 |
| 1:4 | 92.75 | 86.00   | 77.75     | 21.75    | 23.25                 | 41.50    | 25.25 | 40.25    | 80.75        | 54.36 |
| 1:5 | 91.50 | 87.00   | 74.00     | 18.00    | 28.00                 | 38.25    | 24.50 | 52.25    | 82.25        | 55.08 |

Table 9: Performance of **GraphWiz**-Mistral-7B on different graph types.

|          | Cycle | Connectivity | Bipartite | Hamilton | Shortest | Flow |
|----------|-------|--------------|-----------|----------|----------|------|
| ER       | 92    | 89.5         | 19        | 26.5     | 31.3     | 29.3 |
| BA       | 99    | 92           | 68.5      | 51.2     | 59       | 39   |
| Path     | 55    | 90           | 34.3      | 77.6     | 37       | 33   |
| Star     | 73    | 100          | 21.2      | 44.3     | 73.5     | 67   |
| Complete | 100   | 100          | 100       | 73.9     | 94       | 32.1 |