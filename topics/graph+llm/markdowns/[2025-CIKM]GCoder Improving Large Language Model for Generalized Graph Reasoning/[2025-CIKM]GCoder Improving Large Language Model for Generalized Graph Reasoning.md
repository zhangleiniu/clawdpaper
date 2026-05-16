# **GCoder**: Improving Large Language Model for Generalized Graph Reasoning

## [Qifan Zhang](https://orcid.org/0009-0003-4687-5793)<sup>∗</sup>

Hong Kong University of Science and Technology (Guangzhou) Guangzhou, Guangdong, China qzhang297@connect.hkust-gz.edu.cn

## [Xiaobin Hong](https://orcid.org/0000-0001-8019-0075)\* Nanjing University Nanjing, Jiangsu, China

xiaobinhong@smail.nju.edu.cn

## [Jianheng Tang](https://orcid.org/0000-0001-9341-7312)\* Hong Kong University of Science and Technology Hong Kong, China jtangbf@connect.ust.hk

## [Nuo Chen](https://orcid.org/0009-0000-5880-4712)

Hong Kong University of Science and Technology Hong Kong, China chennuo26@gmail.com

## [Yuhan Li](https://orcid.org/0000-0003-1324-5819)

Hong Kong University of Science and Technology (Guangzhou) Guangzhou, Guangdong, China yuhanli98@gmail.com

[Wengzhong Li](https://orcid.org/0000-0002-9199-3655) Nanjing University Nanjing, Jiangsu, China lwz@nju.edu.cn

## [Jing Tang](https://orcid.org/0000-0002-0785-707X)

Hong Kong University of Science and Technology (Guangzhou) Guangzhou, Guangdong, China jingtang@hkust-gz.edu.cn

## [Jia Li](https://orcid.org/0000-0002-6362-4385)†

Hong Kong University of Science and Technology (Guangzhou) Guangzhou, Guangdong, China jialee@hkust-gz.edu.cn

#### Abstract

Large Language Models (LLMs) have demonstrated remarkable progress across a variety of reasoning tasks. Among these, graphrelated tasks—which require the integration of multiple reasoning paradigms and whose complexity increases with graph size—present unique challenges for LLMs. Existing research primarily centers on chain-of-thought (CoT) methods and code-based approaches. While CoT methods have shown promise in many domains, they often underperform in graph reasoning due to unverifiable reasoning steps, computational inaccuracies, and limited generalization capabilities. Code-based approaches, which leverage LLMs to generate executable programs, offer an alternative paradigm by offloading complex computations to external tools. However, current LLMs still face challenges related to closed-source restrictions, deployment difficulties, code quality, and generalization. To address these limitations, we propose GCoder, a code-based LLM specifically designed to enhance performance in generalized graph reasoning tasks. Our approach includes the construction of a comprehensive training dataset, GraphWild, which encompasses a wide range of graph formats and algorithms. We employ a multi-stage post-training process, incorporating Supervised Fine-Tuning (SFT) and Reinforcement Learning from Compiler Feedback (RLCF), to

Permission to make digital or hard copies of all or part of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for components of this work owned by others than the author(s) must be honored. Abstracting with credit is permitted. To copy otherwise, or republish, to post on servers or to redistribute to lists, requires prior specific permission and/or a fee. Request permissions from permissions@acm.org.

CIKM '25, Seoul, Republic of Korea.

© 2025 Copyright held by the owner/author(s). Publication rights licensed to ACM. ACM ISBN 979-8-4007-2040-6/2025/11 <https://doi.org/10.1145/3746252.3761066>

further refine the model's capabilities. For unseen tasks, a hybrid retrieval strategy is utilized to boost performance. Experimental results demonstrate that GCoder outperforms GPT-4o, achieving an average accuracy improvement of 13.29% across 13 different graph reasoning problems. Additionally, GCoder efficiently handles large-scale graphs with millions of nodes and diverse input formats. This advancement paves the way for more intuitive and effective graph reasoning using LLMs. Our code is available at https://github.com/Bklight999/GCoder.

#### CCS Concepts

- Computing methodologies → Natural language generation;
- Mathematics of computing → Graph algorithms.

## Keywords

Large Language Models, Graph Reasoning, Post-training, RAG

#### ACM Reference Format:

Qifan Zhang, Xiaobin Hong\*, Jianheng Tang\*, Nuo Chen, Yuhan Li, Wengzhong Li, Jing Tang, and Jia Li. 2025. GCoder: Improving Large Language Model for Generalized Graph Reasoning. In Proceedings of the 34th ACM International Conference on Information and Knowledge Management (CIKM '25), November 10–14, 2025, Seoul, Republic of Korea. ACM, New York, NY, USA, [11](#page-10-0) pages.<https://doi.org/10.1145/3746252.3761066>

## 1 Introduction

Large Language Models (LLMs) have achieved remarkable progress across a variety of reasoning tasks, including mathematics [\[18,](#page-9-0) [57\]](#page-10-1), logical reasoning [\[43\]](#page-10-2), and commonsense reasoning [\[27\]](#page-9-1). Among these, graph problems are particularly noteworthy, as they often necessitate the integration of multiple reasoning modalities, such as logical inference, numerical computation, and topological analysis. However, as the size of the graphs increases, LLMs tend to be more susceptible to generating hallucinations [\[45\]](#page-10-3), which poses

<sup>∗</sup>Equal Contribution

<sup>†</sup>Corresponding Author

significant challenges. Consequently, tackling graph-based tasks represents both promising opportunities and unique difficulties for LLMs. Furthermore, graph problems have extensive real-world applications, including social networks [\[4,](#page-9-2) [36\]](#page-9-3), transportation systems [\[1\]](#page-9-4), and web mining [\[8,](#page-9-5) [35,](#page-9-6) [37\]](#page-9-7) . Therefore, the intersection of graph problem reasoning and LLMs has recently emerged as a vibrant research direction, garnering substantial attention in recent literature [\[6,](#page-9-8) [20,](#page-9-9) [30,](#page-9-10) [33,](#page-9-11) [48,](#page-10-4) [59,](#page-10-5) [60\]](#page-10-6).

Recent studies explore the application of chain-of-thought (CoT) techniques, where LLMs break down complex problems into a sequence of simpler, logical steps [\[6,](#page-9-8) [33\]](#page-9-11). These approaches are particularly effective for tasks such as semantic analysis, planning, and abstract reasoning (e.g., commonsense reasoning). However, they face notable challenges in graph problems, such as the unverifiability of reasoning steps—where errors may occur even if the final answer is correct (as illustrated in Figure [1\)](#page-1-0)—as well as difficulties in precise computation, algorithmic processes, and generalization to varying graph structures and tasks.

An alternative paradigm leverages LLMs to generate code [\[18,](#page-9-0) [24,](#page-9-12) [41,](#page-9-13) [49,](#page-10-7) [57\]](#page-10-1), streamlining problem-solving by using external tools (e.g., Python interpreters) for complex computations and reasoning. Advanced LLMs like GPT-4o [\[25\]](#page-9-14) and Deepseek R1 [\[19\]](#page-9-15) show strong programming capabilities. However, directly applying them to graph reasoning faces challenges: (1) Many powerful LLMs (e.g., GPT series) are closed-source, while large open-source models like Deepseek R1 are difficult to deploy. (2) Generated code quality is unreliable—often non-executable, incorrect (e.g., GPT-4o's accuracy on Hamilton path and maximum flow tasks is below 70% in Table [2\)](#page-5-0), or inefficient (e.g., brute-force enumeration for maximum clique in Figure [5\)](#page-7-0). These issues arise because such models are general-purpose and not trained on curated code corpora. (3) Their generalization is also weak, struggling with novel graph problems or formats. While graph-specific corpora have been used for training [\[49\]](#page-10-7), these models tend to overfit, performing well only on their own datasets but poorly on others.

To address these limitations, we propose GCoder, a code-based LLM designed for generalized graph reasoning. Our approach incorporates a two-stage pipeline consisting of post-training and Retrieval-Augmented Generation (RAG). The post-training stage enhances the model's foundational capabilities, while the RAG stage improves the model's generalization ability to tackle a wide range of graph problems. Specifically, we first construct a training dataset, GraphWild, which is built from a graph dataset featuring diverse formats and algorithms sourced from reputable graph libraries like NetworkX [\[21\]](#page-9-16). We then employ a multi-stage training process, incorporating Supervised Fine-Tuning (SFT) [\[22\]](#page-9-17) and Reinforcement Learning from Compiler Feedback (RLCF) [\[13\]](#page-9-18) to enhance the model's code-writing skills and reduce common errors. When conducting inference, for unseen tasks, we utilize a hybrid retrieval technique, combining coarse-grained similarity search with finegrained keyword search, to extract relevant documents from our designed code library and append it to the original prompt for inference. Experiments show that this retrieval-augmented method significantly boosts the performance of GCoder on unseen tasks.

Extensive experiments show that our pipeline has the following advantages: (1) Deterministic and verifiable code, code can be easily verified by executing it and comparing the output with the

<span id="page-1-0"></span>Figure 1: (a) While the reasoning step paradigm outputs correct results, intermediate reasoning can be wrong (i.e., red reasoning step, node 2 is not connected to 0 and 5). (b) Our code paradigm processes graph problems with programming.

ground truth, unlike COT-paradigm which is not directly verifiable. This reduces the reliance on manually crafted labels, potentially enhancing performance. (2) Portable and professional, Our experiments show that, compared to GPT-4o, our method achieves superior accuracy with a smaller model size (Table [2,](#page-5-0) averaging 13.29% higher than GPT-4o) while also producing more efficient code (Figure [5\)](#page-7-0). (3) Excellent transferability, for a given task, a single code template can be applied to multiple graphs, increasing its applicability to graph-related problems. Additionally, using RAG techniques can further enhance the performance of GCoder on unseen tasks.

The contribution of our work can be summarized as follows:

- We collect code-based instruction-tuning datasets specifically designed for solving graph problems. This training dataset encompasses diverse graph algorithm codes and graph input formats, significantly enhancing models' capability for solving generalized graph problems.
- We introduce GCoder, a code-based LLM designed to solve graph problems. Experimental results show that GCoder outperforms GPT-4o with an average accuracy improvement of 13.29%, when evaluated on 13 different graph tasks.
- GCoder is also capable of efficiently handling graphs with millions of nodes and supporting a wide range of input formats with high accuracy.

## 2 Methodology

In this section, we present our methodology, which comprises the construction of the training dataset (Section [2.1\)](#page-1-1), multi-stage finetuning (Section [2.2\)](#page-3-0), and RAG-enhanced inference (Section [2.3\)](#page-4-0). Figure [2](#page-2-0) demonstrates our pipeline.

## <span id="page-1-1"></span>2.1 Training Dataset Construction

Unlike previous work [\[6,](#page-9-8) [20,](#page-9-9) [33,](#page-9-11) [45,](#page-10-3) [47](#page-10-8)[–49\]](#page-10-7), which includes datasets with only fixed-format graph inputs and a limited number of tasks, we introduce GraphWild , which features dozens of graph input formats and hundreds of graph tasks.

<span id="page-2-0"></span>Figure 2: The overview framework of **GCoder**, which consists of (a) Model Fine-tuning and (b) Model Inference two pipelines. In model fine-tuning, we develop SFT and RLCF two fine-tuning stages with our constructed GraphWild dataset. In model inference, the in-domain query task is directly prompt our tuned model for code generation, while the out-of-domain task is enhanced by the RAG technique. We execute the generated code and evaluate the code output with a ground-truth answer.

Graphs Dataset. To create a dataset with a diverse graph input format, we construct our graph dataset, which includes graphs with natural language descriptions of two types: graphs of traditional data structure and graphs of real-life scenarios.

- Graphs of Traditional Data Structure G : We construct graphs of fixed format using traditional data structures, such as adjacency matrix, adjacency list, and edge list, through the following method: First, we employ the Erdős-Rényi (ER) model [\[15\]](#page-9-19) to generate random graphs. This model requires two parameters: the number of nodes and the probability of an edge existing between any two nodes. For each node pair, an edge is randomly created with probability . Next, we generate natural language descriptions for random graphs based on different templates corresponding to their topology structures. Note that to accommodate a wider range of graph algorithms, we generate different kinds of graphs, including undirected graphs, directed graphs, bipartite graphs, and weighted graphs. An example of G is given in Appendix [A.](#page-8-0)
- Graphs of Real-Life Scenarios G: We create graphs of unfixed format with real-life scenarios description. We first generate random ER graphs, then prompt two close-sourced LLMs (i.e., GPT-4o and Deepseek) to generate diverse real-world graphs based on these ER graphs across various domains, including Computer Science, Data, Bioinformatics, Finance, Logistics and Transportation,

Chemistry, Web analysis, and Physics. The prompt is given in Appendix [B.](#page-8-1) We define these as real-world graphs because, unlike previous works [\[6,](#page-9-8) [33\]](#page-9-11), the node names are meaningful and domainspecific, and the graphs are not constrained to fixed formats. An example of G is given in Appendix [A.](#page-8-0)

After the above processing, we obtain a collection of graphs with diverse input formats, encompassing both fixed and flexible formats, denoted as G = (G , G). We then utilize GPT-4o to generate various methods for extracting graphs from natural language descriptions. For G , we design regular expressions tailored to each graph for extraction using Python code. In the case of G, we develop step-by-step reasoning analyses to obtain the graphs. The final forms of G and G are defined as G = (NG, CG, TG) and G = (NG, RG, TG), respectively. Here, N<sup>G</sup> denotes the natural language description, <sup>G</sup> is the code used to read the graph, R<sup>G</sup> is the reasoning process applied to interpret the graph, and T<sup>G</sup> specifies the type of the graph (e.g., an undirected graph). An example of <sup>G</sup> and R<sup>G</sup> is given in Appendix [B.](#page-8-1)

Algorithms Dataset. To train a model capable of addressing diverse graph problems, we constructed a dataset of 313 graph algorithm documents sourced from NetworkX [\[21\]](#page-9-16). Each document includes input parameters, problem and algorithm descriptions, and code examples. Using GPT-4o, we annotated each with its corresponding graph type. The dataset is structured as A = (D, TG), where D is the NetworkX document and T<sup>G</sup> is the graph type.

Training Dataset. Our final training dataset is a combination of the graphs dataset and the algorithms dataset. Specifically, these datasets can be viewed as two tables that we join based on their common attribute TG. After connection, we obtain a table containing the following two types of data:

$$\mathcal{D}_d = \{ (\mathcal{N}_{\mathcal{G}}, \mathcal{C}_{\mathcal{G}}, \mathcal{T}_{\mathcal{G}}, D) \}, \quad \mathcal{D}_r = \{ (\mathcal{N}_{\mathcal{G}}, \mathcal{R}_{\mathcal{G}}, \mathcal{T}_{\mathcal{G}}, D) \}, \quad (1)$$

We then prompt GPT-4o to generate graph problems and their corresponding code, forming the final format of the training data. The prompt is given in Appendix [A.](#page-8-0)

After processing, we initially obtained a dataset of 68,597 entries. However, not all data points are usable due to issues such as incorrect outputs or execution failures. To ensure the effectiveness of our training data, we implement a thorough data-cleaning process. We first check each code can be compiled and executed without any errors. Subsequently, both GPT-4o and human experts offer review for programming outputs to verify their correctness. Only those codes that are executable and produce correct results will be retained, resulting in a dataset of 45,236 data points.

Data Augmentation. Although our initial training dataset, generated by LLMs, encompasses over 300 algorithms for graph problems, it still faces two issues.

- Data Imbalance. As previously mentioned, we integrate the graphs dataset with the algorithms dataset and use LLMs to generate problems and code for each integration. However, the code produced by LLMs may not always be accurate. After data cleaning, the distribution of data across graph problems remains uneven. Some graph problems have very limited data, posing challenges to the training process.
- Problem Variants. A single graph problem can have multiple variants. For example, the shortest path problem may refer to the shortest path from a single source to all other nodes, or between two specific nodes. LLM-generated data might only cover one variant, necessitating additional data supplementation.

To address these issues, we perform data augmentation by collaborating with professional researchers in graph algorithms to create additional documents. Each document includes the following elements: Problem, Graphtype, Parameters, and Code, which represent the problem description, the type of graph, the necessary parameters, and the code to solve the problem, respectively. These documents are then compiled into an algorithm dataset as previously mentioned. We use the same method to integrate this additional data with the graph dataset to generate extra training data encompassing more graph problems. After data augmentation, our final GraphWild dataset contains = 49, 224 samples, servers for the following model fine-tuning. Table [1](#page-3-1) provides an overview of the key statistics of GraphWild , including the composition of synthetic and real-world graphs, the variety of question types, as well as the distribution of problem difficulty and graph structures.

#### <span id="page-3-0"></span>2.2 Multi-Stage Training

Based on the constructed diverse graph code dataset GraphWild, we develop GCoder by fine-tuning open-sourced LLMs. Figure [2\(](#page-2-0)a)

Table 1: Statistics of GraphWild corpus.

<span id="page-3-1"></span>

| Class            | Answer Type   |       |        | Difficulty   |     | Graph Type          |        |
|------------------|---------------|-------|--------|--------------|-----|---------------------|--------|
|                  | True or False | Path  | Number | P            | NP  | Undirected Directed |        |
| Synthetic Graph  | 5,266         | 4,911 | 34,000 | 42,073 2,104 |     | 37,327              | 6,850  |
| Real-World Graph | 1,117         | 702   | 3,228  | 4,881        | 166 | 3,193               | 1,854  |
| Total            | 6,383         | 5,613 | 37,228 | 46,954 2,270 |     | 40,520              | 11,704 |

demonstrates our training pipeline. The fine-tuning process involves two major techniques: multi-task Supervised Fine-Tuning (SFT) and Reinforcement Learning from Compiler Feedback (RLCF). SFT enhances the model's tool-using capability for solving diverse graph problems. RLCF improves its cognitive ability to distinguish incorrect code from correct code.

• Supervised Fine-Tuning (SFT). In the supervised fine-tuning stage, we train the model on GraphWild to teach it how to solve complex problems. The model is trained to generate code Cˆ based on a given problem Q and its corresponding input graph G . The training loss is calculated as the difference between the model's predicted code Cˆ and the ground-truth code C in the training dataset, formally defined as follows:

$$\mathcal{L}_{SFT} = -\sum_{i=1}^{N} \log \mathbf{P}(\hat{C}_{i}|Q_{i}, \mathcal{G}_{i}, \theta), \tag{2}$$

where is the size of our training dataset, and is the parameters of the base model M. In our experiment, we fine-tune Llama3.1-8b and Qwen2.5-coder with the Low-Rank Adaption (LORA) method [\[22\]](#page-9-17). The fine-tuned model is termed as MSFT.

• Reinforcement Learning from Compiler Feedback (RLCF). In order to refine the model's code generation process to enhance task-specific performance, we propose Reinforcement Learning from Compiler Feedback (RLCF), similar to Reinforcement Learning from Human Feedback (RLHF) but with preferences determined by the compiler instead of humans. Specifically, its objective is to train our model to distinguish between runnable code that produces the correct solution and incorrect code. To achieve this, we construct a training corpus using the following method: for each problem, the trained model MSFT performs inference 100 times, generating codes with corresponding prompt {Q, G}. Each code is executed, and the result is compared to the ground truth. Runnable code that provides the correct answer performs the chosen item, while code yielding incorrect results performs the rejected item. The paired sample chosen can be denoted as:

$$C_t \succ C_f | (Q, \mathcal{G}), \quad \{(Q, \mathcal{G}), C_t, C_f\} \sim \mathcal{D}_{RLCF},$$
 (3)

where C and C denote the preferred and dispreferred codes respectively. RLCF directly optimizes the policy that best satisfies preferences through a simple categorical objective, fitting an implicit reward model, and the corresponding optimal policy can be extracted in closed form. The parametrized policy model M is optimized with a maximum likelihood objective:

$$\mathcal{L}_{\text{RLCF}}(\mathcal{M}_{\theta}; \mathcal{M}_{\text{SFT}}) = -\mathbb{E}_{(Q, \mathcal{G}; C_t, C_f) \sim \mathcal{D}_{\text{RLCF}}} \left[ \log \sigma \left( \beta \log \frac{\mathcal{M}_{\theta}(C_t | Q, \mathcal{G})}{\mathcal{M}_{\text{SFT}}(C_t | Q, \mathcal{G})} - \beta \log \frac{\mathcal{M}_{\theta}(C_f | Q, \mathcal{G})}{\mathcal{M}_{\text{SFT}}(C_f | Q, \mathcal{G})} \right) \right], \tag{4}$$

where DRLCF is our selected dataset with {(Q, G) − C − C } for policy optimization, we collect 3,000 samples for our RLCF training corpus. is a scaling factor that controls the extent to which

the implicit reward model is incorrect about the complementary ordering, accounting for the strength of constraint.

## <span id="page-4-0"></span>2.3 RAG-Enhanced Inference

After fine-tuning the model with our GraphWild dataset, we reach the final stage of our pipeline: conducting inference on GCoder to generate high-quality code for the queried graph problem. Unlike previous work that mainly relies on in-context learning to enhance LLMs' performance on graph reasoning tasks, our approach uses Retrieval Augmentation Generation (RAG) technique based on LangChain [\[28\]](#page-9-20), through which documents can be retrieved back to GCoder to improve the transferability to unseen tasks of GCoder as well as automate the entire process of adding examples. Figure [2\(](#page-2-0)b) demonstrates our inference pipeline, which consists of the following key steps: Domain Classification, Code Library Construction, Indexing, Retrieval and Generation.

Domain Classification. Although the correct documents retrieved by RAG techniques can enhance GCoder's performance on graph tasks not included in GraphWild (we call them Out-of-Domain tasks), several issues arise with the use of RAG: (1) The retrieval process incurs additional time overhead, particularly when the retrieval library is large, increasing user wait times. (2) GCoder already performs well on tasks contained in the training dataset (We call them In-Domain tasks), and retrieved documents might be incorrect, potentially degrading performance on these tasks. To address this, we perform domain classification by maintaining a list of in-domain tasks and checking if the query matches these tasks. We then conduct direct inference for in-domain tasks and RAG-enhanced inference for out-of-domain tasks, respectively.

Code Library Construction. To develop a robust and high-quality code library tailored for Retrieval-Augmented Generation (RAG) with an emphasis on improving out-of-domain generalization, we propose constructing the library with the following components: (1) Codes from Existing Python Libraries: By incorporating functionalities from two established Python libraries, igraph and networkit, in addition to the widely-used networkx, we enhance the diversity of tasks that GCoder can handle, ensuring broader applicability and flexibility across various use cases. (2) Codes from Real-World Scenarios: Adding codes derived from real-world scenarios strengthens the ability of GCoder to handle practical graph-related tasks, bridging the gap between theoretical development and real-world applications. (3) Codes Designed by Algorithm Experts: Integrating codes designed by algorithm experts improve the efficiency of the codes generated by GCoder , ensuring they meet high performance standards and are optimized for various use cases. This combination of resources ensures a comprehensive, high-quality, and efficient code library tailored to diverse and practical graph-related tasks. Indexing. We calculate the length for each data in the code library and set the longest one as the chunk size. Then the code library

piece of data. The chunks are subsequently embedded as vectors using BAAI/bge-base-en-v1.5 [\[52\]](#page-10-9). The vectors are then stored in the Chroma vector database. Retrieval. One challenging issue is retrieving the most relevant code for a given graph task. This difficulty arises because many

similar tasks exist in the code library, such as the maximum clique

is segmented into smaller chunks, where each chunk represents a

problem (finding the largest complete subgraph, i.e., a subset of vertices all mutually connected) and the maximal clique problem (finding a complete subgraph that cannot be extended by including any adjacent vertex). To address this, we combine similarity search with keyword search. For a user query, we apply a similarity search based on the query and data to filter out irrelevant data. Then, we perform a keyword search using the task name of each data entry to accurately match the query and distinguish the most relevant data entries from similar entries. Retrieved documents are appended to the original query. The query is sent to GCoder to generate code, which is executed by external tools.

#### 3 Experiments

In this section, we evaluate GCoder by addressing the following research questions:

RQ1: How does GCoder perform across different in-domain graph tasks, and how does it compare to other powerful LLMs?

RQ2: How does GCoder perform as the graph size increases, and how large graph can GCoder handle?

RQ3: What is the ability of GCoder to handle diverse input formats?

RQ4: What is the effectiveness of RLCF?

RQ5: How does GCoder handle out-of-domain (OOD) tasks with the help of RAG?

#### 3.1 Experiments Settings

Baseline LLMs. The baseline LLMs in our experiments fall into three categories: closed-source (GPT-4o, GPT-4o-mini), open-source (Deepseek-R1-Distill-Llama-8b, Qwen2.5 Coder, Llama3.1-8b), and graph-task-specific models (Graphwiz based on Llama2-13b).

Evaluation Datasets. To thoroughly evaluate LLMs across a variety of tasks and graph input formats, we utilized data from 4 graph reasoning datasets: GraphInstruct [\[33\]](#page-9-11), NLGraph [\[47\]](#page-10-8), Graphwiz [\[6\]](#page-9-8), and GraphArena [\[45\]](#page-10-3). These datasets provide a diverse range of graph-related challenges, ensuring a comprehensive assessment of LLM capabilities.

In addition to these datasets, we recognized that GCoder addresses a wider spectrum of graph problems than those currently available. To bridge this gap, we generated additional graph tasks using a program-aided generator based on the dataset construction method mentioned in Section [2.1.](#page-1-1) This approach ensures that our evaluation encompasses unique and complex graph scenarios, further testing the adaptability and proficiency of the LLMs in handling a broader array of graph-based problems.

Experimental Setup. In our experiments, we utilize open-source models Llama 3.1-8b and Qwen2.5-coder as our backbone architectures for post-training, enabling us to construct GCoder at multiple scales. Our codebase leverages Llamafactory [\[61\]](#page-10-10) and the Huggingface Library. For all models, we configure the learning rate to 1e-5, run for 2 epochs, and set the maximum sequence length to 4096, using NVIDIA 4×A800-80GB GPUs. The batch size is either 8 or 16.

#### 3.2 Main Experiments (RQ1)

In this experiment, we selected 13 graph tasks to evaluate baseline LLMs and GCoder. These tasks are categorized into those with parameter input and those without, including polynomial-time and

<span id="page-5-0"></span>Table 2: Performance of **GCoder** and other baselines on our test sets. Where DS-R1-Distill denotes the distillation version from DeepSeek-R1 to Llama-8B, **GCoder**-Q and **GCoder**-L represent our model fine-tuned based on Qwen2.5-coder and Llama3.1-8b, respectively. The best is highlighted in bold, and the second-best is underlined.

| Task                   | GPT-4o | DS-R1-Distill | GPT-4o-mini | Qwen2.5 coder | Llama3.1-8b | Graphwiz | GCoder-Q | GCoder-L |
|------------------------|--------|---------------|-------------|---------------|-------------|----------|----------|----------|
| Bipartite              | 99.25  | 43.33         | 99.75       | 92.75         | 24.50       | 72.00    | 95.75    | 100.00   |
| Topology Sort          | 97.75  | 58.33         | 94.50       | 83.50         | 4.25        | 34.50    | 99.00    | 99.50    |
| Shortest Path          | 93.50  | 11.25         | 73.50       | 97.00         | 6.75        | 13.00    | 77.00    | 100.00   |
| Hamilton Path          | 68.00  | 26.75         | 59.25       | 70.75         | 62.33       | 38.00    | 72.00    | 98.75    |
| Maximum Flow           | 43.33  | 8.00          | 48.00       | 22.00         | 7.25        | 48.75    | 93.67    | 81.00    |
| Clustering Coefficient | 62.67  | 11.00         | 50.33       | 68.66         | 52.00       | 21.00    | 78.33    | 78.30    |
| Common Neighbor        | 98.14  | 44.20         | 64.65       | 96.27         | 98.14       | 18.60    | 99.53    | 95.81    |
| Connected Component    | 52.33  | 27.66         | 33.33       | 30.33         | 5.67        | 2.33     | 82.67    | 83.30    |
| Connectivity           | 100.00 | 46.67         | 91.33       | 78.50         | 89.67       | 51.00    | 100.00   | 100.00   |
| Euler Path             | 75.00  | 3.00          | 66.33       | 78.00         | 49.25       | 48.33    | 100.00   | 100.00   |
| Diameter               | 82.00  | 29.33         | 94.00       | 98.00         | 43.00       | 11.67    | 100.00   | 100.00   |
| Regular                | 100.00 | 65.00         | 100.00      | 99.75         | 68.75       | 47.75    | 99.00    | 96.25    |
| Distance Regular       | 99.75  | 4.29          | 79.50       | 85.25         | 69.75       | 50.25    | 99.25    | 99.75    |
| Overall                | 81.08  | 29.13         | 73.00       | 76.29         | 42.63       | 35.17    | 91.27    | 94.39    |

<span id="page-5-1"></span>Figure 3: Performance with different graph sizes on Bipartite and Shortest tasks. **GCoder** clearly outperforms Qwen2.5 coder and Graphwiz baselines and achieves stable performance with graph size increasing.

NP-hard tasks, as well as judgment-based, path generation and computational problems. The test data for these tasks is generated using our data generation method, as described in Section [2.1.](#page-1-1) We employed accuracy as the evaluation metric, defined as the ratio of correctly answered samples to the total number of samples. Each evaluation was repeated three times, and we reported the average performance. Additionally, to ensure fairness, Graphwiz is required to generate answers through step-by-step reasoning, while other LLMs are tasked with generating code. Table [2](#page-5-0) presents the results. We have the following observation: (1) The minimum accuracy achieved by GCoder is 78.30% in the Clustering Coefficient task, while the maximum accuracy is 100% in tasks such as Bipartite, Connectivity, Euler Path, and Regular. The average accuracy for models based on Qwen2.5-coder is 91.27%, and for Llama3.1-8b, it is 94.39%. This indicates a strong capability in handling various tasks, whether they are polynomial-time, NP-hard, judgment-based, or computational. (2) GCoder achieves performance comparable to powerful models like GPT-4o, GPT-4o-mini. In some tasks, it

<span id="page-5-2"></span>Figure 4: Input with language for reasoning cannot handle large graph, while **GCoder** is free from graph size by writing code and then executing with reading the graph from a file.

even surpasses them significantly, demonstrating the effectiveness of our pipeline. (3) GCoder performs significantly better than its base models, i.e., Llama3.1-8b and Qwen2.5-coder, highlighting the successful application of our multi-stage fine-tuning techniques, which substantially enhance performance over the base models.

## 3.3 **GCoder** on Large Graphs (RQ2)

To evaluate the performance of GCoder on large graphs, we conduct two experiments to asses performance variants when graph size changes and a case study with respect to a million nodes graph. Performance Variability of Different LLMs with Changing Graph Size. In this experiment, we investigated the impact of graph size on performance, focusing on the robustness of GCoder compared to others. We tested GCoder on two tasks: Bipartite and Shortest Path. Figure [3](#page-5-1) illustrates the results. It is evident that GCoder consistently achieved nearly 100% accuracy across all graph sizes, demonstrating its superior stability and effectiveness. In contrast, other models showed significant performance fluctuations and declines as graph size increased.

<span id="page-6-0"></span>Figure 5: Performance of Graphwiz, GPT-4o, and **GCoder** on 3 open-sourced datasets: NLGraph, GraphInstruct, and the dataset of Graphwiz. **GCoder** achieves the highest accuracy, exceeding 60% across all datasets, outperforming the other LLMs.

Graphwiz's difficulties are primarily due to its reliance on reasoningbased approaches, which become problematic with larger graphs. Two main issues arise: (1) As graph size grows, Graphwiz experiences hallucinations when reading graphs. It occasionally extracts non-existent nodes and edges, leading to errors. This misinterpretation significantly contributes to its performance decline. (2) Additionally, larger graphs require longer and more complex natural language reasoning. The longer the natural language reasoning, the more likely a language model is to make errors, increasing cognitive load and leading to inaccuracies.

Conversely, GCoder excels in these scenarios due to its codebased problem-solving approach. By generating code, GCoder bypasses the need for a complete structural understanding. It simply memorizes the graph and inputs parameters into the code, reducing cognitive demands. Furthermore, the shorter inference path associated with code generation minimizes error potential, providing a clear advantage over reasoning-heavy methods.

Moreover, while both GCoder and Qwen2.5-coder employ codebased solutions, GCoder is specifically optimized for graph problems. This specialization allows it to outperform the Qwen2.5-coder, as evidenced by its consistent near 100% accuracy across various graph sizes. Our pipeline equips GCoder to handle graph-related tasks more effectively, underscoring its superior adaptability and precision.

Case study: **GCoder** 's performance on million-node graphs. We present a case study to assess GCoder 's ability to handle largescale graphs using the well-known web graph Web-Wikipedia2009 from Networkrepository [\[40\]](#page-9-21), which contains 1.9 million nodes and 4.5 million edges. The task is to find a minimum edge cover, i.e., a smallest set of edges such that every vertex is incident to at least one edge. Given the graph's massive size, we circumvent GCoder 's input token limitation by prompting it with only the problem description and asking it to generate code for reading the graph from a '.txt' file and solving the problem. A classic solver is also used to obtain the ground truth. As illustrated in Figure [4,](#page-5-2) directly inputting the graph's natural language description into LLMs exceeds their token limits, while GCoder can generate code based on the file. We execute the generated code and verify its output against the ground truth, confirming correctness. This demonstrates that GCoder can solve much larger graph problems than previous LLMs, which are typically limited to graphs of up to 100 nodes.

<span id="page-6-1"></span>Table 3: Performance evaluation of GraphForge vs. GCoder across their respective datasets. We test three tasks from each benchmark with the Llama base model, bold is the better.

| Dataset                            | From GCoder            |                          | From GraphForge          |                          |  |
|------------------------------------|------------------------|--------------------------|--------------------------|--------------------------|--|
| Model                              | GCoder<br>GraphForge   |                          | GraphForge               | GCoder                   |  |
| Connectivity<br>Degree<br>Shortest | 50.00<br>21.00<br>0.00 | 98.80<br>98.00<br>100.00 | 98.80<br>98.20<br>100.00 | 86.50<br>98.00<br>100.00 |  |

## 3.4 **GCoder** on Diverse Graph Input (RQ3)

Experimentation on Graphs of Different Datasets. In this experiment, we evaluate three LLMs: GCoder, Graphwiz, and GPT-4o, on three datasets designed for graph problems: GraphInstruct, Graphwiz's dataset, and NLGraph. The graphs in these datasets are described using traditional data structures such as edge lists and adjacency lists. We focus on three tasks that are common across these datasets: shortest path, maximum flow, and connectivity. Figure [5](#page-6-0) illustrates the results. We can observe that: (1) GCoder performs well across all datasets. This is largely because its training data includes abundant examples of graphs described using traditional data structures. (2) Graphwiz performs best on its own dataset but does not generalize as well to others. This is likely due to its limited exposure to the input formats found in other datasets. (3) GPT-4o shows good performance across various datasets. However, it lags behind GCoder because it has not been fine-tuned specifically for graph-related tasks.

Comparison with Another Graph-Code LLM: GraphForge. In this experiment, we compare GCode-Llama with another LLM designed for generating code to solve graph problems: GraphForge [\[49\]](#page-10-7). The evaluation is conducted on their respective benchmark datasets to ensure a fair comparison. The results, presented in Table [3,](#page-6-1) indicate that GCode and GraphForge both achieve strong results on the GraphForge evaluation dataset. However, when tested on the GCode dataset, GraphForge's performance drops sharply, especially on the connectivity and shortest path tasks, where its accuracy is much lower than that of GCode. This disparity highlights GCode's superior ability to process diverse input formats, which can likely be attributed to the broader range of graph formats represented in GraphWild .

<span id="page-7-1"></span>Figure 6: RLCF boosts the performance of **GCoder**.

<span id="page-7-2"></span>Table 4: Performance with different numbers of retrieved docs on 6 OOD tasks. Where 0-shot represents direct inference by **GCoder**, and the rest are from RAG in **GCoder**.

| Task   | MIS   | MCP    | MVC   | Cycle | Max_Core_Num | Diameter |
|--------|-------|--------|-------|-------|--------------|----------|
| 0-shot | 0.00  | 0.00   | 0.00  | 0.00  | 3.50         | 8.75     |
| 1-doc  | 22.50 | 99.50  | 23.25 | 98.25 | 98.00        | 9.75     |
| 2-doc  | 40.25 | 100.00 | 95.50 | 99.25 | 98.25        | 18.25    |
| 3-doc  | 39.25 | 100.00 | 97.75 | 99.00 | 99.00        | 56.75    |
| 4-doc  | 37.50 | 100.00 | 98.50 | 99.75 | 98.00        | 71.00    |
| 5-doc  | 43.75 | 100.00 | 99.00 | 99.75 | 99.25        | 82.75    |

## 3.5 Effectiveness of RLCF (RQ4)

To evaluate the effectiveness of RLCF in enhancing the performance of GCoder on tasks with relatively low accuracy, we compared GCoder with and without RLCF across three tasks: Hamilton Path, Shortest Path, and Clustering Coefficient. Figure [6](#page-7-1) illustrates the results. Incorporating RLCF led to accuracy improvements of 5%, 26%, and 2.17% for these tasks, respectively, showing that GCoder can better identify and optimize its output to achieve superior performance through the reward mechanism of RLCF.

#### 3.6 Effectivness of RAG (RQ5)

In this section, we evaluate the effectiveness of RAG according to two aspects: the ability of GCoder to handle out-of-domain (OOD) problems and the ability of GCoder to solve complex graph problems efficiently.

**GCoder**'s ability of handling OOD tasks. In this experiment, we evaluate GCoder's performance on 6 OOD problems, which can be categorized into 3 categories:

- Out of library problems. Since our training dataset is entirely composed of networkX functions, GCoder is ineffective at solving graph problems that are not included in networkX. We refer to these as out-of-library problems. In this experiment, we select four such problems: maximum clique problem, maximum independent set, minimum vertex cover, and maximum core number.
- Data imbalance problems. Due to the data cleaning process described in Section 2.1, the training dataset exhibits class imbalance. For problems with limited data, GCoder performs poorly. The cycle detection problem, representing a low-sample scenario, is selected for evaluation.
- Real-world problems. The input graph descriptions for realworld problems are diverse. We choose a real-world problem, diameter, this benchmark is proposed by GraphArena [\[45\]](#page-10-3), and it is not included in GraphWild for out-of-domain setting.

We evaluate the performance of GCoder using the backbone models Llama3.1-8b under settings of 0-shot inference and 1 to 5 documents are retrieved using RAG techniques. Table [4](#page-7-2) illustrates

Figure 7: The generated code showcases from GPT-4o and **GCode**, where **GCode** outputs more efficient codes.

<span id="page-7-0"></span>Table 5: The code extraction time (s) of GPT-4o and **GCode**.

| Num_Nodes | GPT-4o   | GCode          | Speed-up    |
|-----------|----------|----------------|-------------|
| 101       | 5 × 10−3 | × 10−5<br>4.46 | 112.108     |
| 102       | >1000    | × 10−3<br>7.13 | >142857.143 |
| 103       | >1000    | 1.68           | >595.238    |
| 104       | >1000    | 2.61           | >383.142    |

the results. It can be observed that in the 0-shot setting, GCoder performs poorly, as these problems are OOD tasks that are not well-represented in GraphWild . However, as the number of retrieved documents increases, the performance of GCoder improves significantly. Notably, in the 5-shot setting, GCoder achieves nearly 100% accuracy on certain tasks. This improvement can be attributed to the effectiveness of our RAG techniques and the strong transferability of our trained model.

**GCoder**'s ability of solving complex graph problems efficiently. In this experiment, we evaluate the performance of GPT-4o and GCoder by asking both models to generate code for the same problem: the maximum clique problem, a classical NP-complete problem characterized by high computational complexity. We then compare the running time of the generated code on ER-graphs with sizes ranging from 10 to 10,000 nodes. A time limit of 1,000 seconds is imposed, and code execution is terminated if it exceeds this limit. Table [5](#page-7-0) presents the output code generated by both models and the corresponding running time results.

It can be observed that the code generated by GPT-4o enumerates all combinations of nodes to find the maximum clique, which is extremely time consuming, while the code generated by GCoder utilizes igraph, a C-based graph algorithm library composed of well-designed efficient code. Therefore, compared to GPT-4o, the code generated by GCoder demonstrates significantly better efficiency, achieving a speed-up of up to 10<sup>5</sup> times over GPT-4o in some cases. Thanks to the training strategy and RAG techniques, GCoder is able to generate higher-quality code while utilizing significantly fewer model parameters compared to GPT-4o.

## 4 Related Works

### 4.1 LLMs on Graphs

Large Language Models (LLMs) offer robust capabilities to enhance graph analytics and learning, especially for predictive tasks in text-attributed networks [\[9,](#page-9-22) [10,](#page-9-23) [14,](#page-9-24) [16,](#page-9-25) [23,](#page-9-26) [31,](#page-9-27) [46,](#page-10-11) [47,](#page-10-8) [51\]](#page-10-12). Compared to machine learning tasks on graphs, such as node classification [\[10\]](#page-9-23), graph problems present greater challenges for LLMs. These challenges arise from the need for a deeper understanding of structural information and long-term, multi-step reasoning. In this domain, GraphWiz [\[6\]](#page-9-8) introduced an instruction-tuning dataset to guide LLMs' reasoning path on graph computation problems. GraphInstruct [\[33\]](#page-9-11) evaluated LLMs' graph understanding, facilitated the development of GraphLM and GraphLM+, and demonstrated their effectiveness in graph reasoning tasks. GraphLLM [\[5\]](#page-9-28) and GraphGPT [\[44\]](#page-10-13) further explored methods to enhance LLM performance in graph-related tasks by integrating encoded information from graph neural networks (GNNs). Most recently, Graph-Mind [\[58\]](#page-10-14) and GraphPRM [\[39\]](#page-9-29) provided new insights into this domain by addressing graph problems through continue-pretraining and process reward model. Additionally, several benchmarks [\[2,](#page-9-30) [11,](#page-9-31) [20,](#page-9-9) [29,](#page-9-32) [30,](#page-9-10) [32,](#page-9-33) [45,](#page-10-3) [47,](#page-10-8) [50,](#page-10-15) [54,](#page-10-16) [56,](#page-10-17) [60\]](#page-10-6) have been developed to assess LLMs' ability to solve graph problems. Despite their success in practicing the potential of LLM for graph reasoning tasks, these reasoning-step-based approaches are unable to handle large-scale graph data and are less efficient.

## 4.2 Code-Augmented LLMs

Augmenting LLMs with code can largely alleviate LLMs' limitations and improve their reasoning capabilities [\[12,](#page-9-34) [18,](#page-9-0) [26\]](#page-9-35). Recent works boosted LLMs' generalization with programming as thought processes [\[7,](#page-9-36) [34,](#page-9-37) [38,](#page-9-38) [55\]](#page-10-18), or integrating tool retrievers [\[3,](#page-9-39) [42\]](#page-10-19). MAmmoTH [\[57\]](#page-10-1) proposed MathInstruct dataset for math reasoning, excels in math problem-solving by combining chain-of-thought and program-of-thought rationales helping LLMs use external tools. CRITIC [\[17\]](#page-9-40) enabled LLMs to validate and improve their outputs by interacting with tools, mimicking human validation processes. TORA [\[18\]](#page-9-0) is a tool-integrated reasoning framework that significantly improves mathematical problem-solving by combining natural language reasoning with external computational tools, achieving substantial performance gains on various datasets. Xie et al. [\[53\]](#page-10-20) introduced a step-wise self-evaluation mechanism with stochastic beam search to enhance LLM reasoning accuracy and robustness, achieving significant improvements in benchmark tests. Most recently, Wang et al. [\[49\]](#page-10-7) introduced GraphForge, an LLM fine-tuned on code data to solve graph problems. It is paired with their prompt framework, GraphTool Instruction, which decomposes graph reasoning into three distinct subtasks, each guided by specialized instructions. However, the model struggles to handle graph input formats not present in its training corpus.

## 5 Conclusion

In this work, we present GCoder, a code-based LLM specifically for generalized graph reasoning. To achieve this, we employed a multistage post-training strategy, combining supervised fine-tuning with reinforcement learning from compiler feedback. The model was

trained on our comprehensive dataset, GraphWild , which encompasses a diverse collection of graph algorithms and input formats. Additionally, we enhanced GCode's generalization and transferability capabilities through hybrid retrieval techniques. Extensive experiments show that GCode achieves high accuracy across a variety of tasks and scales effectively to large graphs and diverse graph input formats.

### 6 Acknowledgements

This work was supported by National Key Research and Development Program of China Grant No. 2023YFF0725100 and Guangdong S&T Program C019.

## <span id="page-8-0"></span>A Prompt Example

#### Prompts A.1: Prompt for Real-World Scenario Graph Construction

You are provided with the following inputs:

- (1) A graph described in natural language.
- (2) A real-world domain.

Your task is to analyze the given graph and transform its abstract structure into a meaningful, domain-grounded representation by mapping each node to a real-world entity based on the given domain, then describing the relationships between connected nodes using precise, context-appropriate terms.

Here is relative information:

Graph: {Graph} Domain: {Domain}

#### Prompts A.2: Prompt for Training Data Generation

You are a sophisticated AI. You are provided with the following:

- (1) A description of a graph in natural language.
- (2) The graph type.
- (3) Code or step-by-step analysis to extract the graph.
- (4) A documentation reference.

Your task is to combine this information and output:

Problem: State the problem clearly, incorporating the graph description, and present it without explanation.

Code: Provide the code necessary to solve this problem using the graph data, including the description of the graph in natural language as a string variable. Reference the documentation. Provide the code without any explanation.

Here is relative information:

Graph: {Graph}

Graph type: {Graph type}

Graph extraction method: {Graph extraction method}

Documentation: {Documentation}

## <span id="page-8-1"></span>B Data Example

Due to page limitations, we have moved this part to Github[1](#page-8-2)

.

<span id="page-8-2"></span><sup>1</sup>https://github.com/Bklight999/GCoder.

#### GenAI Usage Disclosure

In the process of preparing this work, we utilize several generative AI tools to assist with different aspects of writing and data generation:

- Language Polishing: We use large language models such as GPT (e.g., OpenAI's ChatGPT) to polish the language throughout the manuscript, ensuring clarity, coherence, and academic style.
- Data Generation: As referenced in Section [2.1,](#page-1-1) we employ both GPT and DeepSeek to generate part of the synthetic data required for experiments and analysis. These tools help to efficiently create datasets that support the objectives of this study.
- Code Assistance: We use the Cursor tool, which leverages AI capabilities, to generate, refactor, and modify portions of the codebase. This accelerates the development process and improved code quality.

#### References

- <span id="page-9-4"></span>[1] Sara Ahmadian, Sreenivas Gollapudi, Gregory Hutchins, Kostas Kollias, and Xizhi Tan. 2024. Extracting Small Subgraphs in Road Networks. In Proceedings of the ACM on Web Conference 2024. 493–502.
- <span id="page-9-30"></span>[2] Federico Baldassarre, David Menéndez Hurtado, Arne Elofsson, and Hossein Azizpour. 2021. GraphQA: protein model quality assessment using graph convolutional networks. Bioinformatics 37, 3 (2021), 360–366.
- <span id="page-9-39"></span>[3] Sebastian Borgeaud, Arthur Mensch, Jordan Hoffmann, Trevor Cai, Eliza Rutherford, Katie Millican, George Bm Van Den Driessche, Jean-Baptiste Lespiau, Bogdan Damoc, Aidan Clark, et al. 2022. Improving language models by retrieving from trillions of tokens. In International conference on machine learning. PMLR, 2206–2240.
- <span id="page-9-2"></span>[4] Matteo Ceccarello, Andrea Pietracaprina, and Geppino Pucci. 2024. Fast and Accurate Fair k-Center Clustering in Doubling Metrics. In Proceedings of the ACM on Web Conference 2024. 756–767.
- <span id="page-9-28"></span>[5] Ziwei Chai, Tianjie Zhang, Liang Wu, Kaiqiao Han, Xiaohai Hu, Xuanwen Huang, and Yang Yang. 2023. Graphllm: Boosting graph reasoning ability of large language model. arXiv preprint arXiv:2310.05845 (2023).
- <span id="page-9-8"></span>[6] Nuo Chen, Yuhan Li, Jianheng Tang, and Jia Li. 2024. GraphWiz: An Instruction-Following Language Model for Graph Problems. arXiv preprint arXiv:2402.16029 (2024).
- <span id="page-9-36"></span>[7] Wenhu Chen, Xueguang Ma, Xinyi Wang, and William W Cohen. 2022. Program of thoughts prompting: Disentangling computation from reasoning for numerical reasoning tasks. arXiv preprint arXiv:2211.12588 (2022).
- <span id="page-9-5"></span>[8] Xiaolong Chen, Yifan Song, and Jing Tang. 2024. Link Recommendation to Augment Influence Diffusion with Provable Guarantees. In Proceedings of the ACM on Web Conference 2024. 2509–2518.
- <span id="page-9-22"></span>[9] Zhikai Chen, Haitao Mao, Hang Li, Wei Jin, Hongzhi Wen, Xiaochi Wei, Shuaiqiang Wang, Dawei Yin, Wenqi Fan, Hui Liu, et al. 2024. Exploring the potential of large language models (llms) in learning on graphs. ACM SIGKDD Explorations Newsletter 25, 2 (2024), 42–61.
- <span id="page-9-23"></span>[10] Zhikai Chen, Haitao Mao, Hongzhi Wen, Haoyu Han, Wei Jin, Haiyang Zhang, Hui Liu, and Jiliang Tang. 2024. Label-free Node Classification on Graphs with Large Language Models (LLMs). In The Twelfth International Conference on Learning Representations.
- <span id="page-9-31"></span>[11] Xinnan Dai, Haohao Qu, Yifen Shen, Bohang Zhang, Qihao Wen, Wenqi Fan, Dongsheng Li, Jiliang Tang, and Caihua Shan. 2024. How Do Large Language Models Understand Graph Patterns? A Benchmark for Graph Pattern Comprehension. arXiv preprint arXiv:2410.05298 (2024).
- <span id="page-9-34"></span>[12] Debrup Das, Debopriyo Banerjee, Somak Aditya, and Ashish Kulkarni. 2024. MATHSENSEI: A Tool-Augmented Large Language Model for Mathematical Reasoning. arXiv preprint arXiv:2402.17231 (2024).
- <span id="page-9-18"></span>[13] Shihan Dou, Yan Liu, Haoxiang Jia, Limao Xiong, Enyu Zhou, Wei Shen, Junjie Shan, Caishuang Huang, Xiao Wang, Xiaoran Fan, et al. 2024. Stepcoder: Improve code generation with reinforcement learning from compiler feedback. arXiv preprint arXiv:2402.01391 (2024).
- <span id="page-9-24"></span>[14] K Duan, Q Liu, TS Chua, S Yan, WT Ooi, Q Xie, and J Simteg He. 2023. A frustratingly simple approach improves textual graph learning. arXiv preprint arXiv:2308.02565 (2023).
- <span id="page-9-19"></span>[15] Paul Erdős, Alfréd Rényi, et al. 1960. On the evolution of random graphs. Publ. math. inst. hung. acad. sci 5, 1 (1960), 17–60.
- <span id="page-9-25"></span>[16] Bahare Fatemi, Jonathan Halcrow, and Bryan Perozzi. 2023. Talk like a Graph: Encoding Graphs for Large Language Models. In NeurIPS 2023 Workshop: New

- Frontiers in Graph Learning.
- <span id="page-9-40"></span>[17] Zhibin Gou, Zhihong Shao, Yeyun Gong, Yelong Shen, Yujiu Yang, Nan Duan, and Weizhu Chen. 2023. Critic: Large language models can self-correct with tool-interactive critiquing. arXiv preprint arXiv:2305.11738 (2023).
- <span id="page-9-0"></span>[18] Zhibin Gou, Zhihong Shao, Yeyun Gong, Yelong Shen, Yujiu Yang, Minlie Huang, Nan Duan, and Weizhu Chen. 2023. Tora: A tool-integrated reasoning agent for mathematical problem solving. arXiv preprint arXiv:2309.17452 (2023).
- <span id="page-9-15"></span>[19] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. 2025. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948 (2025).
- <span id="page-9-9"></span>[20] Jiayan Guo, Lun Du, Hengyu Liu, Mengyu Zhou, Xinyi He, and Shi Han. 2023. Gpt4graph: Can large language models understand graph structured data? an empirical evaluation and benchmarking. arXiv preprint arXiv:2305.15066 (2023).
- <span id="page-9-16"></span>[21] Aric Hagberg, Pieter J Swart, and Daniel A Schult. 2008. Exploring network structure, dynamics, and function using NetworkX. Technical Report. Los Alamos National Laboratory (LANL), Los Alamos, NM (United States).
- <span id="page-9-17"></span>[22] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. 2021. Lora: Low-rank adaptation of large language models. arXiv preprint arXiv:2106.09685 (2021).
- <span id="page-9-26"></span>[23] Xuanwen Huang, Kaiqiao Han, Dezheng Bao, Quanjin Tao, Zhisheng Zhang, Yang Yang, and Qi Zhu. 2023. Prompt-based node feature extractor for few-shot learning on text-attributed graphs. arXiv preprint arXiv:2309.02848 (2023).
- <span id="page-9-12"></span>[24] Binyuan Hui, Jian Yang, Zeyu Cui, Jiaxi Yang, Dayiheng Liu, Lei Zhang, Tianyu Liu, Jiajun Zhang, Bowen Yu, Keming Lu, et al. 2024. Qwen2. 5-coder technical report. arXiv preprint arXiv:2409.12186 (2024).
- <span id="page-9-14"></span>[25] Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihinda, Alan Hayes, Alec Radford, et al. 2024. Gpt-4o system card. arXiv preprint arXiv:2410.21276 (2024).
- <span id="page-9-35"></span>[26] Aditya Kalyanpur, Kailash Saravanakumar, Victor Barres, Jennifer Chu-Carroll, David Melville, and David Ferrucci. 2024. Llm-arc: Enhancing llms with an automated reasoning critic. arXiv preprint arXiv:2406.17663 (2024).
- <span id="page-9-1"></span>[27] Stefanie Krause and Frieder Stolzenburg. 2023. Commonsense reasoning and explainable artificial intelligence using large language models. In European Conference on Artificial Intelligence. Springer, 302–319.
- <span id="page-9-20"></span>[28] LangChain-AI. [n. d.]. https://www.langchain.com/. Accessed: 2024-05-25.
- <span id="page-9-32"></span>[29] Xin Li, Weize Chen, Qizhi Chu, Haopeng Li, Zhaojun Sun, Ran Li, Chen Qian, Yiwei Wei, Zhiyuan Liu, Chuan Shi, et al. 2024. Can Large Language Models Analyze Graphs like Professionals? A Benchmark, Datasets and Models. arXiv preprint arXiv:2409.19667 (2024).
- <span id="page-9-10"></span>[30] Yunxin Li, Baotian Hu, Haoyuan Shi, Wei Wang, Longyue Wang, and Min Zhang. 2024. VisionGraph: Leveraging Large Multimodal Models for Graph Theory Problems in Visual Context. arXiv preprint arXiv:2405.04950 (2024).
- <span id="page-9-27"></span>[31] Yuhan Li, Zhixun Li, Peisong Wang, Jia Li, Xiangguo Sun, Hong Cheng, and Jeffrey Xu Yu. 2023. A survey of graph meets large language model: Progress and future directions. arXiv preprint arXiv:2311.12399 (2023).
- <span id="page-9-33"></span>[32] Chang Liu and Bo Wu. 2023. Evaluating large language models on graphs: Performance insights and comparative analysis. arXiv preprint arXiv:2308.11224 (2023).
- <span id="page-9-11"></span>[33] Zihan Luo, Xiran Song, Hong Huang, Jianxun Lian, Chenhao Zhang, Jinqi Jiang, Xing Xie, and Hai Jin. 2024. GraphInstruct: Empowering Large Language Models with Graph Understanding and Reasoning Capability. arXiv preprint arXiv:2403.04483 (2024).
- <span id="page-9-37"></span>[34] Grégoire Mialon, Roberto Dessì, Maria Lomeli, Christoforos Nalmpantis, Ram Pasunuru, Roberta Raileanu, Baptiste Rozière, Timo Schick, Jane Dwivedi-Yu, Asli Celikyilmaz, et al. 2023. Augmented language models: a survey. arXiv preprint arXiv:2302.07842 (2023).
- <span id="page-9-6"></span>[35] Atsushi Miyauchi, Lorenzo Severini, and Francesco Bonchi. 2024. Local Centrality Minimization with Quality Guarantees. In Proceedings of the ACM on Web Conference 2024. 410–421.
- <span id="page-9-3"></span>[36] Lutz Oettershagen, Honglian Wang, and Aristides Gionis. 2024. Finding Densest Subgraphs with Edge-Color Constraints. In Proceedings of the ACM on Web Conference 2024. 936–947.
- <span id="page-9-7"></span>[37] Jiayang Pang, Chenhao Ma, and Yixiang Fang. 2024. A Similarity-based Approach for Efficient Large Quasi-clique Detection. In Proceedings of the ACM on Web Conference 2024. 401–409.
- <span id="page-9-38"></span>[38] Aaron Parisi, Yao Zhao, and Noah Fiedel. 2022. Talm: Tool augmented language models. arXiv preprint arXiv:2205.12255 (2022).
- <span id="page-9-29"></span>[39] Miao Peng, Nuo Chen, Zongrui Suo, and Jia Li. 2025. Rewarding graph reasoning process makes llms more generalized reasoners. In Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 2. 2257–2268.
- <span id="page-9-21"></span>[40] Ryan A. Rossi and Nesreen K. Ahmed. 2015. The Network Data Repository with Interactive Graph Analytics and Visualization. In AAAI. [https:](https://networkrepository.com) [//networkrepository.com](https://networkrepository.com)
- <span id="page-9-13"></span>[41] Baptiste Roziere, Jonas Gehring, Fabian Gloeckle, Sten Sootla, Itai Gat, Xiaoqing Ellen Tan, Yossi Adi, Jingyu Liu, Romain Sauvestre, Tal Remez, et al. 2023. Code llama: Open foundation models for code. arXiv preprint arXiv:2308.12950

- <span id="page-10-0"></span>(2023).
- <span id="page-10-19"></span>[42] Zhihong Shao, Yeyun Gong, Yelong Shen, Minlie Huang, Nan Duan, and Weizhu Chen. 2023. Enhancing retrieval-augmented large language models with iterative retrieval-generation synergy. arXiv preprint arXiv:2305.15294 (2023).
- <span id="page-10-2"></span>[43] Hongda Sun, Weikai Xu, Wei Liu, Jian Luan, Bin Wang, Shuo Shang, Ji-Rong Wen, and Rui Yan. 2024. Determlr: Augmenting llm-based logical reasoning from indeterminacy to determinacy. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers). 9828–9862.
- <span id="page-10-13"></span>[44] Jiabin Tang, Yuhao Yang, Wei Wei, Lei Shi, Lixin Su, Suqi Cheng, Dawei Yin, and Chao Huang. 2024. Graphgpt: Graph instruction tuning for large language models. In Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval. 491–500.
- <span id="page-10-3"></span>[45] Jianheng Tang, Qifan Zhang, Yuhan Li, and Jia Li. 2024. GraphArena: Benchmarking Large Language Models on Graph Computational Problems. arXiv preprint arXiv:2407.00379 (2024).
- <span id="page-10-11"></span>[46] Jianheng Tang, Kangfei Zhao, and Jia Li. 2023. A Fused Gromov-Wasserstein Framework for Unsupervised Knowledge Graph Entity Alignment. In Findings of the Association for Computational Linguistics: ACL 2023, Anna Rogers, Jordan Boyd-Graber, and Naoaki Okazaki (Eds.). Association for Computational Linguistics, Toronto, Canada, 3320–3334.
- <span id="page-10-8"></span>[47] Heng Wang, Shangbin Feng, Tianxing He, Zhaoxuan Tan, Xiaochuang Han, and Yulia Tsvetkov. 2023. Can Language Models Solve Graph Problems in Natural Language?. In Thirty-seventh Conference on Neural Information Processing Systems. <https://openreview.net/forum?id=UDqHhbqYJV>
- <span id="page-10-4"></span>[48] Jianing Wang, Junda Wu, Yupeng Hou, Yao Liu, Ming Gao, and Julian McAuley. 2024. InstructGraph: Boosting Large Language Models via Graph-centric Instruction Tuning and Preference Alignment. arXiv preprint arXiv:2402.08785 (2024).
- <span id="page-10-7"></span>[49] Rongzheng Wang, Shuang Liang, Qizhi Chen, Jiasheng Zhang, and Ke Qin. 2024. GraphTool-Instruction: Revolutionizing Graph Reasoning in LLMs through Decomposed Subtask Instruction. arXiv preprint arXiv:2412.12152 (2024).
- <span id="page-10-15"></span>[50] Qiming Wu, Zichen Chen, Will Corcoran, Misha Sra, and Ambuj K Singh. 2024. Grapheval2000: Benchmarking and improving large language models on graph datasets. arXiv preprint arXiv:2406.16176 (2024).

- <span id="page-10-12"></span>[51] Lianghao Xia, Ben Kao, and Chao Huang. 2024. Opengraph: Towards open graph foundation models. arXiv preprint arXiv:2403.01121 (2024).
- <span id="page-10-9"></span>[52] Shitao Xiao, Zheng Liu, Peitian Zhang, Niklas Muennighoff, Defu Lian, and Jian-Yun Nie. 2023. C-pack: Packaged resources to advance general chinese embedding. arXiv preprint arXiv:2309.07597 (2023).
- <span id="page-10-20"></span>[53] Yuxi Xie, Kenji Kawaguchi, Yiran Zhao, Xu Zhao, Min-Yen Kan, Junxian He, and Qizhe Xie. 2023. Decomposition enhances reasoning via self-evaluation guided decoding. arXiv preprint arXiv:2305.00633 2 (2023).
- <span id="page-10-16"></span>[54] Yutaro Yamada, Yihan Bao, Andrew K Lampinen, Jungo Kasai, and Ilker Yildirim. 2023. Evaluating spatial understanding of large language models. arXiv preprint arXiv:2310.14540 (2023).
- <span id="page-10-18"></span>[55] Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. 2023. ReAct: Synergizing Reasoning and Acting in Language Models. In International Conference on Learning Representations (ICLR).
- <span id="page-10-17"></span>[56] Zike Yuan, Ming Liu, Hui Wang, and Bing Qin. 2024. GraCoRe: Benchmarking Graph Comprehension and Complex Reasoning in Large Language Models. arXiv preprint arXiv:2407.02936 (2024).
- <span id="page-10-1"></span>[57] Xiang Yue, Xingwei Qu, Ge Zhang, Yao Fu, Wenhao Huang, Huan Sun, Yu Su, and Wenhu Chen. 2023. Mammoth: Building math generalist models through hybrid instruction tuning. arXiv preprint arXiv:2309.05653 (2023).
- <span id="page-10-14"></span>[58] Qifan Zhang, Nuo Chen, Zehua Li, Miao Peng, Jing Tang, and Jia Li. 2025. Improving LLMs' Generalized Reasoning Abilities by Graph Problems. arXiv preprint arXiv:2507.17168 (2025).
- <span id="page-10-5"></span>[59] Yizhuo Zhang, Heng Wang, Shangbin Feng, Zhaoxuan Tan, Xiaochuang Han, Tianxing He, and Yulia Tsvetkov. 2024. Can LLM Graph Reasoning Generalize beyond Pattern Memorization? arXiv preprint arXiv:2406.15992 (2024).
- <span id="page-10-6"></span>[60] Zeyang Zhang, Xin Wang, Ziwei Zhang, Haoyang Li, Yijian Qin, Simin Wu, and Wenwu Zhu. 2023. LLM4DyG: Can Large Language Models Solve Problems on Dynamic Graphs? arXiv preprint arXiv:2310.17110 (2023).
- <span id="page-10-10"></span>[61] Yaowei Zheng, Richong Zhang, Junhao Zhang, Yanhan Ye, Zheyan Luo, Zhangchi Feng, and Yongqiang Ma. 2024. LlamaFactory: Unified Efficient Fine-Tuning of 100+ Language Models. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 3: System Demonstrations). Association for Computational Linguistics, Bangkok, Thailand. [http://arxiv.org/](http://arxiv.org/abs/2403.13372) [abs/2403.13372](http://arxiv.org/abs/2403.13372)