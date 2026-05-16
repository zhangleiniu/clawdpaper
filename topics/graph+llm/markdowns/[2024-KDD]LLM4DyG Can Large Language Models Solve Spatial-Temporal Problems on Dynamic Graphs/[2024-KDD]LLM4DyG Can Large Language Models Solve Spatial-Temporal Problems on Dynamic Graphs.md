# LLM4DyG: Can Large Language Models Solve Spatial-Temporal Problems on Dynamic Graphs?

[Zeyang Zhang](https://orcid.org/0000-0003-1329-1313) DCST, Tsinghua University Beijing, China zy-zhang20@mails.tsinghua.edu.cn

[Haoyang Li](https://orcid.org/0000-0003-3544-5563) DCST, Tsinghua University Beijing, China lihy218@gmail.com

[Xin Wang](https://orcid.org/0000-0002-0351-2939)<sup>∗</sup> DCST, BNRist, Tsinghua University Beijing, China xin\_wang@tsinghua.edu.cn

[Yijian Qin](https://orcid.org/0000-0002-0419-5226) DCST, Tsinghua University Beijing, China qinyj19@mails.tsinghua.edu.cn

[Ziwei Zhang](https://orcid.org/0000-0003-2451-843X) DCST, Tsinghua University Beijing, China zw-zhang16@tsinghua.org.cn

[Wenwu Zhu](https://orcid.org/0000-0003-2236-9290)<sup>∗</sup> DCST, BNRist, Tsinghua University Beijing, China wwzhu@tsinghua.edu.cn

#### ABSTRACT

In an era marked by the increasing adoption of Large Language Models (LLMs) for various tasks, there is a growing focus on exploring LLMs' capabilities in handling web data, particularly graph data. Dynamic graphs, which capture temporal network evolution patterns, are ubiquitous in real-world web data. Evaluating LLMs' competence in understanding spatial-temporal information on dynamic graphs is essential for their adoption in web applications, which remains unexplored in the literature. In this paper, we bridge the gap via proposing to evaluate LLMs' spatial-temporal understanding abilities on dynamic graphs, to the best of our knowledge, for the first time. Specifically, we propose the LLM4DyG benchmark, which includes nine specially designed tasks considering the capability evaluation of LLMs from both temporal and spatial dimensions. Then, we conduct extensive experiments to analyze the impacts of different data generators, data statistics, prompting techniques, and LLMs on the model performance. Finally, we propose Disentangled Spatial-Temporal Thoughts (DST2) for LLMs on dynamic graphs to enhance LLMs' spatial-temporal understanding abilities. Our main observations are: 1) LLMs have preliminary spatial-temporal understanding abilities on dynamic graphs, 2) Dynamic graph tasks show increasing difficulties for LLMs as the graph size and density increase, while not sensitive to the time span and data generation mechanism, 3) the proposed DST2 prompting method can help to improve LLMs' spatial-temporal understanding abilities on dynamic graphs for most tasks. The data and codes are publicly available at [Github.](https://github.com/wondergo2017/LLM4DyG)

# CCS CONCEPTS

• Information systems → Data mining; • Computing methodologies → Natural language processing; Knowledge representation and reasoning.

<sup>∗</sup>Corresponding Authors.

[This work is licensed under a Creative Commons Attribution](https://creativecommons.org/licenses/by/4.0/) [International 4.0 License.](https://creativecommons.org/licenses/by/4.0/)

KDD '24, August 25–29, 2024, Barcelona, Spain © 2024 Copyright held by the owner/author(s). ACM ISBN 979-8-4007-0490-1/24/08. <https://doi.org/10.1145/3637528.3671709>

## KEYWORDS

Dynamic Graph; Large Language Model; Spatial-Temporal; Benchmark; Evaluation; Disentanglement

#### ACM Reference Format:

Zeyang Zhang, Xin Wang, Ziwei Zhang, Haoyang Li, Yijian Qin, and Wenwu Zhu. 2024. LLM4DyG: Can Large Language Models Solve Spatial-Temporal Problems on Dynamic Graphs?. In Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '24), August 25–29, 2024, Barcelona, Spain. ACM, New York, NY, USA, [12](#page-11-0) pages. [https:](https://doi.org/10.1145/3637528.3671709) [//doi.org/10.1145/3637528.3671709](https://doi.org/10.1145/3637528.3671709)

#### 1 INTRODUCTION

In an era marked by the increasing adoption of Large Language Models (LLMs) for various tasks beyond natural language processing, such as image recognition [\[1\]](#page-8-0), healthcare diagnostics [\[58\]](#page-9-0), and autonomous agents [\[61\]](#page-9-1), there has been a growing body of research dedicated to exploring LLMs' abilities to tackle the vast troves of web data. One area of particular interest is the handling of graph data, which ubiquitously exists on the Internet. The World Wide Web itself can be seen as a colossal interconnected graph of webpages, hyperlinks, and content. For example, social media platforms like Facebook, Twitter, and Instagram generate dynamic social graphs reflecting user interactions and connections.

To leverage the in-context learning and commonsense knowledge of LLMs, several pioneer works have been dedicated to adopting LLMs on static graphs. For instance, Wang et al. [\[60\]](#page-9-2) and Guo et al. [\[22\]](#page-8-1) propose benchmarks to evaluate LLMs' proficiency in comprehending and reasoning about graph structures, with tasks like graph connectivity, topological sort, etc, demonstrating the LLMs' abilities of in-context learning and reasoning to solve static graph problems. Ye et al. [\[76\]](#page-10-0) and Chen et al. [\[13\]](#page-8-2) propose to finetune the LLMs to solve graph tasks in natural language, showing the strong potential of LLMs to leverage text information, generate human-readable explanations, and integrate commonsense knowledge to enhance the reasoning over structures.

Dynamic graphs, in comparison with static graphs, possess a wealth of temporal evolution information, which is more prevalent on the internet. For instance, on platforms such as Twitter, users engage in continuous interactions with each other, and on Wikipedia, knowledge graphs are kept updated over time. On the one hand, with the additional temporal dimension, it is possible for LLMs to interpret the ever-changing relationships and information

updates on dynamic graphs, which are ignored in static graphs. On the other hand, there exist additional research challenges for capturing the graph dynamics, and evaluating LLMs' proficiency in comprehending spatial-temporal information is critical for the applications of LLMs on dynamic graphs. Such investigations hold the potential to shed light on broader web applications such as sequential recommendation, trend prediction, fraud detection, etc.

To this end, in this paper, we propose to explore the following research question:

Can large language models understand and handle the spatialtemporal information on dynamic graphs in natural language?

However, this problem remains unexplored in literature, and is non-trivial with the following challenges:

- How to design dynamic graph tasks to assess the capabilities of LLMs to understand temporal and structural information both separately and simultaneously.
- How to investigate the impacts of spatial and temporal dimensions, where they have complex and mixed interactions on dynamic graphs.
- How to design the prompts for dynamic graphs and tasks, where spatial-temporal information should be taken into consideration in natural language.

To address these issues, we further propose LLM4DyG, a comprehensive benchmark for evaluating the spatial-temporal understanding abilities of LLMs on dynamic graphs. Specifically, we design nine specially designed tasks (illustrated in Figure [1\)](#page-2-0) that consider the capability evaluation from both temporal and spatial dimensions, and question LLMs when, what or whether the spatialtemporal patterns, ranging from temporal links, and chronological paths to dynamic triadic closure, take place. To obtain a deeper analysis of the impacts of spatial and temporal dimensions for LLMs on dynamic graphs, we make comparisons on these tasks with three data generators (including Erdős-Rényi model [\[18\]](#page-8-3), stochastic block model [\[25\]](#page-9-3), and forest fire model [\[31\]](#page-9-4)), various data statistics (including time span, graph size and density), four general prompting techniques (including zero/one-shot prompting, zero/one-shot chain-of-thoughts prompting [\[69\]](#page-9-5)), and five LLMs (including closedsource GPT-3.5 and open-source LLMs Vicuna-7B, Vicuna-13B [\[14\]](#page-8-4), Llama-2-13B [\[59\]](#page-9-6), and CodeLlama-2-13B [\[49\]](#page-9-7)). Inspired by the observations and dynamic graph learning literature, we further design a dynamic graph prompting technique, i.e., Disentangled Spatial-Temporal Thoughts (DST2), to encourage LLMs to process spatial and temporal information sequentially. We observe the following findings from conducting extensive experiments with LLM4DyG :

- (1) LLMs have preliminary spatial-temporal understanding abilities on dynamic graphs. We find that LLMs significantly outperform the random baseline on the dynamic graph tasks, and the improvements range from +9.8% to +73% on average in Table [2,](#page-6-0) which shows that LLMs are able to recognize structures and time, and to perform reasoning in dynamic graph tasks.
- (2) Dynamic graph tasks exhibit increasing difficulties for LLMs as the graph size and density grow, while not sensitive to the time span and data generation mechanism. Specifically, the performance of GPT-3.5 in the 'when link' task

- drops from 48% to 27% when the density increases from 0.3 to 0.7, while the performance varies slightly as the time span changes for most tasks in Figure [3.](#page-5-0) We also find that in the 'when connect' task the performance drops from 97.7% to 17.7% when the graph size increases from 5 to 20 in Table [2.](#page-6-0)
- (3) Our proposed DST2 prompting technique can help LLMs to improve spatial-temporal understanding abilities. We find that the results of the existing prompting techniques vary a lot for different tasks in Table [3.](#page-6-1) Inspired by dynamic graph literature, our proposed DST2 encourages LLMs to first consider time before nodes, thus improving the performance for most tasks, particularly, from 33.7% to 76.7% in the 'when link' task in Table [6.](#page-8-5)

To summarize, we make the following contributions:

- We propose to evaluate LLMs' spatial-temporal understanding capabilities on dynamic graphs for the first time, to the best of our knowledge.
- We propose the LLM4DyG benchmark to comprehensively evaluate LLMs on dynamic graphs. LLM4DyG consists of nine dynamic graph tasks in natural language with considerations of both temporal and spatial dimensions, ranging from temporal links, and chronological paths to dynamic triadic closure and covering questions regarding when, what or whether for LLMs.
- We conduct extensive experiments taking into account three data generators, three graph parameters, four general prompts, and five different LLMs. Based on the experiments, we provide fine-grained analyses and observations about the evaluation of LLMs on dynamic graphs.
- We propose a Disentangled Spatial-Temporal Thoughts (DST2) prompting technique. Experimental results show that it can greatly improve the spatial-temporal reasoning ability of LLMs.

#### 2 RELATED WORK

#### 2.1 LLMs for tasks with graph data

Recently, there has been a surge of works about LLMs for solving tasks with graph data [\[29,](#page-9-8) [39,](#page-9-9) [81,](#page-10-1) [82\]](#page-10-2). He et al. [\[24\]](#page-8-6) proposed an approach that LLMs not only execute zero-shot predictions but also generate coherent explanations for their decisions. These explanations are subsequently leveraged to enhance the features of graph nodes for node classification in text-attributed graphs. Chen et al. [\[13\]](#page-8-2) proposes to explore LLMs-as-Enhancers and LLMs-as-Predictors for solving graph-related tasks, where the former augment the GNN with LLMs, and the latter directly adopts LLMs to make predictions. Wang et al. [\[60\]](#page-9-2) introduced NLGraph, a benchmarking framework tailored for evaluating the performance of LLMs on traditional graph-related tasks. Simultaneously, Guo et al. [\[22\]](#page-8-1) conducted a comprehensive empirical study focused on utilizing LLMs to tackle structural and semantic understanding tasks within graph-based contexts. Recent contributions in this line of research include InstructGLM [\[76\]](#page-10-0), a method for fine-tuning LLMs inspired by LLaMA [\[59\]](#page-9-6), designed specifically for node classification tasks. Zhang [\[80\]](#page-10-3) and Jiang et al. [\[28\]](#page-9-10) have initiated the exploration of this frontier by interfacing LLMs with external tools and enhancing their reasoning capabilities over structured data sources such as knowledge graphs (KGs) and tables. Yao et al. [\[75\]](#page-9-11) explores

#### <span id="page-2-0"></span>When link **Question:** Given an undirected dynamic graph with the edges [(1, 2, 0), (0, 1, 1), (3, 4, 4)]. When are node 0 and node 1 linked? **Answer: 1** 1 2 0 3 4 0 1 4 When connect **Question:** Given an undirected dynamic graph with the edges [(1, 2, 0), (0, 1, 1), (2, 3, 2), (3, 4, 4)]. When are node 0 and node 3 first connected? **Answer: 2** 1 2 0 3 4 0 1 4 2 When triadic closure **Question:** Given an undirected dynamic graph with the edges [(1, 2, 0), (0, 1, 1), (2, 0, 2), (3, 4, 4)]. When are node 0, 1 and 2 first close the triad? **Answer: 2** 1 2 0 3 4 0 1 4 2 **Temporal** Check temporal path **Question:** Given an undirected dynamic graph with the edges [(1, 2, 1), (0, 1, 1), (3, 4, 4)]. Did nodes 0, 1, 2 form a chronological path? **Answer: Yes** 1 2 0 3 4 1 1 4 Find temporal path **Question:** Given an undirected dynamic graph with the edges [(1, 2, 0), (2, 0, 1), (2, 3, 2)]. Find a chronological path starting from node 1. **Answer: [1, 2, 3]** 1 2 0 3 4 0 2 Sort edge by time 1 2 0 3 4 0 1 4 2 1 **Question:** Given an undirected dynamic graph with the edges [(2, 0, 2), (3, 4, 4), (1, 2, 0), (0, 1, 1)]. Sort the edges by time from earliest to latest. **Answer: [(1, 2, 0), (0, 1, 1), (2, 0, 2), (3, 4, 4)]. Spatial-Temporal** What neighbors at time **Question:** Given an undirected dynamic graph with the edges [(1, 2, 1), (0, 1, 1), (3, 4, 4)]. What nodes are linked with node 1 at time 1? **Answer: [0, 2]** 1 2 0 3 4 1 1 4 What neighbors in periods **Question:** Given an undirected dynamic graph with the edges [(1, 2, 0), (2, 0, 1), (2, 3, 2)]. What nodes are linked with node 2 at or after time 1? **Answer: [0, 3]** 1 2 0 3 4 0 2 Check triadic closure **Question:** Given an undirected dynamic graph with the edges [(1, 2, 0), (0, 1, 1), (2, 0, 2), (3, 4, 4)]. Did node 0, 1 and 2 form a closed triad? **Answer: Yes** 1 **Spatial** 1 2 0 3 4 0 1 4 2 u Node u Target Node u v t Temporal Link u v t Target Time m

Figure 1: An overview of the tasks in the LLM4DyG Benchmark. The tasks are designed to consider both temporal and spatial dimensions, and question LLMs in natural language when, what or whether the spatial-temporal patterns take place. The spatialtemporal patterns range from temporal links, and chronological paths to dynamic triadic closure. The tasks are classified based on the targets of the queries. An example prompt and graph illustration are provided for each task.

v t2≥ t1

Temporal Path (u→v) u

t1

leveraging LLMs for graph generation, which have potentials for various real-world tasks like drug discoveries. Li et al. [\[37\]](#page-9-12) utilizes LLMs to recognize and provide the possible latent causal structures given the rich domain knowledge in the textual corpus. However, these works mainly focus on static graphs, ignoring the temporal nature of graphs in real-world web applications. In this paper, we propose to explore LLMs' spatial-temporal understanding on dynamic graphs, which remains unexplored in the literature.

Path to Connect Nodes u m

#### 2.2 LLMs for other related tasks

v **…**

u m t1

LLMs have been recently applied to other related tasks, including time-series forecasting, recommendation, etc. Yu et al. [\[79\]](#page-10-4) presents a novel study on harnessing LLMs' outstanding knowledge and reasoning abilities for explainable financial time series forecasting. Chang et al. [\[7\]](#page-8-7) leverages pre-trained LLMs to enhance timeseries forecasting and has shown exceptional capabilities as both a robust representation learner and an effective few-shot learner. Sun et al. [\[55\]](#page-9-13)summarizes two strategies for completing time-series (TS) tasks using LLM: LLM-for-TS that designs and trains a fundamental large model for TS data and TS-for-LLM that enables the pre-trained LLM to handle TS data. Feng et al. [\[20\]](#page-8-8) and [\[77\]](#page-10-5) evaluate the temporal or sequential understanding abilities of LLMs in visual tasks. Lyu et al. [\[41\]](#page-9-14) investigates various prompting strategies for enhancing personalized recommendation performance with large language models through input augmentation. However, these works do not consider the role of structures, and in this paper, we mainly focus on exploring the spatial-temporal understanding abilities of LLMs on dynamic graphs.

v

Temporal Triadic Closure

t1 t2 t3

<span id="page-3-0"></span>Figure 2: An overview of the pipeline in the LLM4DyG Benchmark, which includes various dynamic graph generators, tasks, prompt methods, and LLMs for evaluation.

#### 2.3 Dynamic Graph Learning

Dynamic graphs are pervasive in a multitude of real-world applications, spanning areas such as event forecasting, recommendation systems, etc [\[6,](#page-8-9) [16,](#page-8-10) [32,](#page-9-15) [68,](#page-9-16) [70,](#page-9-17) [78\]](#page-10-6). This prevalence has prompted significant research interest in the development and refinement of dynamic graph neural networks [\[8,](#page-8-11) [54,](#page-9-18) [91,](#page-10-7) [95\]](#page-10-8). These networks are designed to model intricate graph dynamics, which incorporate evolving structures and features over time. A variety of approaches have been proposed to address the challenges posed by dynamic graphs. Some research efforts have focused on employing Graph Neural Networks (GNNs) to aggregate neighborhood information for each individual snapshot of the graph. Subsequently, these methods use a sequence module to capture and model the temporal information [\[23,](#page-8-12) [50,](#page-9-19) [52,](#page-9-20) [56,](#page-9-21) [73\]](#page-9-22). In contrast, other studies have proposed the use of time-encoding techniques. These methods encode the temporal links into specific time-aware embeddings, and then utilize a GNN or memory module [\[15,](#page-8-13) [48,](#page-9-23) [67,](#page-9-24) [71\]](#page-9-25) to process and handle the structural information embedded in the graph. Recently, there are some works focusing on studying dynamic graphs under distribution shifts [\[83,](#page-10-9) [85–](#page-10-10)[87\]](#page-10-11). However, these methods require the model to be trained every time they encounter a new dynamic graph task, limiting their widespread usage in real-world scenarios. In this paper, we explore the potential of LLMs on solving dynamic graph tasks with in-context learning skills and evaluate their spatial-temporal understanding abilities on dynamic graphs.

#### 3 THE LLM4DYG BENCHMARK

In this section, we introduce our proposed LLM4DyG benchmark to evaluate whether LLMs are capable of understanding spatialtemporal information on the dynamic graph. Specifically, we first adopt a random dynamic graph generator to generate the base dynamic graphs with controllable parameters like time span. Then, we design nine dynamic graph tasks to evaluate LLMs' abilities considering both spatial and temporal dimensions. The overall pipeline is illustrated in Figure [2.](#page-3-0) Based on this pipeline, we can control the data generation, statistics, prompting methods, and LLMs for each task to conduct fine-grained analyses.

#### 3.1 Dynamic Graph Data Generators

We first adopt a random dynamic graph data generator to control the statistics of the dynamic graph. In default, we adopt an Erdős-Rényi (ER) model to generate an undirected graph, and randomly assign a time-stamp for each edge. Denote a graph G = (V, E) with the node set V = {1, 2, . . . } and edge set E = {1, 2, . . . , }. We first generate the graph with the ER model G = ( , ) where

 is the number of nodes in the graph, and is the probability of edge occurrence between each node pair. In this way, controls the graph size, and controls the graph density. After obtaining the graph G, we assign each edge with a random timestamp ∼ ({0, 1, . . . , −1}), where controls the time span. For a generated dynamic graph, each edge = ( , , ) denotes that node and node are linked at time . We also include other dynamic graph generators, stochastic block (SB) model, and forest fire (FF) model. For real-world datasets, we adopt a random sampler to sample ego-graphs from the real graphs for evaluation.

#### 3.2 Dynamic Graph Tasks

To evaluate LLMs' spatial-temporal understanding abilities, we design nine tasks considering both temporal and spatial dimensions. The tasks are classified based on the targets of the queries, e.g., the temporal tasks make queries about the time, the spatial tasks make queries about the nodes, while the solutions in spatial-temporal tasks are more complex and include the spatial-temporal patterns mixed together. We introduce the definition and generation of each task as follows.

- Temporal Task 1: when link. We ask when two nodes are linked in this task. In a dynamic graph G = (V, E), two nodes and are linked at time if there exists a temporal edge (, , ) in the edge set E. We randomly select an edge from the edge set as the query.
- Temporal Task 2: when connect. We ask when two nodes are connected in this task. In a dynamic graph G = (V, E), two nodes and are connected at time if there exists a path [(, 1, ), (1, 2, ), . . . , ( , , )] from node to node at time in the edge set E. We randomly select a pair of nodes that are connected at some time as the query.
- Temporal Task 3: when triadic closure (tclosure). We ask when the three given nodes first form a closed triad in this task. Dynamic triadic closure has been shown critical for dynamic graph analyses [\[94\]](#page-10-12). In a dynamic graph G = (V, E), two nodes with a common neighbor are said to have a triadic closure, if they are linked since some time so that the three nodes have linked with each other to form a triad. We randomly select a closed triad as the query.

Note that while these temporal tasks focus on making queries about time, they also require the model to understand structures so that the model can recognize when some structural patterns exist, from links and paths to dynamic triads. Next, we introduce the spatial tasks that require the model to spot the specific time and discover the structures.

- Spatial Task 1: what neighbor at time. In this task, we ask what nodes are linked with a given node at a given time. We randomly select a time and a node not isolated in the timerelated graph snapshot to construct the query.
- Spatial Task 2: what neighbor in periods. In this task, we ask what nodes are linked with a given node after or at a given time, but not linked before the given time. We randomly select a time and a node not isolated before the given time to construct the query. This task measures the model's abilities to understand structures within a time period, e.g., the latest links.
- Spatial Task 3: check triadic closure (tclosure). We ask whether the three given nodes form a closed triad in the dynamic graph through true/false questions. We uniformly sample from the sets of closed triads and open triads to construct the positive and negative samples respectively. We also keep a balanced number of positive and negative samples in the dataset.

Similarly, these tasks also require the model to spot the time, from a specific time and time period to the full-time span, and then to recognize what structural patterns or whether the given structural patterns meet the requirements of the queries. Next, we introduce the spatial-temporal tasks that directly require the LLMs to process the spatial-temporal targets.

- Spatial-Temporal Task 1: check temporal path (tpath). In this task, we ask whether the given three ordered nodes form a chronological path. In a dynamic graph G = (V, E), a sequence of nodes [1, 2, . . . , ] construct a chronological path if the timestamps of the edges do not decrease from source node <sup>1</sup> to target node in the path. We randomly select positive and negative samples from the set of chronological paths and non-chronological paths to construct a balanced dataset.
- Spatial-Temporal Task 2: find temporal path (tpath). In this task, we ask the model to find a chronological path starting from a given node in the dynamic graph. We randomly select a node that is a starting node at any chronological path to construct the queries. Note that any valid chronological path starting at the given node is a correct answer.
- Spatial-Temporal Task 3: sort edge by time. In this task, we shuffle the edges and ask the model to sort the edges by time from earliest to latest. In the cases where some edges have the same timestamp, the orders within these edges do not matter for the correct answers.

These tasks require the model to understand the spatial-temporal information at the local or global scale. The targets of the queries include both temporal and spatial information on the dynamic graph. The example prompts and illustrations are shown in Fig. [1.](#page-2-0)

#### 4 EXPERIMENTS

In this section, we conduct experiments to evaluate LLMs' spatialtemporal understanding abilities on dynamic graphs. We conduct fine-grained analyses with various settings from different aspects, including data, prompting methods, models, etc.

#### 4.1 Setups

Random baseline. To verify whether the model can understand dynamic graphs instead of outputting random answers, we adopt a random baseline that uniformly selects one of the possible solutions

<span id="page-4-0"></span>Table 1: An example of prompt construction for the 'when connect' task.

| Prompt             | Example                                                                                                                                                                                                                                                                                                                          |
|--------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| DyG Instruction    | In an undirected dynamic graph, (u, v, t)<br>means that node u and node v are linked<br>with an undirected edge at time t.                                                                                                                                                                                                       |
| Task Instruction   | Your task is to answer when two nodes are<br>first connected in the dynamic graph. Two<br>nodes are connected if there exists a path<br>between them.                                                                                                                                                                            |
| Answer Instruction | Give the answer as an integer number at<br>the last of your response after 'Answer:'                                                                                                                                                                                                                                             |
| Exemplar           | Here is an example: Question: Given an<br>undirected dynamic graph with the edges<br>[(0, 1, 0), (1, 2, 1), (0, 2, 2)]. When are node<br>0 and node 2 first connected? Answer:1                                                                                                                                                  |
| Question           | Question: Given an undirected dynamic<br>graph with the edges [(0, 9, 0), (1, 9, 0), (2,<br>5, 0), (1, 2, 1), (2, 6, 1), (3, 7, 1), (4, 5, 2), (4,<br>7, 2), (7, 8, 2), (0, 1, 3), (1, 6, 3), (5, 6, 3), (0,<br>4, 4), (3, 4, 4), (3, 6, 4), (4, 6, 4), (4, 9, 4), (6,<br>7, 4)]. When are node 2 and node 1 first<br>connected? |
| Answer             | Answer:1                                                                                                                                                                                                                                                                                                                         |

as the answer. The accuracies of the random baseline for the tasks can be calculated by the ratio of the number of correct solutions over the number of possible solutions, which are specifically provided as follows. For the tasks 'when connect' and 'when tclosure', the baseline accuracy is <sup>1</sup> . For the task 'when link', the baseline accuracy is <sup>1</sup> <sup>Í</sup> ( ,) , where ( ,) is the combination number. For the tasks 'neighbor at time' and'neighbor in periods', the baseline accuracy is <sup>1</sup> <sup>Í</sup> ( ,) . For the tasks 'check tclosure' and'check tpath', the baseline accuracies are 1/2, as the answer is either no or yes. For the tasks 'find tpath' and 'check tpath', the baseline accuracies are calculated by enumerating possible solutions and correct solutions for each instance.

Prompting methods. To investigate how different prompting techniques affect the model's abilities, we compare various prompting methods, including zero-shot prompting, few-shot prompting [\[5\]](#page-8-14), chain-of-thought prompting (COT) [\[69\]](#page-9-5) and few-shot prompting with COT. We adopt one example for few-shot prompting, and use one-shot prompting as the default prompting approach. For each problem instance, the prompt is constructed by sequentially concatenating dynamic graph instruction, task instruction, answer instruction, exemplar prompts, and question prompts. An example of the prompt construction is shown in Table [1.](#page-4-0)

Models. We use GPT-3.5-turbo-instruct as the default LLM, and we also include other LLMs like Vicuna-7B, Vicuna-13B, Llama-2- 13B and CodeLlama-2-13B. For all models, we set temperature = 0 for reproducibility. We adopt accuracy as the metric for all tasks.

Data. In default settings, we set = 10, = 0.3, = 5, and ER model for generating dynamic graphs. For each task and setting, we randomly generate one hundred problem instances for evaluation.

We run the experiments three times with different seeds, and report the average performance and their standard deviations.

#### 4.2 Results with data of different statistics

We first compare GPT-3.5 on each task with different graph sizes, where is set to 5, 10 and 20 respectively. From Table [2,](#page-6-0) we have the following observations.

#### Observation 1. LLMs have preliminary spatial-temporal understanding abilities on dynamic graphs.

As shown in Table [2,](#page-6-0) on average, GPT-3.5 has shown significant performance improvement (from +9.8% to +73.0%) over the baseline for all tasks, indicating that LLMs indeed understand the dynamic graph as well as the question in the task, and are able to exploit spatial-temporal information to give correct answers instead of guessing by outputting randomly generated answers. Overall, we can find that LLMs have the ability to recognize time, structures, and spatial-temporal patterns.

#### Observation 2. Most dynamic graph tasks exhibit increasing difficulty for LLMs as the graph size grows.

As shown in Table [2,](#page-6-0) for most tasks, the performance of GPT-3.5 drops as the graph size increases. For example, the performance drops from 97.7% to 17.7% on 'when connect' task, and 42.3% to 2.0% on 'neighbor in periods' task. This phenomenon may be due to two factors: 1) From the task perspective, the solution space is enlarged so that it is harder for any model to obtain the correct solution, e.g., the accuracy of the random baseline also drops significantly on 'sort edge' task. 2) From the model perspective, it is harder for the model to retrieve the useful information inside the data since the input space is enlarged, e.g., on 'when connect' task, the performance drops drastically while the solution space remains the same. This observation shows that it is worthy of exploring handling larger dynamic graph contexts with LLMs.

We then compare GPT-3.5 on each task with different time span and density , where is set to 10, 20, and 30 respectively, and is set to 0.3, 0.5, and 0.7 respectively. From Figure [3,](#page-5-0) we have the following observations.

#### Observation 3. For LLMs, the difficulties of dynamic graph tasks are not sensitive to the time span but sensitive to the graph density.

As shown in Figure [3,](#page-5-0) for most tasks, the model performance is close as the time span increases while the density remains the same. If we keep the time span the same and increase the density , the model performance drops for most tasks. One exception is the task 'find tpath' where the model performance increases as the two factors increase. Another interesting finding from the heatmap is that LLMs are relatively more sensitive with the time span in temporal tasks while the density in spatial tasks, possibly due to the different points of focus for these tasks. It can be also observed in spatial-temporal tasks, where the model performance mainly changes along with the diagonal of the time span and density .

To investigate how the performance of LLMs varies when the task requires additional temporal information other than only structural information, we make comparisons with different time span

<span id="page-5-0"></span>Figure 3: Performance comparisons (ACC%) on the dynamic graph tasks with different density and time span . (Best viewed in color)

<span id="page-5-1"></span>Figure 4: Performance of GPT-3.5 on the 'neighbor at time' task as the time span increases with different network sizes . Note that when = 1, the data degenerates to a static graph, since there is only one timestamp on the graph.

 and graph size on the 'neighbor at time' task. We have the following observation.

#### Observation 4. Temporal information adds additional difficulties to LLMs in comparisons with static graphs.

As shown in Figure [4,](#page-5-1) GPT-3.5 has a drastic performance drop when the time span increases from 1 to 2. The possible reason is that the task is changed from static to dynamic, serving as a more challenging setting, since the model has to capture the additional temporal information. Similar to the results from Figure [3,](#page-5-0) the model performance is not sensitive to the time span when the task is already a dynamic graph problem.

<span id="page-6-0"></span>Table 2: The overall model performance (ACC%) on the dynamic graph tasks. In the data column, 'N' denotes the number of nodes in the dynamic graph. In the model column, 'Random' denotes the random baseline which uniformly outputs one of the possible solutions, and 'Δ' denotes the performance improvement of GPT-3.5 over the random baseline.

| Task   |         |              | Temporal        |                  |                     | Spatial                |                   |                | Spatial-Temporal |              |
|--------|---------|--------------|-----------------|------------------|---------------------|------------------------|-------------------|----------------|------------------|--------------|
| Data   | model   | when<br>link | when<br>connect | when<br>tclosure | neighbor<br>at time | neighbor<br>in periods | check<br>tclosure | check<br>tpath | find<br>tpath    | sort<br>edge |
| N = 5  | GPT-3.5 | 68.0±2.8     | 97.7±0.9        | 52.7±2.4         | 86.0±2.2            | 42.3±1.7               | 69.0±2.2          | 58.7±2.1       | 79.0±4.1         | 78.0±1.4     |
|        | Random  | 3.2          | 20.0            | 20.0             | 3.2                 | 3.2                    | 50.0              | 50.0           | 9.3              | 13.1         |
|        | Δ       | +64.8        | +77.7           | +32.7            | +82.8               | +39.1                  | +19.0             | +8.7           | +69.7            | +64.9        |
| N = 10 | GPT-3.5 | 33.7±2.1     | 77.0±2.9        | 73.0±1.6         | 34.0±1.4            | 15.7±4.2               | 66.7±4.5          | 63.7±2.6       | 78.3±6.0         | 29.3±4.0     |
|        | Random  | 3.2          | 20.0            | 20.0             | 0.1                 | 0.1                    | 50.0              | 50.0           | 6.7              | 0.0          |
|        | Δ       | +30.4        | +57.0           | +53.0            | +33.9               | +15.6                  | +16.7             | +13.7          | +71.6            | +29.3        |
| N = 20 | GPT-3.5 | 40.3±1.7     | 17.7±4.2        | 63.3±0.9         | 17.7±1.7            | 2.0±0.8                | 64.3±7.3          | 57.0±2.2       | 85.0±0.8         | 0.0±0.0      |
|        | Random  | 3.2          | 20.0            | 20.0             | 0.0                 | 0.0                    | 50.0              | 50.0           | 7.3              | 0.0          |
|        | Δ       | +37.1        | -2.3            | +43.3            | +17.7               | +2.0                   | +14.3             | +7.0           | +77.7            | 0.0          |
| Avg.   | GPT-3.5 | 47.3±1.2     | 64.1±0.3        | 63.0±1.0         | 45.9±3.1            | 20.0±0.8               | 66.7±2.9          | 59.8±0.8       | 80.8±0.3         | 35.8±2.0     |
|        | Random  | 3.2          | 20.0            | 20.0             | 1.1                 | 1.1                    | 50.0              | 50.0           | 7.8              | 4.4          |
|        | Δ       | +44.1        | +44.1           | +43.0            | +44.8               | +18.9                  | +16.7             | +9.8           | +73.0            | +31.4        |

<span id="page-6-1"></span>Table 3: Performance comparisons (ACC%) of various prompting methods on the dynamic graph tasks. 'Random' denotes the random baseline which uniformly outputs one of the possible solutions. The best result for each task is in bold.

| Task          |          | Temporal |          |          | Spatial    |          |          | Spatial-Temporal |          |
|---------------|----------|----------|----------|----------|------------|----------|----------|------------------|----------|
| Prompt        | when     | when     | when     | neighbor | neighbor   | check    | check    | find             | sort     |
| Method        | link     | connect  | tclosure | at time  | in periods | tclosure | tpath    | tpath            | edge     |
| zero-shot     | 2.3±0.5  | 73.3±2.1 | 68.0±0.8 | 36.0±4.3 | 4.3±2.1    | 70.7±1.7 | 66.0±5.4 | 56.3±9.0         | 33.7±7.4 |
| one-shot      | 33.7±2.1 | 77.0±2.9 | 73.0±1.6 | 34.0±1.4 | 15.7±4.2   | 66.7±4.5 | 63.7±2.6 | 78.3±6.0         | 29.3±4.0 |
| zero-shot COT | 1.0±0.8  | 58.3±1.2 | 70.0±1.6 | 32.0±0.8 | 4.3±2.6    | 55.0±1.4 | 62.3±2.9 | 58.0±9.1         | 44.7±0.5 |
| one-shot COT  | 10.3±0.5 | 76.0±2.4 | 80.0±1.6 | 27.7±1.9 | 13.0±3.6   | 57.7±2.1 | 57.7±3.4 | 81.3±2.6         | 24.7±2.4 |

#### 4.3 Results with different prompting methods

We then make comparisons with different prompting methods, including zero-shot prompting, one-shot prompting, zero-shot chainof-thoughts, and one-shot chain-of-thoughts. From Tab. [3,](#page-6-1) we have the following observations.

Observation 5. General advanced prompting techniques do not guarantee a performance boost in tackling spatialtemporal information.

As shown in Table [3,](#page-6-1) some advanced prompting methods like zero-shot COT and one-shot COT achieve higher performance than other prompting methods in the tasks 'when tclosure', 'find tpath' and 'sort edge'. Note that these tasks involve more complex dynamic graph concepts or have to tackle a large time span, which shows that the chain-of-thoughts method can, to some extent, activate the model's reasoning ability by thinking step by step on complex tasks. However, no prompting methods consistently achieve the best performance on all tasks, which calls for the need to design special advanced prompting methods to boost LLMs' performance in handling spatial-temporal information on dynamic graphs.

<span id="page-6-2"></span>Figure 5: Performance comparisons (ACC%) of various LLMs on the dynamic graph tasks. 'Random' denotes the random baseline which uniformly outputs one of the possible solutions. (Best viewed in color)

<span id="page-7-0"></span>Table 4: Valid rate (%) of different LLMs. An answer is judged as valid if it meets the requirement of the answer template and can be parsed by the evaluator program.

| Valid Rate      | when<br>link | when<br>connect | when<br>tclosure | neighbor<br>at time | neighbor<br>in periods | sort<br>edge |
|-----------------|--------------|-----------------|------------------|---------------------|------------------------|--------------|
| Vicuna-7B       | 100          | 100             | 100              | 100                 | 99                     | 10           |
| Vicuna-13B      | 92           | 89              | 100              | 93                  | 97                     | 92           |
| Llama-2-13B     | 99           | 97              | 95               | 21                  | 91                     | 74           |
| CodeLlama-2-13B | 100          | 100             | 100              | 100                 | 96                     | 100          |
| GPT-3.5         | 100          | 100             | 100              | 100                 | 100                    | 100          |

<span id="page-7-1"></span>Table 5: Performance comparisons (ACC%) of various prompting methods and dynamic graph generation models on the 'when link' task.

| Generation Model | ER Model | SB Model | FF Model |
|------------------|----------|----------|----------|
| zero-shot        | 2.3±0.5  | 7.7±1.7  | 5.3±2.5  |
| one-shot         | 33.7±2.1 | 46.0±2.9 | 48.0±7.1 |
| zero-shot COT    | 1.0±0.8  | 5.7±3.1  | 2.0±1.6  |
| one-shot COT     | 10.3±0.5 | 15.3±0.9 | 13.0±2.9 |

#### 4.4 Results with different LLMs

We then make comparisons with different LLMs, including GPT-3.5, Llama-2-13B, Vicuna-7B, Vicuna-13B and CodeLlama-2-13B. From Figure [5,](#page-6-2) we have the following observations.

#### Observation 6. LLMs' abilities on dynamic graph tasks are related to the model scale.

As shown in Figure [5,](#page-6-2) smaller LLMs like vicuna-7B and Llama-2- 13B have performance lower than GPT-3.5 for all tasks, and even lower than random baseline for several tasks like 'when connect' and 'check tclosure'. Overall, for these tasks, larger LLMs have better performance.

To further investigate whether the lower performance stems from the incompetence of understanding instructions or performing reasoning, we show the valid rate of the answers given by different LLMs in several tasks. An answer is judged as valid if it meets the requirement of the answer template and can be parsed by the evaluator program. From Table [4,](#page-7-0) we find that 1) smaller models have significantly lower valid rates for some tasks, e.g., 21% of Llama-2-13B in the task 'neighbor at time', demonstrating their limitations in understanding human instructions for dynamic graph tasks. 2) In some tasks, the smaller models have high valid rates, while having significantly lower performance than GPT-3.5, showing their limitations in reasoning for dynamic graph tasks.

#### Observation 7. Training on codes may help LLMs tackle on dynamic graph tasks.

As shown in Figure [5,](#page-6-2) compared with Llama-2-13B, CodeLlama-2-13B shows significantly better results in most tasks. In particular, CodeLlama-2-13B even outperforms GPT-3.5 in the task 'when link'. Note that in comparison with Llama-2-13B, CodeLlama-2- 13B is further pretrained on a large corpus of code data, which shows the potential of improving the performance of LLMs on dynamic graph tasks by training with codes. One possible reason is that the code data covers more implicit knowledge of structures

and sequences, e.g., the control flows of the programs and their comments as explanations, which might be useful for LLMs to understand dynamic graphs.

#### 4.5 Results with different data generators

We make comparisons with various prompting methods and dynamic graph generation models, including Erdős–Rényi (ER) model, Stochastic Block (SB) model, and Forest Fire (FF) model, on the 'when link' task. To keep the number of edges similar, we set the class number as 2, the in-class probability as 0.4, the cross-class probability as 0.2 for SB model, and the forward burning probability as 0.5 for FF model.

#### Observation 8. General prompting methods have consistent performance with different dynamic graph generators in the same task.

As shown in Table [5,](#page-7-1) the 'one-shot' prompt method consistently achieves the best performance with different dynamic graph generation models in the 'when link' task. The results indicate that the evaluation of different prompting methods on dynamic graphs may not be closely related to the dynamic graph generators.

#### 4.6 Exploring advanced dynamic graph prompts

In this section, we aim to explore advanced dynamic graph prompting techniques to improve the reasoning ability of LLMs on dynamic graphs. The chain-of-thoughts prompting is shown as a general advanced prompting technique to activate LLMs' complex reasoning abilities, while it does not effectively improve performance on dynamic graphs as shown in Table [3.](#page-6-1)

To have further developments, we draw inspiration from dynamic graph learning literature where most works tackle spatialtemporal information separately, e.g., to tackle time first and then structures, or to tackle structures first and then time. Intuitively, this thought breaks down the complex spatial-temporal information into two separate dimensions so that the difficulty can be decreased. To this end, we propose Disentangled Spatial-Temporal Thoughts (DST2) to improve LLMs' reasoning abilities on dynamic graphs, that is to instruct LLMs to sequentially think about the nodes or time. Specifically, we design several prompts and add the prompts after the task instruction in the one-shot prompt, which are denoted as 'v1' to 'v4' respectively in Table [6.](#page-8-5)

#### Observation 9. The prompting of instructing LLMs to separately tackle spatial and temporal information significantly improves the performance.

As shown in Table [6,](#page-8-5) the prompt 'v4' achieves the accuracy of 76.7% in the 'when link' task, significantly surpassing the one-shot prompt (33.7%), showing that guiding the LLM to handle time before nodes may help the model improve the spatio-temporal understanding ability on dynamic graphs. For spatial tasks, it seems that it would be better for the LLM to think about spatial information before temporal information ( e.g., the prompt 'v1' achieves 69.3% in the 'check tclosure' task). While our proposed methods provide performance gains in most tasks, there exist some tasks that are not positively affected. Designing specific prompting methods for LLMs on dynamic graphs is still an open research question.

<span id="page-8-5"></span>Table 6: Model performance (ACC%) on the dynamic graph tasks with one-shot prompting method and our proposed DST2 prompting methods (v1 to v4). The best and the second-best results for each task are in bold and underlined respectively.

| Task                                  |              | Temporal        |                  |                     | Spatial                |                   |                | Spatial-Temporal |              |
|---------------------------------------|--------------|-----------------|------------------|---------------------|------------------------|-------------------|----------------|------------------|--------------|
| Prompting methods                     | when<br>link | when<br>connect | when<br>tclosure | neighbor<br>at time | neighbor<br>in periods | check<br>tclosure | check<br>tpath | find<br>tpath    | sort<br>edge |
| one-shot prompt                       | 33.7±2.1     | 77.0±2.9        | 73.0±1.6         | 34.0±1.4            | 15.7±4.2               | 66.7±4.5          | 63.7±2.6       | 78.3±6.0         | 29.3±4.0     |
| v1: Think (about) nodes and then time | 40.0±1.6     | 77.0±4.1        | 74.0±1.4         | 34.0±0.8            | 15.0±4.2               | 69.3±1.7          | 61.0±3.3       | 79.0±7.5         | 30.0±3.6     |
| v2: Think (about) time and then nodes | 37.3±2.6     | 76.7±3.4        | 73.3±0.5         | 31.7±1.9            | 15.7±3.4               | 67.0±2.9          | 61.3±1.9       | 79.0±7.5         | 30.7±3.9     |
| v3: Pick nodes and then time          | 59.3±2.1     | 77.0±2.4        | 68.0±0.8         | 35.0±2.9            | 16.7±4.7               | 65.0±3.7          | 62.3±2.9       | 78.0±5.4         | 30.0±2.9     |
| v4: Pick time and then nodes          | 76.7±1.7     | 76.3±3.9        | 68.7±0.9         | 35.7±2.5            | 15.3±3.3               | 65.3±2.9          | 63.3±2.6       | 78.3±5.8         | 29.3±2.9     |

#### 5 CONCLUSION

In this paper, we propose a novel LLM4DyG benchmark to evaluate LLMs' spatial-temporal understanding capabilities on dynamic graphs, which remains unexplored in literature. The proposed benchmark encompasses nine specially devised tasks, which assess the capabilities of LLMs to handle both temporal and spatial information on dynamic graphs. The evaluation procedure involves a diverse range of LLMs, prompting techniques, data generators, and data statistics. We also propose Disentanlged Spatio-Temporal Thoughts (DST2) as an advanced prompting method to enhance reasoning capabilities by guiding LLMs to think about time and structures separately. Through comprehensive experiments, we provide nine fine-grained observations that would be helpful for understanding LLMs' reasoning abilities on dynamic graphs. We hope that future work can be developed based on our proposed benchmark and observations.

#### ACKNOWLEDGMENTS

This work is supported by the National Key Research and Development Program of China No. 2023YFF1205001, National Natural Science Foundation of China (No. 62222209, 62250008, 62102222, 62206149), Beijing Key Lab of Networked Multimedia and Beijing National Research Center for Information Science and Technology under Grant No. BNR2023RC01003, BNR2023TD03006.

#### REFERENCES

- <span id="page-8-0"></span>[1] Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katherine Millican, Malcolm Reynolds, et al. 2022. Flamingo: a visual language model for few-shot learning. Advances in Neural Information Processing Systems 35 (2022), 23716–23736.
- <span id="page-8-22"></span>[2] Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, Xiaodong Deng, Yang Fan, Wenbin Ge, Yu Han, Fei Huang, et al. 2023. Qwen technical report. arXiv preprint arXiv:2309.16609 (2023).
- <span id="page-8-16"></span>[3] Yoshua Bengio, Aaron Courville, and Pascal Vincent. 2013. Representation learning: A review and new perspectives. IEEE transactions on pattern analysis and machine intelligence 35, 8 (2013), 1798–1828.
- <span id="page-8-20"></span>[4] Maciej Besta, Nils Blach, Ales Kubicek, Robert Gerstenberger, Michal Podstawski, Lukas Gianinazzi, Joanna Gajda, Tomasz Lehmann, Hubert Niewiadomski, Piotr Nyczyk, et al. 2024. Graph of thoughts: Solving elaborate problems with large language models. In AAAI, Vol. 38. 17682–17690.
- <span id="page-8-14"></span>[5] Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel Ziegler, Jeffrey Wu, Clemens Winter, Chris Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, and Dario Amodei. 2020. Language Models are Few-Shot Learners. In Advances in Neural Information Processing Systems. 1877–1901.

- <span id="page-8-9"></span>[6] Lei Cai, Zhengzhang Chen, Chen Luo, Jiaping Gui, Jingchao Ni, Ding Li, and Haifeng Chen. 2021. Structural temporal graph neural networks for anomaly detection in dynamic graphs. In Proceedings of the 30th ACM international conference on Information & Knowledge Management. 3747–3756.
- <span id="page-8-7"></span>[7] Ching Chang, Wen-Chih Peng, and Tien-Fu Chen. 2023. LLM4TS: Two-Stage Fine-Tuning for Time-Series Forecasting with Pre-Trained LLMs. arXiv preprint arXiv:2308.08469 (2023).
- <span id="page-8-11"></span>[8] Chao Chen, Haoyu Geng, Nianzu Yang, Xiaokang Yang, and Junchi Yan. 2023. EasyDGL: Encode, Train and Interpret for Continuous-time Dynamic Graph Learning. arXiv preprint arXiv:2303.12341 (2023).
- <span id="page-8-19"></span>[9] Hong Chen, Yudong Chen, Xin Wang, Ruobing Xie, Rui Wang, Feng Xia, and Wenwu Zhu. 2021. Curriculum Disentangled Recommendation with Noisy Multifeedback. NeurIPS 34 (2021), 26924–26936.
- <span id="page-8-17"></span>[10] Hong Chen, Xin Wang, Yipeng Zhang, Yuwei Zhou, Zeyang Zhang, Siao Tang, and Wenwu Zhu. 2024. DisenStudio: Customized Multi-subject Text-to-Video Generation with Disentangled Spatial Control. arXiv[:2405.12796](https://arxiv.org/abs/2405.12796) [cs.CV]
- [11] Hong Chen, Yipeng Zhang, Simin Wu, Xin Wang, Xuguang Duan, Yuwei Zhou, and Wenwu Zhu. 2023. Disenbooth: Identity-preserving disentangled tuning for subject-driven text-to-image generation. In The Twelfth International Conference on Learning Representations.
- <span id="page-8-18"></span>[12] Xi Chen, Yan Duan, Rein Houthooft, John Schulman, Ilya Sutskever, and Pieter Abbeel. 2016. Infogan: Interpretable representation learning by information maximizing generative adversarial nets. NeurIPS 29 (2016).
- <span id="page-8-2"></span>[13] Zhikai Chen, Haitao Mao, Hang Li, Wei Jin, Hongzhi Wen, Xiaochi Wei, Shuaiqiang Wang, Dawei Yin, Wenqi Fan, Hui Liu, and Jiliang Tang. 2023. Exploring the Potential of Large Language Models (LLMs) in Learning on Graphs. arXiv preprint arXiv:2307.03393 (2023).
- <span id="page-8-4"></span>[14] Wei-Lin Chiang, Zhuohan Li, Zi Lin, Ying Sheng, Zhanghao Wu, Hao Zhang, Lianmin Zheng, Siyuan Zhuang, Yonghao Zhuang, Joseph E. Gonzalez, Ion Stoica, and Eric P. Xing. 2023. Vicuna: An Open-Source Chatbot Impressing GPT-4 with 90%\* ChatGPT Quality.<https://lmsys.org/blog/2023-03-30-vicuna/>
- <span id="page-8-13"></span>[15] Weilin Cong, Yanhong Wu, Yuandong Tian, Mengting Gu, Yinglong Xia, Mehrdad Mahdavi, and Chun-cheng Jason Chen. 2021. Dynamic Graph Representation Learning via Graph Transformer Networks. arXiv preprint (2021).
- <span id="page-8-10"></span>[16] Songgaojun Deng, Huzefa Rangwala, and Yue Ning. 2020. Dynamic knowledge graph based multi-event forecasting. In Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. 1585–1595.
- <span id="page-8-23"></span>[17] Zhengxiao Du, Yujie Qian, Xiao Liu, Ming Ding, Jiezhong Qiu, Zhilin Yang, and Jie Tang. 2022. GLM: General Language Model Pretraining with Autoregressive Blank Infilling. In Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers). 320–335.
- <span id="page-8-3"></span>[18] Paul Erdős, Alfréd Rényi, et al. 1960. On the evolution of random graphs. Publ. math. inst. hung. acad. sci 5, 1 (1960), 17–60.
- <span id="page-8-15"></span>[19] Bahare Fatemi, Jonathan Halcrow, and Bryan Perozzi. 2024. Talk like a graph: Encoding graphs for large language models. ICLR (2024).
- <span id="page-8-8"></span>[20] Wei Feng, Xin Wang, Hong Chen, Zeyang Zhang, Zihan Song, Yuwei Zhou, and Wenwu Zhu. 2023. LLM4VG: Large Language Models Evaluation for Video Grounding. arXiv preprint arXiv:2312.14206 (2023).
- <span id="page-8-21"></span>[21] Chaoyu Guan, Ziwei Zhang, Haoyang Li, Heng Chang, Zeyang Zhang, Yijian Qin, Jiyan Jiang, Xin Wang, and Wenwu Zhu. 2021. AutoGL: A Library for Automated Graph Learning. In ICLR 2021 Workshop GTRL.
- <span id="page-8-1"></span>[22] Jiayan Guo, Lun Du, and Hengyu Liu. 2023. GPT4Graph: Can Large Language Models Understand Graph Structured Data? An Empirical Evaluation and Benchmarking. arXiv preprint arXiv:2305.15066 (2023).
- <span id="page-8-12"></span>[23] Ehsan Hajiramezanali, Arman Hasanzadeh, Krishna Narayanan, Nick Duffield, Mingyuan Zhou, and Xiaoning Qian. 2019. Variational graph recurrent neural networks. Advances in neural information processing systems 32 (2019).
- <span id="page-8-6"></span>[24] Xiaoxin He, Xavier Bresson, Thomas Laurent, and Bryan Hooi. 2023. Explanations as Features: LLM-Based Features for Text-Attributed Graphs. arXiv preprint

- arXiv:2305.19523 (2023).
- <span id="page-9-3"></span>[25] Paul W Holland, Kathryn Blackmond Laskey, and Samuel Leinhardt. 1983. Stochastic blockmodels: First steps. Social networks 5, 2 (1983), 109–137.
- <span id="page-9-30"></span>[26] Jun-Ting Hsieh, Bingbin Liu, De-An Huang, Li F Fei-Fei, and Juan Carlos Niebles. 2018. Learning to decompose and disentangle representations for video prediction. Advances in neural information processing systems 31 (2018).
- <span id="page-9-47"></span>[27] Albert Q Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, et al. 2023. Mistral 7B. arXiv preprint arXiv:2310.06825 (2023).
- <span id="page-9-10"></span>[28] Jinhao Jiang, Kun Zhou, Zican Dong, Keming Ye, Wayne Xin Zhao, and Ji-Rong Wen. 2023. Structgpt: A general framework for large language model to reason over structured data. arXiv preprint arXiv:2305.09645 (2023).
- <span id="page-9-8"></span>[29] Bowen Jin, Gang Liu, Chi Han, Meng Jiang, Heng Ji, and Jiawei Han. 2023. Large language models on graphs: A comprehensive survey. arXiv preprint arXiv:2312.02783 (2023).
- <span id="page-9-42"></span>[30] Takeshi Kojima et al. 2022. Large Language Models are Zero-Shot Reasoners. arXiv preprint arXiv:2205.11916 (2022).
- <span id="page-9-4"></span>[31] Jure Leskovec, Jon Kleinberg, and Christos Faloutsos. 2007. Graph evolution: Densification and shrinking diameters. ACM transactions on Knowledge Discovery from Data (TKDD) 1, 1 (2007), 2–es.
- <span id="page-9-15"></span>[32] Haoyang Li, Peng Cui, Chengxi Zang, Tianyang Zhang, Wenwu Zhu, and Yishi Lin. 2019. Fates of Microscopic Social Ecosystems: Keep Alive or Dead?. In Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. 668–676.
- <span id="page-9-33"></span>[33] Haoyang Li, Xin Wang, Zeyang Zhang, Haibo Chen, Ziwei Zhang, and Wenwu Zhu. 2024. Disentangled Graph Self-supervised Learning for Out-of-Distribution Generalization. In International conference on machine learning. PMLR.
- [34] Haoyang Li, Xin Wang, Ziwei Zhang, Jianxin Ma, Peng Cui, and Wenwu Zhu. 2021. Intention-aware sequential recommendation with structured intent transition. IEEE Transactions on Knowledge and Data Engineering (2021).
- [35] Haoyang Li, Xin Wang, Ziwei Zhang, Zehuan Yuan, Hang Li, and Wenwu Zhu. 2021. Disentangled contrastive learning on graphs. Advances in Neural Information Processing Systems 34 (2021), 21872–21884.
- <span id="page-9-34"></span>[36] Haoyang Li, Ziwei Zhang, Xin Wang, and Wenwu Zhu. 2022. Disentangled Graph Contrastive Learning With Independence Promotion. IEEE Transactions on Knowledge and Data Engineering (2022).
- <span id="page-9-12"></span>[37] Peiwen Li, Xin Wang, Zeyang Zhang, Yuan Meng, Fang Shen, Yue Li, Jialong Wang, Yang Li, and Wenweu Zhu. 2024. LLM-Enhanced Causal Discovery in Temporal Domain from Interventional Data. arXiv:2404.14786 (2024).
- <span id="page-9-44"></span>[38] Peiwen Li, Xin Wang, Zeyang Zhang, Yijian Qin, Ziwei Zhang, Jialong Wang, Yang Li, and Wenwu Zhu. 2024. Causal-Aware Graph Neural Architecture Search under Distribution Shifts. arXiv[:2405.16489](https://arxiv.org/abs/2405.16489) [cs.LG]
- <span id="page-9-9"></span>[39] Yuhan Li, Zhixun Li, Peisong Wang, Jia Li, Xiangguo Sun, Hong Cheng, and Jeffrey Xu Yu. 2023. A survey of graph meets large language model: Progress and future directions. arXiv preprint arXiv:2311.12399 (2023).
- <span id="page-9-35"></span>[40] Yanbei Liu, Xiao Wang, Shu Wu, and Zhitao Xiao. 2020. Independence promoted graph disentangled networks. In AAAI, Vol. 34. 4916–4923.
- <span id="page-9-14"></span>[41] Hanjia Lyu, Song Jiang, Hanqing Zeng, Yinglong Xia, and Jiebo Luo. 2023. LLM-Rec: Personalized Recommendation via Prompting Large Language Models. arXiv preprint arXiv:2307.15780 (2023).
- <span id="page-9-36"></span>[42] Jianxin Ma, Peng Cui, Kun Kuang, Xin Wang, and Wenwu Zhu. 2019. Disentangled graph convolutional networks. In ICML. PMLR, 4212–4221.
- <span id="page-9-31"></span>[43] Liqian Ma, Qianru Sun, Stamatios Georgoulis, Luc Van Gool, Bernt Schiele, and Mario Fritz. 2018. Disentangled person image generation. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 99–108.
- <span id="page-9-40"></span>[44] Jane Pan. 2023. What in-context learning "learns" in-context: Disentangling task recognition and task learning. Ph. D. Dissertation. Princeton University.
- <span id="page-9-45"></span>[45] Yijian Qin, Xin Wang, Zeyang Zhang, and Wenwu Zhu. 2021. Graph differentiable architecture search with structure learning. In NeurIPS.
- <span id="page-9-41"></span>[46] Yijian Qin, Xin Wang, Ziwei Zhang, and Wenwu Zhu. 2023. Disentangled representation learning with large language models for text-attributed graphs. arXiv preprint arXiv:2310.18152 (2023).
- <span id="page-9-46"></span>[47] Yijian Qin, Ziwei Zhang, Xin Wang, Zeyang Zhang, and Wenwu Zhu. 2022. NAS-Bench-Graph: Benchmarking Graph Neural Architecture Search. In Advances in Neural Information Processing Systems.
- <span id="page-9-23"></span>[48] Emanuele Rossi, Ben Chamberlain, Fabrizio Frasca, Davide Eynard, Federico Monti, and Michael Bronstein. 2020. Temporal graph networks for deep learning on dynamic graphs. arXiv preprint arXiv:2006.10637 (2020).
- <span id="page-9-7"></span>[49] Baptiste Rozière, Jonas Gehring, Fabian Gloeckle, Sten Sootla, Itai Gat, Xiaoqing Ellen Tan, Yossi Adi, Jingyu Liu, Tal Remez, Jérémy Rapin, Artyom Kozhevnikov, Ivan Evtimov, Joanna Bitton, Manish Bhatt, Cristian Canton Ferrer, Aaron Grattafiori, Wenhan Xiong, Alexandre Défossez, Jade Copet, Faisal Azhar, Hugo Touvron, Louis Martin, Nicolas Usunier, Thomas Scialom, and Gabriel Synnaeve. 2023. Code Llama: Open Foundation Models for Code. arXiv[:2308.12950](https://arxiv.org/abs/2308.12950) [cs.CL]
- <span id="page-9-19"></span>[50] Aravind Sankar, Yanhong Wu, Liang Gou, Wei Zhang, and Hao Yang. 2020. Dysat: Deep neural representation learning on dynamic graphs via self-attention

- networks. In Proceedings of the 13th International Conference on Web Search and Data Mining. 519–527.
- <span id="page-9-28"></span>[51] Matthias Schäfer, Martin Strohmeier, Vincent Lenders, Ivan Martinovic, and Matthias Wilhelm. 2014. Bringing up OpenSky: A large-scale ADS-B sensor network for research. In IPSN-14 Proceedings of the 13th International Symposium on Information Processing in Sensor Networks. IEEE, 83–94.
- <span id="page-9-20"></span>[52] Youngjoo Seo, Michaël Defferrard, Pierre Vandergheynst, and Xavier Bresson. 2018. Structured sequence modeling with graph convolutional recurrent networks. In International Conference on Neural Information Processing.
- <span id="page-9-26"></span>[53] Jitesh Shetty and Jafar Adibi. 2004. The Enron email dataset database schema and brief statistical report. Information sciences institute technical report, University of Southern California 4, 1 (2004), 120–128.
- <span id="page-9-18"></span>[54] Joakim Skarding, Bogdan Gabrys, and Katarzyna Musial. 2021. Foundations and Modeling of Dynamic Networks Using Dynamic Graph Neural Networks: A Survey. IEEE Access 9 (2021), 79143–79168.
- <span id="page-9-13"></span>[55] Chenxi Sun, Yaliang Li, Hongyan Li, and Shenda Hong. 2023. TEST: Text Prototype Aligned Embedding to Activate LLM's Ability for Time Series. arXiv preprint arXiv:2308.08241 (2023).
- <span id="page-9-21"></span>[56] Li Sun, Zhongbao Zhang, Jiawei Zhang, Feiyang Wang, Hao Peng, Sen Su, and Philip S Yu. 2021. Hyperbolic variational graph neural network for modeling dynamic graphs. In AAAI, Vol. 35. 4375–4383.
- <span id="page-9-27"></span>[57] Jie Tang, Jing Zhang, Limin Yao, Juanzi Li, Li Zhang, and Zhong Su. 2008. Arnet-Miner: Extraction and Mining of Academic Social Networks. In KDD'08. 990–998.
- <span id="page-9-0"></span>[58] Arun James Thirunavukarasu, Darren Shu Jeng Ting, Kabilan Elangovan, Laura Gutierrez, Ting Fang Tan, and Daniel Shu Wei Ting. 2023. Large language models in medicine. Nature medicine 29, 8 (2023), 1930–1940.
- <span id="page-9-6"></span>[59] Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, et al. 2023. Llama: Open and efficient foundation language models. arXiv preprint arXiv:2302.13971 (2023).
- <span id="page-9-2"></span>[60] Heng Wang, Shangbin Feng, Tianxing He, Zhaoxuan Tan, Xiaochuang Han, and Yulia Tsvetkov. 2023. Can Language Models Solve Graph Problems in Natural Language? arXiv preprint arXiv:2305.10037 (2023).
- <span id="page-9-1"></span>[61] Lei Wang, Chen Ma, Xueyang Feng, Zeyu Zhang, Hao Yang, Jingsen Zhang, Zhiyuan Chen, Jiakai Tang, Xu Chen, Yankai Lin, et al. 2023. A survey on large language model based autonomous agents. arXiv preprint arXiv:2308.11432 (2023).
- <span id="page-9-43"></span>[62] Xuezhi Wang et al. 2022. Self-Consistency Improves Chain of Thought Reasoning in Language Models. arXiv preprint arXiv:2203.11171 (2022).
- <span id="page-9-29"></span>[63] Xin Wang, Hong Chen, Si'ao Tang, Zihao Wu, and Wenwu Zhu. 2023. Disentangled Representation Learning. arXiv[:2211.11695](https://arxiv.org/abs/2211.11695) [cs.LG]
- <span id="page-9-37"></span>[64] Xin Wang, Hong Chen, Yuwei Zhou, Jianxin Ma, and Wenwu Zhu. 2022. Disentangled Representation Learning for Recommendation. IEEE Transactions on Pattern Analysis and Machine Intelligence (2022).
- <span id="page-9-38"></span>[65] Xin Wang, Zirui Pan, Yuwei Zhou, Hong Chen, Chendi Ge, and Wenwu Zhu. 2023. Curriculum co-disentangled representation learning across multiple environments for social recommendation. In International Conference on Machine Learning. PMLR, 36174–36192.
- <span id="page-9-32"></span>[66] Xin Wang, Zihao Wu, Hong Chen, Xiaohan Lan, and Wenwu Zhu. 2023. Mixup-Augmented Temporally Debiased Video Grounding with Content-Location Disentanglement. (2023).
- <span id="page-9-24"></span>[67] Yanbang Wang, Yen-Yu Chang, Yunyu Liu, Jure Leskovec, and Pan Li. 2021. Inductive representation learning in temporal networks via causal anonymous walks. arXiv preprint arXiv:2101.05974 (2021).
- <span id="page-9-16"></span>[68] Yanbang Wang, Pan Li, Chongyang Bai, and Jure Leskovec. 2021. TEDIC: Neural modeling of behavioral patterns in dynamic social interaction networks. In Proceedings of the Web Conference 2021. 693–705.
- <span id="page-9-5"></span>[69] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. 2022. Chain-of-thought prompting elicits reasoning in large language models. NeurIPS 35 (2022), 24824–24837.
- <span id="page-9-17"></span>[70] Jiapeng Wu, Meng Cao, Jackie Chi Kit Cheung, and William L Hamilton. 2020. Temp: Temporal message passing for temporal knowledge graph completion. arXiv preprint arXiv:2010.03526 (2020).
- <span id="page-9-25"></span>[71] Da Xu, Chuanwei Ruan, Evren Korpeoglu, Sushant Kumar, and Kannan Achan. 2020. Inductive representation learning on temporal graphs. arXiv preprint arXiv:2002.07962 (2020).
- <span id="page-9-48"></span>[72] Aiyuan Yang, Bin Xiao, Bingning Wang, Borong Zhang, Ce Bian, Chao Yin, Chenxu Lv, Da Pan, Dian Wang, Dong Yan, et al. 2023. Baichuan 2: Open largescale language models. arXiv preprint arXiv:2309.10305 (2023).
- <span id="page-9-22"></span>[73] Menglin Yang, Min Zhou, Marcus Kalander, Zengfeng Huang, and Irwin King. 2021. Discrete-time Temporal Network Embedding via Implicit Hierarchical Learning in Hyperbolic Space. In Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery & Data Mining. 1975–1985.
- <span id="page-9-39"></span>[74] Yiding Yang, Zunlei Feng, Mingli Song, and Xinchao Wang. 2020. Factorizable graph convolutional networks. Advances in Neural Information Processing Systems 33 (2020), 20286–20296.
- <span id="page-9-11"></span>[75] Yang Yao, Xin Wang, Zeyang Zhang, Yijian Qin, Ziwei Zhang, Xu Chu, Yuekui Yang, Wenwu Zhu, and Hong Mei. 2024. Exploring the Potential of Large Language Models in Graph Generation. arXiv preprint arXiv:2403.14358 (2024).

- <span id="page-10-0"></span>[76] Ruosong Ye, Caiqi Zhang, Runhui Wang, Shuyuan Xu, and Yongfeng Zhang. 2023. Natural Language is All a Graph Needs. arXiv preprint arXiv:2308.07134 (2023).
- <span id="page-10-5"></span>[77] Hong Chen Jiapei Fan Weigao Wen Hui Xue Hong Mei Wenwu Zhu Yipeng Zhang, Xin Wang. 2024. Large Language Model With Curriculum Reasoning for Visual Concept Recognition. In ACM SIGKDD.
- <span id="page-10-6"></span>[78] Jiaxuan You, Yichen Wang, Aditya Pal, Pong Eksombatchai, Chuck Rosenburg, and Jure Leskovec. 2019. Hierarchical temporal convolutional networks for dynamic recommender systems. In The world wide web conference. 2236–2246.
- <span id="page-10-4"></span>[79] Xinli Yu, Zheng Chen, Yuan Ling, Shujing Dong, Zongyi Liu, and Yanbin Lu. 2023. Temporal Data Meets LLM–Explainable Financial Time Series Forecasting. arXiv preprint arXiv:2306.11025 (2023).
- <span id="page-10-3"></span>[80] Jiawei Zhang. 2023. Graph-ToolFormer: To Empower LLMs with Graph Reasoning Ability via Prompt Augmented by ChatGPT. arXiv:2304.11116 (2023).
- <span id="page-10-1"></span>[81] Ziwei Zhang, Haoyang Li, Zeyang Zhang, Yijian Qin, Xin Wang, and Wenwu Zhu. 2023. Graph meets llms: Towards large graph models. In NeurIPS 2023 Workshop: New Frontiers in Graph Learning.
- <span id="page-10-2"></span>[82] Ziwei Zhang, Haoyang Li, Zeyang Zhang, Yijian Qin, Xin Wang, and Wenwu Zhu. 2023. Large Graph Models: A Perspective. Advances in Neural Information Processing Systems GLFrontiers Workshop (2023).
- <span id="page-10-9"></span>[83] Zeyang Zhang, Xingwang Li, Fei Teng, Ning Lin, Xueling Zhu, Xin Wang, and Wenwu Zhu. 2023. Out-of-Distribution Generalized Dynamic Graph Neural Network for Human Albumin Prediction. In IEEE International Conference on Medical Artificial Intelligence.
- <span id="page-10-15"></span>[84] Zeyang Zhang, Xin Wang, Yijian Qin, Hong Chen, Ziwei Zhang, Xu Chu, and Wenwu Zhu. 2024. Disentangled Continual Graph Neural Architecture Search with Invariant Modularization. In International Conference on Machine Learning.
- <span id="page-10-10"></span>[85] Zeyang Zhang, Xin Wang, Ziwei Zhang, Haoyang Li, Zhou Qin, and Wenwu Zhu. 2022. Dynamic graph neural networks under spatio-temporal distribution shift. In NeurIPS.
- [86] Zeyang Zhang, Xin Wang, Ziwei Zhang, Haoyang Li, and Wenwu Zhu. 2023. Outof-Distribution Generalized Dynamic Graph Neural Network with Disentangled Intervention and Invariance Promotion. arXiv preprint arXiv:2311.14255 (2023).
- <span id="page-10-11"></span>[87] Zeyang Zhang, Xin Wang, Ziwei Zhang, Zhou Qin, Weigao Wen, Hui Xue, Haoyang Li, and Wenwu Zhu. 2023. Spectral Invariant Learning for Dynamic Graphs under Distribution Shifts. In NeurIPS.
- <span id="page-10-16"></span>[88] Zeyang Zhang, Xin Wang, Ziwei Zhang, Guangyao Shen, Shiqi Shen, and Wenwu Zhu. 2023. Unsupervised Graph Neural Architecture Search with Disentangled Self-supervision. In Advances in Neural Information Processing Systems.
- <span id="page-10-19"></span>[89] Zhuosheng Zhang, Aston Zhang, Mu Li, and Alex Smola. 2022. Automatic chain of thought prompting in large language models. arXiv:2210.03493 (2022).
- <span id="page-10-17"></span>[90] Zhuosheng Zhang, Aston Zhang, Mu Li, Hai Zhao, George Karypis, and Alex Smola. 2023. Multimodal chain-of-thought reasoning in language models. arXiv preprint arXiv:2302.00923 (2023).
- <span id="page-10-7"></span>[91] Zeyang Zhang, Ziwei Zhang, Xin Wang, Yijian Qin, Zhou Qin, and Wenwu Zhu. 2023. Dynamic Heterogeneous Graph Attention Neural Architecture Search. In Thirty-Seventh AAAI Conference on Artificial Intelligence.
- <span id="page-10-20"></span>[92] Zeyang Zhang, Ziwei Zhang, Xin Wang, and Wenwu Zhu. 2022. Learning to Solve Travelling Salesman Problem with Hardness-adaptive Curriculum. arXiv preprint arXiv:2204.03236 (2022).
- <span id="page-10-18"></span>[93] Denny Zhou et al. 2023. Teaching Small Language Models to Reason. arXiv preprint arXiv:2301.09208 (2023).
- <span id="page-10-12"></span>[94] Lekui Zhou, Yang Yang, Xiang Ren, Fei Wu, and Yueting Zhuang. 2018. Dynamic network embedding by modeling triadic closure process. In Proceedings of the AAAI conference on artificial intelligence, Vol. 32.
- <span id="page-10-8"></span>[95] Yuecai Zhu, Fuyuan Lyu, Chengming Hu, Xi Chen, and Xue Liu. 2022. Learnable Encoder-Decoder Architecture for Dynamic Graph: A Survey. arXiv preprint arXiv:2203.10480 (2022).

### A ADDITIONAL EXPERIMENTS

Results of spatial tasks on real-world datasets. We add experiments on three larger-scale real-world datasets. The details are as follows:

- Enron [\[53\]](#page-9-26), an email correspondence dataset containing emails exchanged among employees of the ENRON energy company with 50K edges.
- DBLP [\[57\]](#page-9-27), an academic networks dataset containing citations between papers with 100K edges. Each node is the paper published at year , and each edge denotes the citation between the two paper.
- Flights [\[51\]](#page-9-28), a dynamic flight network illustrating the development of the air traffic during the COVID-19 pandemic with 2M edges. This dataset encompasses all flights documented by the

Table 7: Task instructions in DyG prompts.

<span id="page-10-14"></span>

| Task       | Task Instruction                                         |
|------------|----------------------------------------------------------|
| when link  | Your task is to answer when two nodes are linked         |
|            | in the dynamic graph.                                    |
| when       | Your task is to answer when two nodes are first          |
| connect    | connected in the dynamic graph. Two nodes are            |
|            | connected if there exists a path between them.           |
| when       | Your task is to answer when the three nodes in the       |
| tclosure   | dynamic graph first close the triad. Two nodes with      |
|            | a common neighbor is said to have a triadic closure,     |
|            | if they are linked since some time so that the three     |
|            | nodes have linked with each other to form a triad.       |
| neighbor   | Your task is to answer what nodes are linked with        |
| at time    | a given node at a given time in the dynamic graph.       |
| neighbor   | Your task is to answer what nodes are linked with        |
| in periods | one node only after some time in the dynamic graph       |
| check      | Your task is to answer whether three nodes in the        |
| tclosure   | dynamic graph formed a closed triad. A closed triad      |
|            | is composed of three nodes which have linked with        |
|            | each other some time.                                    |
| check      | Your task is to answer whether a path is chronologi      |
| tpath      | cal in the dynamic graph. The time of the edges in a     |
|            | chronological path from source node to target node       |
|            | must not decrease, e.g., [2, 3, 5] is a chronological    |
|            | path in the dynamic graph [(2, 3, 0), (3, 5, 1)]         |
| find tpath | Your task is to find a chronological path in the dy      |
|            | namic graph. The time of the edges in a chronolog        |
|            | ical path from source node to target node must not       |
|            | decrease, e.g., [2, 3, 5] is a chronological path in the |
|            | dynamic graph [(2, 3, 0), (3, 5, 1)]                     |
| sort edge  | Your task is to sort the edges in the dynamic graph      |
|            | by time from earlest to latest.                          |

<span id="page-10-13"></span>Table 8: Results (ACC) on real-world datasets in the spatial task 'neighbors at time'.

| Datasets  | Enron | DBLP | Flights |
|-----------|-------|------|---------|
| NLGraph   | 0.19  | 0.33 | 0.42    |
| GPT4Graph | 0.30  | 0.35 | 0.47    |
| Ours      | 0.45  | 0.43 | 0.47    |
|           |       |      |         |

2500 members of the OpenSky network since January 1st, 2020. The nodes represent airports and there is an edge between two nodes at time , if on day there is a flight between two airports.

We compare the performance (ACC) of static baseline methods NLGraph [\[60\]](#page-9-2), GPT4Graph [\[22\]](#page-8-1) in the spatial task 'neighbors at time'. As shown in Table [8,](#page-10-13) our method has a significant performance over the baselines on larger-scale real-world dynamic graphs, which can be credited to our consideration of temporal information on dynamic graphs. Though we focus on evaluating LLMs' spatial-temporal understanding abilities on dynamic graphs, the proposed method out-performs the recent baselines for static graphs in real-world datasets.

<span id="page-11-1"></span><span id="page-11-0"></span>Table 9: Comparisons (ACC) on several spatial tasks.

| Task      | neighbor at time | neighbor in periods |
|-----------|------------------|---------------------|
| NLGraph   | 0.18             | 0.06                |
| GPT4Graph | 0.22             | 0.12                |
| Ours      | 0.34             | 0.16                |

<span id="page-11-2"></span>Table 10: Comparisons on link prediction tasks.

| Dataset   | Enron |        | DBLP |        |
|-----------|-------|--------|------|--------|
| Metric    | F1    | Recall | F1   | Recall |
| NLGraph   | 0.11  | 0.12   | 0.26 | 0.29   |
| GPT4Graph | 0.17  | 0.22   | 0.27 | 0.35   |
| Ours      | 0.29  | 0.60   | 0.33 | 0.74   |

<span id="page-11-3"></span>Table 11: Comparisons (ACC) with different time formatting types on several tasks.

| Time types | when tclosure | check tclosure |
|------------|---------------|----------------|
| Original   | 0.59          | 0.56           |
| UNIX       | 0.35          | 0.53           |
| Date       | 0.47          | 0.57           |

<span id="page-11-4"></span>Table 12: Comparisons (ACC) with different node formatting types on several tasks.

| Node name types | when tclosure | check tclosure |
|-----------------|---------------|----------------|
| Original        | 0.59          | 0.56           |
| Random indexes  | 0.62          | 0.55           |
| People names    | 0.68          | 0.62           |

Comparisons of static baselines on spatial tasks. We compare the static baselines [\[22,](#page-8-1) [60\]](#page-9-2) on spatial tasks. As shown in Table [9,](#page-11-1) our method out-performs the recent static baselines, showing the effectiveness of our method for tackling problems on dynamic graphs.

Links prediction tasks on real-world datasets. we add experiments for link prediction tasks to further compare the baselines [\[22,](#page-8-1) [60\]](#page-9-2) for predictive tasks. As shown in Table [10,](#page-11-2) our method out-performs static baselines NLGraph and GPT4Graph with a large margin, demonstrating the effectiveness of handling spatial-temporal information on dynamic graphs.

Effects of time formatting types. We add experiments with different types of timestamps, including original, UNIX timestamp, Date, using Codellama2-13B and two tasks. The results are shown in the table [11.](#page-11-3) The original timestamp is an integer ranging from 1 to , where T is the time span. The UNIX timestamp ranges from 2010-01-01 00:00:00 to 2020-01-01 00:00:00. The date is formatted as '%Year%Month%Day', e.g., '20200101'. The results show that using UNIX timestamp or date for time formatting reduces the performance, which may be due to the increased complexity for LLMs to infer the ordering between time.

Effects of node formatting types. We add experiments with different types of node names, including original, random indexes, people names, using Codellama2-13B and two tasks. The results are shown in the table [12.](#page-11-4) The original node formatting uses integers ranging from 0 to to represent the nodes, where refers to the number of nodes, while the random indexes adopt integers ranging from 0 to 1e8. For the formatting of people names, several names are adopted to represent nodes, e.g., 'Aiden', 'Priya', 'Dmitri'. One interesting phenomenon is that using names to represent nodes may improve the performance, which may be due to that LLMs may be more familiar with names than integers. The results are consistent with previous literature[\[19\]](#page-8-15).

#### B IMPLEMENTATION DETAILS

Task prompts. For each problem instance, the prompt is constructed by a unified template including DyG instructions describing a dynamic graph, task instructions describing the task, answer instructions describing the answer template, examplars (in few-shot learning) and questions. An example is illustrated in Table [1](#page-4-0) and we provide the task instruction for each task in Table [7.](#page-10-14)

#### C ADDITIONAL RELATED WORKS

Disentangled Representation Learning. Disentangled representation learning seeks to identify and clarify the distinct latent factors underlying observable data, with each factor represented as a unique vector [\[3,](#page-8-16) [63\]](#page-9-29). These factors are crucial for unraveling the intrinsic processes shaping data formation and for generating robust representations for subsequent applications. This approach has demonstrated its utility in various fields, including computer vision [\[10–](#page-8-17)[12,](#page-8-18) [26,](#page-9-30) [43,](#page-9-31) [66\]](#page-9-32), and graph representation learning [\[9,](#page-8-19) [33–](#page-9-33) [36,](#page-9-34) [40,](#page-9-35) [42,](#page-9-36) [64,](#page-9-37) [65,](#page-9-38) [74,](#page-9-39) [84,](#page-10-15) [88\]](#page-10-16). Pan [\[44\]](#page-9-40) explores and evaluate the in-context learning in large language models by disentangling the effects of task recognition and task learning. Qin et al. [\[46\]](#page-9-41) integrates tailored disentangled graph neural network layers to capture complex structural relationships within text for better performance and interpretability. In this paper, we focus on studying the spatialtemporal understanding abilities of LLMs on dynamic graphs, and explore a disentangled prompt to improve performance via letting the model think of spatial and temporal dimensions separately.

Chain-of-Thoughts. The concept of chain-of-thoughts (CoT) [\[69\]](#page-9-5) has garnered significant attention in recent years. CoT refers to the process by which a model generates intermediate reasoning steps that lead to the final answer, thereby mimicking human-like reasoning patterns, which has been shown to improve the performance of language models on complex tasks that require multi-step reasoning. Subsequent research has built upon these findings, exploring various techniques to optimize CoT prompting and extend its applicability to a broader range of tasks [\[30,](#page-9-42) [62,](#page-9-43) [90,](#page-10-17) [93\]](#page-10-18). Besta et al. [\[4\]](#page-8-20) model the information generated by an LLM as an arbitrary graph, enhancing thoughts using feedback loops. Zhang et al. [\[89\]](#page-10-19) design an automated process for generating CoT prompts. Since the enhanced CoT in our framework still have mixed results, one possible future direction is design automated CoT with automated graph techniques [\[21,](#page-8-21) [38,](#page-9-44) [45,](#page-9-45) [47,](#page-9-46) [92\]](#page-10-20). We also leave extending the framework to recently released LLMs [\[2,](#page-8-22) [17,](#page-8-23) [27,](#page-9-47) [72\]](#page-9-48) in future works.