# End-to-End Graph Flattening Method for Large Language Models

## Bin Hong

*State Key Laboratory of Cognitive Intelligence University of Science and Technology of China* Hefei, China hb2002@mail.ustc.edu.cn

Jinze Wu *iFLYTEK Research, iFLYTEK Co., Ltd* Hefei, China jzwu4@iflytek.com Jiayu Liu

*State Key Laboratory of Cognitive Intelligence University of Science and Technology of China* Hefei, China jy251198@mail.ustc.edu.cn

# Liang Ding *iFLYTEK Research, iFLYTEK Co., Ltd* Hefei, China liangding3@iflytek.com

Jing Sha *iFLYTEK Research, iFLYTEK Co., Ltd* Hefei, China jingsha@iflytek.com

# Kai Zhang\*

*State Key Laboratory of Cognitive Intelligence University of Science and Technology of China* Hefei, China kkzhang08@ustc.edu.cn

# Shijin Wang *iFLYTEK AI Research (Central China), iFLYTEK Co., Ltd* Hefei, China sjwang3@iflytek.com

Zhenya Huang *State Key Laboratory of Cognitive Intelligence University of Science and Technology of China* Hefei, China huangzhy@ustc.edu.cn

*Abstract*—In recent years, the breakthrough of Large Language Models (LLMs) offers new ideas for achieving universal methods on graph data. The common practice of converting graphs into natural language for LLMs, which refers to graph flattening, exhibits good generalizability and interpretability. However, the poor organization of the textual format results in poor performance in long-distance scenario understanding. Inspired by human cognitive reasoning habits, we propose a novel method for graph flattening to fit LLMs, termed as End-to-End DAG-Path prompting (EEDP). Experiments on real-world datasets show that EEDP enhances the reasoning performance of LLMs in long-distance scenarios while maintaining excellent performance in short-distance scenarios, demonstrating good robustness in the face of distance variations.

*Index Terms*—graph flattening, Large Language Model, graph representation

## I. INTRODUCTION

Recent progress in large language models (LLMs) has been remarkable, showcasing strong text processing capabilities across various tasks, including those involving multi-modal data such as graphs [1]. Graphs are crucial in applications like social networks [2], recommender systems [3], knowledge graphs [4], [5], molecular graphs [6], and natural language processing [7], [8]. Leveraging LLMs for graph data aims to achieve a universal method for graph processing [9].

LLMs have been applied to tasks with implicit graph structures, such as path planning [10] and multi-hop question answering [11]. Recent research has explored LLMs' ability to understand explicit graph structures [12], [13]. Since

\*Kai Zhang is the corresponding author.

LLMs cannot directly handle explicit graphs, they use textual descriptions, known as graph-flattening [14], like adjacency lists. Flatten-based methods fit various downstream tasks, demonstrating generalizability and interpretability.

Many real-world graph-related tasks require handling longrange dependencies, such as textual coherence analysis, inference chains, and time series forecasting. Existing flattened methods are effective in short-distance scenarios but perform poorly in long-distance ones. The textual format of a flattened graph significantly influences LLM performance [15]. Thus, designing an efficient flattened format for graphs is necessary.

We explores optimizing graph-flattening by combining human cognitive habits and real-world graph structures. We propose a novel graph representation method, *End-to-End DAG-Path (EEDP) prompting*, which leverages main backbone paths within a graph to generate textual descriptions. Wang et al. [12] found learning from examples did not occur in complex graph reasoning problems, so we focus on zero-shot performance. We establish two benchmarks based on realworld data: Merged 1000 and ZINC test 2500. Experiments demonstrate our method's effectiveness in both long-distance and short-distance scenarios.

## II. RELATED WORK

## *A. Graph Description Language*

Graph description languages are standardized languages used to define or represent graph-structured data [15]. Himsolt et al. proposed a Python-like language called Graph Modelling Language (GML) [16], while Brandes et al. introduced

Fig. 1. The framework of EEDP and an example of how EEDP handles a input graph *G*. It is first used to generate *DAG*EEDP. *P ath*EEDP are extracted from *G* based on the endpoints *V*end found by using *DAG*EEDP. *P ath*EEDP can be compressed if needed. Finally, *P ath*EEDP and *G*adjlst are concatenated to obtain the EEDP-flattened graph *G*EEDP.

an XML-based language called Graph Markup Language (GraphML) [17]. In a broader sense, graph description languages include various traditional representations based on 1 hop connections, such as adjacency lists, adjacency matrices, and edge lists.

In graph deep learning, processing large-scale graph structures often requires specialized methods. Some approaches employ walk sequences. RandomWalk [18] starts from a node and randomly jumps to a neighbor, generating a sequence after several hops, which is then used to create new node representations. Node2VecWalk [19] optimizes RandomWalk by weighting transition probabilities. GraphSAGE [20] constructs an ego-graph for each node, starting from a central node and sampling neighbors within a k-hop radius.

## III. METHODOLOGY

## *A. Problem Definition*

Graph-flattening method generates a textual representation of the input graph *G* = *{V, E}*: *G*flat = *f*flat(*G*).

EEDP optimizes *f*flat similarly to human cognition by using the main backbone paths *P ath*EEDP among endpoints *V*end within *G* as the main components of the textual description.

We define endpoints as nodes with either zero in-degree or zero out-degree and main backbone paths as the paths connecting each pair of these endpoints.

In our method, a special directed acyclic graph *DAG*EEDP is generated based on *G*. Then The definition of *V*end can be formalized as below:

$$\mathcal{V}_{\text{end}} = \{ v \mid v \in DAG_{\text{EEDP}}.\mathcal{V}, v.\text{in\_degree} = 0 \\ \lor v.\text{out\_degree} = 0 \}.$$
 (1)

For every simple path *p* in *G*, we use *p.*start and *p.*end to denote the start node and end node separately. Then the formal definition of *P ath*EEDP is:

$$Path_{\text{EEDP}} = \{ p \mid p \in \mathcal{G}.\text{all\_simple\_paths()}, \\ p.\text{start} \in \mathcal{V}_{\text{end}} \land p.\text{end} \in \mathcal{V}_{\text{end}} \}$$
 (2)

For those paths in *P ath*EEDP which exists in both *G* and *DAG*EEDP, we define them as *P ath*DAG.

## *B. End-to-End DAG-Path Prompting*

To build a flattened-graph *G*EEDP upon *V*end and *P ath*EEDP, we introduce our EEDP framework, as shown in Fig. 1. To further enhance the capability of EEDP in short-distance scenarios, we concatenate *P ath*EEDP together with *G*adjlst to get the final textual representation *G*EEDP. An example of how our framework processes a graph is shown in Fig. 1.

*1) Graph Preprocessing Module:* To find the endpoints to generate the *P ath*EEDP, We firstly transfer the graph to a special directed acyclic graph *DAG*EEDP. *DAG*EEDP has the properties as sharing the same set of nodes *V* as the input graph *G* and containing both nodes with zero in-degree and nodes with zero out-degree.

These favorable properties of *DAG*EEDP ensure the existence of *P ath*EEDP. Therefore, generating *DAG*EEDP from the input *G* is the most crucial step in the EEDP method.

To obtain the desired *DAG*EEDP while minimizing information loss, we propose EEDP-DAG Algorithm based on BFS, as shown in Algorithm 1. In EEDP-DAG Algorithm, *DAG*EEDP is initialized as an empty directed graph. The algorithm traverses the edges of the input graph *G* in breadth-first order and selectively adds edges to *DAG*EEDP to avoid cycles.

*2) Path Extract Module:* In this part, we build the main part of EEDP upon endpoints. As shown by Theorem 1, all the nodes in *V*end of the generated *DAG*EEDP also exist in *G.V*. Therefore, Path Extract Module first uses the generated *DAG*EEDP to find the endpoints *V*end in the input graph *G*. After that, we can extract *P ath*EEDP connecting each pair of the endpoints using depth-fist search (DFS).

To help LLMs better reasoning in short-distance scenarios, the adjacency list *G*adjlst of the input *G* is introduced. For each head node in *G*, we set it as a dictionary key and the adjacent tail nodes are grouped into a list and set as the dictionary value. Equation (2) outlines a formalized description of the construction process of *G*adjlst. Here is an example of the adjacency list: *{*0 : [1*,* 2*,* 3]*,* 1 : [2*,* 3]*,* 3 : [2]*}*.

Algorithm 1: EEDP-DAG Algorithm.

```
Data: G
  Result: DAGEEDP
1 search list ↔ empty queue();
2 node ↔ G.V[0];
3 visited heads ↔ empty set();
4 future heads ↔ empty set();
5 DAGEEDP ↔ empty DirectedGraph();
6 foreach edge → G.E do
7 if edge.head == node then
8 search list.enqueue(edge);
9 end
10 end
11 future heads.add(node);
12 while search list.length > 0 do
13 current edge ↔ search list.dequeue();
14 head ↔ current edge.head;
15 tail ↔ current edge.tail;
16 if tail → visited heads and tail → future heads
      then
17 continue;
18 end
19 if current edge.reverse →/ DAGEEDP .E then
20 DAGEEDP .add edge(current edge);
21 visited heads.add(head);
22 end
23 flag ↔ False;
24 foreach edge → G.E do
25 if edge.head == tail and
         edge /→ DAGEEDP .E and
         edge.reverse →/ DAGEEDP .E then
26 search list.enqueue(edge);
27 flag ↔ True;
28 end
29 end
30 if flag then
31 future heads.add(tail);
32 end
33 end
```

The two representations of *G* are concatenated to obtain the final EEDP-flattened graph *G*EEDP, as shown in Fig. 1.

*3) Path Compress Module:* In the original *P ath*EEDP between a endpoint pair, there are shared parts besides the endpoints. We utilize generalized lists to represent the different parts while merging the shared parts. There is an example of the compressed *G*EEDP and the original *G*EEDP on the right of Fig. 1. If needed, *G*EEDP can be compressed in this manner to reduce the number of tokens in prompts.

In particular, we design a differential pointer-based algorithm for path merging. We maintain a differential pointer for each path. The pointer advances only when pointing to a shared node; otherwise, only the pointer pointing to a nonshared node advances. While traversing the paths using differential pointers, we simultaneously track the shared segments and the non-shared segments of each path, and finally perform the merging.

The Path Compressing Module reduces the average prompt length from 520.775 to 487.981 tokens on the Merged 1000 dataset and from 2673.7248 to 1148.1972 tokens on the ZINC test 2500 dataset1.

## IV. EXPERIMENTS

## *A. Task Definition*

To assess the model's understanding of graph structures, we designed two edge prediction tasks:

- 1. Edge Prediction Connectivity Prediction (EP-CP): Given a pure graph and a pair of nodes, determine whether there is a directed path from the first node to the second node. The LLM must output a binary classification result, either "yes" or "no." The answer is considered correct if the model's response matches the ground truth label.
- 2. Edge Prediction Distance Prediction (EP-DP): Given a pure graph and a pair of nodes, determine if there is a directed path from the source node to the target node. If such a path exists, the model must also output the length of the path. If no path exists, the path length is defined as -1. The answer is considered correct if it accurately reflects the length of any one of the simple paths between the given node pair in the graph.

## *B. Benchmarks*

We construct two benchmarks from real-world graph data: Merged 1000 and ZINC test 2500. The statistics of them are listed in Table I. We used accuracy as the evaluation metric.

- *1) Merged 1000:* Merged 1000 is a dataset built upon realworld educational data. We harvest pure graph structures from various educational knowledge graphs. Each graph represents a correlation between a range of knowledge concepts. The full Merged 1000 dataset contains 1,000 graphs.
- *2) ZINC test 2500:* We selected the publicly available real-world dataset ZINC [21]. ZINC2 is a large molecular graph dataset widely used in computational chemistry. The official standard split of ZINC yielding a test set of 5,000 graphs. We randomly sampled 2,500 graphs from the ZINC test set.

For each graph, we sampled four groups of node pairs based on their shortest path distances: 1, 2, 3, and over 5 hops. We sampled four pairs of nodes for each distance category, resulting in a total of 16 node pairs per graph. If fewer than four pairs were available for a particular distance category, all available pairs were used. These graphs and test cases constitute the test set used in this study.

## *C. Experimental Setup*

*1) LLM Backbone:* In our experiments, GPT-4-turbo [22] is selected as the backbone LLM. GPT-4-turbo is one of the most powerful LLMs, recognized for its high performance and widespread usage in research.

<sup>1</sup>The numbers of tokens are calculated using the official tokenizer for ChatGPT: https://github.com/openai/tiktoken.

<sup>2</sup>https://www.chrsmrrs.com/graphkerneldatasets/ZINC test.zip

#### TABLE I STATISTICS OF BENCHMARKS

| dataset        | # graphs | # avg. nodes | # avg. edges | # 1-hop | # 2-hop | # 3-hop | # →5-hop |
|----------------|----------|--------------|--------------|---------|---------|---------|----------|
| Merged 1000    | 1000     | 13.16        | 12.11        | 2000    | 1822    | 1434    | 497      |
| ZINC test 2500 | 2500     | 23.07        | 49.60        | 10000   | 10000   | 10000   | 9995     |

TABLE II RESULTS ON CONNECTIVITY PREDICTION TASK

|                  |       |       | ZINC test 2500       |        |       |       |       |       |        |       |
|------------------|-------|-------|----------------------|--------|-------|-------|-------|-------|--------|-------|
| Methods          | 1-hop | 2-hop | Merged 1000<br>3-hop | →5-hop | Total | 1-hop | 2-hop | 3-hop | →5-hop | Total |
| Random           | 50.00 | 50.00 | 50.00                | 50.00  | 50.00 | 50.00 | 50.00 | 50.00 | 50.00  | 50.00 |
| Adjacency Matrix | 96.20 | 63.34 | 42.33                | 30.38  | 66.68 | 96.53 | 82.41 | 73.25 | 56.53  | 77.18 |
| Adjacency List   | 98.40 | 95.12 | 82.22                | 55.53  | 89.62 | 98.61 | 90.09 | 69.41 | 47.52  | 76.41 |
| Edge List        | 99.45 | 93.30 | 84.45                | 56.34  | 90.04 | 99.30 | 85.37 | 64.05 | 44.36  | 73.27 |
| Ego-graph        | 96.20 | 66.36 | 44.70                | 23.74  | 67.65 | 96.57 | 76.96 | 49.62 | 29.81  | 63.25 |
| Walk Sequence    | 61.75 | 52.85 | 43.31                | 44.87  | 52.88 | 78.41 | 55.45 | 40.39 | 20.10  | 48.59 |
| GML              | 99.40 | 91.22 | 75.03                | 39.64  | 85.57 | 99.01 | 79.83 | 53.41 | 29.94  | 65.55 |
| GraphML          | 99.35 | 92.92 | 79.71                | 50.50  | 88.20 | 98.99 | 81.00 | 52.85 | 28.53  | 65.35 |
| Natural Language | 99.40 | 92.86 | 81.45                | 45.88  | 88.23 | 99.12 | 81.35 | 58.54 | 38.73  | 77.18 |
| EEDP             | 99.05 | 97.53 | 96.09                | 92.15  | 97.24 | 99.40 | 91.44 | 87.55 | 82.07  | 90.12 |

TABLE III RESULTS ON DISTANCE PREDICTION TASK

|                  |       |       | Merged 1000 |        | ZINC test 2500 |       |       |       |        |       |  |
|------------------|-------|-------|-------------|--------|----------------|-------|-------|-------|--------|-------|--|
| Methods          | 1-hop | 2-hop | 3-hop       | →5-hop | Total          | 1-hop | 2-hop | 3-hop | →5-hop | Total |  |
| Random           | 9.50  | 9.24  | 9.22        | 11.36  | 9.49           | 9.00  | 9.50  | 9.30  | 14.20  | 10.50 |  |
| Adjacency Matrix | 72.10 | 41.05 | 28.31       | 8.85   | 45.89          | 64.97 | 38.56 | 32.68 | 8.65   | 36.22 |  |
| Adjacency List   | 86.40 | 68.50 | 57.53       | 33.20  | 68.94          | 90.55 | 60.05 | 49.98 | 17.58  | 54.54 |  |
| Edge List        | 97.70 | 72.72 | 61.92       | 31.59  | 75.16          | 91.21 | 53.32 | 38.33 | 10.98  | 48.46 |  |
| Ego-graph        | 90.65 | 62.51 | 47.07       | 17.30  | 64.54          | 82.99 | 58.51 | 41.34 | 9.43   | 48.07 |  |
| Walk Sequence    | 58.60 | 33.10 | 23.43       | 13.08  | 37.82          | 52.98 | 24.27 | 17.27 | 2.60   | 24.28 |  |
| GML              | 98.75 | 76.84 | 61.09       | 25.96  | 76.13          | 92.42 | 63.77 | 46.80 | 13.98  | 54.25 |  |
| GraphML          | 98.10 | 78.49 | 65.97       | 24.55  | 77.52          | 86.91 | 60.06 | 45.96 | 13.22  | 51.54 |  |
| Natural Language | 98.35 | 78.27 | 68.27       | 34.81  | 79.00          | 93.47 | 57.13 | 43.33 | 13.52  | 51.87 |  |
| EEDP             | 92.30 | 78.54 | 79.50       | 69.01  | 82.74          | 95.42 | 61.72 | 65.12 | 47.72  | 67.50 |  |

*2) Baseline:* We selected the following methods.

Traditional graph description languages: Adjacency Matrix, Adjacency List and Edge List.

Sampling methods for graph deep learning: Ego-graph, with neighbor range set to 1 and no limit for the number of neighbors. Walk Sequence, with the probability of transitioning set to the same and the upper limit of sequence length set to 5.

Structured graph description languages: Graph Modelling Language (GML) [16] and Graph Markup Language (GraphML) [17].

Others: Natural Language, which use natural language to describe edge lists. Random: For EP-CP task, answers are generated with equal probability from 'yes' and 'no'; for EP-DP task, a random integer is generated from -1 to the total number of nodes in the graph as the answer. This baseline is set to distinguish whether the LLM is performing non-random responsible reasoning in graph inference tasks.

## *D. Results on Edge Prediction*

We conduct the prediction tasks as mentioned before. Table II and Table III report the overall results on both datasets.

From the tables, we can draw the following conclusions:

- 1. Overall, the proposed EEDP method outperforms all baseline methods. In short-distance scenarios, it surpasses the majority of baseline methods in both tasks across two datasets. In long-distance scenarios, EEDP achieves even greater improvements, demonstrating its effectiveness.
- 2. LLMs possess basic reasoning capabilities for graphs, but this ability diminishes as the reasoning path length increases. In short-distance scenarios, the reasoning performance of baseline methods is better than random. However, in longdistance scenarios, the performance of most baseline methods is worse than random. EEDP, however, outperforms random in all scenarios.

## *E. Ablation Study*

To investigate the contribution of each component of the EEDP method to reasoning performance, we conducted ablation experiments with several simplified models: removing only the adjacency list *G*adjlst, removing all 'main backbone paths' *P ath*EEDP, and removing both the adjacency list *G*adjlst and part of the 'main backbone paths' *P ath*DAG shared by *G* and *DAG*EEDP. Table IV shows the performance variations of the EEDP method after removing different components.

TABLE IV RESULTS OF ABLATION STUDY ON EEDP

|       |                               |       |       | Merged 1000 |        |       | ZINC test 2500 |       |       |        |       |  |
|-------|-------------------------------|-------|-------|-------------|--------|-------|----------------|-------|-------|--------|-------|--|
| Task  | Method                        | 1-hop | 2-hop | 3-hop       | →5-hop | Total | 1-hop          | 2-hop | 3-hop | →5-hop | Total |  |
|       | EEDP                          | 99.05 | 97.53 | 96.09       | 92.15  | 97.24 | 99.40          | 91.44 | 87.55 | 82.07  | 90.12 |  |
|       | EEDP w/o Gadjlst              | 95.90 | 91.38 | 91.56       | 87.53  | 92.66 | 95.50          | 86.09 | 87.10 | 85.21  | 88.48 |  |
| EP-CP | EEDP w/o P athEEDP            | 98.40 | 95.12 | 82.22       | 55.53  | 89.62 | 98.61          | 90.09 | 69.41 | 47.52  | 76.41 |  |
|       | EEDP w/o {Gadjlst + P athDAG} | 95.85 | 89.96 | 90.24       | 86.72  | 91.80 | 94.73          | 72.36 | 68.72 | 52.27  | 72.02 |  |
|       | EEDP                          | 92.30 | 78.54 | 79.50       | 69.01  | 82.74 | 95.42          | 61.72 | 65.12 | 47.72  | 67.50 |  |
| EP-DP | EEDP w/o Gadjlst              | 68.80 | 28.05 | 30.89       | 18.11  | 42.31 | 88.62          | 43.95 | 41.89 | 26.48  | 50.24 |  |
|       | EEDP w/o P athEEDP            | 86.40 | 68.50 | 57.53       | 33.20  | 68.94 | 90.55          | 60.05 | 49.98 | 17.58  | 54.54 |  |
|       | EEDP w/o {Gadjlst + P athDAG} | 70.50 | 30.35 | 31.73       | 21.53  | 43.89 | 85.97          | 43.02 | 37.92 | 19.43  | 46.59 |  |

Key observations are as follows:

- 1. Each component of EEDP is effective, particularly in long-distance scenarios. EEDP consistently achieves the highest accuracy. Removing any single component degrades performance, demonstrating the effectiveness of our human cognition-centric strategy.
- 2. EEDP exhibits robustness to changes in inference length. The performance reduction the EEDP method remains relatively smooth as inference distance varies. Methods including *P ath*EEDP show a similar trend, indicating excellent stability.

## V. CONCLUSION

We propose an end-to-end graph flattening method, End-to-End DAG-Path prompting (EEDP). Our EEDP method draws on the human cognitive process for graph data, optimizing the graph flattening process. We conduct experiments on our proposed dataset Merged 1000 and ZINC test 2500. The experimental results show that the EEDP method outperforms all baseline methods in zero-shot prediction scenarios for pure graph structures, demonstrating excellent inference performance in both short and long-distance contexts and robustness to varying connection distances.

## ACKNOWLEDGMENT

This research was partially supported by grants from the National Key Research and Development Program of China (2022YFC3303504), the University Synergy Innovation Program of Anhui Province (GXXT-2022-042), and the Fundamental Research Funds for the Central Universities (WK2150110034).

## REFERENCES

- [1] W. X. Zhao, K. Zhou, J. Li, T. Tang, X. Wang, Y. Hou, Y. Min, B. Zhang, J. Zhang, Z. Dong *et al.*, "A survey of large language models," *arXiv preprint [arXiv:2303.18223](http://arxiv.org/abs/2303.18223)*, 2023.
- [2] L. Yang, Z. Liu, Y. Dou, J. Ma, and P. S. Yu, "Consisrec: Enhancing gnn for social recommendation via consistent neighbor aggregation," in *Proceedings of the 44th international ACM SIGIR conference on Research and development in information retrieval*, 2021, pp. 2141– 2145.
- [3] S. Wang, K. Zhang, L. Wu, H. Ma, R. Hong, and M. Wang, "Privileged graph distillation for cold start recommendation," in *Proceedings of the 44th International ACM SIGIR Conference on Research and Development in Information Retrieval*, 2021, pp. 1187–1196.
- [4] Y. Liu, K. Zhang, Z. Huang, K. Wang, Y. Zhang, Q. Liu, and E. Chen, "Enhancing hierarchical text classification through knowledge graph integration," in *Findings of the Association for Computational Linguistics: ACL 2023*, 2023, pp. 5797–5810.

- [5] X. Liu, K. Zhang, Y. Liu, E. Chen, Z. Huang, L. Yue, and J. Yan, "Rhgn: Relation-gated heterogeneous graph network for entity alignment in knowledge graphs," in *Findings of the Association for Computational Linguistics: ACL 2023*, 2023, pp. 8683–8696.
- [6] Z. Guo, C. Zhang, W. Yu, J. Herr, O. Wiest, M. Jiang, and N. V. Chawla, "Few-shot graph learning for molecular property prediction," in *Proceedings of the web conference 2021*, 2021, pp. 2559–2567.
- [7] K. Zhang, D. Zhang, L. Wu, R. Hong, Y. Zhao, and M. Wang, "Labelaware debiased causal reasoning for natural language inference," *AI Open*, vol. 5, pp. 70–78, 2024.
- [8] K. Zhang, Q. Liu, Z. Huang, M. Cheng, K. Zhang, M. Zhang, W. Wu, and E. Chen, "Graph adaptive semantic transfer for cross-domain sentiment classification," in *Proceedings of the 45th International ACM SIGIR Conference on Research and Development in Information Retrieval*, 2022, pp. 1566–1576.
- [9] Z. Chen, H. Mao, H. Li, W. Jin, H. Wen, X. Wei, S. Wang, D. Yin, W. Fan, H. Liu *et al.*, "Exploring the potential of large language models (llms) in learning on graphs," *ACM SIGKDD Explorations Newsletter*, vol. 25, no. 2, pp. 42–61, 2024.
- [10] N. Tandon, B. D. Mishra, K. Sakaguchi, A. Bosselut, and P. Clark, "Wiqa: A dataset for" what if..." reasoning over procedural text," *arXiv preprint [arXiv:1909.04739](http://arxiv.org/abs/1909.04739)*, 2019.
- [11] A. Madaan, S. Zhou, U. Alon, Y. Yang, and G. Neubig, "Language models of code are few-shot commonsense learners," *arXiv preprint [arXiv:2210.07128](http://arxiv.org/abs/2210.07128)*, 2022.
- [12] H. Wang, S. Feng, T. He, Z. Tan, X. Han, and Y. Tsvetkov, "Can language models solve graph problems in natural language?" *Advances in Neural Information Processing Systems*, vol. 36, 2024.
- [13] B. Fatemi, J. Halcrow, and B. Perozzi, "Talk like a graph: Encoding graphs for large language models," *arXiv preprint [arXiv:2310.04560](http://arxiv.org/abs/2310.04560)*, 2023.
- [14] Y. Li, Z. Li, P. Wang, J. Li, X. Sun, H. Cheng, and J. X. Yu, "A survey of graph meets large language model: Progress and future directions," *arXiv preprint [arXiv:2311.12399](http://arxiv.org/abs/2311.12399)*, 2023.
- [15] J. Guo, L. Du, and H. Liu, "Gpt4graph: Can large language models understand graph structured data? an empirical evaluation and benchmarking," *arXiv preprint [arXiv:2305.15066](http://arxiv.org/abs/2305.15066)*, 2023.
- [16] M. Himsolt, "Gml: Graph modelling language," *University of Passau*, 1997.
- [17] U. Brandes, M. Eiglsperger, J. Lerner, and C. Pich, "Graph markup language (graphml)," 2013.
- [18] G. F. Lawler and V. Limic, *Random walk: a modern introduction*. Cambridge University Press, 2010, vol. 123.
- [19] A. Grover and J. Leskovec, "node2vec: Scalable feature learning for networks," in *Proceedings of the 22nd ACM SIGKDD international conference on Knowledge discovery and data mining*, 2016, pp. 855– 864.
- [20] W. Hamilton, Z. Ying, and J. Leskovec, "Inductive representation learning on large graphs," *Advances in neural information processing systems*, vol. 30, 2017.
- [21] X. Bresson and T. Laurent, "A two-step graph convolutional decoder for molecule generation," *arXiv preprint [arXiv:1906.03412](http://arxiv.org/abs/1906.03412)*, 2019.
- [22] J. Achiam, S. Adler, S. Agarwal, L. Ahmad, I. Akkaya, F. L. Aleman, D. Almeida, J. Altenschmidt, S. Altman, S. Anadkat *et al.*, "Gpt-4 technical report," *arXiv preprint [arXiv:2303.08774](http://arxiv.org/abs/2303.08774)*, 2023.