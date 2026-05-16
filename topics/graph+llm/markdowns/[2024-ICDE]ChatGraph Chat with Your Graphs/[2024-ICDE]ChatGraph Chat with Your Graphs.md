# ChatGraph: Chat with Your Graphs

Yun Peng<sup>1</sup> , Sen Lin<sup>1</sup> , Qian Chen<sup>2</sup> , Lyu Xu<sup>2</sup> , Xiaojun Ren<sup>1</sup> , Yafei Li<sup>3</sup> , Jianliang Xu<sup>2</sup> <sup>1</sup>*Guangzhou University,* <sup>2</sup>*Hong Kong Baptist University,* <sup>3</sup>*Zhengzhou University* {yunpeng,slin,xjren}@gzhu.edu.cn, {qchen,cslyuxu,xujl}@comp.hkbu.edu.hk, ieyfli@zzu.edu.cn

*Abstract*—Graph analysis is fundamental in real-world applications. Traditional approaches rely on SPARQL-like languages or clicking-and-dragging interfaces to interact with graph data. However, these methods either require users to possess high programming skills or support only a limited range of graph analysis functionalities. To address the limitations, we propose a large language model (LLM)-based framework called Chat-Graph. With ChatGraph, users can interact with graphs through natural language, making it easier to use and more flexible than traditional approaches. *The core of ChatGraph lies in generating chains of graph analysis APIs based on the understanding of the texts and graphs inputted in the user prompts.* To achieve this, ChatGraph consists of three main modules: an API retrieval module that searches for relevant APIs, a graph-aware LLM module that enables the LLM to comprehend graphs, and an API chain-oriented finetuning module that guides the LLM in generating API chains. We have implemented ChatGraph and will showcase its usability and efficiency in four scenarios using real-world graphs.

*Index Terms*—Graph analysis, Large language models, API chain generation

#### I. INTRODUCTION

Graphs have been widely used to model unstructured data in various real-world applications, such as chemi-informatics, bioinformatics, and computer vision, among others. Traditional approaches to interact with graph data include the declarative language (*e.g.*, SPARQL [\[1\]](#page-3-0) and GraphQL [\[2\]](#page-3-1)) and the clicking-and-dragging interface (*e.g.*, GBLENDER [\[3\]](#page-3-2) and CATAPULT [\[4\]](#page-3-3)). However, the former approach requires users to possess high programming skills in order to accurately express their needs, which may not be practical for domain experts who are not proficient in programming. On the other hand, the latter approach currently supports only a limited range of graph processing functionalities and requires significant effort to extend beyond its current capabilities.

Recently, there has been a growing trend in the use of large language model (LLM)-based frameworks for data interaction. Examples of such frameworks include ChatGPT [\[5\]](#page-3-4), LangChain [\[6\]](#page-3-5), Semantic Kernel [\[7\]](#page-3-6), and Gorilla [\[8\]](#page-3-7). The third-party data analysis APIs can be integrated by LLMs. Users can specify their needs using natural language, and the LLM recognizes the user's intent and invokes an appropriate chain of APIs. Data interaction using LLM-based frameworks becomes significantly easier to use and more flexible compared to traditional approaches.

Unfortunately, existing systems do not support graphs. In graph analysis tasks, users often need to provide both textual information and graphs in their prompts. For LLMs to effectively handle these prompts, they must possess a certain

<span id="page-0-1"></span>Fig. 1. System overview of ChatGraph

level of understanding of the graphs. Existing methods that support multi-modal prompts can be broadly classified into two categories. The first is designing multi-modal LLMs (*e.g.* GPT-4V [\[9\]](#page-3-8) and Next-GPT [\[10\]](#page-3-9)). The second is finetuning unimodal LLMs with multi-modal instructions (*e.g.*, Gorilla [\[8\]](#page-3-7)). However, despite the consideration of text, image, and voice in existing works, graphs have not been thoroughly studied.

To address the aforementioned limitations, this demonstration proposes a novel framework called ChatGraph, which falls into the second category of existing approaches. ChatGraph incorporates three key ideas to enhance the capabilities of LLMs in graph analysis. First, we develop a graph-aware LLM module that enables the LLM to understand graphs. Second, we introduce an API chain-oriented finetuning module that guides the LLM in generating API chains. Third, we propose an API retrieval module that searches for relevant APIs in the high-dimensional space, which is critical for performance [\[8\]](#page-3-7). Contributions. The contributions of this work are as follows.

- We design and implement ChatGraph, an LLM-based framework to interact with graphs. To the best of our knowledge, this is the first chat-based LLM framework to interact with graphs.
- We provide three powerful modules: API retrieval, graphaware LLM, and API chain-oriented finetuning to support graph analysis through natural language.
- We demonstrate how our ChatGraph works in four realworld scenarios using diverse graph datasets.

Organization. In the remainder of this demonstration paper, we will provide an overview of ChatGraph in Sec. [II.](#page-0-0) Following that, we present the implementation details and demonstration scenarios in Sec. [III](#page-2-0) and Sec. [IV,](#page-2-1) respectively.

## II. CHATGRAPH OVERVIEW

<span id="page-0-0"></span>A graph G is a tuple (V, E), where V is the set of nodes and E is the set of edges. An API chain is denoted by C and an API is denoted by a.

#### *A. System Overview*

Fig. [1](#page-0-1) presents the architecture of ChatGraph. Suppose a user inputs a text and a graph in her prompt. The API retrieval module consists of an embedding sub-module and an ANN search sub-module. The text of the prompt is first embedded into a vector, and then the APIs whose embeddings are the most similar vectors to the text's embedding vector are found. The graph-aware LLM module consists of a graph sequentializer sub-module and an LLM sub-module. The graph of the prompt is first transformed into sequences and the LLM generates the API chain. The generation is guided by the API chain-oriented finetuning module, which consists of a node matching-based loss sub-module and a search-based prediction sub-module.

The (sub)-modules, including the graph sequentializer, the API chain-oriented finetuning, and the ANN search, are presented below. Other (sub)-modules utilize existing methods.

#### *B. Graph Sequentializer*

Since the LLM requires sequential input data, we decompose a graph G into paths. A naive method is to enumerate all possible paths in G. However, since G can have an exponential number of paths, we adopt the length-constrained path cover method proposed in our prior works [\[11\]](#page-3-10), [\[12\]](#page-3-11). The main idea is that for each node u in G, we use the paths starting at u of length at most l to cover the subgraph of G within l hops of u. The total number of paths to cover G is at most O(|G|2 l ), where |G| is the number of nodes in G.

Considering that graphs often have multi-level structures (*e.g.*, the tertiary structure of proteins and the community structure of social networks), the graph sequentializer can produce paths at different levels. In particular, for a graph G, we adopt the method in [\[13\]](#page-3-12) to compute a super-graph for G, where each super-node represents a motif of G. The paths of G and the super-graph of G are inputted to the LLM to learn multi-level structures of G.

#### *C. API Chain-oriented Finetuning*

The API chain has two inherent properties. First, one node in the generated API chain should match one node in the ground-truth API chain. Second, there may be several API chains that are equivalent to answering the user's question. Therefore, we design two sub-modules in the API chainoriented finetuning. The node matching-based loss sub-module is to encode the first property. The search-based prediction sub-module is to encode the second property.

Node matching-based loss function. The node matchingbased loss function is widely used for graph matching [\[14\]](#page-3-13). The key ideas are to i) minimize the graph edit distance between the generated API chain and the ground-truth and ii) encode the one-to-one matching property.

Suppose C and C ′ denote the generated and the groundtruth API chains, respectively. Let M denote the matching between the nodes of C and C ′ , where Mi,j = 1, if the node u<sup>i</sup> of C matches the node v<sup>j</sup> of C ′ ; otherwise, Mi,j = 0.

*Definition 1:* The node matching-based loss function is min<sup>M</sup> X + αY , where X is the graph edit distance between C and C ′ , Y = P ui∈C (1 − P <sup>v</sup>k∈C′ Mi,k) <sup>2</sup> + P <sup>P</sup> <sup>v</sup>k∈C′ (1 <sup>−</sup> <sup>u</sup>i∈<sup>C</sup> Mi,k) 2 is the regularizer to encode the one-to-one matching, and α is a weight to balance X and Y .

Search-based prediction. The API chain generation is to iteratively extend a partial chain to a full chain. In each iteration, an API is added. Since there are a large number of APIs, we adopt the search method with random rollouts to guide the prediction [\[14\]](#page-3-13) to reduce the space of prediction.

Let C<sup>p</sup> denote the partial API chain generated so far and S denote the set of candidate APIs that can be used to extend C<sup>p</sup> in the current iteration. For each API a in S, we conduct r random rollouts. In each rollout, we randomly extend C<sup>p</sup> + {a} to a full chain C and the loss between C and a groundtruth API chain is used to score a. Since there may be several ground-truth API chains, the smallest loss of C is used to score a. The API having the highest score is added to Cp. We repeat this procedure until a full chain is generated.

Dataset preparation. The dataset for finetuning the LLM is prepared in this way. We recruited a group of students from the College of Chemistry to search for questions related to chemical molecules. Then, the students solved their questions by invoking APIs manually, and their actions were logged. Subsequently, we extracted the API chains from the logs as ground truths for the corresponding questions. We can also crawl questions and answers from chemistry software websites for finetuning data.

#### *D. Approximate Nearest Neighbor Search*

The descriptions of APIs and the text of user's prompt are embedded into high-dimensional vectors and ANN search in the embedding space finds the best API w.r.t user's prompt.

*Definition 2:* Given a set D of data vectors, a query vector h, and a parameter ϵ, the approximate nearest neighbor (ANN) search returns a vector h ′ in D s.t. d(h ′ , h) < (1 +ϵ)d(h ∗ , h), where d is the distance function between two vectors and h ∗ denotes the exact nearest neighbor of h in D.

Recent works [\[15\]](#page-3-14)–[\[17\]](#page-3-15) show that the proximity graph (PG) index outperforms other indexes on large-scale ANN search applications. A PG of D is a graph, where each node is a vector in D and two nodes have an edge if the two nodes satisfy some proximity property. Vectors that are similar to the query vector h can be found through a greedy routing process within the PG. During each routing step, the router navigates greedily to the neighbor that is closest to h. τ -MG, proposed in our prior work [\[18\]](#page-3-16), is considered the state-of-the-art PG. The key component of τ -MG is its edge occlusion rule.

*Definition 3:* (Edge occlusion rule [\[18\]](#page-3-16)) Given three nodes u, u ′ , and v in a τ -MG, if the edge (u, u′ ) is in the τ -MG and u ′ is in the intersection of ball(u, δ(u, v)) and ball(v, δ(u, v)− 3τ ), then the edge (u, v) is not in the τ -MG, where ball(u, r) denotes the ball centered at u with radius r.

The nearest neighbor of h can be found by a greedy routing on τ -MG in O(n 1 <sup>m</sup> (ln n) 2 ) time, which is smaller than all existing PGs.

Fig. 2. Interface of ChatGraph

### <span id="page-2-3"></span>III. IMPLEMENTATION

<span id="page-2-0"></span>ChatGraph is implemented based on the open source library Gradio.[1](#page-2-2) The LLMs integrated are ChatGLM, MOSS, and Vicuna, which are downloaded from HuggingFace. The codes for the ANN search, the graph sequentializer, the node matching-based loss function, and the search-based prediction are modified from the source codes of the respective papers, which are obtained from GitHub.

The interface of ChatGraph is shown in Fig. [2,](#page-2-3) which consists of three panels. The dialogs between the user and the model is displayed in Panel ⃝<sup>1</sup> . Panel ⃝<sup>2</sup> shows the suggested questions. The user can input her questions and upload graphs in Panel ⃝<sup>3</sup> .

Fig. [3](#page-2-4) shows the configuration parameters of ChatGraph. The left part of Fig. [3](#page-2-4) shows the parameters for the ANN search, the graph sequentializer, and the finetuning modules. The right part of Fig. [3](#page-2-4) shows the parameters for the LLM.

#### IV. DEMONSTRATION SCENARIOS

<span id="page-2-1"></span>In the demonstration, we will showcase the usability and efficiency of ChatGraph in four different scenarios.

*1) Chat-based Graph Understanding:* Graph understanding is important in real-world applications. For a social network, users are often interested in the social properties of the network. For a chemical molecule, users are often interested in its chemical properties. ChatGraph supports graph understanding

Fig. 3. Configuration parameters of ChatGraph

<span id="page-2-4"></span><span id="page-2-5"></span>Fig. 4. Chat-based graph understanding

through natural language. For example, as shown in Fig. [4,](#page-2-5) a user submits a graph G and a text "Write a brief report for G" in her prompt. ChatGraph first predicts the type of G. If G is a social network, social-specific APIs (*e.g.*, community and connectivity) will be invoked to analyze G. Similarly, if G is a molecule graph, molecule-specific APIs (*e.g.*, toxicity and solubility) will be invoked. A report is generated based on the results of the APIs.

- *2) Chat-based Graph Comparison:* Graph comparison is a fundamental task in graph analysis. Drug designers use graph comparison in the virtual filtering of drug development. HRs use graph comparison in social networks to find the teams of their interest. This scenario demonstrates the chat-based graph comparison. For example, as shown in Fig. [5,](#page-3-17) a user submits a graph G and a text "What molecules are similar to G". ChatGraph invokes the similarity search API for G against a molecule graph database and outputs the top two similar molecules.
- *3) Chat-based Graph Cleaning:* Graph cleaning is also important in practice. Data scientists need to clean the mislabels

<span id="page-2-2"></span><sup>1</sup>https://www.gradio.app

<span id="page-3-17"></span><span id="page-3-18"></span>Fig. 6. Chat-based graph cleaning

of graphs before using the graphs for model training. Users of knowledge graphs wish to reduce the noises in the knowledge graphs. We demonstrate the chat-based graph cleaning in this scenario. For example, as shown in Fig. [6,](#page-3-18) a user submits a knowledge graph G and a text "Clean G". ChatGraph first invokes the knowledge inference APIs to detect the incorrect edges and the missing edges in G and asks the user for confirmation. After that, the graph edit APIs are invoked to edit the edges in G.

*4) Chat-based API Chain Monitoring:* The API chain generated by the LLM may not be completely correct. Therefore, users need to confirm the API chain before it is executed and edit it if needed. What is more, users may also wish to monitor the progress during the execution of the API chain. An example of such monitoring is shown in Fig. [7.](#page-3-19)

#### V. CONCLUSION

We have presented ChatGraph, a chat-based framework to interact with graphs. It is mainly composed of three modules: the API retrieval module, which adopts the SOTA τ -MG method to search for APIs in the embedding space, the graphaware LLM module, where a graph sequentializer is proposed to transform graphs into paths, and the API chain-oriented finetuning module, which consists of the node matching-based loss function and the search-based prediction. Furthermore, we demonstrate four scenarios using real-world graphs to showcase the usability and efficiency of ChatGraph.

- <span id="page-3-19"></span><span id="page-3-0"></span>[1] J. Perez, M. Arenas, and C. Gutierrez, "Semantics and complexity of ´ sparql," *ACM Trans. Database Syst.*, vol. 34, no. 3, 2009.
- <span id="page-3-1"></span>[2] H. Shang, Y. Zhang, X. Lin, and J. X. Yu, "Taming verification hardness: an efficient algorithm for testing subgraph isomorphism," *Proc. VLDB*
- <span id="page-3-2"></span>[3] C. Jin, S. S. Bhowmick, X. Xiao, J. Cheng, and B. Choi, "GBLENDER: towards blending visual query formulation and query processing in graph databases," in *ACM SIGMOD*, 2010, pp. 111–122.
- <span id="page-3-3"></span>[4] K. Huang, H. Chua, S. S. Bhowmick, B. Choi, and S. Zhou, "CATA-PULT: data-driven selection of canned patterns for efficient visual graph query formulation," in *Proceedings of the ACM International Conference on Management of Data, SIGMOD*, 2019, pp. 900–917.
- <span id="page-3-4"></span>[5] OpenAI, "Introducing ChatGPT," 2022, [https://openai.com/blog/chatgpt.](https://openai.com/blog/chatgpt)
- <span id="page-3-5"></span>[6] S. Yao, J. Zhao, D. Yu, N. Du, I. Shafran, K. Narasimhan, and Y. Cao, "React: Synergizing reasoning and acting in language models," 2023.
- <span id="page-3-6"></span>[7] Microsoft, "What is Semantic Kernel?" Website, 2023, [https://learn.](https://learn.microsoft.com/en-us/semantic-kernel/overview/) [microsoft.com/en-us/semantic-kernel/overview/.](https://learn.microsoft.com/en-us/semantic-kernel/overview/)
- <span id="page-3-7"></span>[8] S. G. Patil, T. Zhang, X. Wang, and J. E. Gonzalez, "Gorilla: Large language model connected with massive apis," 2023.
- <span id="page-3-8"></span>[9] Z. Yang, L. Li, K. Lin, J. Wang, C.-C. Lin, Z. Liu, and L. Wang, "The dawn of LMMs: Preliminary explorations with GPT-4V(ision)," 2023.
- <span id="page-3-9"></span>[10] S. Wu, H. Fei, L. Qu, W. Ji, and T.-S. Chua, "Next-GPT: Any-to-any multimodal LLM," 2023.
- <span id="page-3-10"></span>[11] L. Xu, J. Jiang, B. Choi, J. Xu, and S. S. Bhowmick, "Privacy preserving strong simulation queries on large graphs," in *IEEE International Conference on Data Engineering, ICDE*, 2021, pp. 1500–1511.
- <span id="page-3-11"></span>[12] L. Xu, B. Choi, Y. Peng, J. Xu, and S. S. Bhowmick, "A framework for privacy preserving localized graph pattern query processing," *Proc. ACM Manag. Data, SIGMOD*, vol. 1, no. 2, pp. 129:1–129:27, 2023.
- <span id="page-3-12"></span>[13] Y. Yu, Z. Lu, J. Liu, G. Zhao, and J. Wen, "RUM: network representation learning using motifs," in *IEEE International Conference on Data Engineering, ICDE*. IEEE, 2019, pp. 1382–1393.
- <span id="page-3-13"></span>[14] Y. Peng, B. Choi, and J. Xu, "Graph edit distance learning via modeling optimum matchings with constraints," 2021, pp. 1534–1540.
- <span id="page-3-14"></span>[15] L. C. Shimomura, R. S. Oyamada, M. R. Vieira, and D. S. Kaster, "A survey on graph-based methods for similarity searches in metric spaces," *Information Systems*, vol. 95, p. 101507, 2021.
- [16] W. Li, Y. Zhang, Y. Sun, W. Wang, M. Li, W. Zhang, and X. Lin, "Approximate nearest neighbor search on high dimensional data experiments, analyses, and improvement," *IEEE Transactions on Knowledge and Data Engineering*, vol. 32, no. 8, pp. 1475–1488, 2020.
- <span id="page-3-15"></span>[17] M. Wang, X. Xu, Q. Yue, and Y. Wang, "A comprehensive survey and experimental comparison of graph-based approximate nearest neighbor search," *Proceedings of the VLDB Endowment*, vol. 14, no. 11, pp. 1964– 1978, 2021.
- <span id="page-3-16"></span>[18] Y. Peng, B. Choi, T. N. Chan, J. Yang, and J. Xu, "Efficient approximate nearest neighbor search in multi-dimensional databases," *Proc. ACM Manag. Data*, vol. 1, no. 1, may 2023.