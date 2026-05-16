# Language is All a Graph Needs

Ruosong Ye<sup>1</sup> , Caiqi Zhang<sup>2</sup> , Runhui Wang<sup>1</sup> , Shuyuan Xu<sup>1</sup> , Yongfeng Zhang<sup>1</sup> <sup>1</sup>Department of Computer Science, Rutgers University, New Brunswick, US <sup>2</sup>Language Technology Lab, University of Cambridge, UK ruosong.ye@rutgers.edu, cz391@cam.ac.uk, runhui.wang@rutgers.edu, shuyuan.xu@rutgers.edu, yongfeng.zhang@rutgers.edu

### Abstract

The emergence of large-scale pre-trained language models has revolutionized various AI research domains. Transformers-based Large Language Models (LLMs) have gradually replaced CNNs and RNNs to unify fields of computer vision and natural language processing. Compared with independent data samples such as images, videos or texts, graphs usually contain rich structural and relational information. Meanwhile, language, especially natural language, being one of the most expressive mediums, excels in describing complex structures. However, existing work on incorporating graph problems into the generative language modeling framework remains very limited. Considering the rising prominence of LLMs, it becomes essential to explore whether LLMs can also replace GNNs as the foundation model for graphs. In this paper, we propose Instruct-GLM (Instruction-finetuned Graph Language Model) with highly scalable prompts based on natural language instructions. We use natural language to describe multi-scale geometric structure of the graph and then instruction finetune an LLM to perform graph tasks, which enables Generative Graph Learning. Our method surpasses all GNN baselines on ogbnarxiv, Cora and PubMed datasets, underscoring its effectiveness and sheds light on generative LLMs as new foundation model for graph machine learning. Our code is available at [https://github.com/agiresearch/InstructGLM.](https://github.com/agiresearch/InstructGLM)

### 1 Introduction

Prior to the advent of Transformers [\(Vaswani et al.,](#page-12-0) [2017\)](#page-12-0), various artificial intelligence domains with different inductive biases had diverse foundational model architectures. For instance, CNNs [\(LeCun](#page-11-0) [et al.,](#page-11-0) [1995;](#page-11-0) [Szegedy et al.,](#page-12-1) [2016\)](#page-12-1) were designed with considerations for spatial invariance in images, leading to superior performance in computer vision tasks [\(Deng et al.,](#page-9-0) [2009;](#page-9-0) [Lin et al.,](#page-11-1) [2014\)](#page-11-1). Memoryenhanced models like RNNs [\(Elman,](#page-10-0) [1990\)](#page-10-0) and

LSTM [\(Hochreiter and Schmidhuber,](#page-10-1) [1997;](#page-10-1) [Cho](#page-9-1) [et al.,](#page-9-1) [2014\)](#page-9-1) were widely used for handling sequential data such as natural language [\(Sarlin et al.,](#page-12-2) [2020\)](#page-12-2) and audio [\(Chen et al.,](#page-9-2) [2021\)](#page-9-2). Graph Neural Networks (GNNs) have long been the preferred choice in graph learning due to their proficiency in capturing topological information through message passing and aggregation mechanisms [\(Kipf and](#page-11-2) [Welling,](#page-11-2) [2016;](#page-11-2) [Velickovi](#page-12-3) ˇ c et al. ´ , [2017;](#page-12-3) [Hamilton](#page-10-2) [et al.,](#page-10-2) [2017;](#page-10-2) [Han et al.,](#page-10-3) [2023a\)](#page-10-3).

In recent years, the AI community has witnessed the emergence of numerous powerful pre-trained Large Language Models (LLMs) [\(Devlin et al.,](#page-9-3) [2018;](#page-9-3) [Raffel et al.,](#page-11-3) [2020;](#page-11-3) [Brown et al.,](#page-9-4) [2020;](#page-9-4) [Tou](#page-12-4)[vron et al.,](#page-12-4) [2023;](#page-12-4) [Ouyang et al.,](#page-11-4) [2022\)](#page-11-4), which are driving huge advancements and lead to the pursuit of Artificial General Intelligence (AGI) [\(Ge et al.,](#page-10-4) [2023;](#page-10-4) [Bubeck et al.,](#page-9-5) [2023\)](#page-9-5). Under this background, there is a trend towards unification in model architectures across different domains. Specifically, pretrained Transformers have demonstrated remarkable performance on various modalities, such as images [\(Dosovitskiy et al.,](#page-10-5) [2020\)](#page-10-5) and videos [\(Arnab](#page-9-6) [et al.,](#page-9-6) [2021\)](#page-9-6) in computer vision, text in natural language processing [\(Singh et al.,](#page-12-5) [2021\)](#page-12-5), structured data in graph machine learning [\(Ying et al.,](#page-13-0) [2021\)](#page-13-0), personalized data in recommender systems [\(Geng](#page-10-6) [et al.,](#page-10-6) [2022\)](#page-10-6), decision sequences in reinforcement learning [\(Di Palo et al.,](#page-9-7) [2023\)](#page-9-7), and visual-text pairs in multimodal tasks [\(Radford et al.,](#page-11-5) [2021\)](#page-11-5). There has even been Transformers capable of handling twelve modalities [\(Zhang et al.,](#page-13-1) [2023b\)](#page-13-1).

Alongside advancements in model architectures, there is also a noteworthy trend towards the adoption of unified processing techniques for multimodal data. T5 [\(Raffel et al.,](#page-11-3) [2020\)](#page-11-3) established a text-to-text framework, unifying all NLP tasks as a sequence generation problem. Moreover, models like CLIP [\(Radford et al.,](#page-11-5) [2021\)](#page-11-5) utilize image-text pairs for multimodal tasks with the images captioned by natural language. In the realm of rein-

Figure 1: Illustration of the InstructGLM Framework. We fine-tune InstructGLM under a Multi-task Multi-prompt instruction tuning framework, enabling it to solve various graph machine learning tasks with the structure information purely described by natural language.

forcement learning, [Di Palo et al.](#page-9-7) [\(2023\)](#page-9-7) improves the agent by employing natural language to describe environmental states. P5 [\(Geng et al.,](#page-10-6) [2022;](#page-10-6) [Hua et al.,](#page-10-7) [2023;](#page-10-7) [Xu et al.,](#page-13-2) [2023\)](#page-13-2) and its variants [\(Geng et al.,](#page-10-8) [2023;](#page-10-8) [Hua et al.,](#page-10-9) [2024;](#page-10-9) [Ji et al.,](#page-10-10) [2024\)](#page-10-10), further contributes to this trend by reformulating all personalized recommendation tasks as language modeling tasks via prompts. The aforementioned works collectively demonstrate that employing natural language for multimodal data representation has emerged as a prominent and promising trend.

However, in graph machine learning, such an exploration still remains limited. Existing methods that utilize LLMs for graph can be roughly categorized into two types: 1) Combining LLMs and GNNs, where the LLM acts as a feature extractor or data augmentation module to enhance the downstream GNNs [\(He et al.,](#page-10-11) [2023;](#page-10-11) [Mavromatis et al.,](#page-11-6) [2023;](#page-11-6) [Zhao et al.,](#page-13-3) [2023\)](#page-13-3). These methods often require training multiple models, incurring significant computational overhead and tend to easily inherit drawbacks of GNNs such as over-smoothing [\(Cai and Wang,](#page-9-8) [2020\)](#page-9-8). 2) Purely relying on Transformers but necessitating novel designs of token embedding for nodes and edges [\(Kim et al.,](#page-11-7) [2022\)](#page-11-7) or creating complex graph attention modules to learn structural information [\(Dwivedi and Bresson,](#page-10-12) [2020;](#page-10-12) [Nguyen et al.,](#page-11-8) [2022\)](#page-11-8). This type of method

demands local attention calculation on every node during each optimization step, leading to considerable computation costs and thus limiting each node's scope to only 1-hop neighbors. Additionally, the complex pipeline with special attention mechanisms or token representations prevents the model from directly observing and learning structural information like GNNs, thus restricting further improvement on performance.

To address the issues of LLM-based graph learning and bridge the gap between languages and graphs, we propose InstructGLM (Instructionfinetuned Graph Language Model). Given that LLMs have succeeded in many AI domains, we aim to answer the question: Besides CNNs and RNNs, can LLMs also replace GNNs as the foundation model for graph machine learning? Intuitively, as one of the most expressive medium, natural language is adept at describing complex structures such that InstructGLM owns the following advantages over GNNs:

1) *Flexibility*. A natural language sentence is capable of effectively describing the connectivity at any desired hop level and intermediate paths without iterative message passing and aggregation. Even multimodal features of the nodes and edges can be directly integrated into natural language prompts, making natu-

- ral language a very flexible medium to convey both structure and content on the graph.
- 2) *Scalability*. Injecting graph structure into multiple natural language sentences enables mini-batch training and independent gradient propagation, which facilitates scalable distributed training and low machine communication overhead for massive graphs.
- 3) *Compatibility*. With structure descriptions, InstructGLM is able to consistently reformulate various graph learning pipelines as language modeling tasks. This aligns well with the LLM-based multimodal processing framework, enabling the integration of graph learning with other AI domains, including vision, language, and recommendation, to build unified AI systems.

In this paper, we focus on node classification and link prediction—two of the most fundamental tasks for graph learning. Besides, self-supervised link prediction can augment and enhance the node classification performance. We design a series of graph prompts for generative LLMs. Specifically, we systematically employ natural language to describe the graphs' topological structures according to our prompts, making the graph structure clearly and intuitively provided to LLM without complex pipelines tailored to graphs. Therefore, we can handle graph tasks efficiently and succinctly by the vanilla Transformer architecture [\(Vaswani et al.,](#page-12-0) [2017\)](#page-12-0) and language modeling objective [\(Zhang and](#page-13-4) [Sabuncu,](#page-13-4) [2018\)](#page-13-4) in a generative manner. Overall, our contributions can be summarized as:

- Structural information is the most fundamental information for graphs, and our research shows that this fundamental information can be effectively described by languages. To the best of our knowledge, we are the first to propose purely using natural language for graph structure representation and conduct instruction tuning on generative LLMs to solve graph problems. We eliminate the requirement of designing specific complex attention mechanisms tailored for graphs. Instead, we offer a concise and efficient natural language processing interface for graph learning, which exhibits high scalability to a unified multimodal and multitask framework, aligning with the current trend across other AI domains.
- Inspired by various message passing mechanisms in GNNs, we have designed a series of rule-based,

- highly scalable instruction prompts for general graph structure representation and graph ML. Although in this paper, our focus lies in exploring instruction tuning on Large Language Models, these prompts can also be utilized for zero-shot experiments on LLMs.
- We conduct self-supervised link prediction as an generic auxiliary task and further investigate its influence on the primary node classification task under a multitask instruction tuning framework. This investigation offers valuable insights into future LLM-based multitask graph learning, highlighting the importance of self-supervised link prediction in enhancing large language models' understanding of graph structures.
- We implement extensive experiments on three widely used graphs: ogbn-arxiv, Cora, PubMed. The results demonstrate our InstructGLM outperforms previous competitive GNN baselines and Transformers-based methods across all three datasets, achieving the top-ranked performance. LLM envisions a technical paradigm where "everything is tokenized". Benefiting from LLM's powerful expressive capability in representing raw data of various modality into text or non-text tokens, all types of node or edge features can essentially be transformed into LLM-compatible tokens, thereby reshaping both the graph structure and the graph attribute information into language tokens, showing the general applicability of our approach. Our experimental results validate the effectiveness of InstructGLM under general graph problem settings and emphasize the trend of utilizing generative LLMs as the new foundational model for graph machine learning.

# 2 Related Work

#### 2.1 GNN-based Methods

Graph Neural Networks (GNNs) [\(Zhou et al.,](#page-13-5) [2020;](#page-13-5) [Wu et al.,](#page-12-6) [2020;](#page-12-6) [Han et al.,](#page-10-3) [2023a;](#page-10-3) [Wu and Wang,](#page-12-7) [2022\)](#page-12-7) have been dominant in graph machine learning for a long period. Leveraging message passing and aggregation, GNNs excel in simultaneously learning node features and graph topology. Overall, GNNs with various message passing mechanisms can be categorized as spatial-based ones [\(Hamil](#page-10-2)[ton et al.,](#page-10-2) [2017;](#page-10-2) [Velickovi](#page-12-3) ˇ c et al. ´ , [2017;](#page-12-3) [Xu et al.,](#page-12-8) [2018a;](#page-12-8) [Monti et al.,](#page-11-9) [2017\)](#page-11-9) and spectral-based ones [\(Kipf and Welling,](#page-11-2) [2016;](#page-11-2) [Defferrard et al.,](#page-9-9) [2016;](#page-9-9)

[Yadati et al.,](#page-13-6) [2019\)](#page-13-6). Inherently, GNNs easily suffer from over-smoothing [\(Cai and Wang,](#page-9-8) [2020\)](#page-9-8), with various regularization techniques such as Mix-Hop, Jump Knowledge and EdgeDrop [\(Xu et al.,](#page-12-9) [2018b;](#page-12-9) [Abu-El-Haija et al.,](#page-9-10) [2019;](#page-9-10) [Rong et al.,](#page-12-10) [2019\)](#page-12-10) proposed to mitigate such an overfitting. Another major drawback of GNNs is their inability to directly process non-numeric raw data such as text or images, requiring additional feature engineering techniques like BoW, TF-IDF, or Skip-gram as a preprocessing step [\(Wang et al.,](#page-12-11) [2021\)](#page-12-11). Its lack of compatibility with existing large-scale generative models presents a significant challenge for integration with other AI domains such as vision and language into a unified intelligent system.

### 2.2 Transformers-based Methods

Attention-based Transformer models can be utilized for graph processing by representing nodes and edges as distinct tokens [\(Müller et al.,](#page-11-10) [2023\)](#page-11-10). However, it is computationally intensive for handling large-scale graphs and the global attention mechanism can not effectively capture the graph's topology [\(Kim et al.,](#page-11-7) [2022\)](#page-11-7). To mitigate the issue, some methods incorporate graph structure information into attention matrices [\(Ying et al.,](#page-13-0) [2021;](#page-13-0) [Park](#page-11-11) [et al.,](#page-11-11) [2022\)](#page-11-11), while others restrict attention to local subgraphs [\(Nguyen et al.,](#page-11-8) [2022\)](#page-11-8) or ingeniously design graph orthogonal vectors for node and edge tokens [\(Kim et al.,](#page-11-7) [2022\)](#page-11-7). These newly designed complex pipelines result in indirect representation of graph structure and significantly increase the learning difficulty. [Zhang et al.](#page-13-7) [\(2021a\)](#page-13-7) utilizes natural language templates for biological concept linking [\(Sokal and Crovello,](#page-12-12) [1970;](#page-12-12) [Wang et al.,](#page-12-13) [2023b\)](#page-12-13). However, it can be difficult to be extended beyond classification due to the use of encoder-only model [\(Liu et al.,](#page-11-12) [2019\)](#page-11-12). Additionally, its natural language templates are not designed for general graph learning thus not as expressive and flexible to serve as a foundation model for graph learning.

### 2.3 Fuse GNN and Transformers

GNNs excel at learning structure, while Transformers are proficient in capturing multi-modality features. To combine the advantages of both, [Chien](#page-9-11) [et al.](#page-9-11) [\(2021\)](#page-9-11) and [Duan et al.](#page-10-13) [\(2023\)](#page-10-13) utilizes multiscale neighborhood prediction and LoRA [\(Hu et al.,](#page-10-14) [2021\)](#page-10-14), respectively, to incorporate language models for generating structure enhanced feature for downstream GNNs. [Mavromatis et al.](#page-11-6) [\(2023\)](#page-11-6) employs GNNs to perform knowledge distillation on LMs,

[Zhao et al.](#page-13-3) [\(2023\)](#page-13-3) trains GNNs and LMs iteratively in a variational inference framework, while [Rong](#page-12-14) [et al.](#page-12-14) [\(2020\)](#page-12-14) attempts to replace attention heads with GNNs to better capture global information. The main drawback of the aforementioned methods is the lack of decoupling between Transformers and GNNs, results in training multiple models and incurs significant computational overhead [\(Nguyen](#page-11-8) [et al.,](#page-11-8) [2022\)](#page-11-8). Moreover, the model performance is still susceptible to inherent issues of GNNs, such as over-smoothing [\(Yang et al.,](#page-13-8) [2020\)](#page-13-8) and the pipeline of multi-model training is usually very complex compared to the simplicity of a single generative LLM framework.

### 2.4 Large Language Model based Methods

Inspired by the remarkable zero-shot capabilities, leveraging LLMs in graph problems has attracted considerable attention. Existing works have included utilizing LLM to select the most suitable graph processor based on the query [\(Zhang,](#page-13-9) [2023\)](#page-13-9), employing LLM's zero-shot explanations for data augmentation to obtain advanced graph features [\(He et al.,](#page-10-11) [2023\)](#page-10-11), generating prompts and benchmarks for graph construction, evaluation, biology and structural reasoning [\(Han et al.,](#page-10-15) [2023b;](#page-10-15) [Jiang](#page-10-16) [et al.,](#page-10-16) [2023;](#page-10-16) [Qian et al.,](#page-11-13) [2023;](#page-11-13) [Guo et al.,](#page-10-17) [2023\)](#page-10-17). There are three works sharing similarities with ours. [Guo et al.](#page-10-17) [\(2023\)](#page-10-17) attempts to complete graph tasks by describing graphs. However, it uses complex formal languages like [\(Brandes et al.,](#page-9-12) [2013;](#page-9-12) [Himsolt,](#page-10-18) [1997\)](#page-10-18) but not flexible natural language. [Wang et al.](#page-12-15) [\(2023a\)](#page-12-15) and [Chen et al.](#page-9-13) [\(2023b\)](#page-9-13) both explore using natural language with LLM for graph problems, with [\(Wang et al.,](#page-12-15) [2023a\)](#page-12-15) focusing on mathematical problems on small graphs while [\(Chen et al.,](#page-9-13) [2023b\)](#page-9-13) concentrating on node classification in Text-Attributed Graphs (TAGs) [\(Hu et al.,](#page-10-19) [2020\)](#page-10-19). In comparison, our natural language instruction prompts exhibit better scalability, applicable to both small and large graphs and not limited to specific graph type. Besides, the three related works only explored the basic capability of LLM for graph tasks in a zero-shot setting. Their performance does not surpass GNN baselines for the most of time with the model freezed, merely demonstrating the potential of LLM as an optional candidate for graph tasks. By contrast, we successfully bridge this gap by conducting instruction tuning on generative LLMs with simple prompts, achieving experimental results that surpass all competitive GNN baselines.

# 3 InstructGLM

In this section, we introduce InstructGLM, a framework utilizing natural language to describe both graph structure and meta features of node and edge for generative LLMs and further addressing graph-related tasks by instruction-tuning. We start with notation setup, followed by outlining the principles behind the design of instruction prompts, and then present a detailed illustration of the pipeline.

# 3.1 Preliminary

Formally, a general graph can be represented as G = (V, A, E, {Nv}v∈V, {Ee}e∈E), where V is the set of nodes, E ⊆ V × V is the edge set, A ∈ {0, 1} |V|×|V| is the adjacent matrix, N<sup>v</sup> is the node feature of v ∈ V and E<sup>e</sup> is the edge feature of e ∈ E. It is worth noting that the node features and edge features can be in various modalities and in diverse forms. For example, node features can be textual information in citation networks, visual images in photography graphs, user profiles in social networks, and even video or audio signals in movie networks. Similarly, edge features can be user friendships in social networks, or product reviews in user-item interaction graph of recommender systems, etc.

#### 3.2 Instruction Prompt Design

In order to comprehensively convey the structure information of a graph and ensure the adaptability of the created instruction prompts to various types of graphs, we have systematically designed a set of graph description prompts centered around a central node. We mainly consider the following three questions when designing the prompts: i) What is the largest hop level of neighbor information about the central node in the prompt? ii) Does the prompt include meta node features or edge features? iii) For prompts with large (≥ 2) hop level neighbors about the central node, does the prompt encompass information about the intermediate nodes or paths along the corresponding connecting route?

Regarding question i), prompts can be classified into two types: those exclusively contain 1-hop connection information, and those with a maximum of 2-hop or 3-hop connection details. Prior works have shown that utilizing up to 3-hop connectivity is sufficient for excellent performance [\(Hamil](#page-10-2)[ton et al.,](#page-10-2) [2017;](#page-10-2) [Velickovi](#page-12-3) ˇ c et al. ´ , [2017;](#page-12-3) [Kipf and](#page-11-2) [Welling,](#page-11-2) [2016\)](#page-11-2), while information beyond 3-hop typically owns a minor impact on improvement and

might even lead to negative effects [\(Zhang et al.,](#page-13-10) [2021b;](#page-13-10) [Cai and Wang,](#page-9-8) [2020\)](#page-9-8). Therefore, the maximum level of neighbor information included in the prompts is up to three. However, benefiting from the flexibility of natural language, our designed prompts can actually accommodate structural information of any hop level. Regarding question ii) and iii), there are two possible scenarios for each question, i.e., if or not to include the node or edge meta features in the prompt, and if or not to include the intermediate connecting paths in the prompt.

We then denote an instruction prompt as T (·) such that I = T (v, A, {Nv}v∈V, {Ee}e∈E) is the input natural language sentence to LLM and v is the central node of this prompt. For instance, the simplest form of a graph description prompt containing at most 2-hop neighbor information is:

$$\mathcal{T}(v,\mathcal{A})=\{v\}$$
 is connected with 
$$\{[v_2]_{v_2\in\mathcal{A}_2^v}\} \text{ within two hops.}$$

while its most detailed form which includes node features, edge features and the corresponding intermediate paths should be:

$$\begin{split} \mathcal{T}(v, &\mathcal{A}, \{\mathcal{N}_v\}_{v \in \mathcal{V}}, \{\mathcal{E}_e\}_{e \in E}) = \{(v, \mathcal{N}_v)\} \text{ is} \\ &\text{connected with } \{[(v_2, \mathcal{N}_{v_2})]_{v_2 \in \mathcal{A}_2^v}\} \\ &\text{within two hops through } \{[(v_1, \mathcal{N}_{v_1})]_{v_1 \in \mathcal{A}_1^v}\} \\ &\text{and featured paths } \{[(\mathcal{E}_{(v,v_1)}, \mathcal{E}_{(v_1,v_2)})] \\ & v_1 \in \mathcal{A}_1^v, v_2 \in \mathcal{A}_1^{v_1}\}, \text{ respectively.} \end{split}$$

where <sup>A</sup><sup>v</sup> k represents the list of node v's k-hop neighbor nodes. Essentially, the above prompt should contain all 2-hop paths with node and edge features like (v, Nv) E(v,v1) −→ (v1, Nv<sup>1</sup> ) E(v1,v2) −→ (v2, Nv<sup>2</sup> ) centering at node v. All our instruction prompts are summarized in Appendix [E.](#page-15-0)

# 3.3 Generative Instruction Tuning for Node Classification

In prompt engineering [\(Li and Liang,](#page-11-14) [2021;](#page-11-14) [Lester](#page-11-15) [et al.,](#page-11-15) [2021;](#page-11-15) [Shin et al.,](#page-12-16) [2020\)](#page-12-16) or in-context learning [\(Dong et al.,](#page-10-20) [2022\)](#page-10-20), pretrained models are usually frozen. Instruction Tuning [\(Wei et al.,](#page-12-17) [2021;](#page-12-17) [Chung](#page-9-14) [et al.,](#page-9-14) [2022\)](#page-9-14), however, directly conveys the requirements of downstream tasks to pretrained models by fusing the original input data with task-specific instructional prompts under the framework of multiprompt training. This facilitates remarkably effective fine-tuning, especially when coupled with

<span id="page-5-0"></span>Figure 2: Illustration of InstructGLM. We use graph prompts to describe each node's multi-hop connectivity and meta features in a scalable mini-batch manner, conveying graph structure concisely and intuitively by pure natural language for learning. Subsequently, we instruct LLMs to generate responses for various graph tasks in a unified language modeling pipeline. We also expand the LLM's vocabulary by creating a new and unique token for each node. More specifically, we set the graph's inherent node feature vectors (e.g. BoW, OGB) as the embedding for these new tokens (depicted as red vectors in the figure) and employ the LLM's pre-trained embedding (depicted as blue vectors in the figure) for natural language tokens.

human feedback (RLHF) [\(Ouyang et al.,](#page-11-4) [2022\)](#page-11-4). Instruction Tuning has already become an indispensable technique for fine-tuning the most powerful large language models.

In this paper, we propose InstructGLM as a multi-prompt instruction-tuning framework tailored for graph learning. Specifically, We utilize a generative large language model, either with an encoder-decoder or a decoder-only architecture, as the backbone. And then we fuse all of our designed instruction prompts, which are spanning at different hop levels with diverse structural information, together as input to the LLM, enabling mutual enhancement among the instructions. By exclusively using natural language to depict graph structures, we succinctly present the graph structure to the LLM and provide a pure NLP interface for all graph-related tasks, making them solvable via a unified pipeline in generative manner. Worth noting that we concentrate on solving node classification task in this study. We train InstructGLM to strictly generate the category label in natural language, and the prevalent Negative Log-Likelihood (i.e. NLL) Loss in language modeling are employed as our objective function.

Given G = (V, A, E, {Nv}v∈V, {Ee}e∈E) and a specific instruction prompt T ∈ {T (·)}, we denote x and y as the LLM's input and target sentence, respectively. Then our pipeline can be formed as:

$$\begin{split} P_{\theta}\left(\mathbf{y}_{j} \mid \mathbf{x}, \mathbf{y}_{< j}\right) &= \text{LLM}_{\theta}\left(\mathbf{x}, \mathbf{y}_{< \mathbf{j}}\right), \\ \mathbf{x} &= \text{Concatenate}(\mathcal{P}; \mathcal{I}; \mathcal{Q}) \\ \mathcal{L}_{\theta} &= -\sum_{j=1}^{|\mathbf{y}|} \log P_{\theta}\left(\mathbf{y}_{j} \mid \mathbf{x}, \mathbf{y}_{< j}\right) \end{split}$$

where I = T (v, A, {Nv}v∈V, {Ee}e∈E) is the graph structure description centering at node v ∈ V, L denotes the NLL loss, P and Q are the taskspecific instruction prefix and query. Specifically, for node classification, we design P and Q for node classification as follows: P = 'Classify the central node into one of the following categories: [<*All category*>]. Pay attention to the multi-hop link relationships between the nodes.' and Q = 'Which category should {v} be classified as?'. More details of the pipeline are depicted in Figure [2](#page-5-0).

Our InstructGLM actually shares essential similarities in mechanisms with various GNNs, thus inheriting their advantages. First, similar to Mix-Hop [\(Abu-El-Haija et al.,](#page-9-10) [2019\)](#page-9-10), which performs graph convolutions on subgraphs extracted at different hop levels, we mix prompts with diverse hoplevel information during training. Second, Jumping Knowledge [\(Xu et al.,](#page-12-9) [2018b\)](#page-12-9) combines outcomes from different convolution layers via jump connections, which is aligned with our prompts featuring

intermediate information and high-hop-level neighbors. Additionally, due to LLM's input length limit, similar to GraphSAGE [\(Hamilton et al.,](#page-10-2) [2017\)](#page-10-2), we conduct neighbor sampling for the central node when filling the prompts to form a mini-batch training. This operation also resembles graph regularization techniques like DropEdge [\(Rong et al.,](#page-12-10) [2019\)](#page-12-10) for preventing over-smoothing [\(Chen et al.,](#page-9-15) [2020a\)](#page-9-15). Moreover, InstructGLM surpasses GNNs in expressiveness. Even a single graph description that contains intermediate paths and k-hop neighbor information is equivalent to a k-layer GNN in expressiveness. Therefore, InstructGLM can readily accommodate the inductive bias of graph tasks without any alterations on LLM's architecture and pipeline. For instance, since our inputs are centralized graph descriptions that directly exhibit the corresponding multi-hop neighbors, self-attention [\(Vaswani et al.,](#page-12-0) [2017\)](#page-12-0) applied on such inputs can be seen as an advanced multi-scale weighted average aggregation mechanism of GATs [\(Velickovi](#page-12-3) ˇ c et al. ´ , [2017;](#page-12-3) [Li et al.,](#page-11-16) [2021\)](#page-11-16), facilitating InstructGLM to effectively grasp different neighbors' varying importance to the central node.

#### 3.4 Auxiliary Self-Supervised Link Prediction

Both SuperGAT [\(Kim and Oh,](#page-10-21) [2022\)](#page-10-21) and DiffPool [\(Ying et al.,](#page-13-11) [2018\)](#page-13-11) introduce auxiliary link prediction task, thus successfully obtain better node representations and performance for node or graph classification, demonstrating that model's comprehension of graph structure can be significantly enhanced by such an auxiliary task. Inspired by them, also to remove the restriction that our instruction prompts can only treat labeled training nodes as central nodes in single-task semi-supervised learning, we introduce self-supervised link prediction as a foundational auxiliary task for InstructGLM. Given arbitrary hop level and central node, we randomly select a neighbor or non-neighbor at this hop level as the candidate. Then we instruct our model to either discriminate whether there is a connection at this hop level between the central node and the candidate node (discriminative prompt) or directly generate the correct neighbor in a generative manner (generative prompt).

Given G = (V, A, E, {Nv}v∈V, {Ee}e∈E), the pipeline of link prediction aligns exactly with node classification. The only distinction lies in the newly designed task-specific prefix and two different query templates for it. Specifically, we design P and Q for link prediction as follows: P =

<span id="page-6-0"></span>

| Method        | OGB          | GIANT        |  |
|---------------|--------------|--------------|--|
| MLP           | 55.50 ± 0.23 | 73.06 ± 0.11 |  |
| GAMLP         | 56.53 ± 0.16 | 73.35 ± 0.08 |  |
| GraphSAGE     | 71.19 ± 0.21 | 74.35 ± 0.14 |  |
| GCN           | 71.74 ± 0.29 | 73.29 ± 0.01 |  |
| DeeperGCN     | 71.92 ± 0.16 | –            |  |
| ALT-OPT       | 72.76 ± 0.00 | –            |  |
| UniMP         | 73.11 ± 0.20 | –            |  |
| LEGNN         | 73.37 ± 0.07 | –            |  |
| GAT           | 73.66 ± 0.11 | 74.15 ± 0.05 |  |
| AGDN          | 73.75 ± 0.21 | 76.02 ± 0.16 |  |
| RvGAT         | 74.02 ± 0.18 | 75.90 ± 0.19 |  |
| DRGAT         | 74.16 ± 0.07 | 76.11 ± 0.09 |  |
| CoarFormer    | 71.66 ± 0.24 | –            |  |
| SGFormer      | 72.63 ± 0.13 | –            |  |
| Graphormer    | 72.81 ± 0.23 | –            |  |
| E2EG          | 73.62 ± 0.14 | –            |  |
| Flan-T5-base  | 73.51 ± 0.16 | 74.45 ± 0.11 |  |
| Flan-T5-large | 74.67 ± 0.08 | 74.80 ± 0.18 |  |
| Llama-7b      | 75.70 ± 0.12 | 76.42 ± 0.09 |  |

Table 1: Results on ogbn-arxiv. We report accuracy on GNNs (Top), Graph Transformers (Middle) and our InstructGLM with different backbones (Bottom).

'Perform link prediction for the central node. Pay attention to the multi-hop link relationships between the nodes.', Qgenerative = 'Which other node will be connected to {v} within {h} hop?' and Qdiscriminative = 'Will {v˜} be connected to {v} within {h} hop?', where v is the central node, v˜ is the candidate node and h is the specified hop level. We enable arbitrary node to act as central node via self-supervised link prediction and ensure a multi-task multi-prompt framework.

### 4 Experiments

### 4.1 Experimental Setup

In this paper, we primarily utilize InstructGLM for node classification, and also conduct selfsupervised link prediction as an auxiliary task. Specifically, we select the following three popular citation graphs: ogbn-arxiv [\(Hu et al.,](#page-10-19) [2020\)](#page-10-19), Cora and PubMed [\(Yang et al.,](#page-13-12) [2016\)](#page-13-12), in which every node represents an academic paper on a specific topic, with its title and abstract included in raw text format. We use accuracy as our metrics in all experiments and employ the default numerical node embedding of the datasets to extend the LLM's

vocabulary by adding node-wise new tokens. Implementation details and elaborated dataset-specific statistics are summarized in Appendix [A](#page-14-0) and [B.](#page-14-1)

#### 4.2 Main Results

Our results achieve single-model state-of-the-art performance, surpassing all single graph learners across all three datasets, including both representative GNN models and graph Transformer models, which demonstrates the promising trend for large language models to serve as the new foundation model for graph learning.

# 4.2.1 ogbn-arxiv

For the ogbn-arxiv, we adopt the same data split as in the OGB open benchmark [\(Hu et al.,](#page-10-19) [2020\)](#page-10-19), i.e. 54%/18%/28% for train/val/test splits, respectively.

We select top-ranked GNNs from the OGB Leaderboard[1](#page-7-0) , including DRGAT, RevGAT, etc., as the baselines [\(Zhang et al.,](#page-13-13) [2022a;](#page-13-13) [Hamilton et al.,](#page-10-2) [2017;](#page-10-2) [Kipf and Welling,](#page-11-2) [2016;](#page-11-2) [Li et al.,](#page-11-17) [2020;](#page-11-17) [Han](#page-10-3) [et al.,](#page-10-3) [2023a;](#page-10-3) [Shi et al.,](#page-12-18) [2020;](#page-12-18) [Yu et al.,](#page-13-14) [2022a;](#page-13-14) [Velickovi](#page-12-3) ˇ c et al. ´ , [2017;](#page-12-3) [Sun et al.,](#page-12-19) [2020;](#page-12-19) [Li et al.,](#page-11-16) [2021;](#page-11-16) [Zhang et al.,](#page-13-15) [2023a\)](#page-13-15). Several most powerful Transformer-based single-model graph learners like Graphormer are also considered for comparison [\(Kuang et al.,](#page-11-18) [2021;](#page-11-18) [Wu et al.,](#page-12-20) [2023;](#page-12-20) [Ying et al.,](#page-13-0) [2021;](#page-13-0) [Dinh et al.,](#page-10-22) [2022\)](#page-10-22).

We instruction-finetune Flan-T5 [\(Chung et al.,](#page-9-14) [2022\)](#page-9-14) and Llama-v1 (LoRA) [\(Touvron et al.,](#page-12-4) [2023;](#page-12-4) [Hu et al.,](#page-10-14) [2021\)](#page-10-14) as the backbone for our InstructGLM. The experimental results in Table [1](#page-6-0) demonstrate that both models outperform all the GNNs and Transformer-based methods. Particularly, when using Llama-v1-7b as the backbone on the default OGB feature, our InstructGLM attains a 1.54% improvement over the best GNN method and a 2.08% improvement over the best Transformer-based method. Moreover, we also achieve new SoTA performance on another popular and advanced feature named GIANT [\(Chien](#page-9-11) [et al.,](#page-9-11) [2021\)](#page-9-11), which is enhanced by graph structure information via multi-scale neighborhood prediction task during preprocessing.

# 4.2.2 Cora & PubMed

In terms of the compared methods for Cora and PubMed datasets [\(He et al.,](#page-10-11) [2023\)](#page-10-11), we select those top-ranked GNNs from the two corresponding

<span id="page-7-3"></span>

| Method        | Cora         | PubMed       |  |
|---------------|--------------|--------------|--|
| MixHop        | 75.65 ± 1.31 | 90.04 ± 1.41 |  |
| GAT           | 76.70 ± 0.42 | 83.28 ± 0.12 |  |
| Geom-GCN      | 85.27 ± 1.48 | 90.05 ± 0.14 |  |
| SGC-v2        | 85.48 ± 1.48 | 85.36 ± 0.52 |  |
| GraphSAGE     | 86.58 ± 0.26 | 86.85 ± 0.11 |  |
| GCN           | 87.78 ± 0.96 | 88.90 ± 0.32 |  |
| BernNet       | 88.52 ± 0.95 | 88.48 ± 0.41 |  |
| FAGCN         | 88.85 ± 1.36 | 89.98 ± 0.54 |  |
| GCNII         | 88.93 ± 1.37 | 89.80 ± 0.30 |  |
| RevGAT        | 89.11 ± 0.00 | 88.50 ± 0.05 |  |
| Snowball-V3   | 89.59 ± 1.58 | 91.44 ± 0.59 |  |
| ACM-GCN+      | 89.75 ± 1.16 | 90.96 ± 0.62 |  |
| Graphormer    | 80.41 ± 0.30 | 88.24 ± 1.50 |  |
| GT            | 86.42 ± 0.82 | 88.75 ± 0.16 |  |
| CoarFormer    | 88.69 ± 0.82 | 89.75 ± 0.31 |  |
| Llama-7b      | 87.08 ± 0.32 | 93.84 ± 0.25 |  |
| Flan-T5-base  | 90.77 ± 0.52 | 94.45 ± 0.12 |  |
| Flan-T5-large | 88.93 ± 1.06 | 94.62 ± 0.13 |  |

Table 2: Results on Cora and PubMed. We report accuracy on GNNs (Top), Graph Transformers (Middle) and our InstructGLM with different backbones (Bottom).

benchmarks[2](#page-7-1) [3](#page-7-2) with 60%/20%/20% train/val/test splits, including Snowball, RevGAT, etc. [\(Abu-](#page-9-10)[El-Haija et al.,](#page-9-10) [2019;](#page-9-10) [Pei et al.,](#page-11-19) [2020;](#page-11-19) [Wu et al.,](#page-12-21) [2019;](#page-12-21) [He et al.,](#page-10-23) [2021;](#page-10-23) [Bo et al.,](#page-9-16) [2021;](#page-9-16) [Chen et al.,](#page-9-17) [2020b;](#page-9-17) [Luan et al.,](#page-11-20) [2022\)](#page-11-20). Three most powerful Transformer-based single-model graph learners on the two benchmarks, i.e., CoarFormer, Graphormer, and GT [\(Dwivedi and Bresson,](#page-10-12) [2020\)](#page-10-12), are also considered as baseline for comparison.

We instruction-finetune Flan-T5 and Llama-v1 (LoRA) as the backbone for our InstructGLM. The experimental results in Table [2](#page-7-3) show that our InstructGLM outperforms all the GNNs and Transformer-based methods. Specifically, Instruct-GLM achieves a 1.02% improvement over the best GNN method and a 2.08% improvement over the best Transformer-based method on Cora dataset, while also achieves a 3.18% improvement over the best GNN and a 4.87% improvement over the best Transformer-based method on PubMed dataset.

#### 4.3 Ablation Study

In our experiments, two crucial operations contributing to the outstanding performance of In-

<span id="page-7-0"></span><sup>1</sup> [stanford-ogbn-arxiv leaderboard](https://ogb.stanford.edu/docs/leader_nodeprop/)

<span id="page-7-1"></span><sup>2</sup>[Cora-60-20-20-random leaderboard](https://paperswithcode.com/sota/node-classification-on-cora-60-20-20-random)

<span id="page-7-2"></span><sup>3</sup> [PubMed-60-20-20-random leaderboard](https://paperswithcode.com/sota/node-classification-on-pubmed-60-20-20-random)

<span id="page-8-0"></span>

| Hop Info              | Link Prediction | ogbn-arxiv  | Cora         | PubMed       |
|-----------------------|-----------------|-------------|--------------|--------------|
|                       |                 | Llama-v1-7b | Flan-T5-base | Flan-T5-base |
| Multi-hop             | w/              | 75.70%      | 90.77%       | 94.45%       |
| Multi-hop             | w/o             | 75.37%      | 87.27%       | 94.35%       |
| 1-hop                 | w/o             | 75.25%      | 86.90%       | 94.30%       |
| Structure-Free-Tuning | w/o             | 74.97%      | 75.65%       | 94.22%       |

Table 3: Ablation Study Results. In particular, since Cora is equipped with the sparsest semantic feature (Bag of Words) among the three datasets (ogbn-arxiv with Skip-gram and PubMed with TF-IDF.), we can observe that introducing multi-hop structural information provides the greatest performance gain on Cora.

structGLM in node classification task are 1) multiprompt instruction-tuning, which provides multihop graph structure information to the LLM, and 2) the utilization of self-supervised link prediction as an auxiliary task. To validate the impact of the two key components on model performance, we conduct ablation experiments on all three datasets, the results are shown in Table [3.](#page-8-0)

Regarding the *Hop Info* column, *Structure-Free-Tuning* indicates fine-tuning the model on titles and abstracts of the nodes, while *1-hop* and *Multi-hop* mean that we utilize prompts that merely include information from 1-hop neighbors and prompts that include information from neighbors with higher hop levels, respectively. The experimental results show that incorporating multi-hop information and including link prediction task can both enhance the model's performance for node classification.

# 5 Conclusions and Future Work

To the best of our knowledge, this work is the first attempt to represent graph structure via natural language description and then further perform instruction-tuning on generative LLMs for graph learning tasks, demonstrating the huge potential of LLMs as the new foundation model for graph ML. Our InstructGLM outperforms all single-model GNNs and Graph Transformers on ogbn-arxiv, Cora and PubMed datasets. Moreover, benefiting from our highly scalable instruction prompts and unified generative pipeline applicable to multi-modality data, InstructGLM can be readily extended to valuable future works along four directions: 1) Leveraging LLMs to generate improved features like TAPE, SimTeG [\(He et al.,](#page-10-11) [2023;](#page-10-11) [Duan et al.,](#page-10-13) [2023\)](#page-10-13) and instruction prompts [\(Wei et al.,](#page-12-22) [2022\)](#page-12-22) for InstructGLM; 2) Enhancing InstructGLM with knowledge distillation [\(Mavro](#page-11-6)[matis et al.,](#page-11-6) [2023\)](#page-11-6) and iterative training [\(Zhao et al.,](#page-13-3) [2023\)](#page-13-3) frameworks; 3) Deploying InstructGLM on more graph tasks such as question answering on knowledge graphs [\(Chen et al.,](#page-9-18) [2023a\)](#page-9-18); 4) Extending InstructGLM to other languages beyond natural language under the premise that "everything is tokenized," to include visual tokens, acoustic tokens, other multi-modality tokens, or even domain specific languages or tokens [\(Li et al.,](#page-11-21) [2024\)](#page-11-21) such as chemical languages. Detailed future works are summarized in Appendix Section [D.](#page-14-2) Overall, our InstructGLM provides a powerful NLP interface for graph machine learning, with generative LLMs and natural language as the driving force, it further contributes to the trend of unifying foundational model architecture and pipeline across multiple AI domains for the AGI pursuit.

# Limitations

The primary limitation of our InstructGLM lies in the input token limit of the large language model (LLM). For example, Flan-T5 can only accept a maximum sentence input length of 512, while Llama allows for 2048. When dealing with largescale graphs, the instruction prompts we construct may not encompass all high-order neighbors within a single natural language sentence due to the limitations of sentence length. The simplest solution to this problem is to construct multiple graph description sentences for each training node (central node) to enumerate all possible neighbors at corresponding hop level. However, this leads to a rapid increase in the training data volume. In this work, learning from GraphSAGE [\(Hamilton et al.,](#page-10-2) [2017\)](#page-10-2), we repeatedly perform random sampling from the multi-hop neighbor lists of the central node until the sentence length reaches the input token limit to mitigate this issue. Despite our implementation achieving impressive results, we believe that improved neighbor sampling and selection strategies

can help InstructGLM better address graph-related tasks, especially in the context of applications involving extremely large-scale graphs like knowledge graphs [\(Pan et al.,](#page-11-22) [2023\)](#page-11-22).

# Ethics Statement

Our method is proposed to provide a powerful natural language processing interface for graph machine learning tasks. Under normal and appropriate usage circumstances, there is no obvious evidence or tendency that our method will lead to significant negative societal impacts.

# References

- <span id="page-9-10"></span>Sami Abu-El-Haija, Bryan Perozzi, Amol Kapoor, Nazanin Alipourfard, Kristina Lerman, Hrayr Harutyunyan, Greg Ver Steeg, and Aram Galstyan. 2019. Mixhop: Higher-order graph convolutional architectures via sparsified neighborhood mixing. In *international conference on machine learning*, pages 21–29. PMLR.
- <span id="page-9-6"></span>Anurag Arnab, Mostafa Dehghani, Georg Heigold, Chen Sun, Mario Luciˇ c, and Cordelia Schmid. 2021. ´ Vivit: A video vision transformer. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 6836–6846.
- <span id="page-9-16"></span>Deyu Bo, Xiao Wang, Chuan Shi, and Huawei Shen. 2021. Beyond low-frequency information in graph convolutional networks. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 35, pages 3950–3957.
- <span id="page-9-12"></span>Ulrik Brandes, Markus Eiglsperger, Jürgen Lerner, and Christian Pich. 2013. Graph markup language (graphml).
- <span id="page-9-4"></span>Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. 2020. Language models are few-shot learners. *Advances in neural information processing systems*, 33:1877–1901.
- <span id="page-9-5"></span>Sébastien Bubeck, Varun Chandrasekaran, Ronen Eldan, Johannes Gehrke, Eric Horvitz, Ece Kamar, Peter Lee, Yin Tat Lee, Yuanzhi Li, Scott Lundberg, et al. 2023. Sparks of artificial general intelligence: Early experiments with gpt-4. *arXiv preprint arXiv:2303.12712*.
- <span id="page-9-8"></span>Chen Cai and Yusu Wang. 2020. A note on oversmoothing for graph neural networks. *arXiv preprint arXiv:2006.13318*.
- <span id="page-9-15"></span>Deli Chen, Yankai Lin, Wei Li, Peng Li, Jie Zhou, and Xu Sun. 2020a. Measuring and relieving the oversmoothing problem for graph neural networks from

- the topological view. In *Proceedings of the AAAI conference on artificial intelligence*, volume 34, pages 3438–3445.
- <span id="page-9-2"></span>I-Fan Chen, Brian King, and Jasha Droppo. 2021. Investigation of training label error impact on rnn-t. *arXiv preprint arXiv:2112.00350*.
- <span id="page-9-18"></span>Jiao Chen, Luyi Ma, Xiaohan Li, Nikhil Thakurdesai, Jianpeng Xu, Jason HD Cho, Kaushiki Nag, Evren Korpeoglu, Sushant Kumar, and Kannan Achan. 2023a. Knowledge graph completion models are few-shot learners: An empirical study of relation labeling in e-commerce with llms. *arXiv preprint arXiv:2305.09858*.
- <span id="page-9-17"></span>Ming Chen, Zhewei Wei, Zengfeng Huang, Bolin Ding, and Yaliang Li. 2020b. Simple and deep graph convolutional networks. In *International conference on machine learning*, pages 1725–1735. PMLR.
- <span id="page-9-13"></span>Zhikai Chen, Haitao Mao, Hang Li, Wei Jin, Hongzhi Wen, Xiaochi Wei, Shuaiqiang Wang, Dawei Yin, Wenqi Fan, Hui Liu, et al. 2023b. Exploring the potential of large language models (llms) in learning on graphs. *arXiv preprint arXiv:2307.03393*.
- <span id="page-9-11"></span>Eli Chien, Wei-Cheng Chang, Cho-Jui Hsieh, Hsiang-Fu Yu, Jiong Zhang, Olgica Milenkovic, and Inderjit S Dhillon. 2021. Node feature extraction by self-supervised multi-scale neighborhood prediction. *arXiv preprint arXiv:2111.00064*.
- <span id="page-9-1"></span>Kyunghyun Cho, Bart Van Merriënboer, Caglar Gulcehre, Dzmitry Bahdanau, Fethi Bougares, Holger Schwenk, and Yoshua Bengio. 2014. Learning phrase representations using rnn encoder-decoder for statistical machine translation. *arXiv preprint arXiv:1406.1078*.
- <span id="page-9-14"></span>Hyung Won Chung, Le Hou, Shayne Longpre, Barret Zoph, Yi Tay, William Fedus, Eric Li, Xuezhi Wang, Mostafa Dehghani, Siddhartha Brahma, et al. 2022. Scaling instruction-finetuned language models. *arXiv preprint arXiv:2210.11416*.
- <span id="page-9-9"></span>Michaël Defferrard, Xavier Bresson, and Pierre Vandergheynst. 2016. Convolutional neural networks on graphs with fast localized spectral filtering. *Advances in neural information processing systems*, 29.
- <span id="page-9-0"></span>Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. 2009. Imagenet: A large-scale hierarchical image database. In *2009 IEEE conference on computer vision and pattern recognition*, pages 248–255. Ieee.
- <span id="page-9-3"></span>Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. 2018. Bert: Pre-training of deep bidirectional transformers for language understanding. *arXiv preprint arXiv:1810.04805*.
- <span id="page-9-7"></span>Norman Di Palo, Arunkumar Byravan, Leonard Hasenclever, Markus Wulfmeier, Nicolas Heess, and Martin Riedmiller. 2023. Towards a unified agent with foundation models. In *Workshop on Reincarnating Reinforcement Learning at ICLR 2023*.

- <span id="page-10-22"></span>Tu Anh Dinh, Jeroen den Boef, Joran Cornelisse, and Paul Groth. 2022. E2eg: End-to-end node classification using graph topology and text-based node attributes. *arXiv preprint arXiv:2208.04609*.
- <span id="page-10-20"></span>Qingxiu Dong, Lei Li, Damai Dai, Ce Zheng, Zhiyong Wu, Baobao Chang, Xu Sun, Jingjing Xu, and Zhifang Sui. 2022. A survey for in-context learning. *arXiv preprint arXiv:2301.00234*.
- <span id="page-10-5"></span>Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, et al. 2020. An image is worth 16x16 words: Transformers for image recognition at scale. *arXiv preprint arXiv:2010.11929*.
- <span id="page-10-13"></span>Keyu Duan, Qian Liu, Tat-Seng Chua, Shuicheng Yan, Wei Tsang Ooi, Qizhe Xie, and Junxian He. 2023. Simteg: A frustratingly simple approach improves textual graph learning. *arXiv preprint arXiv:2308.02565*.
- <span id="page-10-12"></span>Vijay Prakash Dwivedi and Xavier Bresson. 2020. A generalization of transformer networks to graphs. *arXiv preprint arXiv:2012.09699*.
- <span id="page-10-0"></span>Jeffrey L Elman. 1990. Finding structure in time. *Cognitive science*, 14(2):179–211.
- <span id="page-10-24"></span>Wenzheng Feng, Jie Zhang, Yuxiao Dong, Yu Han, Huanbo Luan, Qian Xu, Qiang Yang, Evgeny Kharlamov, and Jie Tang. 2020. Graph random neural networks for semi-supervised learning on graphs. *Advances in neural information processing systems*, 33:22092–22103.
- <span id="page-10-4"></span>Yingqiang Ge, Wenyue Hua, Kai Mei, jianchao ji, Juntao Tan, Shuyuan Xu, Zelong Li, and Yongfeng Zhang. 2023. OpenAGI: When LLM meets domain experts. In *Thirty-seventh Conference on Neural Information Processing Systems*.
- <span id="page-10-6"></span>Shijie Geng, Shuchang Liu, Zuohui Fu, Yingqiang Ge, and Yongfeng Zhang. 2022. Recommendation as language processing (rlp): A unified pretrain, personalized prompt & predict paradigm (p5). In *Proceedings of the 16th ACM Conference on Recommender Systems*, pages 299–315.
- <span id="page-10-8"></span>Shijie Geng, Juntao Tan, Shuchang Liu, Zuohui Fu, and Yongfeng Zhang. 2023. VIP5: Towards multimodal foundation models for recommendation. In *The 2023 Conference on Empirical Methods in Natural Language Processing*.
- <span id="page-10-25"></span>Ian Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David Warde-Farley, Sherjil Ozair, Aaron Courville, and Yoshua Bengio. 2014. Generative adversarial nets. *Advances in neural information processing systems*, 27.
- <span id="page-10-17"></span>Jiayan Guo, Lun Du, and Hengyu Liu. 2023. Gpt4graph: Can large language models understand graph structured data? an empirical evaluation and benchmarking. *arXiv preprint arXiv:2305.15066*.

- <span id="page-10-2"></span>Will Hamilton, Zhitao Ying, and Jure Leskovec. 2017. Inductive representation learning on large graphs. *Advances in neural information processing systems*, 30.
- <span id="page-10-3"></span>Haoyu Han, Xiaorui Liu, Haitao Mao, MohamadAli Torkamani, Feng Shi, Victor Lee, and Jiliang Tang. 2023a. Alternately optimized graph neural networks. In *International Conference on Machine Learning*, pages 12411–12429. PMLR.
- <span id="page-10-15"></span>Jiuzhou Han, Nigel Collier, Wray Buntine, and Ehsan Shareghi. 2023b. Pive: Prompting with iterative verification improving graph-based generative capability of llms. *arXiv preprint arXiv:2305.12392*.
- <span id="page-10-23"></span>Mingguo He, Zhewei Wei, Hongteng Xu, et al. 2021. Bernnet: Learning arbitrary graph spectral filters via bernstein approximation. *Advances in Neural Information Processing Systems*, 34:14239–14251.
- <span id="page-10-11"></span>Xiaoxin He, Xavier Bresson, Thomas Laurent, and Bryan Hooi. 2023. Explanations as features: Llmbased features for text-attributed graphs. *arXiv preprint arXiv:2305.19523*.
- <span id="page-10-18"></span>Michael Himsolt. 1997. Gml: A portable graph file format. Technical report, Technical report, Universitat Passau.
- <span id="page-10-1"></span>Sepp Hochreiter and Jürgen Schmidhuber. 1997. Long short-term memory. *Neural computation*, 9(8).
- <span id="page-10-14"></span>Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. 2021. Lora: Low-rank adaptation of large language models. *arXiv preprint arXiv:2106.09685*.
- <span id="page-10-19"></span>Weihua Hu, Matthias Fey, Marinka Zitnik, Yuxiao Dong, Hongyu Ren, Bowen Liu, Michele Catasta, and Jure Leskovec. 2020. Open graph benchmark: Datasets for machine learning on graphs. *Advances in neural information processing systems*, 33:22118–22133.
- <span id="page-10-9"></span>Wenyue Hua, Yingqiang Ge, Shuyuan Xu, Jianchao Ji, and Yongfeng Zhang. 2024. Up5: Unbiased foundation model for fairness-aware recommendation. *EACL*.
- <span id="page-10-7"></span>Wenyue Hua, Shuyuan Xu, Yingqiang Ge, and Yongfeng Zhang. 2023. How to index item ids for recommendation foundation models. *SIGIR-AP*.
- <span id="page-10-10"></span>Jianchao Ji, Zelong Li, Shuyuan Xu, Wenyue Hua, Yingqiang Ge, Juntao Tan, and Yongfeng Zhang. 2024. Genrec: Large language model for generative recommendation. *ECIR*.
- <span id="page-10-16"></span>Jinhao Jiang, Kun Zhou, Zican Dong, Keming Ye, Wayne Xin Zhao, and Ji-Rong Wen. 2023. Structgpt: A general framework for large language model to reason over structured data. *arXiv preprint arXiv:2305.09645*.
- <span id="page-10-21"></span>Dongkwan Kim and Alice Oh. 2022. How to find your friendly neighborhood: Graph attention design with self-supervision. *arXiv preprint arXiv:2204.04879*.

- <span id="page-11-7"></span>Jinwoo Kim, Dat Nguyen, Seonwoo Min, Sungjun Cho, Moontae Lee, Honglak Lee, and Seunghoon Hong. 2022. Pure transformers are powerful graph learners. *Advances in Neural Information Processing Systems*, 35:14582–14595.
- <span id="page-11-2"></span>Thomas N Kipf and Max Welling. 2016. Semisupervised classification with graph convolutional networks. *arXiv preprint arXiv:1609.02907*.
- <span id="page-11-18"></span>Weirui Kuang, WANG Zhen, Yaliang Li, Zhewei Wei, and Bolin Ding. 2021. Coarformer: Transformer for large graph via graph coarsening.
- <span id="page-11-0"></span>Yann LeCun, Yoshua Bengio, et al. 1995. Convolutional networks for images, speech, and time series. *The handbook of brain theory and neural networks*, 3361(10):1995.
- <span id="page-11-15"></span>Brian Lester, Rami Al-Rfou, and Noah Constant. 2021. The power of scale for parameter-efficient prompt tuning. *arXiv preprint arXiv:2104.08691*.
- <span id="page-11-16"></span>Guohao Li, Matthias Müller, Bernard Ghanem, and Vladlen Koltun. 2021. Training graph neural networks with 1000 layers. In *International conference on machine learning*, pages 6437–6449. PMLR.
- <span id="page-11-17"></span>Guohao Li, Chenxin Xiong, Ali Thabet, and Bernard Ghanem. 2020. Deepergcn: All you need to train deeper gcns. *arXiv preprint arXiv:2006.07739*.
- <span id="page-11-14"></span>Xiang Lisa Li and Percy Liang. 2021. Prefix-tuning: Optimizing continuous prompts for generation. *arXiv preprint arXiv:2101.00190*.
- <span id="page-11-21"></span>Zelong Li, Wenyue Hua, Hao Wang, He Zhu, and Yongfeng Zhang. 2024. Formal-LLM: Integrating Formal Language and Natural Language for Controllable LLM-based Agents. *arXiv:2402.00798*.
- <span id="page-11-1"></span>Tsung-Yi Lin, Michael Maire, Serge Belongie, James Hays, Pietro Perona, Deva Ramanan, Piotr Dollár, and C Lawrence Zitnick. 2014. Microsoft coco: Common objects in context. In *Computer Vision– ECCV 2014: 13th European Conference, Zurich, Switzerland, September 6-12, 2014, Proceedings, Part V 13*, pages 740–755. Springer.
- <span id="page-11-12"></span>Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer, and Veselin Stoyanov. 2019. Roberta: A robustly optimized bert pretraining approach. *arXiv preprint arXiv:1907.11692*.
- <span id="page-11-23"></span>Ilya Loshchilov and Frank Hutter. 2017. Decoupled weight decay regularization. *arXiv preprint arXiv:1711.05101*.
- <span id="page-11-20"></span>Sitao Luan, Chenqing Hua, Qincheng Lu, Jiaqi Zhu, Mingde Zhao, Shuyuan Zhang, Xiao-Wen Chang, and Doina Precup. 2022. Revisiting heterophily for graph neural networks. *Advances in neural information processing systems*, 35:1362–1375.

- <span id="page-11-24"></span>Sitao Luan, Mingde Zhao, Xiao-Wen Chang, and Doina Precup. 2019. Break the ceiling: Stronger multiscale deep graph convolutional networks. *Advances in neural information processing systems*, 32.
- <span id="page-11-6"></span>Costas Mavromatis, Vassilis N Ioannidis, Shen Wang, Da Zheng, Soji Adeshina, Jun Ma, Han Zhao, Christos Faloutsos, and George Karypis. 2023. Train your own gnn teacher: Graph-aware distillation on textual graphs. *arXiv preprint arXiv:2304.10668*.
- <span id="page-11-9"></span>Federico Monti, Davide Boscaini, Jonathan Masci, Emanuele Rodola, Jan Svoboda, and Michael M Bronstein. 2017. Geometric deep learning on graphs and manifolds using mixture model cnns. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 5115–5124.
- <span id="page-11-10"></span>Luis Müller, Mikhail Galkin, Christopher Morris, and Ladislav Rampášek. 2023. Attending to graph transformers. *arXiv preprint arXiv:2302.04181*.
- <span id="page-11-8"></span>Dai Quoc Nguyen, Tu Dinh Nguyen, and Dinh Phung. 2022. Universal graph transformer self-attention networks. In *Companion Proceedings of the Web Conference 2022*, pages 193–196.
- <span id="page-11-4"></span>Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida, Carroll Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, et al. 2022. Training language models to follow instructions with human feedback. *Advances in Neural Information Processing Systems*, 35:27730–27744.
- <span id="page-11-22"></span>Shirui Pan, Linhao Luo, Yufei Wang, Chen Chen, Jiapu Wang, and Xindong Wu. 2023. Unifying large language models and knowledge graphs: A roadmap. *arXiv preprint arXiv:2306.08302*.
- <span id="page-11-11"></span>Wonpyo Park, Woonggi Chang, Donggeon Lee, Juntae Kim, and Seung-won Hwang. 2022. Grpe: Relative positional encoding for graph transformer. *arXiv preprint arXiv:2201.12787*.
- <span id="page-11-19"></span>Hongbin Pei, Bingzhe Wei, Kevin Chen-Chuan Chang, Yu Lei, and Bo Yang. 2020. Geom-gcn: Geometric graph convolutional networks. *arXiv preprint arXiv:2002.05287*.
- <span id="page-11-13"></span>Chen Qian, Huayi Tang, Zhirui Yang, Hong Liang, and Yong Liu. 2023. Can large language models empower molecular property prediction? *arXiv preprint arXiv:2307.07443*.
- <span id="page-11-5"></span>Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. 2021. Learning transferable visual models from natural language supervision. In *International conference on machine learning*, pages 8748–8763. PMLR.
- <span id="page-11-3"></span>Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J Liu. 2020. Exploring the limits of transfer learning with a unified text-to-text transformer. *The Journal of Machine Learning Research*, 21(1):5485–5551.

- <span id="page-12-14"></span>Yu Rong, Yatao Bian, Tingyang Xu, Weiyang Xie, Ying Wei, Wenbing Huang, and Junzhou Huang. 2020. Self-supervised graph transformer on largescale molecular data. *Advances in Neural Information Processing Systems*, 33:12559–12571.
- <span id="page-12-10"></span>Yu Rong, Wenbing Huang, Tingyang Xu, and Junzhou Huang. 2019. Dropedge: Towards deep graph convolutional networks on node classification. *arXiv preprint arXiv:1907.10903*.
- <span id="page-12-2"></span>Paul-Edouard Sarlin, Daniel DeTone, Tomasz Malisiewicz, and Andrew Rabinovich. 2020. Superglue: Learning feature matching with graph neural networks. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 4938–4947.
- <span id="page-12-18"></span>Yunsheng Shi, Zhengjie Huang, Shikun Feng, Hui Zhong, Wenjin Wang, and Yu Sun. 2020. Masked label prediction: Unified message passing model for semi-supervised classification. *arXiv preprint arXiv:2009.03509*.
- <span id="page-12-16"></span>Taylor Shin, Yasaman Razeghi, Robert L Logan IV, Eric Wallace, and Sameer Singh. 2020. Autoprompt: Eliciting knowledge from language models with automatically generated prompts. *arXiv preprint arXiv:2010.15980*.
- <span id="page-12-5"></span>Shikhar Singh, Nuan Wen, Yu Hou, Pegah Alipoormolabashi, Te-Lin Wu, Xuezhe Ma, and Nanyun Peng. 2021. Com2sense: A commonsense reasoning benchmark with complementary sentences. *arXiv preprint arXiv:2106.00969*.
- <span id="page-12-12"></span>Robert R Sokal and Theodore J Crovello. 1970. The biological species concept: a critical evaluation. *The American Naturalist*, 104(936):127–153.
- <span id="page-12-19"></span>Chuxiong Sun, Jie Hu, Hongming Gu, Jinpeng Chen, and Mingchuan Yang. 2020. Adaptive graph diffusion networks. *arXiv preprint arXiv:2012.15024*.
- <span id="page-12-1"></span>Christian Szegedy, Vincent Vanhoucke, Sergey Ioffe, Jon Shlens, and Zbigniew Wojna. 2016. Rethinking the inception architecture for computer vision. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 2818–2826.
- <span id="page-12-4"></span>Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, et al. 2023. Llama: Open and efficient foundation language models. *arXiv preprint arXiv:2302.13971*.
- <span id="page-12-0"></span>Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. *Advances in neural information processing systems*, 30.
- <span id="page-12-3"></span>Petar Velickovi ˇ c, Guillem Cucurull, Arantxa Casanova, ´ Adriana Romero, Pietro Lio, and Yoshua Bengio. 2017. Graph attention networks. *arXiv preprint arXiv:1710.10903*.

- <span id="page-12-15"></span>Heng Wang, Shangbin Feng, Tianxing He, Zhaoxuan Tan, Xiaochuang Han, and Yulia Tsvetkov. 2023a. Can language models solve graph problems in natural language? *arXiv preprint arXiv:2305.10037*.
- <span id="page-12-13"></span>Qinyong Wang, Zhenxiang Gao, and Rong Xu. 2023b. Exploring the in-context learning ability of large language model for biomedical concept linking. *arXiv preprint arXiv:2307.01137*.
- <span id="page-12-11"></span>Yangkun Wang, Jiarui Jin, Weinan Zhang, Yong Yu, Zheng Zhang, and David Wipf. 2021. Bag of tricks for node classification with graph neural networks. *arXiv preprint arXiv:2103.13355*.
- <span id="page-12-17"></span>Jason Wei, Maarten Bosma, Vincent Y Zhao, Kelvin Guu, Adams Wei Yu, Brian Lester, Nan Du, Andrew M Dai, and Quoc V Le. 2021. Finetuned language models are zero-shot learners. *arXiv preprint arXiv:2109.01652*.
- <span id="page-12-22"></span>Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. 2022. Chain-of-thought prompting elicits reasoning in large language models. *Advances in Neural Information Processing Systems*, 35:24824–24837.
- <span id="page-12-21"></span>Felix Wu, Amauri Souza, Tianyi Zhang, Christopher Fifty, Tao Yu, and Kilian Weinberger. 2019. Simplifying graph convolutional networks. In *International conference on machine learning*, pages 6861–6871. PMLR.
- <span id="page-12-7"></span>Nan Wu and Chaofan Wang. 2022. Gtnet: A tree-based deep graph learning architecture. *arXiv preprint arXiv:2204.12802*.
- <span id="page-12-23"></span>Qitian Wu, Wentao Zhao, Zenan Li, David P Wipf, and Junchi Yan. 2022. Nodeformer: A scalable graph structure learning transformer for node classification. *Advances in Neural Information Processing Systems*, 35:27387–27401.
- <span id="page-12-20"></span>Qitian Wu, Wentao Zhao, Chenxiao Yang, Hengrui Zhang, Fan Nie, Haitian Jiang, Yatao Bian, and Junchi Yan. 2023. Simplifying and empowering transformers for large-graph representations. *arXiv preprint arXiv:2306.10759*.
- <span id="page-12-6"></span>Zonghan Wu, Shirui Pan, Fengwen Chen, Guodong Long, Chengqi Zhang, and S Yu Philip. 2020. A comprehensive survey on graph neural networks. *IEEE transactions on neural networks and learning systems*, 32(1):4–24.
- <span id="page-12-8"></span>Keyulu Xu, Weihua Hu, Jure Leskovec, and Stefanie Jegelka. 2018a. How powerful are graph neural networks? *arXiv preprint arXiv:1810.00826*.
- <span id="page-12-9"></span>Keyulu Xu, Chengtao Li, Yonglong Tian, Tomohiro Sonobe, Ken-ichi Kawarabayashi, and Stefanie Jegelka. 2018b. Representation learning on graphs with jumping knowledge networks. In *International conference on machine learning*, pages 5453–5462. PMLR.

- <span id="page-13-2"></span>Shuyuan Xu, Wenyue Hua, and Yongfeng Zhang. 2023. Openp5: Benchmarking foundation models for recommendation. *arXiv:2306.11134*.
- <span id="page-13-6"></span>Naganand Yadati, Madhav Nimishakavi, Prateek Yadav, Vikram Nitin, Anand Louis, and Partha Talukdar. 2019. Hypergcn: A new method for training graph convolutional networks on hypergraphs. *Advances in neural information processing systems*, 32.
- <span id="page-13-8"></span>Chaoqi Yang, Ruijie Wang, Shuochao Yao, Shengzhong Liu, and Tarek Abdelzaher. 2020. Revisiting over-smoothing in deep gcns. *arXiv preprint arXiv:2003.13663*.
- <span id="page-13-12"></span>Zhilin Yang, William Cohen, and Ruslan Salakhudinov. 2016. Revisiting semi-supervised learning with graph embeddings. In *International conference on machine learning*, pages 40–48. PMLR.
- <span id="page-13-0"></span>Chengxuan Ying, Tianle Cai, Shengjie Luo, Shuxin Zheng, Guolin Ke, Di He, Yanming Shen, and Tie-Yan Liu. 2021. Do transformers really perform badly for graph representation? *Advances in Neural Information Processing Systems*, 34:28877–28888.
- <span id="page-13-11"></span>Zhitao Ying, Jiaxuan You, Christopher Morris, Xiang Ren, Will Hamilton, and Jure Leskovec. 2018. Hierarchical graph representation learning with differentiable pooling. *Advances in neural information processing systems*, 31.
- <span id="page-13-14"></span>Le Yu, Leilei Sun, Bowen Du, Tongyu Zhu, and Weifeng Lv. 2022a. Label-enhanced graph neural network for semi-supervised node classification. *IEEE Transactions on Knowledge and Data Engineering*.
- <span id="page-13-16"></span>Lu Yu, Shichao Pei, Lizhong Ding, Jun Zhou, Longfei Li, Chuxu Zhang, and Xiangliang Zhang. 2022b. Sail: Self-augmented graph contrastive learning. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 36, pages 8927–8935.
- <span id="page-13-9"></span>Jiawei Zhang. 2023. Graph-toolformer: To empower llms with graph reasoning ability via prompt augmented by chatgpt. *arXiv preprint arXiv:2304.11116*.
- <span id="page-13-7"></span>Jiayou Zhang, Zhirui Wang, Shizhuo Zhang, Megh Manoj Bhalerao, Yucong Liu, Dawei Zhu, and Sheng Wang. 2021a. Graphprompt: Biomedical entity normalization using graph-based prompt templates. *arXiv preprint arXiv:2112.03002*.
- <span id="page-13-15"></span>Lei Zhang, Xiaodong Yan, Jianshan He, Ruopeng Li, and Wei Chu. 2023a. Drgcn: Dynamic evolving initial residual for deep graph convolutional networks. *arXiv preprint arXiv:2302.05083*.
- <span id="page-13-10"></span>Wentao Zhang, Zeang Sheng, Yuezihan Jiang, Yikuan Xia, Jun Gao, Zhi Yang, and Bin Cui. 2021b. Evaluating deep graph neural networks. *arXiv preprint arXiv:2108.00955*.

- <span id="page-13-13"></span>Wentao Zhang, Ziqi Yin, Zeang Sheng, Yang Li, Wen Ouyang, Xiaosen Li, Yangyu Tao, Zhi Yang, and Bin Cui. 2022a. Graph attention multi-layer perceptron. In *Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining*, pages 4560–4570.
- <span id="page-13-1"></span>Yiyuan Zhang, Kaixiong Gong, Kaipeng Zhang, Hongsheng Li, Yu Qiao, Wanli Ouyang, and Xiangyu Yue. 2023b. Meta-transformer: A unified framework for multimodal learning. *arXiv preprint arXiv:2307.10802*.
- <span id="page-13-17"></span>Zaixi Zhang, Qi Liu, Qingyong Hu, and Chee-Kong Lee. 2022b. Hierarchical graph transformer with adaptive node sampling. *Advances in Neural Information Processing Systems*, 35:21171–21183.
- <span id="page-13-4"></span>Zhilu Zhang and Mert Sabuncu. 2018. Generalized cross entropy loss for training deep neural networks with noisy labels. *Advances in neural information processing systems*, 31.
- <span id="page-13-3"></span>Jianan Zhao, Meng Qu, Chaozhuo Li, Hao Yan, Qian Liu, Rui Li, Xing Xie, and Jian Tang. 2023. Learning on large-scale text-attributed graphs via variational inference. *ICLR*.
- <span id="page-13-5"></span>Jie Zhou, Ganqu Cui, Shengding Hu, Zhengyan Zhang, Cheng Yang, Zhiyuan Liu, Lifeng Wang, Changcheng Li, and Maosong Sun. 2020. Graph neural networks: A review of methods and applications. *AI open*, 1:57–81.

# APPENDIX

### <span id="page-14-0"></span>A Implementation Details

We employ a multi-prompt instruction-tuning framework for all of our experiments and report test accuracy as our metric. Also, we employ a simple MLP over the default feature embedding of the node tokens to align their dimension with the natural language word token embeddings. All of all our experiments are conducted on four 40G A100 GPUs.

For ogbn-arxiv dataset, we adopt the same dataset splits as in the OGB open benchmark [\(Hu](#page-10-19) [et al.,](#page-10-19) [2020\)](#page-10-19), which is 54%/18%/28%. It takes 3.5 hours per epoch for Flan-T5-Large and 6 hours per epoch for Llama-7b during training. For Cora and PubMed datasets, we use the version that contains raw text information proposed in [\(He et al.,](#page-10-11) [2023\)](#page-10-11) and employ a 60%/20%/20% train/val/test splits for our experiments. It takes about 1.5 hours per epoch for Flan-T5-Large (770M) and 2.5 hours per epoch for Llama-v1-7b-LoRA (18M) during training.

To investigate InstructGLM's performance under low-label-ratio training setting, following [Yang](#page-13-12) [et al.](#page-13-12) [\(2016\)](#page-13-12), we conduct further experiments on the PubMed dataset with the fixed 20 labeled training nodes per class at a 0.3% label ratio, and it takes about 5 minutes per epoch for Flan-T5-Large and 15 minutes per epoch for Llama-v1-7b during training due to limited labeled data.

For both normal setting and low-label-ratio setting, the inference time is about 35ms on Flan-T5- Large and 450ms on Llama-7b per graph prompt sentence.

In terms of hyper-parameter selection, we perform grid search within the specified range for the following parameters: (learning rate: 1e-5, 3e-5, 8e-5, 1e-4, 3e-4, 1e-3), (batch size: 32, 64, 128, 256, 512). We employed the AdamW [\(Loshchilov](#page-11-23) [and Hutter,](#page-11-23) [2017\)](#page-11-23) optimizer with a weight decay at 0. All experiments are conducted with 4 epochs.

# <span id="page-14-1"></span>B Dataset Statistics

The detailed statistics of the datasets are shown in Table [4.](#page-15-1)

### C Instruction Tuning at Low Label Ratio

In previous experiments, our data splits all ensured a relatively high ratio of labeled training nodes. To further investigate the scalability and robustness of our InstructGLM, we conduct experiments on

the PubMed dataset using its another widely-used splits with extremely low label ratio. Specifically, we have only 60 training nodes available in this setting thus the label ratio is 0.3%.

We consider top-ranked GNNs from the corresponding leaderboard[4](#page-14-3) , including SAIL, ALT-OPT, GRAND, etc., as the GNN baselines [\(Luan](#page-11-24) [et al.,](#page-11-24) [2019;](#page-11-24) [Kim and Oh,](#page-10-21) [2022;](#page-10-21) [Feng et al.,](#page-10-24) [2020;](#page-10-24) [Han et al.,](#page-10-3) [2023a;](#page-10-3) [Yu et al.,](#page-13-16) [2022b\)](#page-13-16). We also include the three most outstanding Transformerbased graph learners under this dataset setting, i.e., ANS-GT, NodeFormer and SGFormer [\(Zhang](#page-13-17) [et al.,](#page-13-17) [2022b;](#page-13-17) [Wu et al.,](#page-12-23) [2022,](#page-12-23) [2023\)](#page-12-20). We then instruction-finetune Flan-T5 and Llama as the backbone for our InstructGLM. Experimental results in Table [5](#page-14-4) show that InstructGLM outperforms all GNNs with an improvement of 5.8% against the best GNN baseline. It also surpasses the best Transformer-based model by 9.3% and achieves new SoTA performance on the leaderboard, demonstrating the data-efficiency of InstructGLM.

<span id="page-14-4"></span>

| Method        | Accuracy   |
|---------------|------------|
| GraphSAGE     | 76.8 ± 0.9 |
| GAT           | 79.0 ± 1.4 |
| Snowball      | 79.2 ± 0.3 |
| GCN           | 80.4 ± 0.4 |
| SuperGAT      | 81.7 ± 0.5 |
| ALT-OPT       | 82.5 ± 1.7 |
| GRAND         | 82.7 ± 0.6 |
| SAIL          | 83.8 ± 0.1 |
| ANS-GT        | 79.6 ± 1.0 |
| NodeFormer    | 79.9 ± 1.0 |
| SGFormer      | 80.3 ± 0.6 |
| Llama-7b      | 85.1 ± 0.6 |
| Flan-T5-base  | 88.2 ± 0.3 |
| Flan-T5-large | 89.6 ± 0.4 |

Table 5: Results on PubMed with 60 training nodes: accuracy on GNNs (Top), Graph Transformers (Middle) and InstructGLM with different backbones (Bottom).

## <span id="page-14-2"></span>D Detailed Discussions on Future Work

Potential valuable future work can be explored along three dimensions:

• For TAGs, our experiments only used the default OGB-feature embeddings. Future work can consider using more advanced TAG-related embedding features such as LLM-based features

<span id="page-14-3"></span><sup>4</sup> [PubMed-Planetoid leaderboard](https://paperswithcode.com/sota/node-classification-on-pubmed-with-public)

<span id="page-15-1"></span>

| Dataset    | #Node   | #Edge     | #Class | Default Feature   | #Features |
|------------|---------|-----------|--------|-------------------|-----------|
| ogbn-arxiv | 169,343 | 1,166,243 | 40     | Skip-gram / GIANT | 128 / 768 |
| Cora       | 2,708   | 5,429     | 7      | Bag of Words      | 1433      |
| PubMed     | 19,717  | 44,338    | 3      | TF-IDF            | 500       |

Table 4: Dataset Statistics

like TAPE [\(He et al.,](#page-10-11) [2023\)](#page-10-11) and SimTeG [\(Duan](#page-10-13) [et al.,](#page-10-13) [2023\)](#page-10-13). Additionally, leveraging LLM for Chain-of-Thought [\(Wei et al.,](#page-12-22) [2022\)](#page-12-22), structure information summary, and other data augmentation techniques to generate more powerful instruction prompts will be a promising research direction for graph language models.

- InstructGLM can be integrated into frameworks like GAN and GLEM [\(Goodfellow et al.,](#page-10-25) [2014;](#page-10-25) [Zhao et al.,](#page-13-3) [2023\)](#page-13-3) for multi-model iterative training, or utilize off-the-shelf GNNs for knowledge distillation [\(Mavromatis et al.,](#page-11-6) [2023\)](#page-11-6). Also, classic graph machine learning techniques like label reuse, Self-Knowledge Distillation (Self-KD), Correct & Smooth can further enhance the model's performance.
- Benefiting from the high flexibility and expressiveness of language and the highly scalable design of our instruction prompts, InstructGLM can be easily extended to various kinds of graphs and modalities within a unified generative language modeling framework, since "everything can be tokenized," including texts, images, videos, audios and other modalities, and inserted into language prompts. Besides, our designed instruction prompts can be further used for inductive node classification tasks. Furthermore, with only slight modifications to the prompts, tasks such as graph classification, intermediate node or path prediction, and even relation-based question answering tasks in knowledge graphs with rich edge features can be effectively deployed.

### <span id="page-15-0"></span>E Instruction Prompts

We present all of our designed instruction prompts. It is worth noting that we follow the following conventions when numbering the prompts:

- The length of each prompt number is 4.
- The first digit represents the task index, where 1 represents the node classification task and 2 represents the link prediction task.

- The second digit represents whether node features or edge features (such as text information) other than numerical feature embedding are used in the prompt. 1 means not used and 2 means used.
- The third digit represents the maximum hop order corresponding to the structural information considered in this prompt. 1 represents only the 1-hop neighbors are included, while 2 and 3 represent the structural information including 2-hop and 3-hop neighbors, respectively.
- The fourth digit represents whether the intermediate node information (i.e. the path) in the highorder connection is considered in this prompt. If the digit is even, it means that the intermediate node is considered, while an odd digit indicates otherwise.
- Specially, in node classification task, we designed a graph-structure-free prompt and numbered it as 1-0-0-0.

# E.1 Node Classification

# Task-specific prefix:

Classify the paper according to its topic into one of the following categories:{{All Category List}}.\n Node represents academic paper with a specific topic, link represents a citation between the two papers. Pay attention to the multi-hop link relationship between the nodes.

#### Prompt ID: 1-1-1-1

Input template:

{{central node}} is connected with {{1-hop neighbor list}} within one hop. Which category should {{central node}} be classified as?

Target template: {{category}}

# Prompt ID: 1-1-2-1

Input template:

{{central node}} is connected with {{2-hop neighbor list}} within two hops. Which category should {{central node}} be classified as?

Target template: {{category}}

# Prompt ID: 1-1-2-2

Input template:

{{central node}} is connected with {{2-hop neighbor list}} within two hops through {{the corresponding 1-hop intermediate node list}}, respectively. Which category should {{central node}} be classified as?

Target template: {{category}}

# Prompt ID: 1-1-3-1

Input template:

{{central node}} is connected with {{3-hop neighbor list}} within three hops. Which category should {{central node}} be classified as?

Target template: {{category}}

# Prompt ID: 1-1-3-2

Input template:

{{central node}} is connected with {{3-hop neighbor list}} within three hops through {{the corresponding 2-hop intermediate path list}}, respectively. Which category should {{central node}} be classified as?

Target template: {{category}}

### Prompt ID: 1-2-1-1

Input template:

({{central node}},{{text feature}}) is connected with {{1-hop neighbor list attached with text feature}} within one hop. Which category should ({{central node}},{{text feature}}) be classified as?

Target template: {{category}}

### Prompt ID: 1-2-2-1

Input template:

({{central node}},{{text feature}}) is connected with {{2-hop neighbor list attached with text feature}} within two hops. Which category should ({{central node}},{{text feature}}) be classified as?

Target template: {{category}}

### Prompt ID: 1-2-2-2

Input template:

({{central node}},{{text feature}}) is connected with {{2-hop neighbor list attached with text feature}} within two hops through {{the corresponding 1-hop intermediate node list attached with text feature}}, respectively. Which category should ({{central node}},{{text feature}}) be classified as?

Target template: {{category}}

### Prompt ID: 1-2-3-1

Input template:

({{central node}},{{text feature}}) is connected with {{3-hop neighbor list attached with text feature}} within three hops. Which category should ({{central node}},{{text feature}}) be classified as?

Target template: {{category}}

### Prompt ID: 1-2-3-2

Input template:

({{central node}},{{text feature}}) is connected with {{3-hop neighbor list attached with text feature}} within three hops through {{the corresponding 2-hop intermediate path list attached with text feature}}, respectively. Which category should ({{central node}},{{text feature}}) be classified as?

Target template: {{category}}

### Prompt ID: 1-0-0-0

Input template:

{{central node}} is featured with its {{text feature}}. Which category should {{central node}} be classified as?

Target template: {{category}}

### E.2 Link Prediction

#### Task-specific prefix:

Perform Link Prediction for the central node:\n Node represents academic paper with a specific topic, link represents a citation between the two papers. Pay attention to the multi-hop link relationship between the nodes.

#### Prompt ID: 2-1-1-1

Input template:

{{central node}} is connected with {{1-hop neighbor list}} within one hop. Will {{candidate node}} be connected with {{central node}} within one hop?

Target template: {{yes/no}}

#### Prompt ID: 2-1-1-2

Input template:

{{central node}} is connected with {{1-hop neighbor list}} within one hop. Which other node will be connected to {{central node}} within one hop?

Target template: {{node\_id}}

### Prompt ID: 2-1-2-1

Input template:

{{central node}} is connected with {{2-hop neighbor list}} within two hops. Will {{candidate node}} be connected to {{central node}} within two hops?

Target template: {{yes/no}}

### Prompt ID: 2-1-2-2

Input template:

{{central node}} is connected with {{2-hop neighbor list}} within two hops through {{the corresponding 1-hop intermediate node list}}, respectively. Will {{candidate node}} be connected to {{central node}} within two hops through {{the specified 1-hop intermediate node}}?

Target template: {{yes/no}}

### Prompt ID: 2-1-2-3

Input template:

{{central node}} is connected with {{2-hop neighbor list}} within two hops. Which other node will be connected to {{central node}} within two hops?

Target template: {{node\_id}}

#### Prompt ID: 2-1-2-4

Input template:

{{central node}} is connected with {{2-hop neighbor list}} within two hops through {{the corresponding 1-hop intermediate node list}}, respectively. Which other node will be connected to {{central node}} within two hops through {{the specified 1-hop intermediate node}}?

Target template: {{node\_id}}

# Prompt ID: 2-1-3-1

Input template:

{{central node}} is connected with {{3-hop neighbor list}} within three hops. Will {{candidate node}} be connected with {{central node}} within three hops?

Target template: {{yes/no}}

### Prompt ID: 2-1-3-2

Input template:

{{central node}} is connected with {{3-hop neighbor list}} within three hops through {{the corresponding 2-hop intermediate path list}}, respectively. Will {{candidate node}} be connected to {{central node}} within three hops through {{the specified 2-hop intermediate path}}?

Target template: {{yes/no}}

#### Prompt ID: 2-1-3-3

Input template:

{{central node}} is connected with {{3-hop neighbor list}} within three hops. Which other node will be connected to {{central node}} within three hops?

Target template: {{node\_id}}

# Prompt ID: 2-1-3-4

Input template:

{{central node}} is connected with {{3-hop neighbor list}} within three hops through {{the corresponding 2-hop intermediate path list}}, respectively. Which other node will be connected to {{central node}} within three hops through {{the specified 2-hop intermediate path}}?

Target template: {{node\_id}}

# Prompt ID: 2-2-1-1

Input template:

({{central node}},{{text feature}}) is connected with {{1-hop neighbor list attached with text feature}} within one hop. Will ({{candidate node}},{{candidate text feature}}) be connected to ({{central node}},{{text feature}}) within one hop?

Target template: {{yes/no}}

## Prompt ID: 2-2-1-2

Input template:

({{central node}},{{text feature}}) is connected with {{1-hop neighbor list attached with text feature}} within one hop. Which other node will be connected to ({{central node}},{{text feature}}) within one hop?

Target template: {{node\_id}}

### Prompt ID: 2-2-2-1

Input template:

({{central node}},{{text feature}}) is connected with {{2-hop neighbor list attached with text feature}} within two hops. Will ({{candidate node}},{{candidate text feature}}) be connected to ({{central node}},{{text feature}}) within two hops?

Target template: {{yes/no}}

### Prompt ID: 2-2-2-2

Input template:

({{central node}},{{text feature}}) is connected with {{2-hop neighbor list attached with text feature}} within two hops through {{the corresponding 1-hop intermediate node list attached with text feature}}, respectively. Will ({{candidate node}},{{candidate text feature}}) be connected to ({{central node}},{{text feature}}) within two hops through ({{the specified 1-hop intermediate node attached with text feature}})?

Target template: {{yes/no}}

# Prompt ID: 2-2-2-3

Input template:

({{central node}},{{text feature}}) is connected with {{2-hop neighbor list attached with text feature}} within two hops. Which other node will be connected to ({{central node}},{{text feature}}) within two hops?

Target template: {{node\_id}}

### Prompt ID: 2-2-2-4

Input template:

({{central node}},{{text feature}}) is connected with {{2-hop neighbor list attached with text feature}} within two hops through {{the corresponding 1-hop intermediate node list attached with text feature}}, respectively. Which other node will be connected to ({{central node}},{{text feature}}) within two hops through ({{the specified 1-hop intermediate node attached with text feature}})?

Target template: {{node\_id}}

### Prompt ID: 2-2-3-1

Input template:

({{central node}},{{text feature}}) is connected with {{3-hop neighbor list attached with text feature}} within three hops. Will ({{candidate node}},{{candidate text feature}}) be connected with ({{central node}},{{text feature}}) within three hops?

Target template: {{yes/no}}

### Prompt ID: 2-2-3-2

Input template:

({{central node}},{{text feature}}) is connected with {{3-hop neighbor list attached with text feature}} within three hops through {{the corresponding 2-hop intermediate path list attached with text feature}}, respectively. Will ({{candidate node}},{{candidate text feature}}) be connected to ({{central node}},{{text feature}}) within three hops through {{the specified 2-hop intermediate path attached with text feature}}?

Target template: {{yes/no}}

#### Prompt ID: 2-2-3-3

Input template:

({{central node}},{{text feature}}) is connected with {{3-hop neighbor list attached with text feature}} within three hops. Which other node will be connected to ({{central node}},{{text feature}}) within three hops?

Target template: {{node\_id}}

### Prompt ID: 2-2-3-4

Input template:

({{central node}},{{text feature}}) is connected with {{3-hop neighbor list attached with text feature}} within three hops through {{the corresponding 2-hop intermediate path list attached with text feature}}, respectively. Which other node will be connected to ({{central node}},{{text feature}}) within three hops through {{the specified 2-hop intermediate path attached with text feature}}?

Target template: {{node\_id}}