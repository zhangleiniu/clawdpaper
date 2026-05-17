# BridgeGLM: Bridging Graph and Language Spaces for Domain Generalization

[Jiaxing Qi](https://orcid.org/0000-0002-9530-2858) School of Computer Science and Engineering, Beihang University Beijing, China Beijing Digital Native Digital City Research Center Beijing, China jiaxingqi@buaa.edu.cn

[Ruifei Ma](https://orcid.org/0009-0009-8481-2906) Beijing Digital Native Digital City Research Center Beijing, China m202220831@xs.ustb.edu.cn

[Yifan Xu](https://orcid.org/0009-0004-5136-9083) School of Computer Science and Engineering, Beihang University Beijing, China Beijing Digital Native Digital City Research Center Beijing, China

[Chao Zhang](https://orcid.org/0009-0008-3780-7453)<sup>∗</sup> Beijing Digital Native Digital City Research Center Beijing, China ariczhang2009@gmail.com

yifan\_xu@buaa.edu.cn

[Zhifie Yang](https://orcid.org/0000-0003-0054-8896) School of Computer Science, Peking University Beijing, China Beijing Digital Native Digital City Research Center Beijing, China yangzhifei@stu.pku.edu.cn

[Kuifei Yu](https://orcid.org/0009-0004-3768-8440) Beijing Digital Native Digital City Research Center Beijing, China yukuifei@bdnrc.org.cn

## Abstract

Graph Neural Networks (GNNs) are effective for processing graph data; however, their heavy reliance on label information limits their generalization across domains. At the same time, Large Language Models (LLMs) have made significant progress across diverse domains, sparking growing interest in their potential for processing and understanding graph data. Nevertheless, their effectiveness is constrained by challenges such as space misalignment and global topology blindness, which arise because LLMs are trained primarily on Euclidean data rather than non-Euclidean structures. To address these challenges, we propose BridgeGLM, a novel framework that bridges graph and language spaces to improve domain generalization. BridgeGLM integrates topology-aware graph representations to capture higher-order structural relationships and employs a semantic-aware tokenizer to generate enriched node representations. Furthermore, we introduce three contrastive learning strategies based on graph interactions to effectively align graph and language representations. During testing, task-specific instruction templates facilitate zero-shot node classification. Extensive experiments on six datasets, covering both academic and recommendation graphs, show that BridgeGLM consistently outperforms state-of-the-art baselines across in-dataset, intra-domain, and crossdomain settings. In cross-domain settings, BridgeGLM achieves a 2–7% improvement in key performance metrics compared to the existing state-of-the-art method.

Permission to make digital or hard copies of all or part of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for components of this work owned by others than the author(s) must be honored. Abstracting with credit is permitted. To copy otherwise, or republish, to post on servers or to redistribute to lists, requires prior specific permission and/or a fee. Request permissions from permissions@acm.org.

MM '25, Dublin, Ireland © 2025 Copyright held by the owner/author(s). Publication rights licensed to ACM. ACM ISBN 979-8-4007-2035-2/2025/10 <https://doi.org/10.1145/3746027.3755086>

## CCS Concepts

• Mathematics of computing → Graph algorithms.

## Keywords

GNNs, Large Language Models, Domain Generalization

#### ACM Reference Format:

Jiaxing Qi, Yifan Xu, Zhifie Yang, Ruifei Ma, Chao Zhang, and Kuifei Yu. 2025. BridgeGLM: Bridging Graph and Language Spaces for Domain Generalization. In Proceedings of the 33rd ACM International Conference on Multimedia (MM '25), October 27–31, 2025, Dublin, Ireland. ACM, New York, NY, USA, [10](#page-9-0) pages.<https://doi.org/10.1145/3746027.3755086>

## 1 Introduction

Graph-oriented models, such as Graph Convolutional Networks (GCNs) and Graph Transformers (GTs)[\[15\]](#page-8-0), have demonstrated efficacy in capturing topological relationships within graph-structured data, enabling various applications. However, their reliance on supervised learning presents significant limitations, such as high labeling costs, noisy annotations, and limited generalization to unseen domains[\[35\]](#page-8-1). To address these issues, self-supervised pre-training combined with task-specific fine-tuning has emerged as a promising paradigm in graph representation learning [\[21,](#page-8-2) [32,](#page-8-3) [39\]](#page-8-4). As shown in Figure [1,](#page-1-0) this approach leverages auxiliary tasks on unlabeled data to pre-train a robust graph model, which is subsequently fine-tuned on labeled datasets for downstream tasks. Despite its effectiveness, the fine-tuning phase still requires substantial labeled data, especially as model complexity increases, thereby limiting its potential for domain generalization.

Meanwhile, the advent of Large Language Models (LLMs) has revolutionized natural language processing, demonstrating remarkable domain generalization. Their ability to process unstructured text has inspired researchers to explore their potential in non-Euclidean data such as text-attributed graphs (TAGs) [\[2,](#page-8-5) [27\]](#page-8-6), which can be viewed as a special case of Multimodal Graphs (MMGs) where the node features are exclusively in the text modality. However, two

<sup>∗</sup>Corresponding author

<span id="page-1-0"></span>Figure 1: The workflow and challenges of GNN-based and LLM-based methods.

critical challenges hinder the effective integration of LLMs with TAGs: space misalignment and global topology blindness.

- Space misalignment arises from the fundamental discrepancy between graph-structured data and sequential language representations. While TAGs inherently encode topological relationships and node attributes within a geometric space, LLMs operate in a token-level semantic space optimized for text sequences. Existing methods, such as InstructGLM [\[40\]](#page-8-7) and InstructGraph [\[30\]](#page-8-8), attempt to bridge this gap by converting graph structures into natural language prompts (e.g., "Node A is connected to Node B"). However, this transformation often introduces structural ambiguities. For example, permutation-invariant graph properties (e.g., adjacency matrices) may lose their topological significance when flattened into text, resulting in suboptimal alignment between graph and language spaces. This misalignment is particularly evident in cross-domain tasks requiring structural reasoning, where performance remains limited (Table [3\)](#page-6-0).
- Global topology blindness. The global topological preserving longrange dependencies, which is particularly crucial for ensuring generalizability in cross-domain tasks. Existing methods [\[1,](#page-8-9) [4,](#page-8-10) [24,](#page-8-11) [26\]](#page-8-12) commonly integrate node features encoded by GNNs into LLMs for alignment. However, GNNs suffer from the oversmoothing problem [\[36\]](#page-8-13), making it difficult to capture the global topological structure of the graph, which leads to an inadequate representation of global relationships among nodes. As a result, node representations remain confined to local features and fail to capture the overall structural characteristics of the graph. This limitation impairs performance in cross-domain tasks that require structural reasoning. Although LLMs are adept at capturing long-range dependencies, simply aligning local node features fails to bridge the gap between graph structures and linguistic descriptions, resulting in global information blindness. For instance, GraphGPT[\[26\]](#page-8-12) exhibits suboptimal generalizability (Table [2](#page-6-1) and Table [3\)](#page-6-0).

To address these challenges, we propose BridgeGLM, a novel framework that bridges graph and language spaces for domain generalization by injecting global topology into local interactions, coupled with a cross-modal alignment characterized by contrastive learning. Our key insight is twofold: (1) Graph representations should preserve both local interactions and global topology to align with the semantic richness of language models; (2) Contrastive learning can effectively unify these modalities while maintaining the zero-shot generalization capability of LLMs.

To generate topology-aware graph representations and address the global topology blindness of LLMs, we introduce a parameterfree Graph Tokenizer, which maps graph structures into a unified latent space. Building on this, a flexible Graph Encoder captures complex node interactions, and the outputs from both the tokenizer and encoder are fused to produce enriched topology-aware representations. Additionally, a semantic-aware Text Tokenizer processes node-associated text descriptions. By incorporating TF-IDF weighting to aggregate token embeddings, it generates semantically rich node representations. Ablation studies (Section [4.3\)](#page-6-2) indicate that removing the Graph Tokenizer reduces cross-domain AUC by 9.2%, while removing the Graph Encoder decreases Macro-F1 by 14.7%. Moreover, our framework incorporates a contrastive learning mechanism to align graph-based and language-based representations of the same node, effectively mitigating space misalignment

Finally, we design a task-specific instruction template to embed graph representations into special tokens, allowing the LLM to better interpret graph data and perform zero-shot node classification. By integrating topology-aware tokenization, flexible graph encoding, semantic text processing, and contrastive learning-based alignment, BridgeGLM effectively bridges the gap between graphstructured data and natural language understanding, achieving superior performance in cross-domain scenarios. The key contributions of our work are summarized as follows:

- We propose BridgeGLM, a novel framework that aligns graph and language spaces, thereby facilitating robust domain generalization for node classification tasks. This approach overcomes the challenges of space misalignment and topology blindness.
- We design a topology-aware graph tokenizer, a flexible graph encoder, and a semantic-aware text tokenizer to generate graph representations with global topology and semantic-rich information for LLMs to understand graph data via interaction-based contrastive learning.
- Extensive experiments demonstrate that BridgeGLM outperforms existing state-of-the-art methods across six datasets, showing strong generalization ability in in-dataset, intra-domain, and cross-domain settings.

## 2 Related Work

According to existing research on graph-oriented LLMs, there are three types: 1) LLM as Predictor, 2) LLM as Encoder, and 3) LLM as Aligner [\[15\]](#page-8-0). We briefly review each type as follows.

1) LLM as Predictor. This type of method uses LLMs to capture both the text and structural information of TAG data, enabling various downstream graph learning tasks. Some studies focus on describing graph data with text, which is then used as input to the LLM along with user-defined instructions [\[7,](#page-8-14) [10,](#page-8-15) [12\]](#page-8-16). However, due to the inconsistent quality of user descriptions, direct translation of graph data into text often results in information loss [\[4\]](#page-8-10). To address this, other studies explore implicit methods for feeding graph data into LLMs. They use GNNs to encode graph data, align the graph encoding with text tokens using specifically designed learning objectives, and then input both the graph encoding and text tokens into the LLM [\[11,](#page-8-17) [13,](#page-8-18) [25,](#page-8-19) [29\]](#page-8-20). Our proposed method falls into this category. In addition, some studies have incorporated graph information into LLMs by using virtual tokens within each transformer layer of the LLM [\[1,](#page-8-9) [16–](#page-8-21)[18,](#page-8-22) [37,](#page-8-23) [48\]](#page-9-1).

2) LLM as Encoder. This type of method uses LLMs to generate the text representation of each node in the TAG and then uses GNNs for prediction. Some studies use a cascading architecture that combines LLMs and GNNs, allowing the parameters of both models to be updated simultaneously according to the objectives of downstream tasks [\[3,](#page-8-24) [9\]](#page-8-25). For instance, [\[49\]](#page-9-2) introduced TextGNN, a model that enhances text encoders with GNNs (e.g., GAT and GraphSAGE) using user behavior data, improving language representation and intent understanding in sponsored search. In addition, some approaches use LLMs to generate fine-grained text descriptions for specific nodes, thereby improving the representation of these nodes [\[3,](#page-8-24) [9,](#page-8-25) [41,](#page-8-26) [42\]](#page-8-27). The philosophy of these approaches is to consider LLMs as DataAugmenter, which is widely explored in the NLP community [\[23\]](#page-8-28).

3) LLM as Aligner. This type of method involves using both GNNs and LLMs, which enhance their respective capabilities via iterative learning or cross-modality contrastive learning. For iterative learning, [\[44\]](#page-8-29) presented LTRN, a novel framework for minimally supervised text categorization that leverages both text data and metadata within a text-rich network. It employs a BERT model for text analysis and a custom GNN for network learning, jointly training these modules through co-training and feature sharing. [\[46\]](#page-8-30) introduced GLEM, which employs a variational Expectation-Maximization (EM) approach to alternately update GNNs and LLMs, addressing the computational challenges of joint training. This method allows for scalable and efficient learning of node representations, capturing both text and structure information. Besides, cross-modality contrastive learning directly aligns the latent spaces of the GNN and LLM through contrastive learning and predictive regularization [\[15\]](#page-8-0). [\[22\]](#page-8-31) introduced MolCA, which employs a cross-modal projector, implemented as a Q-Former, to align the representation space of a graph encoder with the text space of an LM, allowing the LM to comprehend both text and graph-based molecular information.

## 3 Overview

## 3.1 Problem Formulation

Notations. Formally, a Text Attributed Graph (TAG) can be defined as G = (V, E, A, X, C), where V is the set of nodes, with |V | = indicating the total number of nodes in the graph. E ⊆ V × V is the edge set that characterizes the relationships between the nodes. A ∈ {0, 1} <sup>×</sup> is the adjacent matrix that encodes the topology of the graph, the element A, is 1 if existing an edge between nodes and else is 0. X ∈ R × is the feature matrix that contains the attribute or feature information associated with each node, where represents the dimensionality of features. C is the set of context or text, each text item associated with a node ∈ V.

Objective. We aim to enable LLMs to better understand the semantic information and topological relationships between nodes in G, allowing LLMs to perform downstream node classification tasks that accurately determine the category to which the target node belongs. The objective can be formalized as follows:

$$y_v = f(\mathcal{G}_v, I_v; \Theta), \tag{1}$$

where G = {V, E, A, X, C } denotes the subgraph with the center of node , I is the corresponding instruction [1](#page-2-0) , (·; Θ) is the predict function with the learnable parameters Θ. Each module that implements is described in detail in the following subsections. The overall framework is shown in Figure [2.](#page-3-0)

## 3.2 Topology-aware Graph Representation

Capturing high-order topological relationships is essential for accurate node classification and comprehensive graph understanding. Traditional graph representation methods, such as adjacency matrices or graph embeddings, often fail to effectively encode the intricate topological information that governs node behavior and interactions. To address this limitation, we propose a topologyaware graph representation that enhances the expressiveness of graph data. The implementation details are described as follows.

First, we consider not only the 1-hop connections between nodes but also the multi-hop connections. Therefore, we leverage the high-order adjacency matrix. To ensure numerical stability, we incorporate the diagonal matrix derived from the adjacency matrix and perform Laplace normalization on the adjacency matrix. For example, given a adjacency matrix A of graph G, we formulate this process as follows:

$$\tilde{\mathcal{A}} = \bar{\mathcal{A}}^1 + \bar{\mathcal{A}}^2 + \dots + \bar{\mathcal{A}}^P, \bar{\mathcal{A}} = L^{-\frac{1}{2}} \mathcal{A} L^{-\frac{1}{2}},$$
 (2)

where A¯ is the matrix after the adjacency matrix A Laplace normalization. A˜ is the high-order adjacency matrix derived from A¯. is the power of A¯, indicating the -order matrix of A¯.

Next, we map the nodes in G to a unified representation space using a function : R <sup>V</sup> → R . The challenge arises from the varying number of nodes across different graph datasets, which leads to differences in the dimensions of A˜ . This variability makes it impractical to use a fixed-input-dimension neural network. To address this, we employ a matrix decomposition-based approach to map each node into a high-dimensional space. Specifically, we implement the mapping function using two iterations of fast singular value decomposition (SVD), which effectively preserves topological information while minimizing computational overhead. We formalize this process as follows:

$$\mathbf{z}_{v} = \phi(\tilde{\mathcal{A}}_{v,:}) = \tilde{\mathcal{A}}_{v,:}LN((\mathbf{U}\sqrt{\Lambda}||\mathbf{V}\sqrt{\Lambda})),$$

$$\mathbf{U}, \sqrt{\Lambda}, \mathbf{V} = SVD(\tilde{\mathcal{A}}),$$
(3)

where (·) is the layer normalization function, U, V ∈ R |V× | are both orthogonal matrix, <sup>√</sup> Λ ∈ R × is a diagonal matrix, and z ∈ R is the topological encoding of node .

Graph Encoder. This module uses GNNs to extract structured information from graph data, with graph G as input and its feature representation as output. We use a multi-layer GCN or GT to build the model. This implementation enables the model to capture complex relationships and interactions between nodes, thereby extracting high-level feature representations of each node.

Specifically, we first use both A and X as input. Then, through multi-layer graph convolution operations, the model aggregates information from neighboring nodes in each layer, gradually enhancing the expressiveness of node features. We formulate this

<span id="page-2-0"></span><sup>1</sup>We manually design the instruction template for the node classification task.

<span id="page-3-0"></span>Figure 2: The overview of BridgeGLM. The framework mainly consists of three modules: Graph Tokenizer, Graph Encoder, and semantic-aware Text Tokenizer. The left panel illustrates the interaction-based alignment process. The right panel illustrates the zero-shot inference process via open-source LLMs.

process as follows:

$$\mathbf{h}_{v}^{(l+1)} = \sigma\left(\sum_{u \in \mathcal{N}(v)} \frac{1}{c_{uv}} \theta_{g}^{(l)} \mathbf{h}_{u}^{(l)(l)}\right),$$

$$\mathbf{h}_{v}^{(0)} = \mathcal{X}_{v,:},$$
(4)

where h (+1) is the th layer feature vector of node , N () is the neighbor nodes set of , is the normalization coefficient, () is the trainable parameters of th layer, is the no-linear activation function such as LeakyReLU.

Fusion Layer. To enhance the generalization capability across diverse graph datasets, we propose a fusion mechanism that synthesizes the outputs of the Graph Tokenizer and Graph Encoder into a unified, topology-aware enhanced representation. This design not only enhances the expressiveness of graph representations but also improves scalability and robustness across diverse domains. We formulate this process as follows:

$$s_v^{(l+1)} = \sigma(\theta_p^{(l)} s_v^{(l)} + b^{(l)}),$$
  

$$s^{(0)} = \mathbf{h}_v \bigoplus \mathbf{z}_v,$$
(5)

where () and () are the trainable parameters of the layer, ∈ R is the node topology-aware enhanced structural information encoding of node , É is the element-wise addition between the h and z .

## 3.3 Semantic-aware Text Tokenizer

To capture the semantic information embedded in the text descriptions associated with each node in the TAG, we introduce

a semantic-aware text tokenizer, which exploits the powerful language understanding provided by LLMs to transform node descriptions into node representations that complement the graph representations generated by the Graph Tokenizer and Graph Encoder.

This process involves tokenizing the text descriptions, such as titles and abstracts of papers in a citation graph, and then feeding these tokens into LLMs. Specifically, we utilize the tokenizer inherent to LLMs to process text descriptions that obtain token sequences. These tokens are then passed through the LLM's embedding layer to obtain corresponding embeddings. After acquiring the embeddings for each token, aggregation is required to synthesize the ultimate node semantic embedding. To do so, the token vectors are weighted and aggregated by the TF-IDF, which is a widely used method in information retrieval. Our proposed method effectively captures each token's unique semantic contributions, providing a comprehensive text representation that complements the graph representation. For example, the semantic embedding of node is calculated as follows:

$$e_{v} = \text{TF-IDF}(e_{v}^{(1)}, e_{v}^{(2)}, \cdots, e_{v}^{(m)}),$$

$$(e_{v}^{(1)}, e_{v}^{(2)}, \cdots, e_{v}^{(m)}) = E((t_{v}^{(1)}, t_{v}^{(2)}, \cdots, t_{v}^{(m)}); \theta_{e}),$$

$$(t_{v}^{(1)}, t_{v}^{(2)}, \cdots, t_{v}^{(m)}) = \text{Tokenizer}(v(t)),$$

$$(6)$$

where ∈ R is the semantic vector that captures the text information associated with , (·; ) is the pre-trained LLM embedding layer with parameter , () is the text description of node .

## 3.4 Interaction-based Alignment

To address the challenge of space misalignment between graph and language space, we propose three contrastive learning objectives designed to align these modalities through self-supervised pretraining. Our primary goal is to ensure that the representations of graphs are coherent across both modalities, thereby enhancing the ability of LLMs to understand graph data. This alignment is crucial for generating high-quality node representations, which in turn enables more effective performance in downstream tasks, such as node classification.

We first define three embedding matrices. Given a graph G, the nodes embedding matrix, the text embedding matrix, and the summary embedding matrix are denoted as follows:

$$S = [s_{v_1}, s_{v_2}, \cdots, s_{v_N}]^{d \times N},$$

$$E = [e_{v_1}, e_{v_2}, \cdots, e_{v_N}]^{d \times N},$$

$$Q = [q_{v_1}, q_{v_2}, \cdots, q_{v_N}]^{d \times N},$$
(7)

where the = 1 N ( ) Í ∈N ( ) is the mean pooling of neighbor node text embedding, we denote ∈ R is the summary text embedding of .

Advantages of Summary Text Embedding: The introduction of the summary text embedding Q offers several key advantages. By aggregating the text embeddings of neighboring nodes, captures the contextual information within the local neighborhood of each node . This enriched representation not only enhances the expressiveness of individual nodes but also provides a more comprehensive understanding of the graph.

3.4.1 Node-Text interaction. The first contrastive learning objective focuses on the interaction between graph embeddings and text embeddings. The goal is to maximize the cosine similarity between the graph and text embeddings of the same node, ensuring that the node's features are aligned across modalities.

$$\mathcal{L}_1 = \frac{1}{2} \left( CE(C_1, y) + CE(C_1^\top, y) \right), \tag{8}$$

where C1 = S <sup>⊤</sup>E · () is the cosine similarity matrix between graph embeddings and text embeddings, () is the trainable temperature parameter to scale the values, y = (1, 2, · · · , ) <sup>⊤</sup> is the label vector for contrastive training. CE is the cross-entropy loss function.

3.4.2 Node/Text-Summary interaction. The second and third contrastive learning objectives focus on high-level interactions, specifically between graph and summary embeddings. For example, in a citation graph, the content of a node is highly relevant to the content of its neighbors. By maximizing this similarity, the model strengthens the link between the embeddings of a node and those of its neighbors.

$$\mathcal{L}_{2} = \frac{1}{2} \left( \operatorname{CE}(\mathbf{C}_{2}, \mathbf{y}) + \operatorname{CE}(\mathbf{C}_{2}^{\top}, \mathbf{y}) \right),$$
  

$$\mathcal{L}_{3} = \frac{1}{2} \left( \operatorname{CE}(\mathbf{C}_{3}, \mathbf{y}) + \operatorname{CE}(\mathbf{C}_{3}^{\top}, \mathbf{y}) \right),$$
(9)

where C2 = S <sup>⊤</sup>Q · () is the cosine similarity matrix between graph and summary embeddings, C2 = E <sup>⊤</sup>Q · () is the cosine similarity matrix between text and summary embeddings.

Finally, we integrate the three contrastive learning objectives mentioned above to obtain the final training objective:

<span id="page-4-0"></span>
$$\arg\min_{\Theta} \mathcal{L}_1 + \lambda(\mathcal{L}_2 + \mathcal{L}_3), \tag{10}$$

where Θ = , , , () is all trainable parameters, ∈ R + is a hyperparameter to balance the contribution from summary-based interactions.

## 3.5 Graph Knowledge Injection-based Instruction

Next, we leverage the LLM to perform the node classification task without the training process (i.e., in cross-domain scenarios). To help the LLM better understand the graph data, we introduce special tokens that represent node features aligned with text features. Additionally, we use Chain-of-Thought (CoT) prompts specifically designed for node classification. These prompts guide the LLM through the inference process step by step, enabling it to arrive at the final answer by engaging in a sequential thought process. Consequently, the generated answer not only includes the node category but also provides detailed explanations, enhancing the interpretability of the decision-making process. Since the LLM does not have any prior category information, we integrate all categories into the pre-designed instructions, guiding the LLM to perform the matching task effectively.

Specifically, we introduce three variables in the instruction template: <graph>, <graph desc>, and <categories list>, which represent the node features of the graph, the text description of the target node, and the category list, respectively. In particular, <graph> is treated as a special token after being processed by the LLM tokenizer. <graph> will be replaced by the token sequence of the input graph: "<g\_start><g\_patch>...<g\_patch><g\_end>", where < g\_patch > will be substituted by the aligned node features, with the first <g\_patch> representing the target node. <g\_start> and <g\_end> represent the start and end of the graph token sequence, respectively. (For more details, please see the supplementary material.)

## 4 Evaluation

## 4.1 Experimental Setups

4.1.1 Dataset. We evaluate the performance of BridgeGLM on six TAG datasets from two domains. 1) Academic Graph: OGB-arxiv [\[31\]](#page-8-32), Cora, and PubMed [\[38\]](#page-8-33). The OGB-arxiv (Arxiv) dataset contains a total of 169,343 nodes divided into 40 categories. The Cora dataset contains 25,120 scientific papers with a total of 70 categories, which is expanded compared to the previous version [\[26\]](#page-8-12). The PubMed dataset includes 19,717 scientific publications on diabetes from the PubMed database, with 3 categories. 2) Recommendation Graph: Children, Crime, and History. These three datasets originate from the Goodreads dataset [\[20\]](#page-8-34), which represents a userbook review network. In this network, nodes correspond to books and users, where a book node contains the book's description as its text, and a user node represents an individual user. Edges signify the relationships between books and users, with the text on each edge representing the user's review of the associated book. The corresponding tasks involve predicting the categories of the items, formulated as a multi-label classification problem.

To evaluate the generalization ability of our method, we design three experimental settings with progressively increasing difficulty: (1) In-Dataset, where training and testing are conducted on the same dataset to evaluate generalization within a single dataset; (2)

<span id="page-5-0"></span>Table 1: Performance comparison of various methods on In-Dataset settings. The best and second best results are highlighted in bold and underlined, respectively.

|                   |       |       |       | Academic |        | Recommendation |          |       |       |       |         |       |  |
|-------------------|-------|-------|-------|----------|--------|----------------|----------|-------|-------|-------|---------|-------|--|
| Method            | Cora  |       | Arxiv |          | Pubmed |                | Children |       | Crime |       | History |       |  |
|                   | Acc   | MacF1 | Acc   | MacF1    | Acc    | MacF1<br>AUC   |          | MacF1 | AUC   | MacF1 | AUC     | MacF1 |  |
| Random walk-based |       |       |       |          |        |                |          |       |       |       |         |       |  |
| Node2Vec★         | 0.345 | 0.262 | 0.336 | 0.260    | 0.690  | 0.674          | 0.750    | 0.632 | 0.815 | 0.710 | 0.732   | 0.701 |  |
| GNN-based         |       |       |       |          |        |                |          |       |       |       |         |       |  |
| GCN∗              | 0.246 | 0.186 | 0.350 | 0.080    | 0.730  | 0.713          | 0.868    | 0.616 | 0.922 | 0.726 | 0.812   | 0.812 |  |
| GAT∗              | 0.120 | 0.032 | 0.445 | 0.106    | 0.761  | 0.759          | 0.860    | 0.610 | 0.920 | 0.720 | 0.810   | 0.810 |  |
| G-UNET∗           | 0.203 | 0.082 | 0.410 | 0.115    | 0.703  | 0.705          | 0.000    | 0.000 | 0.124 | 0.021 | 0.035   | 0.019 |  |
| GraphSAGE∗        | 0.203 | 0.093 | 0.386 | 0.132    | 0.812  | 0.802          | 0.871    | 0.622 | 0.922 | 0.705 | 0.804   | 0.809 |  |
| GraphAny          | 0.427 | 0.383 | 0.573 | 0.479    | 0.741  | 0.757          | 0.875    | 0.625 | 0.930 | 0.735 | 0.815   | 0.820 |  |
| LLM-based         |       |       |       |          |        |                |          |       |       |       |         |       |  |
| GraphText         | 0.149 | 0.131 | 0.266 | 0.138    | 0.682  | 0.631          | 0.860    | 0.610 | 0.920 | 0.720 | 0.805   | 0.810 |  |
| InstructGLM       | 0.152 | 0.148 | 0.273 | 0.159    | 0.688  | 0.642          | 0.863    | 0.622 | 0.918 | 0.738 | 0.812   | 0.788 |  |
| GraphGPT          | 0.185 | 0.139 | 0.576 | 0.228    | 0.751  | 0.722          | 0.865    | 0.615 | 0.925 | 0.725 | 0.810   | 0.815 |  |
| OpenGraph         | 0.354 | 0.185 | 0.533 | 0.381    | 0.711  | 0.674          | 0.868    | 0.616 | 0.932 | 0.736 | 0.812   | 0.812 |  |
| BridgeGLM         | 0.436 | 0.384 | 0.587 | 0.479    | 0.787  | 0.776          | 0.880    | 0.635 | 0.935 | 0.740 | 0.825   | 0.830 |  |

<sup>∗</sup> These GNN-based methods are required to fine-tune a linear classifier on the target graph.

Intra-Domain, where training and testing conducted on different datasets within the same domain (e.g., training on Cora and testing on Arxiv); and (3) Cross-Domain, where training and testing datasets belong to different domains (e.g., training on the Academic Graph and testing on the Recommendation Graph).

- 4.1.2 Evaluation Protocols. We utilize the original training and test set splits and derive the final feature vector for each node using our proposed method. Subsequently, we employ LLMs for zero-shot prediction and evaluate the effectiveness of our approach using Accuracy and Macro-F1 metrics [\[33\]](#page-8-35) for the Academic Graph, and AUC and Macro-F1 for the Recommendation Graph. Since GNNbased baselines are difficult to transfer Intra(Cross)-domains, a linear classifier trained with the transfer graph is employed when evaluating GNN-based models.
- 4.1.3 Baselines. We compare three categories of methods: 1) a traditional random walk-based method: Node2Vec [\[6\]](#page-8-36). 2) GNNbased methods: GCN [\[43\]](#page-8-37), GAT [\[28\]](#page-8-38), G-UNET [\[5\]](#page-8-39), GraphSAGE [\[8\]](#page-8-40), and GraphAny [\[45\]](#page-8-41). 3) LLM-based methods: GraphText [\[47\]](#page-8-42), InstructGLM [\[40\]](#page-8-7), GraphGPT [\[26\]](#page-8-12), and OpenGraph [\[34\]](#page-8-43).
- 4.1.4 Implementation Details. We implement BridgeGLM using PyTorch [\[14\]](#page-8-44), with a learning rate 2e-4 and a 3-layer GCN for the Graph Encoder. The LLM used is Vicuna-7B-v1.5 [\[19\]](#page-8-45), with its tokenizer and input embedding layers employed for the Text Tokenizer. The fusion layer is implemented with a simple addition followed by a linear layer by default. In the training phase, the batch size is 128, three neighbors are randomly sampled to extract summary features, and the weight in the training objective (Eq[.10\)](#page-4-0) is 0.1, which is selected from {0.01, 0.1, 0.5, 1.0} according to the performance on the validation set. A total of 100 epochs of training are performed. For GNN-based methods in Intra(Cross)-domain scenarios, an additional classifier implemented by a linear layer is trained on the test dataset during evaluation due to changes in the number of categories. For LLM-based methods, we use their public code for testing.

## 4.2 Overall Performance

- 4.2.1 In-Dataset Performance. In this setting, the training and testing data originate from the same dataset, primarily assessing the model's learning capability and generalization within a specific dataset. As shown in Table [1,](#page-5-0) the results demonstrate that BridgeGLM outperforms other methods across multiple datasets (e.g., Cora, History). Especially, BridgeGLM achieves state-of-theart results among all LLM-based methods. These findings suggest that when the data distribution remains consistent, BridgeGLM effectively captures both the topological structure and semantic features, leading to superior performance. This strong performance lays a solid foundation for addressing more challenging settings in subsequent experiments.
- 4.2.2 Intra-Domain Performance. This setting further increases task difficulty by requiring the model to make predictions on previously unseen data within the same domain. Although the training and testing datasets differ, they share certain semantic features due to their common domain. For instance, in the academic domain, both Cora and Arxiv are academic citation networks that exhibit structural similarities, such as citation patterns and topical clustering. As shown in Table [2,](#page-6-1) the results demonstrate that BridgeGLM achieves superior performance in both the academic and recommendation domains, indicating its ability to effectively transfer knowledge within the same domain. More critically, GNNbased methods lack intra-domain generalization, as they often rely on fine-tuning on the target dataset to achieve competitive performance. In contrast, BridgeGLM, even under a zero-shot setting, achieves impressive performance, highlighting its robustness and strong generalization capability. This finding aligns with the indataset setting, suggesting that BridgeGLM not only adapts well to individual datasets but also generalizes effectively across different datasets within the same domain by capturing shared structural and semantic patterns.
- 4.2.3 Cross-Domain Performance. The cross-domain setting represents the most challenging test scenario, as the training and testing

Table 2: Performance comparison of various methods on intra-domain settings.

<span id="page-6-1"></span>

|             |            |       |       | Academic |       |       | Recommendation |       |                                                                        |       |       |       |  |  |  |
|-------------|------------|-------|-------|----------|-------|-------|----------------|-------|------------------------------------------------------------------------|-------|-------|-------|--|--|--|
| Method      | Arxiv→Cora |       |       |          |       |       |                |       | Arxiv→PubMed Cora→PubMed Children→Crime Children→History Crime→History |       |       |       |  |  |  |
|             | Acc        | MacF1 | Acc   | MacF1    | Acc   | MacF1 | AUC            | MacF1 | AUC                                                                    | MacF1 | AUC   | MacF1 |  |  |  |
| GNN-based   |            |       |       |          |       |       |                |       |                                                                        |       |       |       |  |  |  |
| GCN∗        | 0.018      | 0.004 | 0.395 | 0.366    | 0.399 | 0.240 | 0.840          | 0.630 | 0.835                                                                  | 0.625 | 0.810 | 0.610 |  |  |  |
| GAT∗        | 0.027      | 0.002 | 0.400 | 0.198    | 0.206 | 0.114 | 0.835          | 0.625 | 0.830                                                                  | 0.620 | 0.805 | 0.605 |  |  |  |
| G-UNET∗     | 0.000      | 0.000 | 0.124 | 0.021    | 0.035 | 0.019 | 0.835          | 0.623 | 0.830                                                                  | 0.618 | 0.805 | 0.610 |  |  |  |
| GraphSAGE∗  | 0.330      | 0.235 | 0.695 | 0.694    | 0.653 | 0.651 | 0.845          | 0.635 | 0.840                                                                  | 0.630 | 0.815 | 0.620 |  |  |  |
| GraphAny    | 0.383      | 0.351 | 0.734 | 0.732    | 0.720 | 0.702 | 0.830          | 0.625 | 0.825                                                                  | 0.610 | 0.825 | 0.613 |  |  |  |
| LLM-based   |            |       |       |          |       |       |                |       |                                                                        |       |       |       |  |  |  |
| GraphText   | 0.149      | 0.121 | 0.673 | 0.615    | 0.671 | 0.602 | 0.840          | 0.625 | 0.835                                                                  | 0.620 | 0.810 | 0.605 |  |  |  |
| InstructGLM | 0.151      | 0.143 | 0.676 | 0.643    | 0.679 | 0.622 | 0.831          | 0.636 | 0.803                                                                  | 0.615 | 0.771 | 0.598 |  |  |  |
| GraphGPT    | 0.181      | 0.127 | 0.724 | 0.713    | 0.718 | 0.686 | 0.845          | 0.635 | 0.840                                                                  | 0.630 | 0.815 | 0.620 |  |  |  |
| OpenGraph   | 0.306      | 0.284 | 0.679 | 0.675    | 0.664 | 0.662 | 0.848          | 0.636 | 0.843                                                                  | 0.631 | 0.818 | 0.623 |  |  |  |
| BridgeGLM   | 0.387      | 0.356 | 0.748 | 0.739    | 0.722 | 0.713 | 0.855          | 0.645 | 0.850                                                                  | 0.640 | 0.830 | 0.625 |  |  |  |

<span id="page-6-0"></span><sup>∗</sup> These GNN-based methods are required to fine-tune a linear classifier on the target graph. ★ Node2Vec does not support intra-domain settings.

Table 3: Performance comparison of various methods on cross-domain settings.

|             |              |       |       | Academic→Recommendation |         | Recommendation→Academic |              |             |       |       |        |       |  |  |
|-------------|--------------|-------|-------|-------------------------|---------|-------------------------|--------------|-------------|-------|-------|--------|-------|--|--|
| Method      | Children     |       | Crime |                         | History |                         | Cora         |             | Arxiv |       | Pubmed |       |  |  |
|             | AUC<br>MacF1 |       | AUC   | MacF1                   | AUC     | MacF1                   | MacF1<br>ACC |             | ACC   | MacF1 | ACC    | MacF1 |  |  |
| GNN-based   |              |       |       |                         |         |                         |              |             |       |       |        |       |  |  |
| GCN∗        | 0.815        | 0.575 | 0.865 | 0.680                   | 0.765   | 0.760                   | 0.240        | 0.180       | 0.345 | 0.075 | 0.686  | 0.685 |  |  |
| GAT∗        | 0.800        | 0.565 | 0.860 | 0.670                   | 0.755   | 0.755                   | 0.115        | 0.030       | 0.440 | 0.100 | 0.755  | 0.750 |  |  |
| G-UNET∗     | 0.800        | 0.560 | 0.855 | 0.665                   | 0.750   | 0.750                   | 0.200        | 0.080       | 0.405 | 0.110 | 0.695  | 0.700 |  |  |
| GraphSAGE∗  | 0.835        | 0.580 | 0.875 | 0.665                   | 0.770   | 0.770                   | 0.195        | 0.090       | 0.380 | 0.128 | 0.805  | 0.795 |  |  |
| GraphAny    | 0.840        | 0.585 | 0.880 | 0.700                   | 0.775   | 0.785                   | 0.420        | 0.375       | 0.541 | 0.465 | 0.735  | 0.750 |  |  |
| LLM-based   |              |       |       |                         |         |                         |              |             |       |       |        |       |  |  |
| GraphText   | 0.825        | 0.575 | 0.870 | 0.675                   | 0.765   | 0.770                   | 0.145        | 0.128       | 0.260 | 0.135 | 0.675  | 0.625 |  |  |
| InstructGLM | 0.844        | 0.591 | 0.866 | 0.625                   | 0.782   | 0.731                   | 0.149        | 0.137       | 0.271 | 0.155 | 0.683  | 0.632 |  |  |
| GraphGPT    | 0.830        | 0.580 | 0.875 | 0.680                   | 0.770   | 0.775                   | 0.180        | 0.135       | 0.570 | 0.225 | 0.745  | 0.720 |  |  |
| OpenGraph   | 0.832        | 0.582 | 0.877 | 0.685                   | 0.772   | 0.780                   | 0.350        | 0.180       | 0.525 | 0.375 | 0.705  | 0.670 |  |  |
| BridgeGLM   | 0.870        | 0.630 | 0.925 | 0.740                   | 0.820   | 0.830                   |              | 0.430 0.380 | 0.580 | 0.475 | 0.782  | 0.777 |  |  |

<span id="page-6-3"></span><sup>∗</sup> These GNN-based methods are required to fine-tune a linear classifier on the target graph. ★ Node2Vec does not support cross-domain settings.

Table 4: Ablation Analysis of Module Components and LLM Backbones.

| Variant   | In-Dataset |       |          |       | Intro-Domain |       |                |       | Cross-Domain |       |           |       |              |       |             |       |  |
|-----------|------------|-------|----------|-------|--------------|-------|----------------|-------|--------------|-------|-----------|-------|--------------|-------|-------------|-------|--|
|           | Cora       |       | Children |       | Arxiv→Cora   |       | Children→Crime |       | Rec→Cora     |       | Rec→Arxiv |       | Aca→Children |       | Aca→History |       |  |
|           | Acc        | MacF1 | AUC      | MacF1 | Acc          | MacF1 | AUC            | MacF1 | Acc          | MacF1 | Acc       | MacF1 | AUC          | MacF1 | AUC         | MacF1 |  |
| w/o GT    | 0.377      | 0.286 | 0.736    | 0.605 | 0.193        | 0.157 | 0.752          | 0.551 | 0.403        | 0.401 | 0.388     | 0.379 | 0.551        | 0.548 | 0.778       | 0.764 |  |
| w/o GE    | 0.371      | 0.308 | 0.687    | 0.569 | 0.261        | 0.202 | 0.744          | 0.538 | 0.389        | 0.375 | 0.403     | 0.395 | 0.532        | 0.517 | 0.743       | 0.737 |  |
| Llama2-7B | 0.433      | 0.364 | 0.876    | 0.632 | 0.376        | 0.343 | 0.851          | 0.643 | 0.433        | 0.385 | 0.577     | 0.476 | 0.866        | 0.621 | 0.823       | 0.832 |  |
| Vicuna-7B | 0.436      | 0.384 | 0.880    | 0.635 | 0.387        | 0.356 | 0.855          | 0.645 | 0.430        | 0.380 | 0.580     | 0.475 | 0.870        | 0.630 | 0.820       | 0.830 |  |

Rec: Recommendation; Aca: Academic.

data come from vastly different domains. For example, the training data may originate from an academic citation network, while the testing data belongs to a recommendation system. These two domains exhibit significant differences in node types, edge connectivity patterns, and textual content. Under this setting, many GNNbased methods experience a sharp performance decline, whereas BridgeGLM demonstrates strong generalization (see Table [3\)](#page-6-0). Statistically, BridgeGLM achieves a 2%–7% improvement over the stateof-the-art method GraphAny across key metrics. Compared to the in-dataset setting, for instance, in the Academic→Recommendation scenario, the History dataset achieves an AUC of 0.820, whereas in

Table [1,](#page-5-0) it is 0.825. This further indicates that BridgeGLM effectively learns generalizable representations and maintains high predictive performance during domain transfer.

## <span id="page-6-2"></span>4.3 Ablation Study

The ablation studies aim to assess the contributions of the Graph Tokenizer and Graph Encoder to overall performance, as well as to compare Llama2-7B and Vicuna-7B as LLM backbones. To systematically study the impact of different model architectures on performance, we evaluate two implementations of the Graph Encoder: GCN and Graph Transformer, both configured with three

<span id="page-7-1"></span><span id="page-7-0"></span>Figure 3: Different implementations of Graph Encoder and Fusion layer.

layers. Additionally, we assess three variations of the Fusion layer: element-wise addition (Addition), concatenation (Concat), and the Cross-Attention layer (CrossAtten).

4.3.1 Impact of Graph Tokenizer and Graph Encoder. The ablation results in Table [4](#page-6-3) highlight the complementary roles of the Graph Tokenizer (GT) and Graph Encoder (GE). Removing GT significantly degrades performance, particularly in intra- and cross-domain settings, where capturing high-order topological relationships is crucial for domain adaptation. For instance, in the Aca→History scenario, the AUC drops from 0.820 (Vicuna-7B) to 0.778 without GT. Similarly, removing GE leads to a performance decline in intradomain settings, such as Arxiv→Cora, where accuracy decreases from 0.387 to 0.261, underscoring the importance of GE in modeling local node interactions. In summary, GT and GE jointly contribute to robust generalization by preserving both global topology and local structural relationships.

4.3.2 Impact of LLM Backbones. The choice of LLM backbones significantly impacts performance, with Vicuna-7B outperforming Llama2-7B. For instance, in Aca→Children, the AUC increases from 0.866 (Llama2-7B) to 0.870 (Vicuna-7B), indicating that Vicuna-7B exhibits superior zero-shot generalization capabilities. While both models achieve comparable performance in intra- and cross-domain tasks, Vicuna-7B demonstrates more stable adaptation across diverse datasets, underscoring the importance of LLM pre-training quality and diversity in enhancing graph-language alignment.

4.3.3 Variants of Module Implementations. As shown in Figures [3\(a\)](#page-7-0) and [3\(b\),](#page-7-1) GCN outperforms the Graph Transformer, likely because its three-layer structure effectively captures local neighborhood information, which is essential for node classification. In contrast, the Graph Transformer is better suited for modeling longrange dependencies. Regarding the Fusion layer, both Addition and Concat achieve comparable performance, whereas Cross-Attention significantly underperforms due to its high computational complexity and strong dependence on extensive cross-modal paired data. This makes it particularly prone to overfitting, especially in intra-domain settings.

## 4.4 Model Scale Efficiency Study

In practice, ensuring model accuracy, scalability, and efficiency is crucial. To this end, we analyze the impact of the number of GCN layers and hidden dimensions in the Graph Encoder on accuracy and inference time across both in-dataset and intra-domain settings.

<span id="page-7-2"></span>(a) Performance and time changes in Cora (In-Dataset Setting).

(b) Performance and time change in Arxiv→PubMed (Intradomain setting).

Figure 4: Different implementations of Graph Encoder in terms of the number of GCN layers and hidden dimensions.

Specifically, we vary the number of GCN layers from 1 to 5 and the hidden dimensions from 256 to 4096, with the default number of layers set to 3. The results are presented in Figure [4.](#page-7-2)

We observe that GCNs exhibit diminishing returns in accuracy as the number of layers increases, particularly in the in-dataset setting. Additionally, increasing the dimensionality of hidden layers has a more pronounced effect in the cross-domain setting compared to the single-domain setting. In the in-dataset setting, accuracy improves from 0.281 with one GCN layer to 0.436 with three layers but then slightly declines to 0.433 with four layers and remains nearly unchanged with five layers. Meanwhile, inference time increases with the number of layers, indicating a trade-off between accuracy and computational efficiency. In the intro-domain setting, accuracy increases more consistently with additional layers, rising from 0.433 with one layer to 0.748 with three layers, followed by a slight decline to 0.723 with five layers. However, the increase in inference time is less pronounced than in the single-domain setting, suggesting a more balanced computational efficiency. This discrepancy arises because PubMed's input graph token length differs from that of Cora.

## 5 Conclusion

In this paper, we propose BridgeGLM, a novel framework that effectively bridges the gap between graph and text embeddings by precisely aligning graph and language spaces. BridgeGLM captures global topological structures and semantic information through a unified representation learning approach, thereby addressing the challenge of global topology blindness. Additionally, by integrating three carefully designed contrastive learning objectives, BridgeGLM effectively mitigates space misalignment. Extensive experiments across three progressively challenging generalization settings demonstrate the superior performance and robustness of BridgeGLM in node classification tasks. Future work will focus on further enhancing cross-domain generalization and exploring additional graph learning tasks to broaden the applicability and flexibility of our framework.

## References

- <span id="page-8-9"></span>[1] Ziwei Chai, Tianjie Zhang, Liang Wu, Kaiqiao Han, Xiaohai Hu, Xuanwen Huang, and Yang Yang. 2023. Graphllm: Boosting graph reasoning ability of large language model. arXiv preprint arXiv:2310.05845 (2023).
- <span id="page-8-5"></span>[2] Yupeng Chang, Xu Wang, Jindong Wang, Yuan Wu, Linyi Yang, Kaijie Zhu, Hao Chen, Xiaoyuan Yi, Cunxiang Wang, Yidong Wang, et al. 2024. A survey on evaluation of large language models. ACM Transactions on Intelligent Systems and Technology 15, 3 (2024), 1–45.
- <span id="page-8-24"></span>[3] Zhikai Chen, Haitao Mao, Hongzhi Wen, Haoyu Han, Wei Jin, Haiyang Zhang, Hui Liu, and Jiliang Tang. [n. d.]. Label-free Node Classification on Graphs with Large Language Models (LLMs). In The Twelfth International Conference on Learning Representations.
- <span id="page-8-10"></span>[4] Bahare Fatemi, Jonathan Halcrow, and Bryan Perozzi. 2023. Talk like a graph: Encoding graphs for large language models. arXiv preprint arXiv:2310.04560 (2023).
- <span id="page-8-39"></span>[5] Hongyang Gao and Shuiwang Ji. 2019. Graph u-nets. In international conference on machine learning. PMLR, 2083–2092.
- <span id="page-8-36"></span>[6] Aditya Grover and Jure Leskovec. 2016. node2vec: Scalable feature learning for networks. In Proceedings of the 22nd ACM SIGKDD international conference on Knowledge discovery and data mining. 855–864.
- <span id="page-8-14"></span>[7] Jiayan Guo, Lun Du, Hengyu Liu, Mengyu Zhou, Xinyi He, and Shi Han. 2023. Gpt4graph: Can large language models understand graph structured data? an empirical evaluation and benchmarking. arXiv preprint arXiv:2305.15066 (2023).
- <span id="page-8-40"></span>[8] Will Hamilton, Zhitao Ying, and Jure Leskovec. 2017. Inductive representation learning on large graphs. Advances in neural information processing systems 30 (2017).
- <span id="page-8-25"></span>[9] Xiaoxin He, Xavier Bresson, Thomas Laurent, Adam Perold, Yann LeCun, and Bryan Hooi. [n. d.]. Harnessing Explanations: LLM-to-LM Interpreter for Enhanced Text-Attributed Graph Representation Learning. In The Twelfth International Conference on Learning Representations.
- <span id="page-8-15"></span>[10] Yuntong Hu, Zheng Zhang, and Liang Zhao. 2023. Beyond Text: A Deep Dive into Large Language Models' Ability on Understanding Graph Data. arXiv preprint arXiv:2310.04944 (2023).
- <span id="page-8-17"></span>[11] Zhengyu Hu, Yichuan Li, Zhengyu Chen, Jingang Wang, Han Liu, Kyumin Lee, and Kaize Ding. 2024. Let's Ask GNN: Empowering Large Language Model for Graph In-Context Learning. In Findings of the Association for Computational Linguistics: EMNLP 2024. 1396–1409.
- <span id="page-8-16"></span>[12] Jin Huang, Xingjian Zhang, Qiaozhu Mei, and Jiaqi Ma. 2023. Can llms effectively leverage graph structural information: when and why. arXiv preprint arXiv:2309.16595 (2023).
- <span id="page-8-18"></span>[13] Xuanwen Huang, Kaiqiao Han, Yang Yang, Dezheng Bao, Quanjin Tao, Ziwei Chai, and Qi Zhu. 2024. Can GNN be Good Adapter for LLMs?. In Proceedings of the ACM Web Conference 2024. 893–904.
- <span id="page-8-44"></span>[14] Sagar Imambi, Kolla Bhanu Prakash, and GR Kanagachidambaresan. 2021. Py-Torch. Programming with TensorFlow: solution for edge computing applications (2021), 87–104.
- <span id="page-8-0"></span>[15] Bowen Jin, Gang Liu, Chi Han, Meng Jiang, Heng Ji, and Jiawei Han. 2023. Large language models on graphs: A comprehensive survey. arXiv preprint arXiv:2312.02783 (2023).
- <span id="page-8-21"></span>[16] Bowen Jin, Wentao Zhang, Yu Zhang, Yu Meng, Xinyang Zhang, Qi Zhu, and Jiawei Han. 2023. Patton: Language model pretraining on text-rich networks. arXiv preprint arXiv:2305.12268 (2023).
- [17] Bowen Jin, Yu Zhang, Yu Meng, and Jiawei Han. 2023. Edgeformers: Graphempowered transformers for representation learning on textual-edge networks. arXiv preprint arXiv:2302.11050 (2023).
- <span id="page-8-22"></span>[18] Bowen Jin, Yu Zhang, Qi Zhu, and Jiawei Han. 2023. Heterformer: Transformerbased deep node representation learning on heterogeneous text-rich networks. In Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining. 1020–1031.
- <span id="page-8-45"></span>[19] Bastien Le Guellec, Alexandre Lefèvre, Charlotte Geay, Lucas Shorten, Cyril Bruge, Lotfi Hacein-Bey, Philippe Amouyel, Jean-Pierre Pruvo, Grégory Kuchcinski, and Aghiles Hamroun. 2024. Performance of an open-source large language model in extracting information from free-text radiology reports. Radiology: Artificial Intelligence (2024), e230364.
- <span id="page-8-34"></span>[20] Zhuofeng Li, Zixing Gou, Xiangnan Zhang, Zhongyuan Liu, Sirui Li, Yuntong Hu, Chen Ling, Zheng Zhang, and Liang Zhao. 2024. TEG-DB: A Comprehensive Dataset and Benchmark of Textual-Edge Graphs. arXiv[:2406.10310](https://arxiv.org/abs/2406.10310)
- <span id="page-8-2"></span>[21] Mingkai Lin, Wenzhong Li, Xiaobin Hong, and Sanglu Lu. 2024. Scalable multisource pre-training for graph neural networks. In Proceedings of the 32nd ACM International Conference on Multimedia. 1292–1301.
- <span id="page-8-31"></span>[22] Zhiyuan Liu, Sihang Li, Yanchen Luo, Hao Fei, Yixin Cao, Kenji Kawaguchi, Xiang Wang, and Tat-Seng Chua. 2023. MolCA: Molecular graph-language modeling with cross-modal projector and uni-modal adapter. arXiv preprint arXiv:2310.12798 (2023).
- <span id="page-8-28"></span>[23] Yu Meng, Jiaxin Huang, Yu Zhang, and Jiawei Han. 2022. Generating training data with language models: Towards zero-shot language understanding. Advances in Neural Information Processing Systems 35 (2022), 462–477.

- <span id="page-8-11"></span>[24] Bryan Perozzi, Bahare Fatemi, Dustin Zelle, Anton Tsitsulin, Mehran Kazemi, Rami Al-Rfou, and Jonathan Halcrow. 2024. Let Your Graph Do the Talking: Encoding Structured Data for LLMs. arXiv[:2402.05862](https://arxiv.org/abs/2402.05862) [cs.LG] [https:](https://arxiv.org/abs/2402.05862) [//arxiv.org/abs/2402.05862](https://arxiv.org/abs/2402.05862)
- <span id="page-8-19"></span>[25] Bryan Perozzi, Bahare Fatemi, Dustin Zelle, Anton Tsitsulin, Mehran Kazemi, Rami Al-Rfou, and Jonathan Halcrow. 2024. Let your graph do the talking: Encoding structured data for llms. arXiv preprint arXiv:2402.05862 (2024).
- <span id="page-8-12"></span>[26] Jiabin Tang, Yuhao Yang, Wei Wei, Lei Shi, Lixin Su, Suqi Cheng, Dawei Yin, and Chao Huang. 2024. Graphgpt: Graph instruction tuning for large language models. In Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval. 491–500.
- <span id="page-8-6"></span>[27] Arun James Thirunavukarasu, Darren Shu Jeng Ting, Kabilan Elangovan, Laura Gutierrez, Ting Fang Tan, and Daniel Shu Wei Ting. 2023. Large language models in medicine. Nature medicine 29, 8 (2023), 1930–1940.
- <span id="page-8-38"></span>[28] Petar Veličković, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Lio, and Yoshua Bengio. 2017. Graph attention networks. arXiv preprint arXiv:1710.10903 (2017).
- <span id="page-8-20"></span>[29] Fengyi Wang, Guanghui Zhu, Chunfeng Yuan, and Yihua Huang. 2024. LLMenhanced Cascaded Multi-level Learning on Temporal Heterogeneous Graphs. In Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval. 512–521.
- <span id="page-8-8"></span>[30] Jianing Wang, Junda Wu, Yupeng Hou, Yao Liu, Ming Gao, and Julian McAuley. 2024. InstructGraph: Boosting Large Language Models via Graph-centric Instruction Tuning and Preference Alignment. arXiv preprint arXiv:2402.08785 (2024).
- <span id="page-8-32"></span>[31] Kuansan Wang, Zhihong Shen, Chiyuan Huang, Chieh-Han Wu, Yuxiao Dong, and Anshul Kanakia. 2020. Microsoft academic graph: When experts are not enough. Quantitative Science Studies 1, 1 (2020), 396–413.
- <span id="page-8-3"></span>[32] Jinyong Wen. 2024. Gaussian Mutual Information Maximization for Efficient Graph Self-Supervised Learning: Bridging Contrastive-based to Decorrelationbased. In Proceedings of the 32nd ACM International Conference on Multimedia. 1612–1621.
- <span id="page-8-35"></span>[33] Jun Wu, Jingrui He, and Jiejun Xu. 2019. Net: Degree-specific graph neural networks for node and graph classification. In Proceedings of the 25th ACM SIGKDD international conference on knowledge discovery & data mining. 406–415.
- <span id="page-8-43"></span>[34] Lianghao Xia, Ben Kao, and Chao Huang. 2024. Opengraph: Towards open graph foundation models. arXiv preprint arXiv:2403.01121 (2024).
- <span id="page-8-1"></span>[35] Shunxin Xiao, Shiping Wang, Yuanfei Dai, and Wenzhong Guo. 2022. Graph neural networks in node classification: survey and evaluation. Machine Vision and Applications 33, 1 (2022), 4.
- <span id="page-8-13"></span>[36] Chaoqi Yang, Ruijie Wang, Shuochao Yao, Shengzhong Liu, and Tarek Abdelzaher. 2020. Revisiting over-smoothing in deep GCNs. arXiv preprint arXiv:2003.13663 (2020).
- <span id="page-8-23"></span>[37] Junhan Yang, Zheng Liu, Shitao Xiao, Chaozhuo Li, Defu Lian, Sanjay Agrawal, Amit Singh, Guangzhong Sun, and Xing Xie. 2021. Graphformers: Gnn-nested transformers for representation learning on textual graph. Advances in Neural Information Processing Systems 34 (2021), 28798–28810.
- <span id="page-8-33"></span>[38] Zhilin Yang, William Cohen, and Ruslan Salakhudinov. 2016. Revisiting semisupervised learning with graph embeddings. In International conference on machine learning. PMLR, 40–48.
- <span id="page-8-4"></span>[39] Zhifei Yang, Keyang Lu, Chao Zhang, Jiaxing Qi, Hanqi Jiang, Ruifei Ma, Shenglin Yin, Yifan Xu, Mingzhe Xing, Zhen Xiao, et al. 2025. Mmgdreamer: Mixedmodality graph for geometry-controllable 3d indoor scene generation. In Proceedings of the AAAI Conference on Artificial Intelligence, Vol. 39. 9391–9399.
- <span id="page-8-7"></span>[40] Ruosong Ye, Caiqi Zhang, Runhui Wang, Shuyuan Xu, and Yongfeng Zhang. 2024. Language is all a graph needs. In Findings of the Association for Computational Linguistics: EACL 2024. 1955–1973.
- <span id="page-8-26"></span>[41] Jianxiang Yu, Yuxiang Ren, Chenghua Gong, Jiaqi Tan, Xiang Li, and Xuecang Zhang. 2023. Leveraging Large Language Models for Node Generation in Few-Shot Learning on Text-Attributed Graphs. arXiv e-prints (2023), arXiv–2310.
- <span id="page-8-27"></span>[42] Jiaxin Zhang, Yiqi Wang, Xihong Yang, Siwei Wang, Yu Feng, Yu Shi, Ruichao Ren, En Zhu, and Xinwang Liu. 2024. Test-Time Training on Graphs with Large Language Models (LLMs). In Proceedings of the 32nd ACM International Conference on Multimedia. 2089–2098.
- <span id="page-8-37"></span>[43] Si Zhang, Hanghang Tong, Jiejun Xu, and Ross Maciejewski. 2019. Graph convolutional networks: a comprehensive review. Computational Social Networks 6, 1 (2019), 1–23.
- <span id="page-8-29"></span>[44] Xinyang Zhang, Chenwei Zhang, Xin Luna Dong, Jingbo Shang, and Jiawei Han. 2021. Minimally-supervised structure-rich text categorization via learning on text-rich networks. In Proceedings of the Web Conference 2021. 3258–3268.
- <span id="page-8-41"></span>[45] Jianan Zhao, Hesham Mostafa, Mikhail Galkin, Michael Bronstein, Zhaocheng Zhu, and Jian Tang. 2024. GraphAny: A Foundation Model for Node Classification on Any Graph. (2024). arXiv[:2405.20445](https://arxiv.org/abs/2405.20445) [cs.LG]
- <span id="page-8-30"></span>[46] Jianan Zhao, Meng Qu, Chaozhuo Li, Hao Yan, Qian Liu, Rui Li, Xing Xie, and Jian Tang. 2022. Learning on large-scale text-attributed graphs via variational inference. arXiv preprint arXiv:2210.14709 (2022).
- <span id="page-8-42"></span>[47] Jianan Zhao, Le Zhuo, Yikang Shen, Meng Qu, Kai Liu, Michael Bronstein, Zhaocheng Zhu, and Jian Tang. 2023. Graphtext: Graph reasoning in text space.

- <span id="page-9-0"></span>arXiv preprint arXiv:2310.01089 (2023).
- <span id="page-9-1"></span>[48] Huachi Zhou, Jiahe Du, Chuang Zhou, Chang Yang, Yilin Xiao, Yuxuan Xie, and Xiao Huang. 2025. Each Graph is a New Language: Graph Learning with LLMs. arXiv e-prints (2025), arXiv–2501.
- <span id="page-9-2"></span>[49] Jason Zhu, Yanling Cui, Yuming Liu, Hao Sun, Xue Li, Markus Pelger, Tianqi Yang, Liangjie Zhang, Ruofei Zhang, and Huasha Zhao. 2021. Textgnn: Improving text encoder via graph neural network in sponsored search. In Proceedings of the Web Conference 2021. 2848–2857.