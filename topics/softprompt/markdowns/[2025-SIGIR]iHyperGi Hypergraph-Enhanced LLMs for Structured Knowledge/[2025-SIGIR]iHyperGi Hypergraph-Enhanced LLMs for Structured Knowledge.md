# HyperG: Hypergraph-Enhanced LLMs for Structured Knowledge

# Sirui Huang<sup>∗</sup>

sirui.huang@connect.polyu.hk Hong Kong Polytechnic University Hong Kong SAR, China sirui.huang@student.uts.edu.au University Technology Sydney Sydney, Australia

# Xuming Hu

xuminghu@hkust-gz.edu.cn Hong Kong University of Science and Technology (Guangzhou) Guangzhou, China

# Hanqian Li<sup>∗</sup>

Hong Kong University of Science and Technology (Guangzhou) Guangzhou, China

# Yanggan Gu

Hong Kong University of Science and Technology (Guangzhou) Guangzhou, China

# Qing Li

Hong Kong Polytechnic University Hong Kong SAR, China

# Guandong Xu

guandong.xu@uts.edu.au University Technology Sydney Sydney, Australia Education University of Hong Kong Hong Kong SAR, China

#### Abstract

Given that substantial amounts of domain-specific knowledge are stored in structured formats, such as web data organized through HTML, Large Language Models (LLMs) are expected to fully comprehend this structured information to broaden their applications in various real-world downstream tasks. Current approaches for applying LLMs to structured data fall into two main categories: serialization-based and operation-based methods. Both approaches, whether relying on serialization or using SQL-like operations as an intermediary, encounter difficulties in fully capturing structural relationships and effectively handling sparse data. To address these unique characteristics of structured data, we propose HyperG, a hypergraph-based generation framework aimed at enhancing LLMs' ability to process structured knowledge. Specifically, HyperG first augment sparse data with contextual information, leveraging the generative power of LLMs, and incorporate a prompt-attentive hypergraph learning (PHL) network to encode both the augmented information and the intricate structural relationships within the data. To validate the effectiveness and generalization of HyperG, we conduct extensive experiments across two different downstream tasks requiring structured knowledge. Our code is publicly available at: [https://anonymous.4open.science/r/HyperG.](https://anonymous.4open.science/r/HyperG)

### CCS Concepts

• Mathematics of computing → Hypergraphs; • Information systems → Retrieval models and ranking.

Permission to make digital or hard copies of all or part of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for components of this work owned by others than the author(s) must be honored. Abstracting with credit is permitted. To copy otherwise, or republish, to post on servers or to redistribute to lists, requires prior specific permission and/or a fee. Request permissions from permissions@acm.org.

XXX '25, XXXX–XXXX, XX, XX

© 2018 Copyright held by the owner/author(s). Publication rights licensed to ACM. ACM ISBN 978-1-4503-XXXX-X/18/06 <https://doi.org/XXXXXXX.XXXXXXX>

### Keywords

Hypergraph, Large Language Models, Table Understanding

#### ACM Reference Format:

Sirui Huang, Hanqian Li, Yanggan Gu, Xuming Hu, Qing Li, and Guandong Xu. 2018. HyperG: Hypergraph-Enhanced LLMs for Structured Knowledge. In Proceedings of XXX (XXX '25). ACM, New York, NY, USA, [12](#page-11-0) pages. <https://doi.org/XXXXXXX.XXXXXXX>

#### 1 Introduction

With the advancement of digitalization across various industries, substantial amounts of structured knowledge are stored in tabular formats. This structured knowledge, often containing domainspecific information closely tied to different downstream tasks, complements the general knowledge acquired by Large Language Models (LLMs) during pre-training, thereby enhancing their capability to support downstream queries and reasoning [\[7,](#page-10-0) [35\]](#page-10-1).

LLMs, leveraging their sophisticated linguistic capabilities and extensive knowledge base, have been widely utilized as one-/fewshot learners in various structured tasks [\[12,](#page-10-2) [13,](#page-10-3) [19,](#page-10-4) [50\]](#page-11-1). Currently, the approaches for applying LLMs on structured knowledge, including tables, fall into two primary categories: serialization-based [\[13,](#page-10-3) [16,](#page-10-5) [25\]](#page-10-6) and operation-based methods [\[17,](#page-10-7) [24,](#page-10-8) [39,](#page-10-9) [42\]](#page-10-10). Serializationbased methods convert structured knowledge into sequences of tokens, enabling the model to process the structured data in conjunction with task descriptions [\[25,](#page-10-6) [33\]](#page-10-11). For example, Hegselmann et al. [\[13\]](#page-10-3) utilize a Table-to-Text model or a LLM as the serializer to convert tables into natural language strings, which are then fed into the LLM along with task descriptions. However, serializing structured data can undermine the inherent structural relationships, especially in larger tables, potentially leading to serve knowledge forgetting and diminished logical coherence during reasoning [\[21,](#page-10-12) [47\]](#page-11-2). Additionally, the serialized formats critically influenced the performance of LLMs [\[34\]](#page-10-13). The operation-based methods extract relevant information from structured data using SQL-like operations based on task requirements, and then incorporate this knowledge into LLMs to generate responses. While the SQL-like operations account for structural relationships, these methods fail to fully harness the extensive knowledge base of LLMs for effective reasoning [\[50\]](#page-11-1). As

<sup>∗</sup>Both authors contributed equally to this research.

<span id="page-1-0"></span>

|  | [Caption] United States House of Representatives Elections, 1972 |  |
|--|------------------------------------------------------------------|--|
|--|------------------------------------------------------------------|--|

|                                           | Incumbent       |                   | Candidates                      |                                                        |  |  |  |
|-------------------------------------------|-----------------|-------------------|---------------------------------|--------------------------------------------------------|--|--|--|
|                                           | John Moss       |                   | Moss (d) 69.9% Mcfall (r) 30.1% |                                                        |  |  |  |
|                                           | George Miller   |                   | Pete (d) 52.9% Lew (r) 47.1%    |                                                        |  |  |  |
|                                           | John Mcfall     |                   | Mcfall (d) unopposed            |                                                        |  |  |  |
| i) Semantic Consistency                   |                 |                   |                                 | ii) Hierarchical Dependencies                          |  |  |  |
|                                           | Incumbent       | Personal<br>names | [Caption]                       |                                                        |  |  |  |
| John Moss<br>John Mcfall<br>George Miller |                 |                   | Incumbent<br>…                  | Candidates<br>…                                        |  |  |  |
| iii) Order Invariance                     |                 |                   | iv) Data Sparsity               | non-exist                                              |  |  |  |
| J. Moss                                   | Moss (d) 69.9%  |                   |                                 | SQL SELECT Parties FROM …                              |  |  |  |
| G. Miller                                 | Pete (d) 52.9%  |                   | In this table, (d) denotes      |                                                        |  |  |  |
| J. Mcfall                                 | Mcfall (d) unop |                   | LLM                             | the Democratic Party, and<br>(r) the Republican Party… |  |  |  |

Figure 1: An example illustrates the three aspects of the structural relationships in tables: i) Semantic Consistency, ii) Hierarchical Dependencies, and iii) Order Invariance. Additionally, it highlights the data sparsity issue iv), where incomplete data affects SQL queries over the table .

shown in Figure [1](#page-1-0) d), the "(d)" and "(r)" represent the Democratic and Republican parties, respectively. Since the parties are not explicitly listed in a separate column, retrieving information about the political affiliations of incumbents via SQL queries is challenging. However, LLMs can easily interpret this information due to their advanced in-context learning abilities and knowledge base. Therefore, structural relationships and data sparsity are two critical challenges that current methods are not fully account for when reasoning over structured knowledge, which differs fundamentally from the unstructured text inputs LLMs typically handle [\[10\]](#page-10-14).

Graphs are structure-aware, making them a natural choice for modeling structural relationships. However, traditional graphs remain insufficient in effectively capturing the group relationships between rows and columns. Unlike traditional graphs, where an edge connects only two nodes, a hyperedge in a hypergraph can connect multiple cells nodes in an unordered manner. Hypergraphs consider the structural relationships within tabular data from three aspects: i) Semantic Consistency. Data in the cells of the same row or column in a table generally correspond to a consistent semantic category, allowing LLMs to identify and infer implicit semantic relationships. As illustrated in Figure [1](#page-1-0) i), the cells in the "Incumbent" column are all personal names. ii) Hierarchical Dependencies. Hyperedges are capable of capturing intricate, higher-order dependencies within structured knowledge, such as the dependencies of the captions, headers, and cells. iii) Order Invariance. Changing word order in natural language can alter meaning, but rearranging rows or columns in a table, e.g., swapping the Moss and McFall rows in Figure [1](#page-1-0) iii), does not affect the overall semantics. To address the sparsity issue such as the incomplete parties in Figure [1](#page-1-0) iv), hypergraphs facilitate high-order information propagation between nodes and hyperedges, thereby supplementing the representations

of incomplete cells with information from their neighbors. In addition, the extensive general knowledge embedded in LLMs can be leveraged to address sparse data issues.

To enhance LLMs' capabilities on structured knowledge, we propose a novel Hypergraph-based Generation framework, namely HyperG, to facilitate seamless integration of knowledge from structure learning with hypergraph neural networks into LLMs, without losing focus on task-specific requirements. Specifically, HyperG explicitly guide the LLMs to augment sparse table cells with contextual information. We then construct semantics hypergraphs with the augmented table and introduce a novel Prompt-Attentive Hypergraph Learning (PHL) module that propagates task-specific inquiries in prompts along with embedded semantic knowledge across structures, and train this module jointly with the LLM. Our contributions are concluded as follows:

- Towards structural relationship. We propose HyperG, which uses hypergraphs to capture the semantic consistency, order invariance, and hierarchical dependencies within structured knowledge, thereby enhancing the LLM's capability to understand and reason over structured knowledge.
- Towards data sparsity. We design a novel hypergraph neural network to tackle the sparsity issue in tabular knowledge by utilizing the generative abilities of LLMs and then facilitates information propagation through hyperedges.
- Experiments. We conduct extensive experiments on various downstream tasks involving structured data to validate the effectiveness of our proposed HyperG framework.

# 2 Problem Definition

Aiming to enhance the capability of LLMs in handling knowledge stored in structured data with hypergraphs, in this paper, we consider tables as the structured data sources to illustrate our HyperG framework. We construct a hypergraph with the structured knowledge in table T. Each table is formally represented as T = {, ℎ , , |0 ≤ ≤ , 0 ≤ ≤ , 0 ≤ ≥ }, where is the table caption, ℎ represents the header for the ℎ column, , represents the cell at the ℎ row (denoted as ∈ R), and the ℎ column (denoted as ∈ C). As depicted in the upper left of Figure [2,](#page-2-0) the very upper-left cell is denoted as 0,0. The task description prompt , provided in natural language to the LLMs, includes a textual representation of the table T (e.g., in markdown format) and the essential inquiry regarding this table, following a specific template, i.e., ⊂ . Specifically, the essential inquiry can be claims in fact verification or questions in question answering. For tasks requiring the knowledge stored in T, we aim to help pretrained LLMs (denoted as (·)) to understand and extract the structured knowledge relevant to the inquiry stored in T, thereby improving the effectiveness of LLM's final generations.

### 3 Methodology

Figure [2](#page-2-0) provides an overview of our proposed HyperG framework, which is designed to enhance the ability of LLMs to handle tasks that require knowledge embedded in structured data. This section details the workflow of HyperG, first augmenting the structured data with contextual information, followed by learning and integrating taskrelevant structured knowledge into the LLMs to generate answers.

<span id="page-2-0"></span>Figure 2: An overview of our proprosed HyperG framework.

#### 3.1 Contextual Augmentation

To address the data sparsity issue caused by missing or incomplete information in cells, i.e., N/A, none, or incompleted descriptions such as the example in Figure [1.](#page-1-0) For each table T, we augment its caption , columns ∈ C, and rows ∈ R with contextual information, leveraging the semantics understanding and generative ability of the large language model (·).

Specifically, as shown in Figure [2,](#page-2-0) the caption "United States House of Representatives Elections, 1972" is vague, as it does not specify where the elections occurred. After being supplemented with the contextual information from the table, the augmented caption, "Results of the 1972 United States House of Representatives Elections in Select California Districts", denoted as ¯, more clearly illustrates the table's content. As for the sparse cells which contain missing or incomplete data, we utilize the LLM to generate descriptions for each row and column. Formally, for the ℎ row,

<span id="page-2-2"></span>
$$\bar{r}_m = LLM(P_0(o, h_:, v_{m,:}))$$
 (1)

where ¯ represents the augmented description for the ℎ row containing cells ,: = (,1, ..., , ), ℎ: = (ℎ1, ..., ℎ ) denotes the headers of table T, and <sup>0</sup> (·) refers to the template used to prompt the LLM in generating the corresponding augmented summary. Specifically, in this paper, we define the augmentation prompt <sup>0</sup> as: "You will be given with the table caption and headers. Please enhance the caption/describe the given row/column corresponding to the table content." The descriptions for the columns in table T are generated in a similar manner, yeilding ¯.

## 3.2 Structured Knowledge Learning

After augmenting the sparse data with contextual information, HyperG learns structural relationships over knowledge that is structurally stored through two steps: first, by constructing hypergraphs that aligns with the semantics (SHC), and second, by

utilizing a novel prompt-attentive neural network for hypergraph learning (PHL). This section will elaborate on how our proposed HyperG conducts these two steps in detail.

<span id="page-2-3"></span>3.2.1 Semantics Hypergraph Construction (SHC). This step embeds the semantics of table T into a hypergraph G = {V, E}, where V = {..., , ...} represents the set of node(vertex), and E = {..., , ...} represents the set of hyperedges. Each hyperedge connects multiple nodes, ∈ N denotes that the node is included in the set of nodes connected by hyperedge , while ∈ N represents the hyperedge is included in the set of hyperedges which connects node . Each cell, in the table T is treated as a node, i.e., ∈ V, |V | = × . The rows ∈ R, columns ∈ C, and the entire table T act as hyperedges, leading to three types: row hyperedges <sup>R</sup> = {..., , ...} ⊆ E, column hyperedges <sup>C</sup> = {..., , ...} ⊆ E, and table hyperedge <sup>T</sup> ⊆ E, i.e., |E | = + + 1. The connections between the nodes ∈ V and hyperedges ∈ E within the hypergraph G are represented by an incidence matrix H ∈ R |V |× | E | , where each element ℎ, = 1 if node is connected by hyperedge , and ℎ, = 0 otherwise.

Specifically, we first tokenize the textual contents of cells, rows, columns, and captions using the BERT [\[8\]](#page-10-15) tokenizer. For example, the augmented table caption is transformed into number of tokens represented by (t,¯ <sup>1</sup>, t,¯ <sup>2</sup>, ..., t,¯ ) = (¯). The tokens are subsequently passed to an embedding layer, represented as (·), which has an output hidden dimension of for semantics learning. Layer normalization and dropout layers are implemented in the embedding process to ensure robust generalization capabilities.

<span id="page-2-1"></span>
$$\mathbf{h}_{e^{\mathcal{T}}} = Dropout(LN(Emb(\mathbf{t}_{\bar{o},1}, \mathbf{t}_{\bar{o},2}, ..., \mathbf{t}_{\bar{o},O}))) \tag{2}$$

where h <sup>T</sup> ∈ R is the hidden embedding of table hyperedge, (·) represents the layer normalization, and (·) refers to a dropout layer with a dropout rate 0.1. By representing the semantics of each cell content ∈ V as node embedding h with

<span id="page-3-0"></span>Figure 3: The detailed architecture of PHL.

Equation [\(2\)](#page-2-1), representing the row and column descriptions ¯ and ¯ as row/column hyperedges h <sup>R</sup> and h <sup>C</sup> , and the table hyperedge h <sup>T</sup> , we construct the semantic hypergraph G. Additionally, we also calculate the semantic embedding for the essential inquiry (as highlighted in teal-blue in the task description prompt in Figure [2\)](#page-2-0), denoted as h for further learning.

3.2.2 Prompt-attentive Hypergraph Learning (PHL). Provided with the hypergraph G, we design a prompt-attentive hypergraph neural network to further learn structured knowledge from G. In traditional hypergraph learning [\[2,](#page-10-16) [9,](#page-10-17) [11,](#page-10-18) [41\]](#page-10-19), hyperedge embeddings typically do not directly participate in the propagation process; instead, hyperedges primarily serve to connect related nodes, with the focus on node embeddings. In HyperG, we aim to integrate the semantic embeddings of both nodes and hyperedges during propagation. Since the table cells contain diverse content, while the augmented hyperedge descriptions (i.e., ¯, ¯, and ¯) are generated by the same LLM and maintain a consistent linguistic style, we apply node-to-edge and edge-to-node propagation using attention scores denoted by and with distinct designs. Specifically, inspired by [\[6\]](#page-10-20), each PHL layer comprises two-step graph attention: first conducts semantic-aware propagation from nodes to their connected hyperedges, then attentively integrate the embedding of the inquiry in the prompt and propagates from edges to nodes.

Semantic-aware propagating. Nodes are embedded from the original table cells content with Equation [\(2\)](#page-2-1), denoted as h . We first propagate the original semantics embedded in h to each connected hyperedge with the -head hypergraph attention mechanism. The attention score () in node-to-edge propagation for node at the ℎ head is calculated as follows.

<span id="page-3-1"></span>
$$\alpha_v^{(k)} = \text{L-ReLU}(\sum_{i} \mathbf{Q}^{(k)} \cdot \mathbf{K}_v^{(k)})$$
 (3)

where L-ReLU(·) denotes the LeakyReLU activation function, the query representation <sup>Q</sup>() <sup>=</sup> <sup>W</sup>,: <sup>∈</sup> <sup>R</sup> 1× is the ℎ vector of a learnable weight W ∈ R × . We use another multi-layer perceptron to learn the key representation of the target node , i.e., K () <sup>=</sup> () (h ) ∈ R 1× .

Next, the information is propagated from the nodes to their connected hyperedges, formally represented as below.

<span id="page-3-2"></span>
$$\mathbf{h}_{e}^{l,(k)} = \sum_{v \in \mathcal{N}_{e}} \sigma(\alpha_{v}^{(k)}) \mathbf{V}_{v}^{(k)} \tag{4}$$

where V () <sup>=</sup> () (h ) ∈ R <sup>1</sup>× denotes a multilayer perceptron used to transform the node embedding h to its value representation, h and h represents the hyperedge and its connected node , respectively, as input to the ℎ layer. The ℎ is initialized by the

semantics embedding of , i.e., h 0 = h ∈ R 1× . The softmax function ( () ) = ( () ) Í ∈N ( () ) computes the normalized attention score for each node ∈ N .The aggregation Í ∈N for the embedding of each node h can be performed using any aggregation function, such as summation.

As shown in Figure [3,](#page-3-0) to increase the representation and generation capability to be compatible with the LLM, the aggregated embedding of hyperedges h are processed using residual connections, normalization, and feed forward layers, following the architecture of transformer [\[38\]](#page-10-21).

$$\hat{\mathbf{h}}_{e}^{l} = LN(FF(LN(\|_{k} \mathbf{h}_{e}^{l,(k)} + \mathbf{W})) + \|_{k} \mathbf{h}_{e}^{l,(k)})$$
 (5)

where ∥ h ,() ∈ R × represents the concatenation of the outputs of heads of the multi-head attention mechanism described in Equation [\(3\)](#page-3-1)[\(4\)](#page-3-2). The hˆ ,() ∈ R <sup>1</sup>× denotes the hyperedge embedding incorporating information propagated from nodes, and is then concatenated to the original semantics embedding of hyperedge , i.e., h +1 = hˆ + h , h +1 ∈ R 1×2 .

Prompt-attentive integrating. The original semantics embedding of hyperedge h are embedded from the LLM-augmented descriptions obtained with Equations [\(1\)](#page-2-2)[\(2\)](#page-2-1). To integrate the task requirements described in prompts into hypergraph learning, we adopt the embedding of the essential inquiry h in the prompt to calculate the attention score () for edge-to-node propagation, similar to the process in Equation [\(3\)](#page-3-1) [\(2\)](#page-2-1). The essential inquiry can be replaced by any textual information that is of particular relevance or concern to downstream tasks in the prompts.

<span id="page-3-3"></span>
$$\beta_v^{(k)} = \text{L-ReLU}(\sum MLP_Q^{(k)}(\mathbf{h}_\omega \cdot MLP_K^{(k)}(\mathbf{h}_e^{l+1}))) \tag{6}$$

<span id="page-3-4"></span>
$$\mathbf{h}_{v}^{l,(k)} = \sum_{e \in \mathcal{N}_{v}} \sigma(\beta_{v}^{(k)} MLP_{V}^{(k)}(\mathbf{h}_{e}^{l+1})) \tag{7}$$

where ∈ N denotes that the set of all the hyperedge which connects the target node , () (h) ∈ R 1× represents the ℎ vector of the query representation (h) ∈ R × , computed by a multilayer perceptron based on h. This operation utilizes task requirements to attentively propagate information from hyperedges to nodes. This operation intuitively aligns with the human reasoning process, where relevant rows or columns are identified first, followed by a detailed examination of individual cells when handling tasks that require structured knowledge.

Similarly, the node embedding h learned from multi-head attentions are further processed with the residual connections, normalization, and feed-forward layers, formally as below.

$$\mathbf{h}_{v}^{l+1} = LN(FF(LN(\|_{k} \mathbf{h}_{v}^{l,(k)} + MLP_{Q}^{(k)}(\mathbf{h}_{\omega}))) + \|_{k} \mathbf{h}_{v}^{l,(k)}))$$
(8)

where ∥ h ,() denotes the concatenation of the outputs of -head attention mechanism described in Equation [\(6\)](#page-3-3)[\(7\)](#page-3-4).

Through the adoptions of semantic-aware propagation and inquiryattentive integration in each PHL layer, the hypergraph neural network attains a comprehensive understanding of the hierarchical semantics embedded within structured data. This approach ensures

semantic consistency, comprehensively captures hierarchical dependencies, and preserves the order invariance property of structural relationships within the knowledge structure.

### 3.3 Structured Knowledge Integration

After completing the hypergraph learning process, the knowledge linked to each cell, along with the columns, rows, and caption, is embedded in the representations of the nodes and hyperedges, which are further integrated into the generation process of LLMs.

3.3.1 Encoding Structured Knowledge. By connecting each cell node to the table hyperedge formed from the caption, as detailed in Section [3.2.1,](#page-2-3) the hidden embedding h<sup>T</sup> effectively captures the task-relevant structured knowledge of the entire table T. Therefore, h T is mapped to the token space of LLM using a projector .

$$\mathbf{e}_{\mathcal{T}} = \pi(\mathbf{h}_{e_{\mathcal{T}}}^{L}) \tag{9}$$

Here, the projected table embedding is denoted as e<sup>T</sup> ∈ R ′ , where ′ denotes the dimension of the input tokens for the LLM. In HyperG, the projector is implemented using two linear layers, with a ReLU activation function in between. The table embedding eT is then integrated into the token embeddings e,: = (<sup>2</sup> ()) of the task description prompt at the designated placeholder position labeled "Table Hyperedge" in natural language, as highlighted by the bold text in the upper left corner of Figure [2.](#page-2-0)

$$\hat{\mathbf{e}}_{x} = (\mathbf{e}_{x,:ph-start}) \| (\mathbf{e}_{\mathcal{T}}) \| (\mathbf{e}_{x,ph-end})$$
 (10)

where e,:ℎ− denotes all the prompt tokens preceding the placeholder, e,ℎ−: denotes all the prompt tokens following the placeholder. Additionally, eˆ represents the tokens that integrate structured knowledge for further inference in the LLMs.

3.3.2 Training. Given the task description, markdown table, and the inquiry in prompt , structured table T, our HyperG jointly train the prompt-attentive hypergraph learning network with the LoRA [\[14\]](#page-10-22). The supervised fine-tuning process can be expressed in terms of the log likelihood loss. Given the input task description prompt and target output from the training set D, there is,

$$\mathbb{E}_{(x,y,\mathcal{T})\in\mathcal{D}}\left[\sum_{t=1}^{T}logp_{\theta}(y_{t}|y_{1:t-1},x,\mathcal{T})\right]$$
(11)

Here, the conditional probability distribution of the target generation output sentence given prompt is represented as (|) = Î =1 ( |< , , T ), where denotes the model parameters and is the length of the generated sequence.

#### 4 Experiments

To validate the effectiveness of HyperG, we have conduct extensive experiments to answer the following research questions.

- RQ1: How does the proposed HyperG perform compared to state-of-the-art (SoTA) methods when using various LLMs as backbones across different downstream tasks?
- RQ2: Is HyperG scalable to tables of different sizes?
- RQ3: How does the proposed HyperG retain the Order Invariance of structural relationships?
- RQ4: How does HyperG retain the Semantic Consistency and Hierarchical Dependencies of structural relationships?

• RQ5: How do the different components of HyperG contribute to to improving the performance of LLMs in learning from structured knowledge?

#### 4.1 Experimental Setups

4.1.1 Tasks. We validate our proposed HyperG on two levels of downstream tasks that require fact-checking, and reasoning based on structured knowledge stored in tables.

- Table Fact Verification (TFV). This task aims at assessing the effectiveness of HyperG in fact-checking over structured knowledge. Specifically, we conduct experiments on the TabFact [\[40\]](#page-10-23) benchmark, which contains 16k Wikipedia tables used as evidence for 118k human-annotated claims to explore fact verification with semi-structured knowledge. The ground truth answer for TFV tasks is either "yes" or "no", signifying whether the given claim is supported or contradicted by the structured knowledge stored in the corresponding table, respectively.
- Table Question Answering (TQA). To validate HyperG is able to facilitate LLMs to reason over structured knowledge and provide better answers to user input questions, we test on the WiKiTableQuestions [\[28\]](#page-10-24) dataset, which includes 14,152 examples of open question-answer pairs for training and 4,344 examples for testing. The expected responses for TQA tasks are open-ended answers, which can be in the form of sentences or phrases.

Table 1: The statistics of training data.

<span id="page-4-0"></span>

| Tasks | Answer Type | #Graphs | Avg. #Nodes | Avg. #Edges | Inquiry Avg. len |
|-------|-------------|---------|-------------|-------------|------------------|
| TFV   | yes/no      | 1849    | 78.65       | 20.39       | 67.37            |
| TQA   | open answer | 10141   | 125.11      | 28.94       | 65.05            |

In particular, we follow the preprocessing steps in [\[45\]](#page-11-3) to prepare the training data, and the statistics for our final training data are listed in the table [1.](#page-4-0) For testing, we retain the original test sets of the two datasets, TabFact [\[40\]](#page-10-23) and WikiTableQuestions [\[28\]](#page-10-24), to ensure fair comparison with the selected baselines.

- 4.1.2 Baselines. We compare our proposed HyperG against 12 baseline methods, categorized by their different ways of handling tables: operation-based methods [\[31,](#page-10-25) [39,](#page-10-9) [43\]](#page-11-4) that use external operations like SQL queries and serialization-based methods [\[1,](#page-10-26) [37,](#page-10-27) [46\]](#page-11-5) that transform information in structures into sequences then prompt into the LLMs. In terms parameter sizes, our comparison covers a range of model sizes range from 2 billion to 70 billion parameters. For a fair comparison, we evaluate the operation-based baseline methods [\[31,](#page-10-25) [39,](#page-10-9) [43\]](#page-11-4) using the same backbone LLMs (i.e., LLaMA3-8B-Instruct, LLaMA3.2-3B-Instruct, Gemma-2-9B-It, and Gemma-2-2B-It) as those used for our HyperG. To reduce the impact of varying instruction-following abilities among different LLMs, we adopt the instruction-tuned verions of all the selected backbone LLMs in our experiments.
- GPT-3.5-Turbo [\[26\]](#page-10-28) is an advanced language model from the GPT-3 family by OpenAI, distinguished by its exceptional balance between cost-efficiency and performance, offering faster inference and lower deployment costs.
- GPT-4o-mini [\[27\]](#page-10-29) is a lightweight variant of GPT-4 by OpenAI, offering strong performance with lower computational demands, ideal for resource-constrained applications.

<span id="page-5-0"></span>Table 2: Comparison of the performance of our HyperG and 13 baseline methods based on varying parameter sizes, where the TFV and TQA tasks are evaluated with respect to Acc. and Denot. Acc., respectively. The first group of methods prompts LLMs with serialized tables, while the methods in each of the last four groups use the same backbone LLMs. The best and second-best results are marked with bold and underline, respectively.

|                             |                      |       | TFV   |       |             | TQA     |         |         |  |  |  |
|-----------------------------|----------------------|-------|-------|-------|-------------|---------|---------|---------|--|--|--|
| Methods                     | Backbones            | Acc.  | Prec. | F1    | Denot. Acc. | ROUGE-1 | ROUGE-2 | ROUGE-L |  |  |  |
| Gemma-2-2B-It [1]           | -                    | 59.80 | 60.55 | 58.54 | 31.88       | 39.68   | 17.81   | 39.60   |  |  |  |
| LLaMA3.2-3B-Instruct [37]   | -                    | 54.90 | 56.66 | 54.89 | 24.77       | 35.11   | 16.62   | 35.07   |  |  |  |
| TableLlama [46]             | LLaMA2-7B            | 70.04 | 71.27 | 69.39 | 24.63       | 28.07   | 13.95   | 27.98   |  |  |  |
| LLaMA3-8B-Instruct [37]     | -                    | 66.29 | 66.29 | 66.28 | 37.85       | 47.58   | 21.42   | 47.49   |  |  |  |
| Gemma-2-9B-It [1]           | -                    | 75.00 | 75.20 | 74.99 | 46.85       | 55.73   | 24.99   | 55.73   |  |  |  |
| Gemma-2-27B-It [1]          | -                    | 76.50 | 76.29 | 75.94 | 53.96       | 61.39   | 27.88   | 61.31   |  |  |  |
| LLaMA-3.1-70B-Instruct [37] | -                    | 79.16 | 79.67 | 79.12 | 55.71       | 64.71   | 29.14   | 64.70   |  |  |  |
| GPT-4o-mini [27]            | -                    | 71.09 | 75.58 | 70.05 | 21.22       | 36.42   | 19.73   | 36.43   |  |  |  |
| GPT-3.5-Turbo [26]          | -                    | 62.03 | 70.86 | 58.27 | 19.96       | 33.69   | 18.67   | 33.63   |  |  |  |
| Text-to-SQL [31]            | LLaMA3.2-3B-Instruct | 57.80 | 58.33 | 56.33 | 28.84       | 35.22   | 12.89   | 34.79   |  |  |  |
| Dater [43]                  | LLaMA3.2-3B-Instruct | 60.03 | 58.39 | 59.10 | 33.93       | 39.18   | 13.58   | 39.05   |  |  |  |
| CHAIN-OF-TABLE [39]         | LLaMA3.2-3B-Instruct | 61.09 | 60.49 | 60.49 | 17.14       | 26.81   | 12.97   | 26.67   |  |  |  |
| LoRA [14]                   | LLaMA3.2-3B-Instruct | 55.21 | 57.84 | 57.34 | 36.33       | 42.51   | 19.71   | 42.51   |  |  |  |
| HyperG (Ours)               | LLaMA3.2-3B-Instruct | 61.95 | 61.95 | 61.93 | 48.50       | 54.50   | 25.80   | 54.47   |  |  |  |
| Text-to-SQL [31]            | LLaMA3-8B-Instruct   | 69.72 | 67.20 | 69.63 | 39.24       | 48.28   | 20.07   | 47.79   |  |  |  |
| Dater [43]                  | LLaMA3-8B-Instruct   | 73.37 | 72.42 | 73.59 | 48.30       | 51.74   | 18.37   | 51.54   |  |  |  |
| CHAIN-OF-TABLE [39]         | LLaMA3-8B-Instruct   | 78.06 | 78.08 | 78.06 | 36.97       | 46.09   | 19.39   | 46.1    |  |  |  |
| LoRA [14]                   | LLaMA3-8B-Instruct   | 66.32 | 67.16 | 63.48 | 49.65       | 56.78   | 25.76   | 56.76   |  |  |  |
| HyperG (Ours)               | LLaMA3-8B-Instruct   | 79.14 | 80.59 | 78.95 | 55.39       | 61.45   | 27.61   | 61.37   |  |  |  |
| Text-to-SQL [31]            | Gemma-2-2B-It        | 51.28 | 51.15 | 52.81 | 34.62       | 45.89   | 18.39   | 44.71   |  |  |  |
| Dater [43]                  | Gemma-2-2B-It        | 55.68 | 54.82 | 57.55 | 40.95       | 55.30   | 19.13   | 55.11   |  |  |  |
| CHAIN-OF-TABLE [39]         | Gemma-2-2B-It        | 57.66 | 61.49 | 57.56 | 38.23       | 45.94   | 18.52   | 45.81   |  |  |  |
| LoRA [14]                   | Gemma-2-2B-It        | 59.24 | 59.81 | 58.02 | 25.15       | 33.04   | 15.59   | 32.97   |  |  |  |
| HyperG (Ours)               | Gemma-2-2B-It        | 60.64 | 61.78 | 60.64 | 41.80       | 47.70   | 22.01   | 47.70   |  |  |  |
| Text-to-SQL [31]            | Gemma-2-9B-It        | 70.18 | 71.21 | 72.03 | 50.88       | 54.46   | 19.71   | 51.53   |  |  |  |
| Dater [43]                  | Gemma-2-9B-It        | 72.88 | 71.60 | 73.31 | 57.94       | 61.95   | 22.91   | 61.64   |  |  |  |
| CHAIN-OF-TABLE [39]         | Gemma-2-9B-It        | 61.55 | 79.59 | 71.77 | 50.83       | 61.92   | 28.16   | 61.74   |  |  |  |
| LoRA [14]                   | Gemma-2-9B-It        | 75.56 | 75.69 | 75.56 | 31.72       | 53.42   | 24.30   | 53.39   |  |  |  |
| HyperG (Ours)               | Gemma-2-9B-It        | 79.14 | 79.20 | 79.13 | 58.54       | 62.60   | 28.07   | 62.56   |  |  |  |

- LLaMA3.1-70B-Instruct [\[37\]](#page-10-27) is a super large model with 70 billion parameters, offering improved performance on more complicated and long-context reasoning.
- LLaMA3-8B-Instruct [\[37\]](#page-10-27) is an instruction-tuned model of the LLaMA3 series with 8 billion parameters, optimized for better instruction understanding and generation.
- LLaMA3.2-3B-Instruct [\[37\]](#page-10-27) is a relatively small model in the LLaMA3.2 series, fine-tuned with 3 billion parameters, and specifically designed for those tasks requiring rapid responses under limited computational resources.
- Gemma-2-It [\[1\]](#page-10-26) is fine-tuned on Gemma-2 with user interactions, focusing on task-specific adaptability while ensuring efficiency through knowledge distillation from the very large model. In this paper, we use the 2B, 9B, 27B variants of Gemma-2-It.
- TableLlama [\[46\]](#page-11-5) adopts LongLoRA to finetune on a dataset that includes a diverse range of serialized tables and the corresponding natural language task instructions.

- Text-to-SQL [\[31\]](#page-10-25) designs in-context samples to instruct LLMs in generating SQL queries for answering questions.
- Dater [\[43\]](#page-11-4) leverages LLMs to decompose the task into multiple sub-tasks, utilizing SQL queries to address each sub-task.
- CHAIN-OF-TABLE [\[39\]](#page-10-9) prompts LLMs through in-context learning to iteratively produce operations and update the table, thereby constructing a reasoning chain in a structured format.
- LoRA [\[14\]](#page-10-22) is a widely used technique for efficiently fine-tuning LLMs by updating a small number of low-rank weights.

4.1.3 Evaluation Protocol. We evaluate the generation of LLMs enhanced by our proposed HyperG framework with respect to the different tasks. For the TFV task, where the answers are either "yes" or "no", we employ accuracy, precision, recall, and F1 score as the evaluation metrics. To mitigate the impact of option bias [\[30,](#page-10-30) [49\]](#page-11-6) in LLMs, we use a weighted version of all these metrics. For the TQA task, where responses may take the form of sentences or phrases, we adopt the following natural language evaluating metrics.

- Denotation Accuracy (Denot. Acc.) [\[29\]](#page-10-31), following [\[17,](#page-10-7) [39\]](#page-10-9), measures how closely a response matches the ground truth answer, regardless of the order of phrases in the answers.
- ROUGE-N measures the similarity between the LLM-generated responses and the ground truth answers by comparing overlapping n-grams, used to evaluate text summaries or translations by quantifying shared word sequences. In this paper, we report both ROUGE-1 and ROUGE-2 scores.
- ROUGE-L evaluates the similarity between the LLM-generated responses and the ground truth answers by identifying the longest common subsequence (LCS) and is used to assess the fluency and coherence of the generated text.

4.1.4 Implementations Details. For HyperG, we explore the learning rates for the LoRA module within the range of {5e-5, 1e-5, 5e-6}, while applying scaling factors for the learning rate in the PHL module (i.e., the novel hypergraph neural networks) and the projector from {1, 10, 20}. We search batch sizes from {8, 16, 32}, and conduct experiments over 1 to 4 epochs, utilizing an early stopping strategy. Specifically, for the LoRA module, we fine-tune the Query, Key, and Value projectors with a rank of 8, a LoRA alpha of 32, and a dropout rate of 0.1. For the selected baseline models, we adopt the optimal configurations from the HuggingFace[1](#page-6-0) and accelerate inference with vllm 0.5.4[2](#page-6-1) . All experiments in this paper are conducted on two NVIDIA A800-SXM4-80GB GPUs. For further details, please refer to our publicly released code linked in the Abstract Section.

### 4.2 Task Performance (RQ1)

Table [2](#page-5-0) presents a comparison of the performance of our HyperG with 13 baseline methods, encompassing both serialization-based methods [\[1,](#page-10-26) [14,](#page-10-22) [26,](#page-10-28) [27,](#page-10-29) [37,](#page-10-27) [46\]](#page-11-5) and operation-based methods [\[31,](#page-10-25) [39,](#page-10-9) [43\]](#page-11-4). We evaluate their capabilities in structured knowledge using the TFV task on the TabFact dataset [\[40\]](#page-10-23) and the TQA task on the WiKiTableQuestion dataset [\[28\]](#page-10-24). In Table [2,](#page-5-0) the first group consists of serialized-based methods utilizing various LLMs, while the last four groups compare the performance of our HyperG with both state-of-the-art operation-based and serialized-based methods across four backbone LLMs. The following observations can be drawn from the performance results in Table [2.](#page-5-0)

• Our HyperG outperforms both the operation-based and serialization-based methods based on LLMs. It can be found in Table [2](#page-5-0) that our HyperG consistently achieve competing performances across both the TFV and TQA tasks. In general, operationsbased methods [\[31,](#page-10-25) [39,](#page-10-9) [43\]](#page-11-4) achieves better outperform the methods [\[1,](#page-10-26) [14,](#page-10-22) [26,](#page-10-28) [27,](#page-10-29) [37,](#page-10-27) [46\]](#page-11-5) of merely prompting LLMs with serialized information, even when the models have been fine-tuned on structural data [\[46\]](#page-11-5). This highlights the importance of maintaining structures when reasoning about questions related to structured data. Our proposed HyperG utilizes hypergraphs to encode structural information, complementing the powerful natural language capabilities of LLMs. It demonstrates an average improvements of 1.73% and 2.43% in accuracy on TFV and TQA, respectively, when compared to the second-best performances in each group. Upon reviewing the response examples, we found

- that CHAIN-OF-TABLE [\[39\]](#page-10-9) encounters difficulties in TQA due to the loss of the question while reasoning over extended chains.
- Our HyperG narrows the performance gap between large and small LLMs, requiring only a modest number of additional parameters. Table [2](#page-5-0) shows that instruction-tuned LLMs [\[1,](#page-10-26) [37,](#page-10-27) [46\]](#page-11-5) with larger parameter sizes achieve better performance with serialization compared to their smaller counterparts. For instance, LLaMA-3.1-70B-Instruct achieves an accuracy of 79.16%, whereas LLaMA-3-8B-Instruct attains only 66.29%. Nevertheless, our HyperG intergrated with LLaMA-3-8B-Instruct, which adds approximately 189M parameters (roughly one-tenth of the parameter difference between LLaMA-3-8B-Instruct and LLaMA-3.1-70B-Instruct), achieves performance comparable to the larger model across both tasks. HyperG provides average improved accuracy of 6.22% and 15.72% on the four backbone models regarding the two tasks, respectively. Similarly, HyperG based on the Gemma-2-9B-It surpasses its 27B variant by 2.64% and 2.58% in the TFV and TQA tasks with respect to accuracy, respectively. This superiority is generalizable from the TQA task to the TFV task, and is attributed to HyperG's ability in encoding enriched structured knowledge, enabling LLMs to produce more accurate answers. Additionally, the results in Table [2](#page-5-0) further demonstrate that our HyperG enhances LLMs across parameters sizes ranging from 2B to 9B.
- Our HyperG delivers improvements in performance and training efficiency compared to other SFT methods. As Supervised Fine-Tuning (SFT) is required in our HyperG, we compare it to the other two SFT baseline methods: LoRA [\[14\]](#page-10-22) and TableLlama [\[46\]](#page-11-5). First, HyperG demonstrates significant improvements, achieving an average enhancement of 6.13% in accuracy and 15.22% in denotation accuracy [\[29\]](#page-10-31) over LoRA for the TFV and TQA tasks, respectively. While LoRA is widely recognized as an efficient tool for instruction tuning, it proves less effective when applied to smaller-scale LLMs, such as Gemma-2-2B-It, particularly for reasoning over serialized structured data. This limitation highlights the challenges of adapting LoRA to tasks requiring nuanced structural understanding. Furthermore, when compared to TableLlama [\[46\]](#page-11-5), which is fine-tuned on a benchmark involving serialized structured knowledge, HyperG provides a more efficient solution by fine-tuning on 189M additional parameters with very limited training data (see Table [1\)](#page-4-0). These observations reinforce our earlier assertion that serializationbased methods can undermine the preservation of structures, further highlighting the necessity of HyperG in enhancing LLMs to fully utilize such knowledge for improved reasoning.

#### 4.3 Order Invariance (RQ2)

In contrast to natural language, where changes in word order can modify the meaning of a sentence, rearranging rows or columns in a table does not affect its meaning. In HyperG, this invariance is handled with hyperedges, which represent rows and columns, are inherently unordered within the structure of hypergraphs. To assess how our proposed HyperG framework helps the LLM maintain the Order Invariance of structural relationships, we shuffle the rows in the test data to evaluate HyperG's robustness to order variations.

<span id="page-6-0"></span><sup>1</sup>https://huggingface.co/models

<span id="page-6-1"></span><sup>2</sup>https://github.com/vllm-project/vllm

<span id="page-7-0"></span>Figure 4: Performances of HyperG under different variances of order simulated by shuffling.

Specifically, we randomly sampled a subset of tables from the TFV testing set and performed shuffling of the rows and columns respectively within each sampled table to introduce variability and evaluate the performance of our proposed HyperG. Figure [4](#page-7-0) displays the performances of HyperG which uses LLaMA3-8B-Instruct as the backbone model, across different shuffle ratios. The x-axis represents the sampling ratio, while the y-axis indicates performance scores with respect to accuracy, precision, and F1 score. As decipted in Figure [4,](#page-7-0) HyperG framework demonstrates stable performance despite variations in row and column order. The accuracy variance of 0.0109 for row shuffling and 0.00043 for columns shuffling, respectively. This stability underscores the robustness of HyperG in maintaining structural representation integrity from the perspective of order invariance, thereby validating our previously stated rationale for employing hypergraphs.

# 4.4 Semantic Consistency and Hierarchical Dependencies (RQ3)

Beyond quantitative metrics, we also conduct qualitative evaluations to investigate whether HyperG retains semantic consistency and hierarchical dependencies of structural relationships during reasoning. In Figure [5,](#page-7-1) we randomly selected two cases and visualized the attention weights between each cell node and the hyperedges associated with the claim's content. This visualization provides insights into how HyperG prioritizes and propagates information between table elements and their relevance to the given queries/claims, specifically demonstrating its ability to maintain semantic consistency and hierarchical dependencies.

The semantic consistency in structural realtionships suggests that cells in the same column are similar in semantics. In Case 1, the claim pretains to the class of a team named "evansville triplets". HyperG first augmented each row with easy-to-understand natural language descriptions based on the row context, as shown in the bottom right of Figure [5.](#page-7-1) This augmentation enables HyperG to better interpret cells with specific missing values (e.g., "none" in the "Class" columns), leading to similar weights for these cells and their counterparts within the same column. In Case 2, the claim queries about the highest crowd participation, which requires examining the "Crowd" column to identify the largest number. Though the crowd numbers for these teams vary, the weights assigned to the column hyperedges are similar thanks to the augmented column descriptions (omitted here) and the Semantics Hypergraph Construction (SHC) in HyperG. This is more evident in the weight

<span id="page-7-1"></span>

|                   |                      | [Caption] bosse field |                     | [Augmented Caption] Overview of Evansville baseball teams at Bosse Field |               |                      |           |                                                  |                                                                                                       |     |                                               |   |   |
|-------------------|----------------------|-----------------------|---------------------|--------------------------------------------------------------------------|---------------|----------------------|-----------|--------------------------------------------------|-------------------------------------------------------------------------------------------------------|-----|-----------------------------------------------|---|---|
|                   | Team                 | Sport                 |                     | League                                                                   |               | Played               |           | Class                                            | Championships                                                                                         |     |                                               |   |   |
|                   | …                    |                       | …                   | …                                                                        |               | …                    |           |                                                  |                                                                                                       |     |                                               | … | … |
| evansville braves |                      | baseball              |                     | three-I league                                                           |               |                      | 1946-1957 | b                                                | three - i league title 1946 , 1948 , 1956 , 1957                                                      |     |                                               |   |   |
|                   | evansville white sox |                       | baseball            | southern league                                                          |               |                      | 1966-1968 | none                                             | none                                                                                                  |     |                                               |   |   |
|                   |                      |                       | evansville triplets |                                                                          | baseball      | american association |           | 1970-1984                                        |                                                                                                       | aaa | american association title 1972 , 1975 , 1979 |   |   |
|                   | evansville otters    | baseball              |                     | frontier league                                                          | 1995-present  |                      | indp      | frontier league title 2006                       |                                                                                                       |     |                                               |   |   |
|                   |                      |                       |                     | [Claim] The evansville triplet baseball team be in the aaa class.        |               |                      |           |                                                  |                                                                                                       |     |                                               |   |   |
| Team              | Sport                | League                | Played              | Class                                                                    | Championships |                      |           |                                                  | [3rd Row Description] The row corresponds to the                                                      |     |                                               |   |   |
| …                 | …                    | …                     | …                   | …                                                                        | …             |                      |           |                                                  | Evansville White Sox, a baseball team that played<br>in the Southern League from 1966 to 1968 and had |     |                                               |   |   |
| 0.21              | 0.20                 | 0.21                  | 0.20                | 0.20                                                                     | 0.21          |                      |           |                                                  | a missing class, with no championships won.                                                           |     |                                               |   |   |
| 0.24              | 0.19                 | 0.20                  | 0.20                | 0.29                                                                     | 0.23          |                      |           |                                                  | [4th Row Description] The row corresponds to the                                                      |     |                                               |   |   |
| 0.36              | 0.32                 | 0.34                  | 0.31                | 0.35                                                                     | 0.36          |                      |           |                                                  | Evansville Triplets, a baseball team that played in<br>the American Association from 1970 to 1984 and |     |                                               |   |   |
| 0.26              | 0.22                 | 0.25                  | 0.24                | 0.29                                                                     | 0.26          |                      |           | won three championships in 1972, 1975, and 1979. |                                                                                                       |     |                                               |   |   |
|                   |                      |                       |                     | cell nodes → row hyperedges                                              |               |                      |           |                                                  |                                                                                                       |     |                                               |   |   |

(a) Case 1. Information about the baseball teams at Bosse Field.

|           | [Caption] 1961 VFL season                                          |                                                                                                 |                 |      |                |      |               |  |               |               |               |  |
|-----------|--------------------------------------------------------------------|-------------------------------------------------------------------------------------------------|-----------------|------|----------------|------|---------------|--|---------------|---------------|---------------|--|
| Home Team |                                                                    | Away Team                                                                                       |                 |      | Venue          |      | Crowd         |  |               | Date          |               |  |
| Hawthorn  |                                                                    | North Melbourne<br>Glenferrie oval                                                              |                 |      | 14000          |      | 5 August 1961 |  |               |               |               |  |
| Essendon  |                                                                    | Geelong                                                                                         |                 |      | Windy hill     |      | 27500         |  |               |               | 5 August 1961 |  |
|           | Collingwood                                                        |                                                                                                 | Footscary       |      | Victoria part  |      | 16889         |  |               | 5 August 1961 |               |  |
| Carlton   |                                                                    |                                                                                                 | South Melbourne |      | Prince park    |      | 16889         |  |               | 5 August 1961 |               |  |
| Sk kilda  |                                                                    | Melbourne                                                                                       |                 |      | Junction oval  |      | 33100         |  | 5 August 1961 |               |               |  |
| Richmond  |                                                                    | Fitzroy                                                                                         |                 |      | Punt road oval |      | 15547         |  | 5 August 1961 |               |               |  |
|           |                                                                    | [Claim] during the 1961 VFL season , junction oval venue record the highest crowd participation |                 |      |                |      |               |  |               |               |               |  |
| Home      | Away                                                               | Venue                                                                                           | Crowd           | Date |                | Home | Away          |  | Venue         | Crowd         | Date          |  |
| 0.12      | 0.13                                                               | 0.14                                                                                            | 0.33            | 0.30 |                | 0.14 | 0.14          |  | 0.13          | 0.15          | 0.15          |  |
| 0.14      | 0.16                                                               | 0.16                                                                                            | 0.50            | 0.41 |                | 0.16 | 0.15          |  | 0.15          | 0.19          | 0.16          |  |
| 0.14      | 0.17                                                               | 0.26                                                                                            | 0.51            | 0.49 |                | 0.16 | 0.16          |  | 0.15          | 0.16          | 0.16          |  |
| 0.14      | 0.16                                                               | 0.25                                                                                            | 0.50            | 0.45 |                | 0.16 | 0.17          |  | 0.19          | 0.18          | 0.24          |  |
| 0.19      | 0.29                                                               | 0.33                                                                                            | 0.55            | 0.49 |                | 0.22 | 0.20          |  | 0.22          | 0.24          | 0.25          |  |
| 0.13      | 0.15                                                               | 0.20                                                                                            | 0.24            | 0.24 |                | 0.15 | 0.15          |  | 0.15          | 0.16          | 0.17          |  |
|           | cell nodes → column hyperedges<br>cell nodes → the table hyperedge |                                                                                                 |                 |      |                |      |               |  |               |               |               |  |

(b) Case 2. The results of the 1961 Victorian Football League (VFL).

Figure 5: Visualization of the weights between cell nodes and different hyperedges in two random cases.

matrix associated with the table hyperedge shown in the right bottom of [5](#page-7-1) (b). Even though the venue names are quite different, the cells in the "Venue" column share similar weights.

The Hierarchical Dependencies refers to the hierarchy across cells, columns, rows, and the whole table. As depicted in Figure [5,](#page-7-1) the attention of HyperG is primarily focused on the cells and the rows/columns related to the claim. This focus extends from cell nodes to row/colum hyperedges, and then the table hyperedges, gradually diminishing in intensity. For example, in Figure [5](#page-7-1) (b), the weights assigned to the queried cell "Junction oval", the evidence cell "33100", and the relevant column "Crowd" exceed the average weights of 0.27 and 0.16 in the weight matrices corresponding to the column hyperedges and the table hyperedge, respectively. This demonstrates how the attention mechanism spans the hierarchical structure, emphasizing specific elements within the table.

#### 4.5 Ablation Study (RQ4)

We are also curious about the contribution of each component in HyperG contributes to the enhancements of HyperG. As shown in Table [3,](#page-8-0) we successively removed the proposed prompt-attentive

<span id="page-8-0"></span>Table 3: The ablation study results of HyperG using LLaMA3- 8B-Instruct as the base model on the TFV task. Red signifies degradation in percentage.

| Methods                                         |                                           |                                           | TFV                                       |                                           |
|-------------------------------------------------|-------------------------------------------|-------------------------------------------|-------------------------------------------|-------------------------------------------|
|                                                 | %Acc.                                     | %F1                                       | %Prec.                                    | %Recall                                   |
| HyperG (Ours)                                   | 77.20 ↑0.00                               | 77.46 ↑0.00                               | 79.98 ↑0.00                               | 77.20 ↑0.00                               |
| w/o PHL<br>w/o PHL, w/ HGNN<br>w/o Inquiry Emb. | 70.96 ↓6.24<br>72.70 ↓4.50<br>72.63 ↓4.57 | 70.86 ↓6.60<br>72.54 ↓4.92<br>73.39 ↓4.07 | 71.35 ↓8.63<br>73.03 ↓6.95<br>74.22 ↓5.76 | 70.96 ↓6.24<br>72.70 ↓4.50<br>74.22 ↓2.98 |

<span id="page-8-1"></span>Figure 6: Performances of HyperG on tables of different sizes.

hypergraph learning (PHL) module, substituted the PHL module with HGNN [\[11\]](#page-10-18), and removed the LLM-based argumentation. Note that this ablation study is conducted under hyperparameters setting different from those used for the results in Table [2.](#page-5-0)

It can be observed from the experimental results in Table [3](#page-8-0) that the original framework of our proposed HyperG delivers the best performance on verifying the factual knowledge stored in structured data. Firstly, removing the PHL module and directing the semantic embeddings directly to the projector results in a 6.24% reduction in accuracy. Furthermore, to examine the role of hypergraph neural networks in enhancing LLMs' comprehension of structured knowledge, we replace our proposed PHL module with the classical HGNN [\[11\]](#page-10-18), leading to a 4.50% decrease in performance compared to HyperG, as shown in the third row of Table [3.](#page-8-0) This performance degradation highlights the effectiveness of hypergraphs in representing structured knowledge. Specifically, We attribute this decline to the inability of HGNN to adequately leverage the information encoded in hyperedges for node updates during propagation. Additionally, we explore the impact of incorporating the inquiry embedding in the PHL module. As demonstrated in the last row of Table [3,](#page-8-0) removing the inquiry embedding causes a substantial 5.76% drop in precision and a more moderate 2.98% decline in recall. This suggests that incorporating inquiry embeddings helps LLMs mitigate the bias toward over-generating positive responses, fostering more cautious reasoning by integrating the essential inquiry within prompts when processing structured data.

### 4.6 Scalability (RQ5)

Scalability is a critical concern, as large tables pose significant challenges for LLMs, which often struggle to interpret and integrate context from lengthy prompts [\[22,](#page-10-32) [44\]](#page-11-7). To evaluate the performances of HyperG on tables of varying sizes, we divided the testing tables in [\[40\]](#page-10-23) into three classes: small (#rows ≤ 5 and #columns≤ 5), medium (6≤#rows≤10 and 6≤#columns≤ 10), and large (#rows≥

10 and #columns≥ 10). We compare the performance of LLaMA3- 8B-Instruct [\[37\]](#page-10-27), Dater [\[43\]](#page-11-4), and HyperG, with LLaMA3-8B-Instruct serving as the backbone model for all.

As illustrated in Figure [6,](#page-8-1) with the table sizes increases there are generally declines in all of the models. HyperG demonstrates relatively stable performance in precision with a variance of 8.84, surpasses LLaMA3-8B-Instruct of 10.87. For small tables, HyperG surpasses Dater in precision and recall by 6.39% and 7.42%, respectively. However, Dater demonstrates superior recall performance compared to HyperG for medium and large tables. Upon careful examination and analysis of the true positive cases, we found that this is primarily due to the LLMs in Dater being inclined to generate positive answers. This is also benefits from its effective approach of decomposing queries and tables into sub- questions and sub-tables. The declines of HyperG in larger tables are primarily observed in recall. We attribute this to the limited number of hypergraph learning layers and aim to address this issue in the future through more sophisticated graph techniques.

# 5 Related Works

Large Language Models (LLMs) excel in a broad spectrum of natural language tasks but face challenges when processing structured knowledge, such as tabular data [\[48\]](#page-11-8). Prior efforts to enhance LLMs' capabilities in handling structured knowledge can be broadly categorized into two main approaches: serialization-based methods [\[13,](#page-10-3) [16,](#page-10-5) [25\]](#page-10-6) and operation-based methods [\[17,](#page-10-7) [20,](#page-10-33) [24,](#page-10-8) [39,](#page-10-9) [42\]](#page-10-10). Serialization-based methods convert structured data into a linear sequence of tokens, similar to how unstructured textual data is formatted for input into LLMs. TableLlama [\[46\]](#page-11-5), a pioneering approach to enhancing LLMs' performance on tabular data, is finetuned on the proposed TableInstruct dataset, which comprises serialized tables and task-specific instructions for several representative tabular tasks. However, when dealing with highly complex tables or graphs, inquiry-relevant knowledge may be overlooked within the excessively long serialized token sequences [\[21,](#page-10-12) [47\]](#page-11-2). The second category of methods resort to one or a series of operations such as SQL queries to help LLMs reason over structured data [\[17,](#page-10-7) [20,](#page-10-33) [24,](#page-10-8) [39,](#page-10-9) [42\]](#page-10-10). For example, Chain-of-Table [\[39\]](#page-10-9) iteratively samples operations to select specific portions of the table that are tailored to the inquiry. Dater [\[42\]](#page-10-10) transforms the sub-questions generated by CodeX [\[4\]](#page-10-34) into SQL queries, enabling step-by-step multi-hop reasoning. Although these operation-based methods effectively locate the inquiry-relevant knowledge from structured data, they struggle when the target cell or neighboring cells contain missing or incomplete information.

As messages propagate through the structures in Graph Neural Networks (GNNs), efforts have been made to integrate GNNs with LLMs to address structured knowledge more effectively [\[3,](#page-10-35) [15,](#page-10-36) [23,](#page-10-37) [32,](#page-10-38) [36\]](#page-10-39). For example, Chai et al. [\[3\]](#page-10-35) uses a transformer module to encode the structured knowledge in graphs as the prefix of inputs to the LLMs. Additionally, graphs serve as powerful tools for representing tabular data [\[5,](#page-10-40) [18\]](#page-10-41). HGT [\[18\]](#page-10-41) explicitly models tables as graphs by connecting various components within the tables to enhance LLM capabilities. Furthermore, HYTREL [\[5\]](#page-10-40) is particularly relevant to our HyperG as it also empolys hypergraphs to represent tabular data, but it overlooks incorporating the semantics of task within prompts during message propagation. Existing works, while

effective, primarily focus on utilizing LLMs rather than improving their inherent capabilities with model-agnostic modules. To the best of our knowledge, we are the first to leverage hypergraphs to enhance the capabilities of LLMs in handling structured knowledge.

#### 6 Conclusion

In this paper, we present a novel hypergraph-based generation framework, HyperG, designed to enhance the understanding and reasoning capabilities of Large Language Models (LLMs) when dealing with knowledge structurally stored. The primary objective of HyperG is to tackle the challenges arising from complex structural relationships and data sparsity, such as incomplete cell information, within structured data. By employing a novel prompt-attentive hypergraph learning (PHL) module, HyperG effectively propagates information across high-order group dependencies, capturing intricate connections within the data. Comprehensive experiments across three distinct tabular tasks consistently demonstrate the impact of HyperG on enhancing the performance of LLMs with different parameter scales. We envision HyperG as a solution for enhancing LLMs in a broader range of applications which requires nuanced understanding of structured information. Furthermore, HyperG facilitates the broader adoption of LLMs in real-world applications, where knowledge is often stored in structured formats, thereby enabling LLMs to better handle and reason over such data.

#### References

- <span id="page-10-26"></span>[1] 2024. Gemma: Open Models Based on Gemini Research and Technology. arXiv[:2403.08295](https://arxiv.org/abs/2403.08295) [cs.CL]<https://arxiv.org/abs/2403.08295>
- <span id="page-10-16"></span>[2] Song Bai, Feihu Zhang, and Philip HS Torr. 2021. Hypergraph convolution and hypergraph attention. Pattern Recognition 110 (2021), 107637.
- <span id="page-10-35"></span>[3] Ziwei Chai, Tianjie Zhang, Liang Wu, Kaiqiao Han, Xiaohai Hu, Xuanwen Huang, and Yang Yang. 2023. Graphllm: Boosting graph reasoning ability of large language model. arXiv preprint arXiv:2310.05845 (2023).
- <span id="page-10-34"></span>[4] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde De Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. 2021. Evaluating large language models trained on code. arXiv preprint arXiv:2107.03374 (2021).
- <span id="page-10-40"></span>[5] Pei Chen, Soumajyoti Sarkar, Leonard Lausen, Balasubramaniam Srinivasan, Sheng Zha, Ruihong Huang, and George Karypis. 2024. HYTREL: Hypergraphenhanced tabular data representation learning. Advances in Neural Information Processing Systems 36 (2024).
- <span id="page-10-20"></span>[6] Eli Chien, Chao Pan, Jianhao Peng, and Olgica Milenkovic. [n. d.]. You are AllSet: A Multiset Function Framework for Hypergraph Neural Networks. In International Conference on Learning Representations.
- <span id="page-10-0"></span>[7] Lingxi Cui, Huan Li, Ke Chen, Lidan Shou, and Gang Chen. 2024. Tabular Data Augmentation for Machine Learning: Progress and Prospects of Embracing Generative AI. arXiv preprint arXiv:2407.21523 (2024).
- <span id="page-10-15"></span>[8] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. 2019. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. In Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers). 4171–4186.
- <span id="page-10-17"></span>[9] Yihe Dong, Will Sawin, and Yoshua Bengio. 2020. Hnhn: Hypergraph networks with hyperedge neurons. arXiv preprint arXiv:2006.12278 (2020).
- <span id="page-10-14"></span>[10] Xi Fang, Weijie Xu, Fiona Anting Tan, Jiani Zhang, Ziqing Hu, Yanjun Jane Qi, Scott Nickleach, Diego Socolinsky, Srinivasan Sengamedu, Christos Faloutsos, et al. 2024. Large language models (LLMs) on tabular data: Prediction, generation, and understanding-a survey. (2024).
- <span id="page-10-18"></span>[11] Yifan Feng, Haoxuan You, Zizhao Zhang, Rongrong Ji, and Yue Gao. 2019. Hypergraph neural networks. In Proceedings of the AAAI conference on artificial intelligence, Vol. 33. 3558–3565.
- <span id="page-10-2"></span>[12] Sungwon Han, Jinsung Yoon, Sercan O Arik, and Tomas Pfister. [n. d.]. Large Language Models Can Automatically Engineer Features for Few-Shot Tabular Learning. In Forty-first International Conference on Machine Learning.
- <span id="page-10-3"></span>[13] Stefan Hegselmann, Alejandro Buendia, Hunter Lang, Monica Agrawal, Xiaoyi Jiang, and David Sontag. 2023. Tabllm: Few-shot classification of tabular data with large language models. In International Conference on Artificial Intelligence and Statistics. PMLR, 5549–5581.
- <span id="page-10-22"></span>[14] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. 2022. LoRA: Low-Rank Adaptation of Large Language Models. In International Conference on Learning Representations. [https:](https://openreview.net/forum?id=nZeVKeeFYf9) [//openreview.net/forum?id=nZeVKeeFYf9](https://openreview.net/forum?id=nZeVKeeFYf9)
- <span id="page-10-36"></span>[15] Xuanwen Huang, Kaiqiao Han, Yang Yang, Dezheng Bao, Quanjin Tao, Ziwei Chai, and Qi Zhu. 2024. Can GNN be Good Adapter for LLMs?. In Proceedings of the ACM Web Conference 2024 (Singapore, Singapore) (WWW '24). Association for Computing Machinery, New York, NY, USA, 893–904. [https://doi.org/10.](https://doi.org/10.1145/3589334.3645627) [1145/3589334.3645627](https://doi.org/10.1145/3589334.3645627)
- <span id="page-10-5"></span>[16] Sukriti Jaitly, Tanay Shah, Ashish Shugani, and Razik Singh Grewal. 2023. Towards Better Serialization of Tabular Data for Few-shot Classification. arXiv preprint arXiv:2312.12464 (2023).
- <span id="page-10-7"></span>[17] Jinhao Jiang, Kun Zhou, Zican Dong, Keming Ye, Xin Zhao, and Ji-Rong Wen. 2023. StructGPT: A General Framework for Large Language Model to Reason over Structured Data. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, Houda Bouamor, Juan Pino, and Kalika Bali (Eds.). Association for Computational Linguistics, Singapore, 9237–9251. [https:](https://doi.org/10.18653/v1/2023.emnlp-main.574) [//doi.org/10.18653/v1/2023.emnlp-main.574](https://doi.org/10.18653/v1/2023.emnlp-main.574)
- <span id="page-10-41"></span>[18] Rihui Jin, Yu Li, Guilin Qi, Nan Hu, Yuan-Fang Li, Jiaoyan Chen, Jianan Wang, Yongrui Chen, and Dehai Min. 2024. HGT: Leveraging Heterogeneous Graphenhanced Large Language Models for Few-shot Complex Table Understanding. arXiv preprint arXiv:2403.19723 (2024).
- <span id="page-10-4"></span>[19] Kezhi Kong, Jiani Zhang, Zhengyuan Shen, Balasubramaniam Srinivasan, Chuan Lei, Christos Faloutsos, Huzefa Rangwala, and George Karypis. [n. d.]. OpenTab: Advancing Large Language Models as Open-domain Table Reasoners. In The Twelfth International Conference on Learning Representations.
- <span id="page-10-33"></span>[20] Hongxin Li, Jingran Su, Yuntao Chen, Qing Li, and Zhaoxiang Zhang. 2023. SheetCopilot: bringing software productivity to the next level through large language models. In Proceedings of the 37th International Conference on Neural Information Processing Systems. 4952–4984.
- <span id="page-10-12"></span>[21] Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh, Acyr Locatelli, Hanchen Ye, Tianle Cai, Patrick Lewis, and Deming Chen. 2024. Snapkv: Llm knows what you are looking for before generation. arXiv preprint arXiv:2404.14469 (2024).

- <span id="page-10-32"></span>[22] Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, and Percy Liang. 2024. Lost in the Middle: How Language Models Use Long Contexts. Transactions of the Association for Computational Linguistics 12 (2024), 157–173. [https://doi.org/10.1162/tacl\\_a\\_00638](https://doi.org/10.1162/tacl_a_00638)
- <span id="page-10-37"></span>[23] Pengfei Liu, Yiming Ren, Jun Tao, and Zhixiang Ren. 2024. Git-mol: A multimodal large language model for molecular science with graph, image, and text. Computers in biology and medicine 171 (2024), 108073.
- <span id="page-10-8"></span>[24] Pan Lu, Baolin Peng, Hao Cheng, Michel Galley, Kai-Wei Chang, Ying Nian Wu, Song-Chun Zhu, and Jianfeng Gao. 2023. Chameleon: Plug-and-Play Compositional Reasoning with Large Language Models. In Thirty-seventh Conference on Neural Information Processing Systems. [https://openreview.net/forum?id=](https://openreview.net/forum?id=HtqnVSCj3q) [HtqnVSCj3q](https://openreview.net/forum?id=HtqnVSCj3q)
- <span id="page-10-6"></span>[25] Dehai Min, Nan Hu, Rihui Jin, Nuo Lin, Jiaoyan Chen, Yongrui Chen, Yu Li, Guilin Qi, Yun Li, Nijun Li, et al. 2024. Exploring the impact of table-to-text methods on augmenting llm-based question answering with domain hybrid data. arXiv preprint arXiv:2402.12869 (2024).
- <span id="page-10-28"></span>[26] OpenAI. 2023. OpenAI's GPT-3.5 Turbo. [https://platform.openai.com/docs/](https://platform.openai.com/docs/models/gpt-3-5-turbo) [models/gpt-3-5-turbo](https://platform.openai.com/docs/models/gpt-3-5-turbo) Accessed: October 6, 2024.
- <span id="page-10-29"></span>[27] OpenAI. 2024. GPT-4o mini: advancing cost-efficient intelligence. [https://openai.](https://openai.com/index/gpt-4o-mini-advancing-cost-efficient-intelligence) [com/index/gpt-4o-mini-advancing-cost-efficient-intelligence](https://openai.com/index/gpt-4o-mini-advancing-cost-efficient-intelligence)
- <span id="page-10-24"></span>[28] Panupong Pasupat and Percy Liang. 2015. Compositional semantic parsing on semi-structured tables. arXiv preprint arXiv:1508.00305 (2015).
- <span id="page-10-31"></span>[29] Panupong Pasupat and Percy Liang. 2015. Compositional Semantic Parsing on Semi-Structured Tables. In Proceedings of the 53rd Annual Meeting of the Association for Computational Linguistics and the 7th International Joint Conference on Natural Language Processing (Volume 1: Long Papers), Chengqing Zong and Michael Strube (Eds.). Association for Computational Linguistics, Beijing, China, 1470–1480.<https://doi.org/10.3115/v1/P15-1142>
- <span id="page-10-30"></span>[30] Pouya Pezeshkpour and Estevam Hruschka. 2024. Large Language Models Sensitivity to The Order of Options in Multiple-Choice Questions. In Findings of the Association for Computational Linguistics: NAACL 2024, Kevin Duh, Helena Gomez, and Steven Bethard (Eds.). Association for Computational Linguistics, Mexico City, Mexico, 2006–2017.<https://doi.org/10.18653/v1/2024.findings-naacl.130>
- <span id="page-10-25"></span>[31] Nitarshan Rajkumar, Raymond Li, and Dzmitry Bahdanau. 2022. Evaluating the text-to-sql capabilities of large language models. arXiv preprint arXiv:2204.00498 (2022).
- <span id="page-10-38"></span>[32] Xubin Ren, Jiabin Tang, Dawei Yin, Nitesh Chawla, and Chao Huang. 2024. A survey of large language models for graphs. In Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining. 6616–6626.
- <span id="page-10-11"></span>[33] Yutong Shao and Ndapandula Nakashole. 2024. On Linearizing Structured Data in Encoder-Decoder Language Models: Insights from Text-to-SQL. In Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers). 131–156.
- <span id="page-10-13"></span>[34] Ananya Singha, José Cambronero, Sumit Gulwani, Vu Le, and Chris Parnin. [n. d.]. Tabular Representation, Noisy Operators, and Impacts on Table Structure Understanding Tasks in LLMs. In NeurIPS 2023 Second Table Representation Learning Workshop.
- <span id="page-10-1"></span>[35] Xiaoyu Tan, Haoyu Wang, Xihe Qiu, Yuan Cheng, Yinghui Xu, Wei Chu, and Yuan Qi. 2024. Struct-X: Enhancing Large Language Models Reasoning with Structured Data. arXiv preprint arXiv:2407.12522 (2024).
- <span id="page-10-39"></span>[36] Yijun Tian, Huan Song, Zichen Wang, Haozhu Wang, Ziqing Hu, Fang Wang, Nitesh V Chawla, and Panpan Xu. 2024. Graph neural prompting with large language models. In Proceedings of the AAAI Conference on Artificial Intelligence, Vol. 38. 19080–19088.
- <span id="page-10-27"></span>[37] Hugo Touvron et al. 2024. The Llama 3 Herd of Models. arXiv[:2407.21783](https://arxiv.org/abs/2407.21783) [cs.CL] <https://arxiv.org/abs/2407.21783>
- <span id="page-10-21"></span>[38] A Vaswani. 2017. Attention is all you need. Advances in Neural Information Processing Systems (2017).
- <span id="page-10-9"></span>[39] Zilong Wang, Hao Zhang, Chun-Liang Li, Julian Martin Eisenschlos, Vincent Perot, Zifeng Wang, Lesly Miculicich, Yasuhisa Fujii, Jingbo Shang, Chen-Yu Lee, and Tomas Pfister. 2024. Chain-of-Table: Evolving Tables in the Reasoning Chain for Table Understanding. In The Twelfth International Conference on Learning Representations.<https://openreview.net/forum?id=4L0xnS4GQM>
- <span id="page-10-23"></span>[40] et al. Wenhu Chen. 2020. TabFact : A Large-scale Dataset for Table-based Fact Verification. In International Conference on Learning Representations (ICLR). Addis Ababa, Ethiopia.
- <span id="page-10-19"></span>[41] Naganand Yadati, Madhav Nimishakavi, Prateek Yadav, Vikram Nitin, Anand Louis, and Partha Talukdar. 2019. Hypergcn: A new method for training graph convolutional networks on hypergraphs. Advances in neural information processing systems 32 (2019).
- <span id="page-10-10"></span>[42] Yunhu Ye, Binyuan Hui, Min Yang, Binhua Li, Fei Huang, and Yongbin Li. 2023. Large Language Models are Versatile Decomposers: Decomposing Evidence and Questions for Table-based Reasoning. In Proceedings of the 46th International ACM SIGIR Conference on Research and Development in Information Retrieval (Taipei, Taiwan) (SIGIR '23). Association for Computing Machinery, New York, NY, USA, 174–184.<https://doi.org/10.1145/3539618.3591708>

- <span id="page-11-4"></span><span id="page-11-0"></span>[43] Yunhu Ye, Binyuan Hui, Min Yang, Binhua Li, Fei Huang, and Yongbin Li. 2023. Large Language Models are Versatile Decomposers: Decomposing Evidence and Questions for Table-based Reasoning. In Proceedings of the 46th International ACM SIGIR Conference on Research and Development in Information Retrieval (Taipei, Taiwan) (SIGIR '23). Association for Computing Machinery, New York, NY, USA, 174–184.<https://doi.org/10.1145/3539618.3591708>
- <span id="page-11-7"></span>[44] Yunhu Ye, Binyuan Hui, Min Yang, Binhua Li, Fei Huang, and Yongbin Li. 2023. Large Language Models are Versatile Decomposers: Decomposing Evidence and Questions for Table-based Reasoning. In Proceedings of the 46th International ACM SIGIR Conference on Research and Development in Information Retrieval (Taipei, Taiwan) (SIGIR '23). Association for Computing Machinery, New York, NY, USA, 174–184.<https://doi.org/10.1145/3539618.3591708>
- <span id="page-11-3"></span>[45] Pengcheng Yin, Graham Neubig, Wen-tau Yih, and Sebastian Riedel. 2020. TaBERT: Pretraining for Joint Understanding of Textual and Tabular Data. In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics. 8413–8426.
- <span id="page-11-5"></span>[46] Tianshu Zhang, Xiang Yue, Yifei Li, and Huan Sun. 2024. TableLlama: Towards Open Large Generalist Models for Tables. In Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers). 6024–6044.

- <span id="page-11-2"></span>[47] Zhenyu Zhang, Ying Sheng, Tianyi Zhou, Tianlong Chen, Lianmin Zheng, Ruisi Cai, Zhao Song, Yuandong Tian, Christopher Re, Clark Barrett, Zhangyang Wang, and Beidi Chen. 2023. H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models. In Thirty-seventh Conference on Neural Information Processing Systems.<https://openreview.net/forum?id=RkRrPp7GKO>
- <span id="page-11-8"></span>[48] Yilun Zhao, Haowei Zhang, Shengyun Si, Linyong Nan, Xiangru Tang, and Arman Cohan. 2023. Investigating Table-to-Text Generation Capabilities of Large Language Models in Real-World Information Seeking Scenarios. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing: Industry Track, Mingxuan Wang and Imed Zitouni (Eds.). Association for Computational Linguistics, Singapore, 160–175. [https://doi.org/10.18653/v1/2023.emnlp](https://doi.org/10.18653/v1/2023.emnlp-industry.17)[industry.17](https://doi.org/10.18653/v1/2023.emnlp-industry.17)
- <span id="page-11-6"></span>[49] Chujie Zheng, Hao Zhou, Fandong Meng, Jie Zhou, and Minlie Huang. 2024. Large Language Models Are Not Robust Multiple Choice Selectors. In The Twelfth International Conference on Learning Representations. [https://openreview.net/](https://openreview.net/forum?id=shr9PXz7T0) [forum?id=shr9PXz7T0](https://openreview.net/forum?id=shr9PXz7T0)
- <span id="page-11-1"></span>[50] Max Zhu, Siniša Stanivuk, Andrija Petrovic, Mladen Nikolic, and Pietro Lio. [n. d.]. Incorporating LLM Priors into Tabular Learners. In NeurIPS 2023 Second Table Representation Learning Workshop.

Received 20 February 2007; revised 12 March 2009; accepted 5 June 2009