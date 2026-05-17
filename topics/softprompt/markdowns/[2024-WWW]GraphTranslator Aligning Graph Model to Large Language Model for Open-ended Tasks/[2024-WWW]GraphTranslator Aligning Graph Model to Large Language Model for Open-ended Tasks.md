# GraphTranslator: Aligning Graph Model to Large Language Model for Open-ended Tasks

Mengmei Zhang<sup>∗</sup> Alibaba Group Holding Limited China Telecom Bestpay China zhangmengmei@bestpay.com.cn

Shen Fan Alibaba Group Holding Limited China fanshen.fs@alibaba-inc.com

Hong Liu Alibaba Group Holding Limited China 229795716@qq.com

Mingwei Sun Alibaba Group Holding Limited China sunmingwei.smw@alibaba-inc.com

Yanhu Mo Alibaba Group Holding Limited China moyanhu.myh@alibaba-inc.com

> Cheng Yang† Peng Cheng Laboratory China albertyang33@gmail.com

Peng Wang Alibaba Group Holding Limited China paulwong.wp@alibaba-inc.com

Xiaoxiao Xu Alibaba Group Holding Limited China xiaoxiao.xuxx@alibaba-inc.com

Chuan Shi† Peng Cheng Laboratory China chuanshi1978@gmail.com

#### ABSTRACT

Large language models (LLMs) like ChatGPT, exhibit powerful zero-shot and instruction-following capabilities, have catalyzed a revolutionary transformation across diverse fields, especially for open-ended tasks. While the idea is less explored in the graph domain, despite the availability of numerous powerful graph models (GMs), they are restricted to tasks in a pre-defined form. Although several methods applying LLMs to graphs have been proposed, they fail to simultaneously handle the pre-defined and openended tasks, with LLM as a node feature enhancer or as a standalone predictor. To break this dilemma, we propose to bridge the pretrained GM and LLM by a Translator, named GraphTranslator, aiming to leverage GM to handle the pre-defined tasks effectively and utilize the extended interface of LLMs to offer various open-ended tasks for GM. To train such Translator, we propose a Producer capable of constructing the graph-text alignment data along node information, neighbor information and model information. By translating node representation into tokens, Graph-Translator empowers an LLM to make predictions based on language instructions, providing a unified perspective for both predefined and open-ended tasks. Extensive results demonstrate the effectiveness of our proposed GraphTranslator on zero-shot node classification. The graph question answering experiments reveal

Permission to make digital or hard copies of all or part of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for components of this work owned by others than the author(s) must be honored. Abstracting with credit is permitted. To copy otherwise, or republish, to post on servers or to redistribute to lists, requires prior specific permission and/or a fee. Request permissions from permissions@acm.org.

WWW '24, May 13–17, 2024, Singapore, Singapore

© 2024 Copyright held by the owner/author(s). Publication rights licensed to ACM. ACM ISBN 979-8-4007-0171-9/24/05. . . \$15.00 <https://doi.org/10.1145/3589334.3645682>

our GraphTranslator potential across a broad spectrum of openended tasks through language instructions. Our code is available at: [https://github.com/alibaba/GraphTranslator.](https://github.com/alibaba/GraphTranslator)

## CCS CONCEPTS

- Computing methodologies → Natural language generation;
- Information systems → Wrappers (data mining).

### KEYWORDS

Large Language Model, Graph Neural Network

#### ACM Reference Format:

Mengmei Zhang, Mingwei Sun, Peng Wang, Shen Fan, Yanhu Mo, Xiaoxiao Xu, Hong Liu, Cheng Yang†, and Chuan Shi†. 2024. GraphTranslator: Aligning Graph Model to Large Language Model for Open-ended Tasks. In Proceedings of the ACM Web Conference 2024 (WWW '24), May 13–17, 2024, Singapore, Singapore. ACM, New York, NY, USA, [12](#page-11-0) pages. <https://doi.org/10.1145/3589334.3645682>

#### 1 INTRODUCTION

Graph is commonly used to model many real-world relationships, such as social networks [\[22,](#page-8-0) [28\]](#page-8-1), citation networks [\[14\]](#page-8-2) and the e-commerce networks [\[41\]](#page-8-3). In recent years, graph models (GMs), such as graph neural networks (GNNs) [\[8,](#page-8-4) [14\]](#page-8-2), which combine node feature information with the graph structure using neural networks, have achieved state-of-the-art performance on a wide range of realworld applications. Despite great success, GMs are restricted to tasks within pre-defined format (e.g., node classification). They only identify pre-defined classes that are present in training phase, which inevitably makes it challenging for GMs to generalize to unseen categories and concepts.

Recently, the emergence of large language models (LLMs) like ChatGPT [1](#page-0-0) has brought about a paradigm shift in natural language processing (NLP) research, showcasing their impressive emergent

<sup>∗</sup>Work done during internship in Alibaba.

<sup>†</sup>Corresponding authors.

<span id="page-0-0"></span><sup>1</sup>https://openai.com/blog/chatgpt

<span id="page-1-0"></span>

- **(a) Existing works versus our work**
- **(b) Pre-defined and open-ended tasks in our work**

Figure 1: Intuitive illustration of our GraphTranslator (a) Comparisons of GraphTranslator with popular paradigms of applying LLMs to graphs. Unlike using LLM as enhancer or sole predictor, GraphTranslator bridges LLM and GM, handling both pre-defined and open-ended tasks. (b) Demonstrations of tasks in GraphTranslator, where GM is leveraged for pre-defined tasks, and the LLM is extended as the interface of GM for open-ended tasks.

abilities [\[30\]](#page-8-5) for flexible open-ended tasks based on natural language instructions. Such development of LLMs also has revolutionized research of diverse modality [\[15,](#page-8-6) [16,](#page-8-7) [32\]](#page-8-8). Taking image as an example, LLMs largely facilitates the visual-centric open-ended tasks, such as instructed image-to-text generation and visual question answering tasks, transforming how we interpret and interact with visual information.

Similarly, for graphs, beyond the foundational pre-defined tasks, there is a strong need for empowering the open-ended tasks. Especially for the text-attributed graphs, which are commonly used in social media and e-commercial, supporting tasks that can be customized by users with text instructions and yield interpretable responses, will greatly enhance the user experience and expand the business scope. To this end, several works have applied LLMs for graph recently, which can be categorized into two classes [\[2\]](#page-8-9) as showed in Figure [1](#page-1-0) (a)-1 and (a)-2: first, leveraging LLMs to enhance nodes' text attributes with their massive knowledge and then generating predictions through GMs [\[2,](#page-8-9) [3,](#page-8-10) [5,](#page-8-11) [10,](#page-8-12) [33\]](#page-8-13); second, regarding node as token or text then employing LLM as standalone predictor [\[2,](#page-8-9) [7,](#page-8-14) [27,](#page-8-15) [35\]](#page-8-16). However, when it comes to practical industrial scenarios, there is a dilemma: The former methods, using LLM as the enhancer of GM predictor, can produce accurate prediction on pre-defined tasks, but fails to process open-ended tasks and lacks interactivity and explainability. The latter methods, employing a LLM as sole predictor, can handle the open-ended tasks while may bring the hallucinations [\[37\]](#page-8-17) and high cost of LLMs, which is unbearable for pre-defined tasks. It naturally raises a question: Can we build a model that can solve both pre-defined and open-ended tasks?

To answer this question, we propose to align the pre-trained GM to LLM, where GM focuses on the pre-defined tasks, and LLM serves as an interface of GM for open-ended tasks. However, it is non-trivial to align GM to LLM for facing two challenges: (1) There exists a significant modality gap between the pre-trained GM and LLM, due to their differences in data format and processing mechanisms. LLMs only operate on sequences of tokens representing natural language text, and they are trained to understand and generate human-readable text. While graph models process structured graph data and output node embeddings. These embeddings capture the structure and features of graph but are not inherently interpretable as natural language. (2) There lacks alignment data for bridging GM and LLM. Without natural alignment data, it's difficult to train models to understand and translate between the two modalities (node embeddings and textual tokens) effectively. Directly converting may result in loss of information or introducing noise. Ideally, for seamless alignment, there should be a dataset with pairs of node embeddings and corresponding textual descriptions, allowing the model to learn the intricate alignment between GM and LLM.

In this paper, to address above challenges, we propose a novel framework called GraphTranslator to align the pre-trained GM to LLM, solving both pre-defined and open-ended tasks. Specifically, for the challenge of modality gap, GraphTranslator introduces a Translator module which converts node embedding into token embedding space. To achieve this, the Translator module learns a set of graph queries to extract the language information of node embeddings, then performs generative learning for adapting to LLM. For the second challenge of lacking alignment data, we introduce a Producer that capable of constructing (node embedding, textual description) pairs through the powerful generation ability of LLMs. To seamlessly textualize the information encoded in node embeddings, we generate the description step by step, including briefing node's attribute, summarizing neighbor attribute, then reasoning their commonality. After training on the alignment data, as presented in Figure [1](#page-1-0) (b), a frozen LLM, equipped with Translator, can handle various open-ended tasks based on the node embedding and instructions. In conclusion, in our GraphTranslator , pre-defined tasks can be tackled efficiently by the customized GM, while LLMs further provide GM with interactivity and interpretability.

We highlight our contributions as follows:

- We propose a novel model GraphTranslator that aligns graph model to large language model, providing a unified perspective for both pre-defined and open-ended tasks.
- GraphTranslator introduces a Translator module to bridge the modality gap, by converting node embeddings learned by GM to a set of tokens. For further training, a Producer module is designed to generate the alignment data, through seamlessly textualizing the information encoded in node embeddings.
- The experimental results on real-world datasets demonstrate the effectiveness of GraphTranslator on zero-shot node classification. The graph question answering experiments reveal the noteworthy potential of GraphTranslator when applied to tasks predicated upon language instructions.

<span id="page-2-0"></span>Figure 2: The overall framework of our GraphTranslator, which aligns GM to LLM by Translator for open-ended tasks. We train the lightweight Translator module following a two-stage paradigm, with the alignment data generated by our Producer.

## 2 METHODOLOGY

In this section, we first present the notations and problem settings used in our model named GraphTranslator, then introduce the architecture of GraphTranslator along with the training strategies.

## 2.1 Notations and Problem Settings

Text-Attributed Graphs We mainly focus on the ubiquitous text-attributed graphs (TAGs), where nodes represent textual entities such as documents or sentences, and edges denote the relationships between them [\[10\]](#page-8-12). The representation learning on TAGs has attracted attention for past years and is applied to broad applications, ranging from text classification [\[11\]](#page-8-18) to fake news detection [\[18\]](#page-8-19). Formally, we define a TAG as G = V, , { }∈V , where V is a set of nodes, and ∈ {0, 1} <sup>×</sup> is the adjacency matrix of graph. For each node , it is associated with a sequential text feature, denoted as . Here we use a subset of nodes for training GraphTranslator, denoted as V ⊂ V.

Pre-defined Tasks In the current landscape of the graph domain, numerous graph models are mainly designed and trained for pre-defined tasks, which refer to tasks that are explicitly defined and specified in advance. These tasks typically have well-defined input and output specifications, along with clear evaluation metrics. When training graph models, researchers or engineers will define these tasks in advance and provide datasets associated with them to train the models. This allows models to focus on solving specific problems and achieve high performance on these tasks, such as node/graph classification[\[34\]](#page-8-20), link prediction[\[36,](#page-8-21) [39\]](#page-8-22), node clustering, etc. On the one hand, these well-formalized tasks provide a

benchmark for model evaluation, on the other hand, these tasks often serve as the core function of real-world graph systems, requiring high levels of efficiency and precision, such as daily update in e-commerce system.

Open-ended Tasks On the contrary, open-ended tasks offer greater flexibility, characterized by the absence of explicit task specifications or evaluation criteria. Models designed for open-ended tasks often depend on autonomous learning and creative problemsolving approaches. In real-world scenarios, new tasks often emerge with evolving business requirements, such as classifying new labels or tasks driven entirely by human instructions. The computer vision community has also adopted the language instruction paradigm for tasks like image-to-text generation [\[15,](#page-8-6) [16\]](#page-8-7). However, current graph models are constrained by predefined tasks and fail to adopt to open-ended task customization guided by language instructions like LLMs.

#### 2.2 Overall Architecture

The primary goal of our GraphTranslator is to align graph models to LLMs, to leverage the emergent capabilities of LLMs for open-ended tasks. Specifically, GraphTranslator consists of four components: (1) Frozen graph model (GM), is pre-trained on a large-scale graph, such as e-commerce graphs with billions of nodes, yielding embeddings for all nodes that encoding the graph's information for downstream tasks. We use the pre-trained GraphSAGE model as an example in this work. (2) Frozen LLM, is trained on broad text corpus, showcasing emergent abilities when the number of parameters reach a certain scale. We employ the pre-trained ChatGLM2-6B for demonstration. (3) Producer, is designed to construct the alignment

data for training the Translator module, i.e., (node embedding, textual description) pairs. (4) Translator module, is designed to project the GM learned node embeddings into LLM space, eliminating the modality gap between GM and LLM.

Figure [2](#page-2-0) illustrates the pipeline of our GraphTranslator. With the node embedding from pretrained graph model, the Producer first textualizes target node, neighbors and their commonality, for constructing alignment pairs. In first-stage training, the Translator is trained with the (node embedding, text description) pairs for alignment. In order to facilitate the node embedding to follow instructions better, we bridge the Translator with LLM, then finetuning the Translator with the pairs. To the end, this framework can be generalized to unseen node representation in inference phase, solving open-ended tasks by conversation.

#### 2.3 Frozen Graph Model

The representation learning of TAGs has been extensively studied. Given a TAG G = V, , { }∈V , the typical graph neural networks (GNNs) [\[8,](#page-8-4) [14,](#page-8-2) [26\]](#page-8-23) is denoted as (,), where is set of learnable parameters, is the node features processed by shallow methods such as bag-of-words (BoW) [\[9\]](#page-8-24) or skip-gram [\[20\]](#page-8-25). Taking the GraphSAGE [\[8\]](#page-8-4) as an example, typically, GraphSAGE samples a fixed-size neighbors N () around target node , then concatenates the node's previous layer embedding −1 with the aggregated neighborhood vectors { −1 , ∀ ∈ N ()} by:

$$\boldsymbol{h}_{v}^{k} = \sigma(\boldsymbol{W}^{k} \cdot \text{CONCAT}(\boldsymbol{h}_{v}^{k-1} \cup \text{AGGREGATE}_{k} \{\boldsymbol{h}_{u}^{k-1}, \forall u \in \mathcal{N}(v)\}). \tag{1}$$

Finally, the pre-trained GM <sup>∗</sup> encodes the local graph information of and yields node embedding = <sup>∗</sup> (,) .

#### 2.4 Frozen Large Language Model

LLMs are trained on extensive text corpora, acquiring a substantial amount of knowledge. It's worth noting that LLMs reveal their capabilities only when they reach a certain parameter scale [\[30\]](#page-8-5). To prevent the potential issues of catastrophic forgetting and the unbearable training costs associated with handling a large number of parameters, here we keep the LLM parameters fixed. Specifically, we employ ChatGLM2-6B, which is open-source bilingual (Chinese-English) language model. ChatGLM2-6B employs a specific type of autoregressive blank infilling task, which aligns with the typical design philosophy of most pretraining tasks. This approach involves a "disrupt and reconstruct" strategy, wherein portions of the original text are masked (disrupted) and subsequently predicted (reconstructed). After extensive training on large-scale corpora, these LLMs acquire the ability to retain a considerable amount of knowledge and provide reasonable answers to human queries.

## 2.5 Producer Module

To align GM and LLM, we construct the alignment data <sup>=</sup> {(, )} =1 where outline the information encoded within node embedding for each node ∈ V . This process is not only related to graph data but also intertwined with the design of the GMs, so we employ LLM to construct high-quality description text with Chain-of-Thought (CoT). Taking GraphSAGE as an example, we have devised a pipeline that guides LLM in constructing descriptive

information along three key dimensions:

- Node Information: Generally, node attributes, such as text or numerical data, are considered as the features for each node. In GMs, these attributes are often transformed into node features, which is achieved by Bag-of-Word or word embeddings models. Therefore, the Producer uses LLM to summarize and analyze the attributes of each node in the training set, yielding node description, denoted as .
- Neighbor Information: GraphSAGE also consider neighboring information. GraphSAGE randomly samples a subset of neighboring nodes N () and aggregate their representations, yielding the neighbor embedding. Node and neighbor information are further fused through weighted summation or concatenation. So our Producer employs LLM to summarize the attributes of the sampled neighbors N (), resulting in the neighbor information description, denoted as N () .
- Model Information: Given that most GNNs tend to uncover similarities between nodes and their neighbors for smoothing purposes, we instruct LLM to summarize the shared information. Therefore, the Producer further utilizes LLM to infer the commonalities between node and its neighbors N () based on and N () , resulting in commonality information denoted as .

Through this carefully designed pipeline, we guide LLM step by step to construct high-quality embedding description text for each node ∈ V , by concatenating node self information, neighbor information, and the model bias, termed = { , N () , }.

### 2.6 Translator Module

,

There exists modality gap between the trained GMs and LLMs, so LLMs fail to interpret node representations. Namely, the sizes of the node embedding and the input token of LLM are different, and they have different feature space. To resolve this discrepancy, inspired by [\[15\]](#page-8-6), we introduce the Translator module, which aims to align GM and LLM by converting the learned node embedding into token representations. A naive solution is applying a simple trainable projection matrix can convert into language embedding tokens, aligning their dimensionality with that of the word embedding space within the language model. While the simple transformation is hard to extract and translate the complex information contained within node representations to natural language, and may struggle to generalize to unseen nodes.

In our Translator module, for a pair (, ) in alignment data, we utilize two encoders, denoted as (·) and (·), to extract their language features for alignment. For textual description , we leverage the text encoder ( ) (e.g., BERT [\[4\]](#page-8-26)) to extract the language features = ( ), where (·) contains 12 layers of Transformer blocks. For node embedding , we also adopt a transformer-based network (·) with learnable token embeddings as input, termed query tokens = =1 , and output features = {, } =1 and = (, ), extracting the information of that is most related to . To achieve this, as inspired by [\[15\]](#page-8-6), the query tokens are designed to interact with each another using self-attention layers, interface with node embedding through cross-attention layers, and communicate with description by sharing the selfattention layers between and .

## 2.7 Model Training

Inspired by [\[15\]](#page-8-6), we train the lightweight Translator module following a two-stage training paradigm, bridging the gap between graph and LLMs step by step. In the first stage, we train the Translator module for extracting from the node embedding most relevant to . In the second stage, we perform the generative learning by connecting the output of the Translator to the frozen LLM. We continue to training the Translator such that its output can be understood by LLM.

Stage 1: Training the Translator for GM-text alignment.

In training, we keep the pretrained node representations frozen and only train Translator module. We jointly optimize three objectives to align and ˜ , which is the [CLS] token embedding of . First, the contrastive objective aligns and ˜ by maximizing their mutual information. We first compute the pairwise similarity between ˜ and each token in , and select the highest one as the similarity score, then contrast the similarity of a positive pair against those of negative pairs. Second, the generative objective aims to train the Translator module for generating text based on the given embedding . The essential information of given is extracted by query tokens = { } =1 in , then is seamlessly relayed to text tokens in through the shared self-attention layers. Now we replace the [CLS] token with [DEC] token for the generation task. By optimizing the cross entropy loss between the generated text and the actual description , the is forced to capture more details in related to the . Third, the matching objective aims to learn the fine-grained alignment. We concatenate each token , ∈ ( ∈ [1 · · · ]) with the [CLS] token ˜ of , then feed them into a binary classifier and compute the matching score by averaging the logits across all queries. More details can be found in [\[15\]](#page-8-6).

Stage 2: Training the Translator for GM-LLM alignment.

We use a linear layer to project the output of Translator module, i.e., token embeddings , into the same dimension with the word embedding of LLM. And the projected embeddings, which can be regarded as a soft prompt, are concatenated with human instructions as the input of LLM. Then we perform generative learning to tune the parameters of Translator with alignment data. In this way, the node embedding can be aligned with the pre-trained LLM word embedding.

## 3 EXPERIMENT

#### 3.1 Experimental Setting

- 3.1.1 Dataset. We conducted experiments of the proposed Graph-Translator on real-world datasets, including the industrial dataset Taobao and the widely used benchmark dataset ArXiv:
- Taobao dataset is a subset extracted from the Taobao e-commerce platform. It consists of 980,000 nodes representing unique Taobao users. The associated attributes include user behaviors like purchases, searches, browsing, favorites, and cart additions. The extracted graph includes 1,790,000 edges, indicating social connections between users.
- ArXiv dataset is a graph constructed by a collection of ArXiv research papers with 169,343 nodes and 1,166,243 edges. Each node represents an individual research paper with textual attributes including the paper's title and abstract, and the edges reflect the

paper citation relationship. For training the graph model, we divide nodes into 90,941 training nodes and 29,799 validation nodes following [\[12\]](#page-8-27). In consideration of LLM's inference speed, our test set contains 4,000 data points for 40 computer science categories, chosen proportionally based on the labels in the public split.

- 3.1.2 Baselines. We compare our model with several pre-trained transformer-based language models. In the zero-shot scenario, we calculate the similarity between node description and the labeled text with a prompt, and predict the most similar class.
- BERT [\[4\]](#page-8-26) and BERT<sup>∗</sup> : BERT is a pre-trained transformer leveraging masked language modeling for bidirectional context representation from unlabeled text. BERT<sup>∗</sup> further refines this by fine-tuning on given datasets, improving adaptability and knowledge for downstream tasks.
- RoBERTa [\[17\]](#page-8-28) and RoBERTa<sup>∗</sup> : RoBERTa is a variant of the BERT model which incorporates additional training techniques and data augmentation strategies to improve the model's performance further. Similar to BERT<sup>∗</sup> , we finetune RoBERTa to obtain RoBERTa<sup>∗</sup> . To further examine the effectiveness of our GraphTranslator , we compare with the methods only using text to query LLM:
- LLM+ : It directly appends the original attribute description to instruction, serving as input for ChatGLM2-6B.
- LLM++N () : It simply merges the vanilla text attribute of node and neighbors to instruction to serve as input for ChatGLM2-6B.

#### 3.1.3 Model Details.

Graph Model. In Taobao dataset, we utilize GraphSAGE [\[8\]](#page-8-4) to generate node embeddings. The GraphSAGE model employs a 2 layer aggregation and samples 10 neighbors for each layer. The dimensions of the intermediate layer isset to 768. For the ArXiv dataset, we configure the intermediate dimension as 1024, while maintaining the remaining settings identical to the Taobao dataset. Large Language Model. The LLM model employed in this research is ChatGLM2-6B, which possesses a total parameter size of approximately 6 billion. The model is composed of 28 Transformer blocks, each with a hidden size of 4096 and 32 attention heads. Additionally, the feed-forward network incorporates an intermediate layer dimension of 13,696. The vocabulary size is set at 65,024, while the maximum sequence length is capped at 32,768.

Translator. The Translator module is implemented based on a BERT model, BERT-base-Chinese for the Taobao dataset and BERTbase-English for the ArXiv dataset. It includes 12 layers of Transformer blocks, with alternate layers conducting cross-attention between node embeddings and query tokens, which includes 32 tokens with the dimension of 768. The attention head's number is set to 12. The maximum sequence length is set at 512, with a vocabulary size of 21,128 for the Taobao dataset and 30,522 for the ArXiv dataset. The final output of the Translator contains 32 embeddings with the dimension of 768.

3.1.4 Experiment Environment. All experiments are conducted on a Linux server with four GPU (Tesla V100, Memory 32G) and CPU (Intel(R) Xeon(R) Platinum 8163 CPU @ 2.50GHz),and its operating system is Ubuntu 20.04. We implement the proposed GraphTranslator with deep learning library PyTorch and PyTorch Geometric. The Python and PyTorch versions are 3.8 and 1.12, respectively.

<span id="page-5-0"></span>

| Dataset                   | Metric            | BERT   | RoBERTa | BERT∗  | RoBERTa∗ | LLM+𝑠𝑣 | LLM+𝑠𝑣+𝑠N (𝑣) | GraphTranslator |
|---------------------------|-------------------|--------|---------|--------|----------|--------|---------------|-----------------|
|                           | Legality Rate (%) | 100.00 | 100.00  | 100.00 | 100.00   | 50.10  | 55.57         | 58.80           |
| Taobao                    | Accuracy (%)      | 34.73  | 33.10   | 32.97  | 34.53    | 33.46  | 34.59         | 35.33           |
| (Lifestage)               | Recall (%)        | 34.73  | 33.10   | 32.97  | 34.53    | 33.46  | 34.59         | 35.33           |
|                           | Macro-F1 (%)      | 27.17  | 24.56   | 25.06  | 25.73    | 31.63  | 32.60         | 32.62           |
|                           | Legality Rate (%) | 100.00 | 100.00  | 100.00 | 100.00   | 31.20  | 45.43         | 98.97           |
| Taobao<br>(Cat Owner)     | Accuracy (%)      | 51.13  | 50.87   | 49.03  | 48.77    | 51.92  | 58.55         | 50.99           |
|                           | Recall (%)        | 87.40  | 60.40   | 63.27  | 11.73    | 12.82  | 45.56         | 95.69           |
|                           | Macro-F1 (%)      | 43.73  | 50.42   | 47.98  | 40.62    | 21.05  | 52.96         | 66.14           |
| Taobao<br>(Vehicle Owner) | Legality Rate (%) | 100.00 | 100.00  | 100.00 | 100.00   | 63.97  | 86.17         | 94.60           |
|                           | Accuracy (%)      | 47.53  | 47.93   | 47.37  | 48.73    | 46.74  | 49.09         | 49.40           |
|                           | Recall (%)        | 59.00  | 54.73   | 51.53  | 64.60    | 63.01  | 61.29         | 83.27           |
|                           | Macro-F1 (%)      | 46.83  | 47.69   | 47.28  | 47.41    | 54.62  | 55.15         | 61.87           |
|                           | Legality Rate(%)  | 100.00 | 100.00  | 100.00 | 100.00   | 99.15  | 99.40         | 97.8            |
|                           | Top-1 Acc (%)     | 1.63   | 3.55    | 14.53  | 6.95     | 14.07  | 17.90         | 28.48           |
| ArXiv                     | Top-3 Acc (%)     | 7.63   | 11.98   | 29.60  | 16.53    | 26.98  | 28.43         | 37.62           |

Table 1: Results on zero-shot node classification.

<span id="page-5-1"></span>Figure 3: Quantitative analysis of graph question answering. The order of response quality ranking is as follows: A > B > C > D.

#### 3.2 Zero-shot Node Classification

Zero-shot classification, as an emergent capability of LLMs, allows the model to predict the class that has not been seen during the training phase. Our GraphTranslator , aligned to LLMs, is expected to classify the nodes to unseen classes. We conduct zero-shot node classification on four tasks as follows: (1) Taobao Lifestage prediction aims to reason the life stage of user to three categories [Single, Married, Parented]. (2) Taobao Cat Owner prediction is to infer whether the user has cat. (3) Taobao Vehicle Owner prediction is to

<span id="page-6-0"></span>Figure 4: A case of graph question answering on Taobao Dataset.

infer whether the user has vehicle. (4) Arixv CS sub-catgories prediction is to determine the paper's category from 40 sub-categories.

The effectiveness is evaluated by utilizing several metrics: (1) Legality Rate, follow [\[40\]](#page-8-29), we use legality rate to measure the ratio that model produces valid answers. (2) Accuracy stands for the percentage of the correct predictions over total predicted samples. (3) Recall is calculated as the positive class recall rate in the 2 class task and macro-recall rate in the muli-class task. (4) F1-score is defined as the harmonic mean of precision and recall. The higher F1-score and legality rate hint the better effectiveness. (5) Top-k classification accuracy represents the percentage of the correct labels which are among the top-k predicted labels (only for Arxiv dataset). Note that the LLM-based models typically make predictions within the format of text rather than discrete labels, so we employ regular expression matching to extract the predicted class from response for evaluation. More details can be found in the Appendix [D.](#page-10-0)

The experimental results on Taobao and ArXiv are presented in Table [1,](#page-5-0) where we have the following observations:

• Our model GraphTranslator achieves better performance than most of baselines, which indicates GM can greatly benefit from LLMs within our GraphTranslator. The BERT-based method performs poorly, as it relies solely on similarity calculations and is

unable to handle complex zero-shot scenarios. Our GraphTranslator model performs better than Vanilla LLM, including LLM+ and LLM++N () , since LLM directly processes the raw text that contains both node and neighbor attribute, bringing noises and excessive complexity. It demonstrates the superior of GraphTranslator to extract the graph information using the soft prompt translated from node embedding.

• In LLM-based methods, our approach achieves the highest legality rate. The reason may be that LLM+ only inputs the raw text attribute of nodes into the LLM, which contains limited information and poses significant reasoning challenges for the LLM. Then LLM++N () enriches it with the attributes of neighbors N (), and gain the higher legality rate but still suffer from the noisy and redundant text. Especially for Taobao dataset, it is challenging for LLM to derive answers of instructions from the intricate shopping history within user attribute. While our GraphTranslator introduces a Producer module to succinctly summarize ,N () and its commonalities, providing rich content while reducing noise. And GraphTranslator takes node representations translated by the Translator, serving as a soft graph prompt that can encapsulate more intricate details than discrete text. Moreover, GraphTranslator projects input embeddings into fixed-length tokens, facilitating

the comprehension of LLM for graph information.

• Our GraphTranslator exhibits a particularly notable improvement in recall for positive instances. Taking the Cat Owner prediction on the Taobao dataset as an example, LLM++N () method requires explicit product terms in the text, such as "cat food" or "cat litter", to predict as a positive instance. However, the translated node embedding in GraphTranslator encodes and compresses the information, where the products implicitly related to cats are also summarized as cat product explicitly. Hence, GraphTranslator is more adept at accurately identifying the positive instances, which is crucial for industrial applications.

#### 3.3 Graph Question Answering (GQA)

To further reveal the potential and commercial value of our Graph-Translator across a wide range of open-ended applications, we showcase the graph question answering (GQA) experiments on Taobao dataset. We query the LLM in a multi-turn dialogue format to deeply investigate the capability of our GraphTranslator to extract, explain and reason the unseen node embedding.

To provide the quantitative analysis of GraphTranslator, we build an evaluation set by randomly sampling 100 nodes and constructing three questions as follows: (1) User Understanding: "Please summarize the user's interests." (2)Friends Understanding: "Please summarize the common interests and preference of these friends." (3)Friendship Analysis: "Why does this user become friends with these people? " For GraphTranslator the translated user embedding is only concatenated with the first question, serving a soft prompt. As a comparison, we directly feed the text attributes of user and neighbors to ChatGLM2-6B. More details of prompts can be found in the Appendix [D.](#page-10-0) As questions are open-ended, we employ both human volunteers and ChatGPT (GPT-3.5-turbo-16k) as the evaluators to perform quantitative analysis. Following [\[29\]](#page-8-30), we gather question-answering pairs of each test sample and use the four-level rating system:

- Rating-A: The answer is correct and concise, the information is correct, and the reasoning is accurate.
- Rating-B: The answer is reasonable, with minor errors or imperfections.
- Rating-C: The answer is relevant to the question, but has obvious errors or inaccuracies in the content.
- Rating-D: The response is irrelevant or completely invalid.

The comparison results are presented in Figure [3,](#page-5-1) where we have following observations:

- Only provided unseen node embedding as prompt for LLM, our GraphTranslator gets 210 A in total, showcasing strong performance comparable to Vanilla LLM which gets 203. This is because that GraphTranslator are trained on the low-noise descriptions generated by our Producer, thus the trained Translator can extract high-quality information from the node embedding for multi-turn dialogue.
- One can observe that our GraphTranslator consistently achieves better performance in Q1 and Q3, especially for the challenging question Q3 which requires model to understand graph and reason why these people become friends. It demonstrates the superior of GraphTranslator to extract graph information based on node embedding.

A detailed case is showed in Figure [4.](#page-6-0) We analyse several basic abilities which are reflected in the model's response, and have the following observations:

- Graph understanding: Taking the summarization of user's and friends' interests (i.e., car) as examples, the Vanilla LLM can understand the instructions, but struggles to extract the key characteristics. Specifically, in response A1, Vanilla LLM lists numerous specific products as marked by the red strikethrough, which belong to friends, not users. And by A2, Vanilla LLM summaries too many hobbies, but only car is the true shared interest. The reason is that the lengthy prompt in Q1 (over 1000 words) may disturb the attention mechanism of LLM. On the other hand, as highlighted in green, our GraphTranslator identifies the primary interests and hobbies in A1, analyzes the personality and life needs, and in A2, successfully concludes that their common interest is cars. It demonstrates the superior ability of GraphTranslator to extract and interpret graph information using the soft prompt translated from node embedding.
- Reasoning ability: The question Q3 requires models to understand graph information and reason why these people become friends. The Vanilla LLM captures much noise information of friends, tending to give a general explanation. Our GraphTranslator provides explanations from three perspectives, i.e., the similarity of hobbies, the maintenance of friendship, and friend influence, which are all centered around the user and friends' shared interest of cars. The final answer is fundamentally accurate, and it presents an explicit and logical reasoning process.
- Multi-turn dialogue ability: By providing graph information only in the first question Q1, we can observe the improvement in our model's multi-turn dialogue capability compared to Vanilla LLM. Our GraphTranslator maintains a consistent graph-centric response throughout the conversation. This capability is attributed to the low-noise descriptions generated by our Producer, thus the trained Translator can extract high-quality information from the node embedding for multi-turn dialogue.

#### 4 CONCLUSIONS

In this paper, we propose a novel framework to align graph models (GMs) to LLM, named GraphTranslator, aiming to utilize the extended interface of LLMs to offer various open-ended tasks for GM. GraphTranslator introduces a Translator module to eliminate the modality gap, by converting node embeddings learned by GM to a set of tokens. For further training, a Producer module is designed to generate the alignment data, through seamlessly textualizing the information encoded in node embeddings. We evaluate our method on real-world datasets for open-ended tasks. The experimental results demonstrate the effectiveness of GraphTranslator on zero-shot node classification. The preliminary graph question answering experiments indicate the capability of our GraphTranslator to extract, explain and reason the graph information, revealing the potential and commercial value.

#### ACKNOWLEDGMENTS

This work is supported by Alibaba Group through Alibaba Innovative Research Program. Thanks to our colleagues at Alibaba for their help on engineering implementation of our GraphTranslator, including Bei Yang and Yudong Luo.

#### REFERENCES

- <span id="page-8-40"></span>[1] Emily M. Bender, Timnit Gebru, Angelina McMillan-Major, and Shmargaret Shmitchell. 2021. On the Dangers of Stochastic Parrots: Can Language Models Be Too Big? Proceedings of the 2021 ACM Conference on Fairness, Accountability, and Transparency (2021).
- <span id="page-8-9"></span>[2] Zhikai Chen, Haitao Mao, Hang Li, Wei Jin, Haifang Wen, Xiaochi Wei, Shuaiqiang Wang, Dawei Yin, Wenqi Fan, Hui Liu, and Jiliang Tang. 2023. Exploring the Potential of Large Language Models (LLMs) in Learning on Graphs. ArXiv abs/2307.03393 (2023).
- <span id="page-8-10"></span>[3] Eli Chien, Wei-Cheng Chang, Cho-Jui Hsieh, Hsiang-Fu Yu, Jiong Zhang, Olgica Milenkovic, and Inderjit S. Dhillon. 2022. Node Feature Extraction by Self-Supervised Multi-scale Neighborhood Prediction. In ICLR.
- <span id="page-8-26"></span>[4] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. 2018. Bert: Pre-training of deep bidirectional transformers for language understanding. arXiv preprint arXiv:1810.04805 (2018).
- <span id="page-8-11"></span>[5] Keyu Duan, Qian Liu, Tat-Seng Chua, Shuicheng Yan, Wei Tsang Ooi, Qizhe Xie, and Junxian He. 2023. Simteg: A frustratingly simple approach improves textual graph learning. arXiv preprint arXiv:2308.02565 (2023).
- <span id="page-8-33"></span>[6] Taoran Fang, Yunchao Zhang, Yang Yang, Chunping Wang, and Lei Chen. 2022. Universal Prompt Tuning for Graph Neural Networks. [https://api.](https://api.semanticscholar.org/CorpusID:258866085) [semanticscholar.org/CorpusID:258866085](https://api.semanticscholar.org/CorpusID:258866085)
- <span id="page-8-14"></span>[7] Jiayan Guo, Lun Du, and Hengyu Liu. 2023. GPT4Graph: Can Large Language Models Understand Graph Structured Data ? An Empirical Evaluation and Benchmarking. ArXiv abs/2305.15066 (2023).
- <span id="page-8-4"></span>[8] William L. Hamilton, Zhitao Ying, and Jure Leskovec. 2017. Inductive Represen-
- <span id="page-8-24"></span>tation Learning on Large Graphs. In Neural Information Processing Systems. [9] Zellig S. Harris. 1954. Distributional Structure. In The philosophy of linguistics.
- <span id="page-8-12"></span>[10] Xiaoxin He, Xavier Bresson, Thomas Laurent, and Bryan Hooi. 2023. Explanations as Features: LLM-Based Features for Text-Attributed Graphs. arXiv preprint arXiv:2305.19523 (2023).
- <span id="page-8-18"></span>[11] Linmei Hu, Tianchi Yang, Chuan Shi, Houye Ji, and Xiaoli Li. 2019. Heterogeneous Graph Attention Networks for Semi-supervised Short Text Classification. In Conference on Empirical Methods in Natural Language Processing.
- <span id="page-8-27"></span>[12] Weihua Hu, Matthias Fey, Marinka Zitnik, Yuxiao Dong, Hongyu Ren, Bowen Liu, Michele Catasta, and Jure Leskovec. 2020. Open graph benchmark: Datasets for machine learning on graphs. Advances in neural information processing systems 33 (2020), 22118–22133.
- <span id="page-8-34"></span>[13] Qian Huang, Hongyu Ren, Peng Chen, Gregor Krvzmanc, Daniel Dajun Zeng, Percy Liang, and Jure Leskovec. 2023. PRODIGY: Enabling In-context Learning Over Graphs. ArXiv abs/2305.12600 (2023).
- <span id="page-8-2"></span>[14] Thomas N Kipf and Max Welling. 2016. Semi-supervised classification with graph convolutional networks. arXiv preprint arXiv:1609.02907 (2016).
- <span id="page-8-6"></span>[15] Junnan Li, Dongxu Li, Silvio Savarese, and Steven Hoi. 2023. BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models. ArXiv abs/2301.12597 (2023).
- <span id="page-8-7"></span>[16] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. 2023. Visual Instruction Tuning. ArXiv abs/2304.08485 (2023). [https://api.semanticscholar.org/](https://api.semanticscholar.org/CorpusID:258179774) [CorpusID:258179774](https://api.semanticscholar.org/CorpusID:258179774)
- <span id="page-8-28"></span>[17] Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer, and Veselin Stoyanov. 2019. Roberta: A robustly optimized bert pretraining approach. arXiv preprint arXiv:1907.11692 (2019).
- <span id="page-8-19"></span>[18] Zhenghao Liu, Chenyan Xiong, Maosong Sun, and Zhiyuan Liu. 2019. Finegrained Fact Verification with Kernel Graph Attention Network. In Annual Meeting of the Association for Computational Linguistics.
- <span id="page-8-35"></span>[19] Zemin Liu, Xingtong Yu, Yuan Fang, and Xinming Zhang. 2023. GraphPrompt: Unifying Pre-Training and Downstream Tasks for Graph Neural Networks. Proceedings of the ACM Web Conference 2023 (2023).
- <span id="page-8-25"></span>[20] Tomas Mikolov, Ilya Sutskever, Kai Chen, Gregory S. Corrado, and Jeffrey Dean. 2013. Distributed Representations of Words and Phrases and their Compositionality. In NIPS.
- <span id="page-8-41"></span>[21] OpenAI. 2023. GPT-4 Technical Report. ArXiv abs/2303.08774 (2023).
- <span id="page-8-0"></span>[22] Bryan Perozzi, Rami Al-Rfou, and Steven S. Skiena. 2014. DeepWalk: online learning of social representations. Proceedings of the 20th ACM SIGKDD international conference on Knowledge discovery and data mining (2014).
- <span id="page-8-32"></span>[23] Taylor Shin, Yasaman Razeghi, Robert L Logan IV, Eric Wallace, and Sameer Singh. 2020. Autoprompt: Eliciting knowledge from language models with automatically generated prompts. arXiv preprint arXiv:2010.15980 (2020).
- <span id="page-8-36"></span>[24] Mingchen Sun, Kaixiong Zhou, Xingbo He, Ying Wang, and Xin Wang. 2022. GPPT: Graph Pre-training and Prompt Tuning to Generalize Graph Neural Networks. Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (2022).
- <span id="page-8-37"></span>[25] Xiangguo Sun, Hongtao Cheng, Jia Li, Bo Liu, and Jihong Guan. 2023. All in One: Multi-Task Prompting for Graph Neural Networks. Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (2023).
- <span id="page-8-23"></span>[26] Petar Velickovic, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Lio, Yoshua Bengio, et al. 2017. Graph attention networks. stat 1050, 20 (2017),

- 10–48550.
- <span id="page-8-15"></span>[27] Heng Wang, Shangbin Feng, Tianxing He, Zhaoxuan Tan, Xiaochuang Han, and Yulia Tsvetkov. 2023. Can Language Models Solve Graph Problems in Natural Language? ArXiv abs/2305.10037 (2023).
- <span id="page-8-1"></span>[28] Xiao Wang, Peng Cui, Jing Wang, Jian Pei, Wenwu Zhu, and Shiqiang Yang. 2017. Community Preserving Network Embedding. In AAAI.
- <span id="page-8-30"></span>[29] Yizhong Wang, Yeganeh Kordi, Swaroop Mishra, Alisa Liu, Noah A Smith, Daniel Khashabi, and Hannaneh Hajishirzi. 2022. Self-instruct: Aligning language model with self generated instructions. arXiv preprint arXiv:2212.10560 (2022).
- <span id="page-8-5"></span>[30] Jason Wei, Yi Tay, Rishi Bommasani, Colin Raffel, Barret Zoph, Sebastian Borgeaud, Dani Yogatama, Maarten Bosma, Denny Zhou, Donald Metzler, Ed Huai hsin Chi, Tatsunori Hashimoto, Oriol Vinyals, Percy Liang, Jeff Dean, and William Fedus. 2022. Emergent Abilities of Large Language Models. Trans. Mach. Learn. Res. 2022 (2022).
- <span id="page-8-31"></span>[31] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Ed Huai hsin Chi, F. Xia, Quoc Le, and Denny Zhou. 2022. Chain of Thought Prompting Elicits Reasoning in Large Language Models. ArXiv abs/2201.11903 (2022).
- <span id="page-8-8"></span>[32] Chenfei Wu, Sheng-Kai Yin, Weizhen Qi, Xiaodong Wang, Zecheng Tang, and Nan Duan. 2023. Visual ChatGPT: Talking, Drawing and Editing with Visual Foundation Models. ArXiv abs/2303.04671 (2023).
- <span id="page-8-13"></span>[33] Han Xie, Da Zheng, Jun Ma, Houyu Zhang, Vassilis N. Ioannidis, Xiang Song, Qing Ping, Sheng Wang, Carl J. Yang, Yi Xu, Belinda Zeng, and Trishul Chilimbi. 2023. Graph-Aware Language Model Pre-Training on a Large Graph Corpus Can Help Multiple Graph Applications. In KDD. 5270–5281.
- <span id="page-8-20"></span>[34] Keyulu Xu, Weihua Hu, Jure Leskovec, and Stefanie Jegelka. 2019. How Powerful are Graph Neural Networks?. In International Conference on Learning Representations.
- <span id="page-8-16"></span>[35] Ruosong Ye, Caiqi Zhang, Runhui Wang, Shuyuan Xu, and Yongfeng Zhang. 2023. Natural Language is All a Graph Needs. ArXiv abs/2308.07134 (2023). <https://api.semanticscholar.org/CorpusID:260887732>
- <span id="page-8-21"></span>[36] Muhan Zhang and Yixin Chen. 2018. Link prediction based on graph neural networks. Advances in neural information processing systems 31 (2018).
- <span id="page-8-17"></span>[37] Yue Zhang, Yafu Li, Leyang Cui, Deng Cai, Lemao Liu, Tingchen Fu, Xinting Huang, Enbo Zhao, Yu Zhang, Yulong Chen, Longyue Wang, Anh Tuan Luu, Wei Bi, Freda Shi, and Shuming Shi. 2023. Siren's Song in the AI Ocean: A Survey on Hallucination in Large Language Models. ArXiv abs/2309.01219 (2023).
- <span id="page-8-38"></span>[38] Silin Zhou, Dan He, Lisi Chen, Shuo Shang, and Peng Han. 2023. Heterogeneous Region Embedding with Prompt Learning. In AAAI Conference on Artificial Intelligence.
- <span id="page-8-22"></span>[39] Tao Zhou. 2021. Progresses and challenges in link prediction. Iscience 24, 11 (2021).
- <span id="page-8-29"></span>[40] Xuanhe Zhou, Guoliang Li, and Zhiyuan Liu. 2023. LLM As DBA. [https://api.](https://api.semanticscholar.org/CorpusID:260775770) [semanticscholar.org/CorpusID:260775770](https://api.semanticscholar.org/CorpusID:260775770)
- <span id="page-8-3"></span>[41] Rong Zhu, Kun Zhao, Hongxia Yang, Wei Lin, Chang Zhou, Baole Ai, Yong Li, and Jingren Zhou. 2019. AliGraph: A Comprehensive Graph Neural Network Platform. Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (2019).
- <span id="page-8-39"></span>[42] Yun Zhu, Jianhao Guo, and Siliang Tang. 2023. SGL-PT: A Strong Graph Learner with Graph Prompt Tuning. ArXiv abs/2302.12449 (2023).

## A DISCUSSION

In this paper, we investigate the alignment of graph models (GMs) with Large Language Models (LLMs) to augment the capability of GMs in addressing open-ended tasks. While the preliminary experiments reveal our GraphTranslator potential on open-ended applications, there are several limitations listed as follows:

- The Producer plays a pivotal role in dictating the overall quality of the Translator model. In future work, more topology information encoded in node embeddings, like node degree, can be included in the description in order to reduce information loss. Moreover, due to limited resources, we employed ChatGLM2-6B to generate descriptions in Producer. In future work, we can use larger-scale LLMs such as ChatGPT, to improve the quality of the generated text descriptions. And integrating novel LLM utilities and techniques, such as with Chain-of-Thought [\[31\]](#page-8-31) and AutoPrompt [\[23\]](#page-8-32), also could further improve the performance.
- In the experiment, we only have labels for quantitative analysis in our zero-shot node classification, and for the GQA task, we merely showcase our GraphTranslator performance through specific cases. To offer a complete and quantitative evaluation of model capabilities in open-ended tasks, such as graph understanding, explaining, reasoning, and multi-round conversation, it's important to develop an evaluation dataset and devise corresponding metrics in future work.

#### B RELATED WORK

### B.1 Graph Representation Learning

Graph representation learning, including earlier shallow graph embedding [\[22\]](#page-8-0) and graph neural networks [\[8,](#page-8-4) [14,](#page-8-2) [26\]](#page-8-23), aims to capture and encode these relationships in a way that facilitates various downstream tasks. Traditional graph models primarily focus on supervised learning, requiring a substantial amount of labeled data for tasks such as node classification. These methods achieve strong performance when sufficient labeled data is available, but tend to underperform in scenarios with limited labeled data. Inspired by pretrained language models, the new paradigm of "Pre-train, Prompt, and Predict" has been recognized for its effectiveness in addressing few-shot downstream tasks [\[6,](#page-8-33) [13,](#page-8-34) [19,](#page-8-35) [24,](#page-8-36) [25,](#page-8-37) [38,](#page-8-38) [42\]](#page-8-39). Despite their advancements, achieving zero-shot learning and open-ended tasks remains challenging.

## B.2 Large Language Model for Graph

The NLP landscape has recently been revolutionized by language modeling (LM), which is one of the major approaches to advancing the language intelligence of machines [\[4\]](#page-8-26). The goal of LM is to model the generative likelihood of text for predicting future (or masked) token probabilities. Recently, researchers have observed that when the model sizes of the pre-trained LMs up to a certain scale, the LMs will showcase some remarkable capabilities, named emergent abilities [\[30\]](#page-8-5). Here we use the term "large language models" (LLMs) to denote such language models that have the extensive number of billions parameters, and have been pre-trained on vast corpora of data [\[1\]](#page-8-40). These LLMs, like ChatGPT and GPT4 [\[21\]](#page-8-41), can effectively follow language even multi-modal instructions, aligned with human intent to complete various real-world tasks. More

recently, applying LLMs for graph domain has received several preliminary research experimental trials already, which can be categorized into two classes [\[2\]](#page-8-9): The first, LLMs-as-Enhancers [\[3,](#page-8-10) [5,](#page-8-11) [10\]](#page-8-12), augments node text attributes with LLM knowledge, and still utilizes GMs for predictions. They can produce accurate predictions on traditional tasks, but fail to make full use of the capabilities of text generation, instruction following for open-ended tasks. The second, LLMs-as-Predictors, treats nodes as tokens or text and uses LLMs as the standalone predictor, which often can generate imaginative content but training/inferring LLMs can be time-consuming. This can actually hinder their widespread deployment for web-scale pre-defined tasks.

#### C EXPERIMENT DETAILS

#### C.1 Code

In the development of our work, we have built upon the efforts and open-source contributions of several pioneering projects, for which we extend our heartfelt gratitude.

- LAVIS (https://github.com/salesforce/LAVIS): The logical architecture of LAVIS library served as the foundation for our code development.
- ChatGLM (https://github.com/THUDM/ChatGLM-6B): An opensource LLM with the amazing language capabilities.
- BLIP2 (https://arxiv.org/abs/2301.12597): our model is inspired from BLIP2.

In the spirit of open science and collaboration, we are also excited to share the source code of our work with the community: [https:](https://github.com/alibaba/GraphTranslator) [//github.com/alibaba/GraphTranslator.](https://github.com/alibaba/GraphTranslator)

#### C.2 Training Details.

- Pre-training Graph Model Phase. In the pre-training phase, we employ link prediction as the self-supervised task for pre-training the graph model. For each batch in the Taobao dataset, we randomly select 1024 positive and negative edges. In the case of the ArXiv dataset, we sample 65,536 edges for each batch, and the ratio of positive and negative examples is set to 1:1 in both datasets. We use Adam as the optimizer and set the learning rate and weight decay to 1e-4 and 1e-3 for the Taobao dataset. For the Arxiv dataset, we set the learning rate to 0.01 and omit the weight decay.
- Pre-training LLM Phase. We adopt the well-pretrained ChatGLM2- 6B [2](#page-9-0) , which is the second-generation version of the open-source bilingual (Chinese-English) chat model ChatGLM-6B.
- Stage 1 Training Phase. We utilize the 274,168 and 90,941 pairs of node representation and textual description for Taobao and ArXiv datasets respectively. We employ a batch size of 16 and train the GraphTranslator for 8 epochs. We adopt the AdamW optimizer and set the learning rate and weight decay to 1e-6 and 0.05 respectively. Furthermore, to accelerate the training process and enlarge the batch size of gradient backpropagation, we incorporate the technique of gradient accumulation with 32 steps. The implementation of gradient accumulation results in an augmented batch size of 512 for gradient backpropagation.
- Stage 2 Training Phase. We maintain the same number of pairs as in stage 1. Due to memory limitations, we employ a batch size of 8

<span id="page-9-0"></span><sup>2</sup><https://huggingface.co/THUDM/chatglm2-6b>

Table 2: Impact of Stage 1 and Stage 2

|                               | Legality Rate | Top-1 | Top-3 | Top-5 |
|-------------------------------|---------------|-------|-------|-------|
| GraphTranslator (Stage1 Only) | 98.28         | 8.22  | 16.94 | 25.92 |
| GraphTranslator (Stage2 Only) | 99.60         | 16.94 | 27.54 | 41.24 |
| GraphTranslator               | 97.80         | 28.28 | 37.63 | 39.88 |

Table 3: Prompts For the Producer

<span id="page-10-2"></span><span id="page-10-1"></span>

| Dataset | Step                      | Prompt                                                                                                                                                                                                                                                                                                                                           |
|---------|---------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Taobao  | User behavior summary     | User Behavior Description: <user behavior="" description="">. Please summarize the characteristics of this user<br/>according to the product behavior information. The answer format is: What kind of characteristics does the<br/>user have in terms of interests, hobbies, personality traits, and life needs</user>                           |
|         | Neighbor behavior summary | Neighbor Behavior Description: <neighbor behavior="" description="">. Please summarize most of the similarities<br/>that this user's friends have based on the product behavior information. The answer format is: What do several<br/>friends of this user have in common in interests, hobbies, personality traits, and life needs?</neighbor> |
| ArXiv   | Paper Summary             | The title and abstract of this paper are as follows: <title text=""> \t <abstract text="">. please summarize this paper<br/>and list five keywords of this paper.</abstract></title>                                                                                                                                                             |
|         | Neighbor Paper Summary    | The paper title and abstract are provided as follows: <title text=""> \t <abstract text="">. \n <title text=""> \t <abstract<br>text&gt; \n Please summarize the topic and content of these papers. All answers are in English and No Chinese<br/>in your answer</abstract<br></title></abstract></title>                                        |

Table 4: Prompts For the Training Stage

<span id="page-10-3"></span>

| Dataset | Prompt                                                                                                                                                                                          |
|---------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Taobao  | Based on the product information, please describe the characteristics of this user, and the common characteristics of his friends in interests,<br>hobbies, personality traits, and life needs. |
| ArXiv   | Please summarize the topic and content of the paper and its cited papers in English.                                                                                                            |

and train the GraphTranslator for 3 epochs. We adopt the AdamW optimizer, and set the learning rate and weight decay to 1e-6 and 0.05 respectively. We also incorporate gradient accumulation technique during the Stage 2, which results in an augmented batch size of 256 for gradient backpropagation.

#### C.3 Further Experiment

To validate the effectiveness of training strategies, we compare our GraphTranslator with its variants, "Stage 1 Only" and "Stage 2 Only". Taking Arxiv dataset as an example, the results are presented in the Table [2.](#page-10-1) We observe that the training of stage 1, despite effectively aligning graph embeddings and texts, fails to map graph embeddings into the semantic space of the LLM. As a result, the LLM is hard to understand semantic information and it exhibits significantly lower performance compared to GraphTranslator. On the other hand, although stage 2 bridges the gap between graph embedding and LLM directly, it lacks the understanding between

embeddings and texts, thus contributing to the sub-optimal performance. In conclusion, the two-phase training of GraphTranslator is crucial for enabling LLM to comprehend the graph information, ultimately leading to the optimal results.

## <span id="page-10-0"></span>D PROMPT DESIGN

The prompts of Taobao and ArXiv datasets are presented in the Table [3,](#page-10-2) [4,](#page-10-3) [5.](#page-11-1) For the prompts of the Taobao dataset, we translate them into English with Youdao [3](#page-10-4) . The prompts for the inference stage are shown in Table [5,](#page-11-1) we force the model to answer the number corresponding to the label in the Taobao dataset. Therefore, we employ regular expression matching to identify the relevant labels based on the digital number. For the ArXiv dataset, we extract labels based on the textual descriptions associated with each category.

<span id="page-10-4"></span><sup>3</sup><https://fanyi.youdao.com/>

Table 5: Prompts For the Inference Stage

<span id="page-11-1"></span><span id="page-11-0"></span>

| Dataset | Step                         | Prompt                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
|---------|------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
|         | Lifestage Prediction         | Question: You are a home marketing analyst, you must use only one character to answer the guess about the<br>user's family situation based on the user's purchase information for yourself or for the family, the answer<br>format is [X] : Answer if the user is a single person who is not in a relationship [1], answer if the user is a<br>childless person who is in a relationship and has no children [2], answer if the user is a married and childless<br>person who has children in the family [3]. Answer:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Taobao  | Cat Owner Prediction         | Question: You are a brand of cat food operator, and you need to distribute the brand of cat food experience kits<br>to users who have pets at home. According to the user's product information, you must use only one character<br>to answer whether to issue brand cat food experience to this user, the answer format is [X]: If it is not necessary<br>to issue experience cat food to this user answer [0], if issue experience cat food to this user answer [1]. Answer:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
|         | Vehicle Owner Prediction     | Question: You are an automobile traffic safety propagandist of the government transportation department, and<br>you need to spend time and energy to popularize automobile driving safety education for users with cars. Please<br>use only one character to answer whether it is necessary to conduct automobile driving safety education for<br>this user according to the product information of the user. The answer format is [X]: If the user does not have a<br>car at home and therefore does not require a car driving safety education answer [0], if the user has a car at<br>home requires a car driving safety education answer [1]. Answer:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| ArXiv   | CS sub-categories Prediction | The summary of the paper is as follows: <paper summary="">. The summary of the related paper is as follows:<br/><neighbor paper="" summary="">. \n Question: Based on the summary of the above paper and citations, please<br/>determine into which of the following 40 ArXiv CS sub-categories would this paper most likely fall? cate<br/>gories: <artificial architecture;="" complexity;="" computational="" engineering,<br="" hardware="" intelligence;="">Finance, and Science; Computational Geometry; Computation and Language; Cryptography and Security;<br/>Computer Vision and Pattern Recognition; Computers and Society; Databases; Distributed, Parallel, and Cluster<br/>Computing; Digital Libraries; Discrete Mathematics; Data Structures and Algorithms; Emerging Technologies;<br/>Formal Languages and Automata Theory; General Literature; Graphics; Computer Science and Game The<br/>ory; Human-Computer Interaction; Information Retrieval; Information Theory; Machine Learning; Logic in<br/>Computer Science; Multiagent Systems; Multimedia; Mathematical Software; Numerical Analysis; Neural and<br/>Evolutionary Computing; Networking and Internet Architecture; Other Computer Science; Operating Systems;<br/>Performance; Programming Languages; Robotics; Symbolic Computation; Sound; Software Engineering; Social<br/>and Information Networks; Systems and Control&gt;. Please give 5 likely categories, in order from most likely<br/>to least likely, and give your reasoning. Provide response in JSON format with the following keys: category,<br/>reason.</artificial></neighbor></paper> |