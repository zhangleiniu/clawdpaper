*Article*

# **Enhancing Small Language Models for Graph Tasks Through Graph Encoder Integration**

**Dongryul Oh <sup>1</sup> , Sujin Kang <sup>2</sup> , Heejin Kim [2](https://orcid.org/0000-0003-4522-8968) and Dongsuk Oh 2,[\\*](https://orcid.org/0000-0003-0969-6844)**

- <sup>1</sup> AI Engineering Part, Vehicle Development DX Team, AVP Division, Hyundai Motors, 150 Hyundaiyeonguso-ro, Namyang-eup, Hwaseong 18280, Republic of Korea; dongryul.oh@hyundai.com
- <sup>2</sup> Department of English Language and Literature, Kyungpook National University, Daegu 41566, Republic of Korea; kangsujin@knu.ac.kr (S.K.); hkim1596@knu.ac.kr (H.K.)
- **\*** Correspondence: inow3555@knu.ac.kr

**Abstract:** Small language models (SLMs) are increasingly utilized for on-device applications due to their ability to ensure user privacy, reduce inference latency, and operate independently of cloud infrastructure. However, their performance is often limited when processing complex data structures such as graphs, which are ubiquitous in real-world datasets like social networks and system interactions. Graphs inherently encode intricate structural dependencies, requiring models to effectively capture both local and global relationships. Traditional language models, designed primarily for text data, struggle to address these requirements, leading to suboptimal performance in graph-related tasks. To overcome this limitation, we propose a novel graph encoder-based prompt tuning framework which integrates a graph convolutional network (GCN) with a graph transformer. By leveraging the complementary strengths of the GCN for local structural modeling and the graph transformer for capturing global relationships, our method enables SLMs to effectively process graph data. This integration significantly enhances the ability of SLMs to handle graph-centric tasks while maintaining the efficiency required for resource-constrained devices. The experimental results show that our approach not only improves the performance of SLMs on various graph benchmarks but also achieves results which closely approach the performance of a large language model (LLM). This work highlights the potential of extending SLMs for graph-based applications and advancing the capabilities of on-device artificial intelligence.

**Keywords:** small language model (SLM); on-device AI; graph neural network (GNN); graph transformer; graph convolutional network (GCN); prompt tuning; graph representation learning

Academic Editor: Jose María Alvarez Rodríguez

Received: 31 December 2024 Revised: 4 February 2025 Accepted: 21 February 2025 Published: 24 February 2025

**Citation:** Oh, D.; Kang, S.; Kim, H.; Oh, D. Enhancing Small Language Models for Graph Tasks Through Graph Encoder Integration. *Appl. Sci.* **2025**, *15*, 2418. [https://doi.org/](https://doi.org/10.3390/app15052418) [10.3390/app15052418](https://doi.org/10.3390/app15052418)

**Copyright:** © 2025 by the authors. Licensee MDPI, Basel, Switzerland. This article is an open access article distributed under the terms and conditions of the Creative Commons Attribution (CC BY) license [\(https://creativecommons.org/](https://creativecommons.org/licenses/by/4.0/) [licenses/by/4.0/\)](https://creativecommons.org/licenses/by/4.0/).

# **1. Introduction**

With the rapid expansion of AI technologies into mobile and edge devices, there has been growing interest in small language models (SLMs) for on-device applications. These models offer several advantages, including enhanced privacy, reduced inference latency, and decreased dependency on network connectivity. By processing user data directly on a device without transmitting it to external servers, SLMs are well suited for privacy-centric computing environments [\[1,](#page-14-0)[2\]](#page-14-1). For example, on-device AI has shown significant potential in healthcare, such as real-time analysis of medical data collected from wearable devices. Processing sensitive data locally allows these systems to deliver actionable insights while maintaining data privacy [\[3\]](#page-14-2).

*Appl. Sci.* **2025**, *15*, 2418 2 of 16

However, the data processed in on-device environments often extends beyond simple text or tabular formats. Real-world datasets, such as social networks and system logs, frequently exhibit graph structures where relationships between nodes and edges form complex patterns [\[4,](#page-14-3)[5\]](#page-14-4). These graph data possess structural dependencies which differ from sequential text data, requiring models to capture both local and global relationships effectively.

One major limitation of on-device SLMs lies in their inability to handle graph-related tasks effectively [\[6\]](#page-14-5). Unlike sequential text, graph data are inherently relational and structured, demanding models to account for both local neighborhood information and global connectivity among nodes and edges. While pretrained language models (PLMs) have demonstrated exceptional performance in text-based tasks, they are not inherently designed for graph data processing. Attempts to linearize graph structures into sequences for autoregressive text prediction often fail to preserve the underlying structural and relational information, resulting in suboptimal performance in graph tasks. This underscores the need for specialized methods to adapt SLMs to graph-based applications.

To address this challenge, prompt tuning [\[6\]](#page-14-5) and fine-tuning [\[6,](#page-14-5)[7\]](#page-14-6) have emerged as effective strategies. Prompt tuning involves learning task-specific prompts which enable a model to utilize pretrained knowledge efficiently, requiring fewer trainable parameters and less computational overhead, which is ideal for resource-constrained environments. In contrast, fine-tuning directly updates the selected parameters of a model to enhance performance, offering greater adaptability for tasks requiring precise adjustments.

In this work, we propose a novel graph encoder which integrates a graph convolutional network (GCN) [\[8\]](#page-14-7) and a graph transformer [\[9\]](#page-14-8) to address these challenges. By combining the strengths of the GCN for local structural modeling and the graph Transformer for capturing global relationships, the proposed encoder enables SLMs to process graph data effectively. Our experimental results demonstrate that this graph encoder significantly improves the performance of SLMs in both prompt tuning and fine-tuning scenarios, achieving results WHICH closely approach the performance of a large language model (LLM).

The key contributions of this work are as follows:

- We propose a novel graph encoder-based approach to enhance the capability of SLMs for graph-based tasks.
- We design a graph encoder which combines a GCN and a graph transformer, minimizing information loss in graph structures and optimizing efficiency for resourceconstrained environments.
- We validate the proposed method in both prompt tuning and fine-tuning scenarios, demonstrating that it significantly improves SLM performance and achieves results comparable to an LLM on graph-related benchmarks.

This study highlights the potential of adapting SLMs to graph data processing and contributes to advancing AI scalability in mobile and edge computing environments.

The remainder of this paper is organized as follows: Section [2](#page-1-0) reviews the related work, focusing on small language models (SLMs) and tuning strategies for pretrained language models (PLMs). Section [3](#page-4-0) introduces the proposed method, detailing the architecture of the graph encoder and its integration with SLMs for node representation. Section [4](#page-7-0) describes the experimental set-up, datasets, baseline models, and results. Finally, Section [5](#page-13-0) concludes the paper and discusses future research directions.

# <span id="page-1-0"></span>**2. Related Works**

#### *2.1. Small Language Models (SLMs)*

On-device models refer to AI systems which run directly on local devices, unlike cloudbased models, which rely on external servers. These models are designed to efficiently

*Appl. Sci.* **2025**, *15*, 2418 3 of 16

handle tasks by using pretrained language models, enabling them to operate within the limited resources of a device. Language models with fewer parameters capable of running directly on devices are commonly known as small language models (SLMs). However, deploying SLMs on devices presents several technical challenges [\[1\]](#page-14-0).

A major challenge is the limited memory, storage, and processing power of most devices [\[10\]](#page-14-9). Many consumer devices do not have enough memory to run large language models (LLMs). Additionally, models with billions of parameters require significant storage space, and loading these models can slow down real-time applications, negatively impacting user experience. Limited memory bandwidth further reduces the models' ability to process information quickly, causing delays in responses. These factors make deploying large models on devices difficult, especially when fast and efficient operation is required.

To address these challenges, researchers are focusing on developing smaller and more efficient SLMs. One common approach is model compression, which reduces the number of parameters and the memory footprint, making the models lighter and easier to run. While this can sometimes lead to performance trade-offs, architectural improvements, such as sharing parts of the model to reduce redundancy, help maintain accuracy and efficiency. These strategies allow SLMs to function well even with limited device resources [\[10\]](#page-14-9).

Although LLMs generally perform better in complex tasks [\[11](#page-14-10)[–13\]](#page-14-11), SLMs can still achieve competitive results on certain benchmarks, such as the AI2 Reasoning Challenge (ARC). For specialized applications, SLMs can deliver sufficient performance with fewer parameters, making them a practical choice for devices with resource constraints [\[2](#page-14-1)[,14](#page-14-12)[,15\]](#page-14-13).

Recent advancements in SLM design have significantly improved their performance, allowing them to match or even exceed earlier versions of larger models in some areas. Innovations in attention mechanisms, including multi-head attention (MHA), multi-query attention, and grouped query attention (GQA) [\[16\]](#page-14-14), have enhanced memory efficiency and processing speeds. By focusing on deeper rather than wider model structures and fine-tuning their parameters, researchers have created lightweight models which maintain strong performance.

HuggingFace introduced SmolLM, employing GQA to design models with parameter scales of 135 M, 360 M, and 1.7 B [\[17\]](#page-14-15). The 135 M and 360 M models in particular prioritize depth over width, enhancing efficiency through hyperparameter optimization. By sharing input and output embeddings, SmolLM minimizes parameter counts without compromising performance. The models are trained on synthetic datasets generated by Mixtral [\[11\]](#page-14-10), alongside publicly available datasets such as CommonCrawl [\[18\]](#page-14-16), FineWebedu [\[19\]](#page-14-17), and python-edu. Consequently, SmolLM achieves state-of-the-art results across benchmarks including MMLU [\[20\]](#page-14-18), TriviaQA [\[21\]](#page-14-19), ARC [\[22\]](#page-14-20), PIQA [\[23\]](#page-15-0), and Hellaswag [\[24\]](#page-15-1), surpassing competing models such as Phi [\[14\]](#page-14-12) and Qwen [\[15\]](#page-14-13).

Building on the success of SmolLM, SmolLM2 [\[25\]](#page-15-2) demonstrates significant advances over its predecessor, particularly in instruction following, knowledge, and reasoning. The 360 M model was trained on 4 trillion tokens using a diverse dataset combination—FineWeb-Edu [\[19\]](#page-14-17), DCLM [\[26\]](#page-15-3), and The Stack [\[27\]](#page-15-4)—along with newly curated filtered datasets which are planned for public release. The instruction tuning version of SmolLM2 was developed through supervised fine-tuning (SFT) using a combination of public datasets and proprietary curated datasets. Direct preference optimization (DPO) was then applied using UltraFeedback [\[28\]](#page-15-5). This instruct model additionally supports tasks such as text rewriting, summarization, and function calling, which are enabled by datasets like Synth-APIGen-v0.1 [\[29\]](#page-15-6), developed by Argilla.

Nano-Mistral-170M [\[30\]](#page-15-7), another lightweight model, reduces the original Mistral LLM to 170 million parameters, achieving an impressive balance between efficiency and performance. By maintaining the key architectural strengths of its larger counterpart, *Appl. Sci.* **2025**, *15*, 2418 4 of 16

Nano-Mistral is designed to operate efficiently in resource-constrained environments while delivering robust performance.

Pythia, part of the Pythia Scaling Suite [\[31\]](#page-15-8), was developed to facilitate interpretability studies and includes models of various sizes, ranging from 70 M to 12 B parameters. Among these, the 160 M model offers an excellent demonstration of scaling down without significant performance loss. This suite's comprehensive range supports both research and practical deployment scenarios, making it a valuable contribution to lightweight AI model development.

SLMs are essential for expanding AI accessibility by enabling powerful models to operate in environments with limited resources. Their continued development is driving the broader adoption of AI across various platforms and devices, supporting the growth of AI technology in diverse applications.

### *2.2. Training Approaches for Pretrained Language Models (PLMs)*

The training process for pretrained language models (PLMs) typically involves two main steps. First, the models are fine-tuned to perform specific tasks. After that, the models are optimized and adjusted to ensure they can run efficiently on the target systems with limited resources. This process helps the models maintain strong performance while being simplified to fit into environments with fewer computational resources.

One common way to adapt models for specific tasks is task-oriented fine-tuning [\[32\]](#page-15-9). In this approach, a new layer is added to the final part of the pretrained language model, and the entire model is fine-tuned. This method often achieves high accuracy for specific tasks, but it requires a great deal of computing power and large amounts of labeled data. As a result, it can be difficult to use this method for on-device applications or in environments with limited resources.

To reduce these challenges, prompt-oriented fine-tuning has become a more efficient alternative. Instead of changing the model's internal settings, this method modifies the input by adding specific prompts to guide the model's output. Hard prompt tuning [\[33,](#page-15-10)[34\]](#page-15-11) uses manually written text prompts, while soft prompt tuning [\[35–](#page-15-12)[38\]](#page-15-13) replaces these text prompts with adjustable vectors that the model learns. This reduces the need to adjust many parts of the model, lowering the computational cost while keeping the model flexible for different tasks. Soft prompt tuning is especially useful when lightweight and scalable solutions are required.

Prefix-tuning is another efficient fine-tuning method which requires fewer adjustments to the model. In this approach, a short, trainable prefix is added to the input, while the rest of the model remains unchanged. This greatly reduces the number of parameters that need to be trained, resulting in lower memory use. Prefix-tuning is ideal for situations where computational power and memory are limited. Despite its simplicity, it performs well in adapting language models to different tasks while using fewer resources [\[39](#page-15-14)[–41\]](#page-15-15).

Training language models for graph-based tasks adds more complexity because graphs are structured differently from regular text data [\[6\]](#page-14-5). Graph tasks, such as classifying nodes or predicting the links between them, require the model to understand the relationships between different points in a graph. Traditional fine-tuning methods often do not perform well for these types of tasks, and thus graph-specific techniques are needed.

To solve this, methods like skip-gram treat graph nodes like words and create embeddings based on their connections. More advanced methods, such as the graph neural networks (GNNs) [\[42\]](#page-15-16), gather information from nearby nodes to create these embeddings. Well-known models, such as the graph convolutional networks (GCNs) [\[8\]](#page-14-7), graph attention networks (GATs) [\[43\]](#page-15-17), and graph transformer [\[9\]](#page-14-8), improve graph representations by using

*Appl. Sci.* **2025**, *15*, 2418 5 of 16

the structure of the graph to map nodes into vector spaces. This helps with tasks like classifying nodes, predicting connections, and grouping similar nodes.

By applying graph-specific fine-tuning methods, PLMs can handle structured graph data more effectively. This expands their use to fields which require understanding graphs and structured data, allowing them to perform well in applications beyond standard text-based tasks.

### *2.3. Graph Neural Networks*

Graph neural networks (GNNs) are a widely used approach for learning on graphstructured data and have been applied to various tasks. Early methods focused on leveraging the spectral and spatial properties of graphs. Sperduti and Starita [\[44\]](#page-15-18) first introduced neural networks for directed acyclic graphs, laying the foundation for later developments. Graph convolutional networks (GCNs) [\[8\]](#page-14-7) extended this idea by applying spectral-based convolution to capture node relationships, achieving strong performance in semi-supervised learning. This led to the development of more advanced models such as graph attention networks (GATs) [\[43\]](#page-15-17) and GraphConv [\[45\]](#page-15-19). Additionally, GraphMAE [\[46\]](#page-15-20) introduced an unsupervised learning framework for graph representation learning, further expanding the capabilities of GNNs.

Recently, researchers have explored integrating transformers with GNNs to enhance graph learning. Transformers, with their multi-head attention mechanism, effectively model long-range dependencies, but they struggle with local structures in graphs. To address this, hybrid models combining GCNs and transformers have been introduced. Li et al. [\[47\]](#page-15-21) proposed a model where transformers encode temporal patterns while GCNs capture spatial patterns, improving performance in time series and spatial analysis tasks such as COVID-19 spread prediction. Another key advancement is graph transformer networks (GTNs) from Yun et al. [\[48\]](#page-15-22), which learn meta-path-based connections in heterogeneous graphs. Unlike conventional GNNs, which operate on fixed graph structures, GTNs dynamically generate optimized graph structures tailored to specific tasks.

Despite these advancements, applying standard transformers directly to graphs remains challenging. Transformers are designed for sequential or grid-like data, whereas graphs have irregular and dynamic structures. This makes it difficult for transformers to process graph connectivity effectively. To address this, Shi et al. [\[9\]](#page-14-8) proposed unified message passing (UniMP), a model which combines the benefits of GNNs and transformers while preserving the graph structure. Unlike standard transformers, which use attention to infer relationships between nodes, UniMP explicitly learns graph connections. It employs a message-passing mechanism to prevent the spread of unnecessary information, ensuring more meaningful graph representations. Additionally, UniMP introduces masked label prediction, a training strategy which masks a portion of node labels and predicts them, reducing overfitting and improving semi-supervised learning.

Building on these studies, this paper proposes a new graph encoder which combines the structured learning of a GCN with the flexibility of a graph transformer (UniMP). By integrating the strengths of the GCN for local feature aggregation and the graph transformer for global pattern learning, our approach aims to improve representation learning for complex graph-based tasks.

### <span id="page-4-0"></span>**3. Proposed Method**

In Figure [1,](#page-5-0) the proposed method integrates graph-structured data with textual information within a unified framework to enhance representation learning. The architecture is composed of two core components: a graph encoder and a small language model (SLM). The graph encoder combines a graph convolutional network (GCN) and graph transformer

*Appl. Sci.* **2025**, *15*, 2418 6 of 16

layers, effectively capturing both local structural dependencies and global relationships within the graph. A projection layer aligns the graph embeddings with the embedding space of the SLM. The SLM, leveraging self-attention mechanisms, processes textual attributes associated with the nodes, such as titles, abstracts, or questions. This integration enables the model to jointly utilize structural and semantic information, making it highly effective for tasks requiring a deep understanding of both graph and language data. The following sections provide a detailed explanation of the design and implementation of this approach.

<span id="page-5-0"></span>**Figure 1.** The proposed method for graph prompt tuning combines a graph encoder and a frozen small language model (SLM) to effectively capture both structural and semantic information. The graph encoder, leveraging a GCN and graph transformer layers, is trained (burned) to learn localized and global dependencies, while the frozen SLM processes textual attributes using self-attention mechanisms. This design ensures efficient integration of graph structural information with pretrained semantic embeddings while preserving the SLM's pretrained knowledge.

#### *3.1. Graph Encoder Architecture*

We propose a graph encoder architecture that combines a graph convolutional network (GCN) [\[8\]](#page-14-7) and a graph transformer [\[9\]](#page-14-8) to effectively capture both local structural features and global relationships in graph-structured data. The encoder processes a graph *G* = V, E,**X**,**E** , where V represents the set of *N* nodes, E denotes the edge set, **X** ∈ R*N*×*<sup>F</sup>* is the node feature matrix, and **E** optionally contains the edge attributes. The adjacency matrix of the graph is denoted by **A**.

The encoder consists of *L* layers. In the initial layer, a GCN is employed to capture the localized structural features of the graph. The operation is defined as:

$$\mathbf{H}^{(l+1)} = \sigma \left( \tilde{\mathbf{D}}^{-\frac{1}{2}} \tilde{\mathbf{A}} \tilde{\mathbf{D}}^{-\frac{1}{2}} \mathbf{H}^{(l)} \mathbf{W}^{(l)} \right), \tag{1}$$

where **A**˜ = **A** + **I** includes self-loops, **D**˜ is the degree matrix of **A**˜ , **W**(*l*) is a trainable weight matrix, and *σ* denotes the activation function (ReLU). This operation yields intermediate embeddings **H**(1) that encode localized graph features.

*Appl. Sci.* **2025**, *15*, 2418 7 of 16

For the subsequent layers (*l* = 1, . . . , *L* − 1), the graph transformer is used to capture both local and global dependencies via multi-head attention. The embedding for each node *i* is computed as:

$$\mathbf{H}_{i}^{(l+1)} = \sum_{j \in \mathcal{N}(i)} \alpha_{ij} \mathbf{V}_{j}, \tag{2}$$

where the attention weight *αij* between nodes *i* and *j* is computed by

$$\alpha_{ij} = \operatorname{softmax}\left(\frac{\left(\mathbf{W}_{Q}\mathbf{H}_{i}^{(l)}\right)\left(\mathbf{W}_{K}\mathbf{H}_{j}^{(l)}\right)^{\top}}{\sqrt{d_{k}}}\right). \tag{3}$$

Here, **W***Q*, **W***K*, and **W***<sup>V</sup>* are trainable parameters used to derive the query, key, and value vectors, respectively. For each node *i* and its neighbors *j*, these vectors are computed as:

$$\mathbf{Q}_i = \mathbf{H}_i^{(l)} \mathbf{W}_Q, \quad \mathbf{K}_j = \mathbf{H}_j^{(l)} \mathbf{W}_K, \quad \mathbf{V}_j = \mathbf{H}_j^{(l)} \mathbf{W}_V. \tag{4}$$

In the final layer, the graph transformer output **H**(*L*) is passed through a projection layer based on a multi-layer perceptron (MLP) to generate the representation for each node:

$$\hat{X}^i = \text{MLP}(\mathbf{H}_i^{(L)}). \tag{5}$$

The projection layer, equipped with trainable parameters, ensures that the output dimension aligns with the embedding space of the small language model (SLM), facilitating seamless integration.

This architecture integrates localized graph convolutional learning with attentionbased global aggregation, enabling effective modeling of complex dependencies in graphstructured data. By combining the strengths of the GCN and graph transformer, the model achieves a balance between computational efficiency and expressive power, making it well-suited for tasks requiring joint graph and language understanding.

#### *3.2. SLM Integration for Node Representation*

After encoding the graph structure through the graph encoder, GraphPrompter [\[6\]](#page-14-5) processes the textual information associated with each node. This stage leverages small language models (SLMs), applying different approaches depending on the tuning method. In prompt tuning, the SLM's parameters remain frozen to preserve its pretrained knowledge, and only the graph and text embeddings are updated. In fine-tuning, the SLM's parameters are fully trainable, allowing the model to adapt its entire architecture to both graph and textual data.

For each node *v<sup>i</sup>* , given its corresponding textual attribute *T<sup>i</sup>* (e.g., the title and abstract of a paper in a citation graph), the text is tokenized using the SLM's tokenizer:

$$T_{\text{tokens}} = \text{Tokenizer}(T_i) \tag{6}$$

The tokenizer converts raw text into discrete tokens aligned with the SLM's vocabulary. These tokens are then embedded into a continuous vector space through the SLM's embedding layer:

$$T_{\text{emb}} = \text{Embed}(T_{\text{tokens}}) \in \mathbb{R}^{M \times d_l}$$
 (7)

where *M* represents the sequence length and *d<sup>l</sup>* is the hidden dimension of the SLM. This text embedding captures the semantic meaning and contextual information of the node's textual attributes.

*Appl. Sci.* **2025**, *15*, 2418 8 of 16

The node embeddings *X*ˆ *<sup>i</sup>* produced by the graph encoder are concatenated with the text embeddings *T*emb to form the final representation:

$$Z^{i} = [\hat{X}^{i}, T_{\text{emb}}] \tag{8}$$

This fusion of graph and textual data enables the model to integrate structural features with semantic context, resulting in richer and more expressive node representations. In prompt tuning, this combination leverages the frozen knowledge of the SLM for rapid adaptation, while in fine-tuning, the entire model is refined to better capture complex node relationships and adapt to new domains.

The combined embeddings are processed through the self-attention layers of the SLM, allowing the model to simultaneously learn node-to-node similarities, textual correlations, and graph structural relationships. This multi-faceted learning approach enhances the model's ability to capture subtle semantic nuances which may not be evident from the graph structure alone. Nodes with similar textual attributes are naturally clustered, improving the accuracy of node classification and link prediction tasks.

This approach is particularly effective for heterogeneous data, such as citation networks, where textual attributes are critical for understanding node characteristics. By integrating structural information from the graph with external knowledge embedded in text, the model achieves a deeper understanding of interactions and dependencies, resulting in stronger predictive performance.

A key distinction between node classification and link prediction lies in the type of information processed. Node classification evaluates the features of individual nodes, while link prediction models the attributes and relationships between pairs of nodes, such as source and target nodes. By embedding both structural and textual data, the proposed framework bridges the gap between semantic and structural understanding, enhancing performance across a wide range of graph-based tasks.

### <span id="page-7-0"></span>**4. Experiments**

*4.1. Experimental Set-Up*

# 4.1.1. Datasets and Baseline Models

This study employs the Citeseer and Ogbn-arxiv datasets [\[6\]](#page-14-5) for node classification and link prediction tasks. Other graph benchmark datasets, such as Cora, PubMed, and Ogbnproducts, were excluded due to restricted access or unavailability.

The small language models (SLMs) used in this study are diverse in terms of size and characteristics. The SmolLM series [\[17,](#page-14-15)[25\]](#page-15-2) consists of lightweight models developed using synthetic data generated from the Mistral LLM [\[11\]](#page-14-10). SmolLM-360M is a lightweight model with 360 million parameters designed for general natural language processing (NLP) tasks. SmolLM2-360M, an improved version of SmolLM-360M, aims to enhance performance by refining the pretraining data and architecture. Additionally, SmolLM-360M-Instruct is an instruction-tuned variant of SmolLM-360M optimized for instruction-based text generation and inference tasks. SmolLM2-360M-Instruct, a more advanced instruction-tuned model based on SmolLM2-360M, is designed to achieve better performance in instruction-based tasks. SmolLM2-135M-Instruct, a Hugging Face-developed model, is a further lightweight version of SmolLM2-360M, with 135 million parameters while being optimized for specific tasks through instruction tuning. Nano-Mistral [\[30\]](#page-15-7), another lightweight model, reduces the original Mistral LLM to 170 million parameters, balancing efficiency and performance. Pythia, part of the Pythia Scaling Suite [\[31\]](#page-15-8), is developed to facilitate interpretability studies. This suite includes models of various sizes, ranging from 70 M to 12 B parameters. In this study, we evaluate the 160 M model, containing 160 million parameters.

*Appl. Sci.* **2025**, *15*, 2418 9 of 16

Four tuning methods are applied to the models. The first is prompt tuning, where the original parameters of the SLM are frozen and the model is trained in a manner similar to soft prompt tuning. The second is fine-tuning, in which the parameters of the SLM are partially or fully updated to adapt to specific downstream tasks. The third is prompt tuning (with GCN-T), which employs the proposed graph encoder that combines GCNs and graph transformers to learn graph embeddings, subsequently integrating them into the SLM input for prompt tuning. Finally, fine-tuning (with GCN-T) combines the graph embeddings with the SLM input and fine-tunes the entire model, effectively capturing relationships between the nodes and edges.

In addition to these models, we utilize Llama-2-7B [\[13\]](#page-14-11), a 7 billion parameter large language model developed by Meta. Llama-2-7B demonstrates strong performance in both helpfulness and safety for a wide range of natural language processing tasks. Demonstrating similar performance in graph-related tasks with significantly fewer parameters is a meaningful contribution, emphasizing the potential of parameter-efficient models in resource-constrained environments.

#### 4.1.2. Implementation Details

Each experiment was conducted five times with different random seeds, and the results are reported as the average of these independent runs. The experiments were performed on a Geforce RTX 4090 24GB. Although the Geforce RTX 4090 has less memory compared with the A100, it provides a sufficient computational capacity for SLM-based model tuning.

Notably, the relatively low hardware requirements highlight the suitability of this approach for on-device deployment. The ability to tune and infer small language models (SLMs) effectively on mid-tier GPUs suggests that the proposed methods can be efficiently applied to edge devices or local systems without relying on large-scale cloud infrastructure.

The hyperparameters for the experiments were set in accordance with [\[6\]](#page-14-5). Specific settings included the epoch, layer size, batch size, and learning rate, as described in the referenced study.

We used accuracy as the primary metric to evaluate the performance of the proposed method in both node classification and link prediction tasks [\[6\]](#page-14-5). Accuracy measures the proportion of correct predictions and is calculated as follows:

$$Accuracy_{Node} = \frac{\sum_{i=1}^{N} \mathbb{1}(\hat{y}_i = y_i)}{N}$$
 (9)

where *N* is the total number of nodes, *y*ˆ*<sup>i</sup>* is the predicted label, and *y<sup>i</sup>* is the ground truth label for node *i*, while

$$Accuracy_{Link} = \frac{\sum_{i=1}^{M} \mathbb{1}(\hat{l}_i = l_i)}{M}$$
 (10)

where *M* is the total number of link pairs, ˆ *li* is the predicted link label, and *l<sup>i</sup>* is the ground truth link label.

These metrics provide a clear and reliable measure of the models' performance in graph learning tasks.

#### *4.2. Main Results*

The experimental results for node classification and link prediction tasks on the Citeseer and Ogbn-arxiv datasets are summarized in Table [1.](#page-9-0) We evaluated SmolLM2- 360M-Instruct using four tuning methods: prompt tuning, fine-tuning, prompt tuning (with GCN-T), and fine-tuning (with GCN-T). Additionally, we compared these results

*Appl. Sci.* **2025**, *15*, 2418 10 of 16

with those of the larger Llama-2-7B model, including its prompt tuning (with GCN) and fine-tuning (with GCN) settings.

<span id="page-9-0"></span>**Table 1.** Performance comparison of SmolLM2-360M-Instruct and Llama-2-7B in node classification and link prediction tasks using Citeseer and Ogbn-arxiv datasets. SmolLM2-360M-Instruct showed significant improvements in both the prompt tuning and fine-tuning scenarios when GCN-T was applied, narrowing the performance gap with Llama-2-7B. Llama-2-7B achieved consistently higher accuracy, particularly in model tuning with a GCN, but the enhancements brought on by GCN-T highlight the potential of parameter-efficient models in graph-related tasks.

| Model                 | Method                     | Node Classification |            | Link Prediction |            |
|-----------------------|----------------------------|---------------------|------------|-----------------|------------|
|                       |                            | Citeseer            | Ogbn-Arxiv | Citeseer        | Ogbn-Arxiv |
| smolLM2-360M-Instruct | Prompt tuning              | 50.67               | 26.53      | 46.00           | 40.36      |
|                       | Fine-tuning                | 70.89               | 67.74      | 66.52           | 76.30      |
|                       | Prompt tuning (with GCN-T) | 69.68               | 52.37      | 64.86           | 70.08      |
|                       | Fine-tuning (with GCN-T)   | 73.15               | 68.12      | 84.16           | 80.19      |
| Llama-2-7B            | Prompt tuning              | 70.97               | 71.99      | 88.87           | 69.13      |
|                       | Fine-tuning                | 73.45               | 74.58      | 87.91           | 70.10      |
|                       | Prompt tuning (with GCN)   | 72.29               | 75.04      | 93.49           | 75.28      |
|                       | Fine-tuning (with GCN)     | 73.61               | 75.61      | 91.67           | 73.21      |

The results show that integrating GCN-T significantly improved the performance of the small language models (SLMs). For node classification, smolLM2-360M-Instruct with fine-tuning (with GCN-T) achieved an accuracy of 73.15% on Citeseer and 68.12% on Ogbnarxiv, outperforming standard fine-tuning by 2.26% and 0.38%, respectively. Similarly, prompt tuning (with GCN-T) improved upon standard prompt tuning, yielding a 19.01% increase on Citeseer and a 25.84% increase on Ogbn-arxiv.

For link prediction, the impact of integrating GCN-T was even more evident. Finetuning (with GCN-T) achieved an accuracy of 84.16% on Citeseer and 80.19% on Ogbnarxiv, significantly surpassing both the standard fine-tuning and prompt tuning results. Similarly, prompt tuning (with GCN-T) showed substantial improvements over baseline prompt tuning, highlighting the importance of graph-aware encoding for modeling node relationships and improving performance.

The larger Llama-2-7B model consistently outperformed SmolLM2-360M-Instruct across all tasks, leveraging its higher parameter count. Notably, Llama-2-7B with prompt tuning (with a GCN) achieved the highest link prediction accuracy, reaching 93.49% on Citeseer and 75.28% on Ogbn-arxiv. Fine-tuning (with a GCN) also delivered strong results, reaching 91.67% on Citeseer and 73.21% on Ogbn-arxiv. These results confirm the effectiveness of graph integration in enhancing the performance of larger models.

However, SmolLM2-360M-Instruct with GCN-T integration narrowed the performance gap with Llama-2-7B, especially for tasks requiring efficient parameter usage. For example, the link prediction accuracy of SmolLM2-360M-Instruct with fine-tuning (with GCN-T) on Citeseer was within 7.5% of Llama-2-7B's fine-tuning (with GCN) result, demonstrating the competitiveness of smaller models with structural enhancements.

These findings highlight the effectiveness of the proposed graph encoder in bridging the performance gap between small and large language models. By enabling small models to achieve competitive results with fewer parameters, this approach provides a scalable and efficient solution for graph-related tasks, particularly in resource-constrained environments. *Appl. Sci.* **2025**, *15*, 2418 11 of 16

### *4.3. Ablation Study on Graph Encoders*

This section presents the results of the ablation study conducted on the Citeseer dataset to evaluate the performance of different graph encoder architectures. Table [2](#page-10-0) summarizes the node classification and link prediction results using the SmolLM2-360M-Instruct model with various graph encoders, including the GCN [\[8\]](#page-14-7), GAT [\[43\]](#page-15-17), graph transformer [\[9\]](#page-14-8), and the proposed GCN-T.

<span id="page-10-0"></span>**Table 2.** Performance comparison of different graph encoders (GCN, GAT, graph transformer, and GCN-T) for SmolLM2-360M-Instruct on the Citeseer dataset. GCN-T consistently outperformed other encoders in terms of both node classification and link prediction tasks, highlighting the benefits of integrating convolutional and transformer-based approaches.

| Citeseer              |                              |                     |                 |  |  |  |
|-----------------------|------------------------------|---------------------|-----------------|--|--|--|
| Model                 | Method                       | Node Classification | Link Prediction |  |  |  |
| smolLM2-360M-Instruct | Prompt tuning (with GCN)     | 67.57               |                 |  |  |  |
|                       | Prompt tuning (with GAT)     | 64.40               | 62.89<br>58.07  |  |  |  |
|                       | Prompt tuning (with G-Trans) | 64.71               | 60.03           |  |  |  |
|                       | Prompt tuning (with GCN-T)   | 69.68               | 64.86           |  |  |  |

The results indicate that the proposed graph convolutional network with transformer (GCN-T) outperformed all other encoders across both tasks. GCN-T achieved a node classification accuracy of 69.68% and a link prediction accuracy of 64.86%, outperforming other encoders by a margin of 2–5%. This performance demonstrates GCN-T's ability to effectively integrate localized and global information, making it particularly suitable for tasks like link prediction, which require understanding complex relationships in graph data.

In summary, this study highlights the strengths and limitations of existing graph encoders while demonstrating the advantages of GCN-T. The GCN is highly effective at aggregating localized information from neighboring nodes, making it strong in tasks which rely on local features. However, it struggles to model long-range dependencies, limiting its performance in tasks like link prediction. The GAT improves on the GCN by introducing attention mechanisms which adaptively weigh neighboring nodes, but its performance suffers in deeper graph structures due to noise accumulation. The graph transformer excels at modeling global dependencies using self-attention but lacks precision in capturing fine-grained local structures.

GCN-T addresses these limitations by combining the GCN's ability to capture localized features with the transformer's capacity for modeling global relationships. This integrated design allows GCN-T to excel across diverse graph tasks, providing a balanced and robust framework which effectively bridges the gap between local and global information processing. By leveraging the complementary strengths of the GCN and transformer architectures, GCN-T sets a new benchmark for graph-based learning tasks and demonstrates its capability to handle both node classification and link prediction with superior performance.

#### *4.4. Node Classification with Different Small Language Models (SLMs)*

In this subsection, we evaluate the proposed graph prompt tuning and fine-tuning methods on various small language models (SLMs) using the Citeseer dataset for node classification tasks. The results, presented in Table [3,](#page-11-0) include three SLMs—Nano-Mistral-170M, Pythia-160M, and SmolLM2-135M-Instruct—with evaluations of prompt tuning, fine-tuning, and their respective integration with GCN-T.

*Appl. Sci.* **2025**, *15*, 2418 12 of 16

<span id="page-11-0"></span>**Table 3.** Node classification results on the Citeseer dataset using different small language models (SLMs). The table compares standalone prompt tuning and fine-tuning with their GCN-T integrated counterparts. The results highlight the importance of incorporating graph structural information for improved performance in graph-related tasks.

| Citeseer                   |                            |                     |  |  |  |
|----------------------------|----------------------------|---------------------|--|--|--|
| Model                      | Method                     | Node Classification |  |  |  |
|                            | Prompt tuning              | 31.98               |  |  |  |
|                            | Fine-tuning                | 60.03               |  |  |  |
| Nano-Mistral-170M [30]     | Prompt tuning (with GCN-T) | 55.66               |  |  |  |
|                            | Fine-tuning (with GCN-T)   | 68.78               |  |  |  |
|                            | Prompt tuning              | 1.06                |  |  |  |
|                            | Fine-tuning                | 24.59               |  |  |  |
| Pythia-160M [31]           | Prompt tuning (with GCN-T) | 9.05                |  |  |  |
|                            | Fine-tuning (with GCN-T)   | 32.73               |  |  |  |
|                            | Prompt tuning              | 34.39               |  |  |  |
|                            | Fine-tuning                | 60.78               |  |  |  |
| SmolLM2-135M-Instruct [25] | Prompt tuning (with GCN-T) | 57.92               |  |  |  |
|                            | Fine-tuning (with GCN-T)   | 71.34               |  |  |  |

For the Nano-Mistral-170M model, fine-tuning (with GCN-T) achieved the highest performance at 68.78, while prompt tuning (with GCN-T) recorded a result of 55.66, significantly outperforming standalone prompt tuning (31.98). These results indicate that Nano-Mistral-170M effectively benefits from the incorporation of graph structural information provided by the graph encoder.

In the case of the Pythia-160M model, the results highlight its difficulty in handling graph-related tasks when only textual information is provided. Standalone prompt tuning achieved a notably low performance result of 1.06, demonstrating that the model struggles with graph tasks in the absence of structural information. However, integrating the graph encoder with prompt tuning (prompt tuning with GCN-T) improved the performance to 9.05, and fine-tuning (with GCN-T) further increased it to 32.73. These findings underscore the importance of incorporating graph structural information for improving the performance of the Pythia-160M model in graph-related tasks.

For the SmolLM2-135M-Instruct model, fine-tuning (with GCN-T) achieved the best performance at 71.34, while prompt tuning (with GCN-T) also performed well with a score of 57.92. This demonstrates that SmolLM2-135M-Instruct is highly capable of leveraging the integration of graph structural information through GCN-T.

Overall, the integration of GCN-T with prompt tuning and fine-tuning significantly improves the performance across all models. Notably, models like SmolLM2-135M-Instruct achieved peak performance in node classification tasks, showcasing the effectiveness of graph prompt tuning in utilizing structural information and pretrained semantic embeddings across diverse SLMs.

### *4.5. Comparison of Instruction-Tuned and Non-Instruction-Tuned Models*

Figure [2](#page-12-0) presents a comparison of instruction-tuned and non-instruction-tuned models in the SmolLM and SmolLM2 series for node classification tasks on the Citeseer dataset. The evaluation involved four models: SmolLM-360M, SmolLM-360M-Instruct, SmolLM2- 360M, and SmolLM2-360M-Instruct. Each model was evaluated using prompt tuning, fine tuning, GCN-T-based prompt tuning, and GCN-T-based fine tuning.

<span id="page-12-0"></span>*Appl. Sci.* **2025**, *15*, 2418 13 of 16

**Figure 2.** The graphs compare the node classification accuracy of different tuning methods (prompt tuning, fine-tuning, and GCN-T-based variations) for four models: SmolLM-360M, SmolLM-360M-Instruct, SmolLM2-360M, and SmolLM2-360M-Instruct. Notably, the instruction-tuned models (SmolLM-360M-Instruct and SmolLM2-360M-Instruct) exhibited worse accuracy in prompt tuning compared with their non-instruction-tuned counterparts (SmolLM-360M and SmolLM2-360M). This highlights the limitations of freezing the SLM during prompt tuning for instruction-tuned models, which may be less effective in graph-based tasks without fine-tuning.

The results reveal that instruction-tuned models generally perform better in finetuning scenarios, especially when integrated with GCN-T. Notably, GCN-T-based finetuning consistently achieved the highest performance across all models, leveraging graph structural information to enhance node classification accuracy. In contrast, standard prompt tuning underperformed on instruction-tuned models, such as SmolLM-360M-Instruct and SmolLM2-360M-Instruct, due to the unstructured nature of textual attributes extracted from graph data. These attributes often fail to align with the explicit instruction patterns expected by instruction-tuned models.

GCN-T-based prompt tuning significantly mitigates this issue by incorporating node relationships into the SLM input through graph embeddings. This method enhances the ability of instruction-tuned models to interpret graph data, resulting in consistent improvements over standard prompt tuning. Fine-tuning, on the other hand, effectively adapts the entire model to the graph data, further improving performance, particularly in instruction-tuned models.

These findings underscore the importance of integrating graph embeddings via GCN-T for both instruction-tuned and non-instruction-tuned models. By capturing both local and global graph information, GCN-T-based tuning provides a robust solution for

*Appl. Sci.* **2025**, *15*, 2418 14 of 16

leveraging structural data in graph-based tasks. The results demonstrate that small language models, when enhanced with GCN-T, can achieve competitive performance, even in resource-constrained environments, highlighting the potential of instruction-tuned models for such tasks.

# <span id="page-13-0"></span>**5. Conclusions**

This paper proposed a novel approach based on a graph encoder to address the performance limitations of small language models (SLMs) for graph-related tasks. Ondevice LMs, which rely heavily on auto-regressive learning methods, face significant challenges when processing structured graph data. Our method enables these models to effectively capture the relational and structural characteristics of graph data while adhering to the computational constraints of on-device environments. The experimental results demonstrated improved performance in graph-related tasks, validating the effectiveness of our approach.

However, the proposed method has certain limitations. The graph encoder primarily focuses on relationships with adjacent nodes, limiting its ability to perform multi-hop reasoning across distant nodes in the graph. Additionally, the learning and inference processes lack sufficient interpretability, making it challenging to understand how the model leverages graph structures to reach its decisions. To address this, we plan to explore techniques like attention maps or feature attribution methods, which can show what parts of the graph the model focuses on when making predictions. This would help make the model's reasoning more understandable and transparent.

In future work, we aim to enhance the multi-hop reasoning capabilities of the graph encoder to support more complex relational inference across the graph. We also plan to generalize our method by testing it in a broader range of tasks, such as node classification on unseen datasets and link prediction under varying levels of noise, to evaluate its adaptability. To provide a comprehensive evaluation of our model, we will incorporate additional metrics, such as the F1 score and model robustness, alongside accuracy and computational efficiency, offering deeper insights into its strengths and trade-offs. Furthermore, we will extend our experiments beyond synthetic graph tasks by incorporating real-world graphs into our evaluation. This would allow us to explore the potential of the proposed method in practical applications, such as answering user questions in multi-hop QA and dialog tasks. By addressing these limitations and expanding the scope of our experiments, we hope to extend the applicability of on-device models to a wider range of graph-based applications while ensuring they remain efficient, accurate, and interpretable in resource-constrained environments.

**Author Contributions:** Conceptualization, D.O. (Dongryul Oh) and D.O. (Dongsuk Oh); methodology, D.O. (Dongryul Oh) and D.O. (Dongsuk Oh); software, D.O. (Dongryul Oh) and D.O. (Dongsuk Oh); validation, S.K. and H.K.; formal analysis, S.K. and H.K.; investigation, D.O. (Dongryul Oh), S.K. and H.K.; resources, S.K. and H.K.; data curation, D.O. (Dongryul Oh); writing—original draft preparation, D.O. (Dongryul Oh), S.K., H.K. and D.O. (Dongsuk Oh); writing—review and editing, D.O. (Dongryul Oh), S.K., H.K. and D.O. (Dongsuk Oh); visualization, D.O. (Dongryul Oh); supervision, D.O. (Dongsuk Oh); project administration, D.O. (Dongsuk Oh); funding acquisition, S.K., H.K. and D.O. (Dongsuk Oh). All authors have read and agreed to the published version of the manuscript.

**Funding:** This research was supported by the Kyungpook National University Research Fund, 2022. **Institutional Review Board Statement:** Not applicable.

**Informed Consent Statement:** The requirement for individual informed consent was waived as all data were fully anonymized, with no identifiable personal heath data.

**Data Availability Statement:** We conducted our experiments using the data provided in Liu et al. [\[6\]](#page-14-5). For detailed information regarding the dataset and its usage, please refer to the original publication. *Appl. Sci.* **2025**, *15*, 2418 15 of 16

**Acknowledgments:** This research was conducted as part of a collaborative effort between humanities and engineering scholars, reflecting the interdisciplinary nature of the project.

**Conflicts of Interest:** Dongryul Oh is an employee of the Hyundai Motors Company. The remaining authors declare that the research was conducted in the absence of any commercial or financial relationships that could be construed as a potential conflict of interest.

### **References**

- <span id="page-14-0"></span>1. Xu, J.; Li, Z.; Chen, W.; Wang, Q.; Gao, X.; Cai, Q.; Ling, Z. On-device language models: A comprehensive review. *arXiv* **2024**, arXiv:2409.00088.
- <span id="page-14-1"></span>2. Lu, Z.; Li, X.; Cai, D.; Yi, R.; Liu, F.; Zhang, X.; Lane, N.D.; Xu, M. Small language models: Survey, measurements, and insights. *arXiv* **2024**, arXiv:2409.15790.
- <span id="page-14-2"></span>3. Wang, X.; Dang, T.; Kostakos, V.; Jia, H. Efficient and Personalized Mobile Health Event Prediction via Small Language Models. In Proceedings of the 30th Annual International Conference on Mobile Computing and Networking, Washington, DC, USA, 18–22 November 2024; pp. 2353–2358.
- <span id="page-14-3"></span>4. Chang, K.S.P.; Myers, B.A.; Cahill, G.M.; Simanta, S.; Morris, E.; Lewis, G. Improving structured data entry on mobile devices. In Proceedings of the 26th Annual ACM Symposium on User Interface Software and Technology, St. Andrews, UK, 8–11 October 2013; pp. 75–84.
- <span id="page-14-4"></span>5. Ravi, S.; Kozareva, Z. On-device structured and context partitioned projection networks. In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, Florence, Italy, 28 July–2 August 2019; pp. 3784–3793.
- <span id="page-14-5"></span>6. Liu, Z.; He, X.; Tian, Y.; Chawla, N.V. Can we soft prompt LLMs for graph learning tasks? In Proceedings of the Companion Proceedings of the ACM on Web Conference 2024, Singapore, 13–17 May 2024; pp. 481–484.
- <span id="page-14-6"></span>7. Tang, J.; Yang, Y.; Wei, W.; Shi, L.; Su, L.; Cheng, S.; Yin, D.; Huang, C. Graphgpt: Graph instruction tuning for large language models. In Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval, Washington, DC, USA, 14–18 July 2024; pp. 491–500.
- <span id="page-14-7"></span>8. Kipf, T.N.; Welling, M. Semi-Supervised Classification with Graph Convolutional Networks. In Proceedings of the 5th International Conference on Learning Representations, ICLR 2017, Toulon, France, 24–26 April 2017.
- <span id="page-14-8"></span>9. Shi, Y.; Huang, Z.; Feng, S.; Zhong, H.; Wang, W.; Sun, Y. Masked label prediction: Unified message passing model for semi-supervised classification. *arXiv* **2020**, arXiv:2009.03509.
- <span id="page-14-9"></span>10. Alizadeh, K.; Mirzadeh, I.; Belenko, D.; Khatamifard, K.; Cho, M.; Del Mundo, C.C.; Rastegari, M.; Farajtabar, M. Llm in a flash: Efficient large language model inference with limited memory. *arXiv* **2023**, arXiv:2312.11514.
- <span id="page-14-10"></span>11. Jiang, A.Q.; Sablayrolles, A.; Mensch, A.; Bamford, C.; Chaplot, D.S.; Casas, D.d.l.; Bressand, F.; Lengyel, G.; Lample, G.; Saulnier, L.; et al. Mistral 7B. *arXiv* **2023**, arXiv:2310.06825.
- 12. Team, G.; Mesnard, T.; Hardin, C.; Dadashi, R.; Bhupatiraju, S.; Pathak, S.; Sifre, L.; Rivière, M.; Kale, M.S.; Love, J.; et al. Gemma: Open models based on gemini research and technology. *arXiv* **2024**, arXiv:2403.08295.
- <span id="page-14-11"></span>13. Touvron, H.; Martin, L.; Stone, K.; Albert, P.; Almahairi, A.; Babaei, Y.; Bashlykov, N.; Batra, S.; Bhargava, P.; Bhosale, S.; et al. Llama 2: Open foundation and fine-tuned chat models. *arXiv* **2023**, arXiv:2307.09288.
- <span id="page-14-12"></span>14. Abdin, M.; Aneja, J.; Awadalla, H.; Awadallah, A.; Awan, A.A.; Bach, N.; Bahree, A.; Bakhtiari, A.; Bao, J.; Behl, H.; et al. Phi-3 technical report: A highly capable language model locally on your phone. *arXiv* **2024**, arXiv:2404.14219.
- <span id="page-14-13"></span>15. Bai, J.; Bai, S.; Chu, Y.; Cui, Z.; Dang, K.; Deng, X.; Fan, Y.; Ge, W.; Han, Y.; Huang, F.; et al. Qwen technical report. *arXiv* **2023**, arXiv:2309.16609.
- <span id="page-14-14"></span>16. Ainslie, J.; Lee-Thorp, J.; de Jong, M.; Zemlyanskiy, Y.; Lebrón, F.; Sanghai, S. Gqa: Training generalized multi-query transformer models from multi-head checkpoints. *arXiv* **2023**, arXiv:2305.13245.
- <span id="page-14-15"></span>17. Allal, L.B.; Lozhkov, A.; Bakouch, E.; von Werra, L.; Wolf, T. SmolLM-Blazingly Fast and Remarkably Powerful. *Hugging Face Blog*, 16 July 2024.
- <span id="page-14-16"></span>18. Patel, J.M.; Patel, J.M. Introduction to common crawl datasets. In *Getting Structured Data from the Internet: Running Web Crawlers/Scrapers on a Big Data Production Scale*; Apress: New York, NY, USA, 2020; pp. 277–324.
- <span id="page-14-17"></span>19. Penedo, G.; Kydlíˇcek, H.; Lozhkov, A.; Mitchell, M.; Raffel, C.; Von Werra, L.; Wolf, T. The fineweb datasets: Decanting the web for the finest text data at scale. *arXiv* **2024**, arXiv:2406.17557.
- <span id="page-14-18"></span>20. Hendrycks, D.; Burns, C.; Basart, S.; Zou, A.; Mazeika, M.; Song, D.; Steinhardt, J. Measuring massive multitask language understanding. *arXiv* **2020**, arXiv:2009.03300.
- <span id="page-14-19"></span>21. Joshi, M.; Choi, E.; Weld, D.S.; Zettlemoyer, L. Triviaqa: A large scale distantly supervised challenge dataset for reading comprehension. *arXiv* **2017**, arXiv:1705.03551.
- <span id="page-14-20"></span>22. Clark, P.; Cowhey, I.; Etzioni, O.; Khot, T.; Sabharwal, A.; Schoenick, C.; Tafjord, O. Think you have solved question answering? try arc, the ai2 reasoning challenge. *arXiv* **2018**, arXiv:1803.05457.

*Appl. Sci.* **2025**, *15*, 2418 16 of 16

<span id="page-15-0"></span>23. Bisk, Y.; Zellers, R.; Gao, J.; Choi, Y. Piqa: Reasoning about physical commonsense in natural language. In Proceedings of the AAAI Conference on Artificial Intelligence, New York, NY, USA, 7–12 February 2020; Volume 34, pp. 7432–7439.

- <span id="page-15-1"></span>24. Zellers, R.; Holtzman, A.; Bisk, Y.; Farhadi, A.; Choi, Y. Hellaswag: Can a machine really finish your sentence? *arXiv* **2019**, arXiv:1905.07830.
- <span id="page-15-2"></span>25. Allal, L.B.; Lozhkov, A.; Bakouch, E.; Blázquez, G.M.; Tunstall, L.; Piqueres, A.; Marafioti, A.; Zakka, C.; von Werra, L.; Wolf, T. SmolLM2: When Smol Goes Big–Data-Centric Training of a Small Language Model. *arXiv* **2025**, arXiv:2502.02737
- <span id="page-15-3"></span>26. Li, J.; Fang, A.; Smyrnis, G.; Ivgi, M.; Jordan, M.; Gadre, S.; Bansal, H.; Guha, E.; Keh, S.; Arora, K.; et al. Datacomp-lm: In search of the next generation of training sets for language models. *arXiv* **2024**, arXiv:2406.11794.
- <span id="page-15-4"></span>27. Kocetkov, D.; Li, R.; Allal, L.B.; Li, J.; Mou, C.; Ferrandis, C.M.; Jernite, Y.; Mitchell, M.; Hughes, S.; Wolf, T.; et al. The stack: 3 tb of permissively licensed source code. *arXiv* **2022**, arXiv:2211.15533.
- <span id="page-15-5"></span>28. Cui, G.; Yuan, L.; Ding, N.; Yao, G.; Zhu, W.; Ni, Y.; Xie, G.; Liu, Z.; Sun, M. UltraFeedback: Boosting Language Models with High-quality Feedback. *arXiv* **2023**, arXiv:cs.CL/2310.01377.
- <span id="page-15-6"></span>29. Liu, Z.; Hoang, T.; Zhang, J.; Zhu, M.; Lan, T.; Kokane, S.; Tan, J.; Yao, W.; Liu, Z.; Feng, Y.; et al. APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets. *arXiv* **2024**, arXiv:2406.18518.
- <span id="page-15-7"></span>30. Nano-Mistral. 2025. Available online: <https://huggingface.co/crumb/nano-mistral> (accessed on 18 January 2025).
- <span id="page-15-8"></span>31. Biderman, S.; Schoelkopf, H.; Anthony, Q.G.; Bradley, H.; O'Brien, K.; Hallahan, E.; Khan, M.A.; Purohit, S.; Prashanth, U.S.; Raff, E.; et al. Pythia: A suite for analyzing large language models across training and scaling. In Proceedings of the International Conference on Machine Learning, Honolulu, HI, USA, 23–29 July 2023; pp. 2397–2430.
- <span id="page-15-9"></span>32. Mangrulkar, S.; Gugger, S.; Debut, L.; Belkada, Y.; Paul, S.; Bossan, B. Peft: State-of-the-Art Parameter-Efficient Fine-Tuning Methods. 2022. Available online: <https://github.com/huggingface/peft> (accessed on 14 December 2024).
- <span id="page-15-10"></span>33. Wen, Y.; Jain, N.; Kirchenbauer, J.; Goldblum, M.; Geiping, J.; Goldstein, T. Hard prompts made easy: Gradient-based discrete optimization for prompt tuning and discovery. *Adv. Neural Inf. Process. Syst.* **2024**, *36*, 51008–51025.
- <span id="page-15-11"></span>34. Xu, Y.; An, Q.; Zhang, J.; Li, P.; Nie, Z. Hard Sample Aware Prompt-Tuning. In Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), Toronto, ON, Canada, 1 July 2023; pp. 12356–12369.
- <span id="page-15-12"></span>35. He, S.; Ding, L.; Dong, D.; Zhang, M.; Tao, D. Sparseadapter: An easy approach for improving the parameter-efficiency of adapters. *arXiv* **2022**, arXiv:2210.04284.
- 36. He, J.; Zhou, C.; Ma, X.; Berg-Kirkpatrick, T.; Neubig, G. Towards a unified view of parameter-efficient transfer learning. *arXiv* **2021**, arXiv:2110.04366.
- 37. Chen, J.; Zhang, A.; Shi, X.; Li, M.; Smola, A.; Yang, D. Parameter-efficient fine-tuning design spaces. *arXiv* **2023**, arXiv:2301.01821.
- <span id="page-15-13"></span>38. Wang, Y.; Mukherjee, S.; Liu, X.; Gao, J.; Awadallah, A.H.; Gao, J. Adamix: Mixture-of-adapter for parameter-efficient tuning of large language models. *arXiv* **2022**, arXiv:2205.12410.
- <span id="page-15-14"></span>39. Li, X.L.; Liang, P. Prefix-tuning: Optimizing continuous prompts for generation. *arXiv* **2021**, arXiv:2101.00190.
- 40. Hu, Z.; Wang, L.; Lan, Y.; Xu, W.; Lim, E.P.; Bing, L.; Xu, X.; Poria, S.; Lee, R.K.W. Llm-adapters: An adapter family for parameter-efficient fine-tuning of large language models. *arXiv* **2023**, arXiv:2304.01933.
- <span id="page-15-15"></span>41. Aghajanyan, A.; Zettlemoyer, L.; Gupta, S. Intrinsic dimensionality explains the effectiveness of language model fine-tuning. *arXiv* **2020**, arXiv:2012.13255.
- <span id="page-15-16"></span>42. Scarselli, F.; Gori, M.; Tsoi, A.C.; Hagenbuchner, M.; Monfardini, G. The graph neural network model. *IEEE Trans. Neural Netw.* **2008**, *20*, 61–80. [\[CrossRef\]](http://doi.org/10.1109/TNN.2008.2005605)
- <span id="page-15-17"></span>43. Veliˇckovi´c, P.; Cucurull, G.; Casanova, A.; Romero, A.; Lio, P.; Bengio, Y. Graph attention networks. *arXiv* **2017**, arXiv:1710.10903.
- <span id="page-15-18"></span>44. Sperduti, A.; Starita, A. Supervised neural networks for the classification of structures. *IEEE Trans. Neural Netw.* **1997**, *8*, 714–735. [\[CrossRef\]](http://dx.doi.org/10.1109/72.572108) [\[PubMed\]](http://www.ncbi.nlm.nih.gov/pubmed/18255672)
- <span id="page-15-19"></span>45. Morris, C.; Ritzert, M.; Fey, M.; Hamilton, W.L.; Lenssen, J.E.; Rattan, G.; Grohe, M. Weisfeiler and leman go neural: Higher-order graph neural networks. In Proceedings of the AAAI Conference on Artificial Intelligence, Honolulu, HI, USA, 27 January–1 February 2019; pp. 4602–4609.
- <span id="page-15-20"></span>46. Hou, Z.; Liu, X.; Cen, Y.; Dong, Y.; Yang, H.; Wang, C.; Tang, J. Graphmae: Self-supervised masked graph autoencoders. In Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, Washington, DC, USA, 14–18 August 2022; pp. 594–604.
- <span id="page-15-21"></span>47. Li, Y.; Wang, Y.; Ma, K. Integrating transformer and GCN for COVID-19 forecasting. *Sustainability* **2022**, *14*, 10393. [\[CrossRef\]](http://dx.doi.org/10.3390/su141610393)
- <span id="page-15-22"></span>48. Yun, S.; Jeong, M.; Kim, R.; Kang, J.; Kim, H.J. Graph transformer networks. *Adv. Neural Inf. Process. Syst.* **2019**, *33*, 11983–11993.

**Disclaimer/Publisher's Note:** The statements, opinions and data contained in all publications are solely those of the individual author(s) and contributor(s) and not of MDPI and/or the editor(s). MDPI and/or the editor(s) disclaim responsibility for any injury to people or property resulting from any ideas, methods, instructions or products referred to in the content.