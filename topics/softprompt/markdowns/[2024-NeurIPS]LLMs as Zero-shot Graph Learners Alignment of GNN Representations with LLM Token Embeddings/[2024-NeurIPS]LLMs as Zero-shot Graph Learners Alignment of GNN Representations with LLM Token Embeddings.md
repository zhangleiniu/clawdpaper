# LLMs as Zero-shot Graph Learners: Alignment of GNN Representations with LLM Token Embeddings

Duo Wang Yuan Zuo<sup>∗</sup> Fengzhi Li Junjie Wu

MIIT Key Laboratory of Data Intelligence and Management, Beihang University {wangduo58, zuoyuan, lifengzhi, wujj}@buaa.edu.cn

# Abstract

Zero-shot graph machine learning, especially with graph neural networks (GNNs), has garnered significant interest due to the challenge of scarce labeled data. While methods like self-supervised learning and graph prompt learning have been extensively explored, they often rely on fine-tuning with task-specific labels, limiting their effectiveness in zero-shot scenarios. Inspired by the zero-shot capabilities of instruction-fine-tuned large language models (LLMs), we introduce a novel framework named Token Embedding-Aligned Graph Language Model (TEA-GLM) that leverages LLMs as cross-dataset and cross-task zero-shot learners for graph machine learning. Concretely, we pretrain a GNN, aligning its representations with token embeddings of an LLM. We then train a linear projector that transforms the GNN's representations into a fixed number of graph token embeddings without tuning the LLM. A unified instruction is designed for various graph tasks at different levels, such as node classification (node-level) and link prediction (edge-level). These design choices collectively enhance our method's effectiveness in zero-shot learning, setting it apart from existing methods. Experiments show that our graph token embeddings help the LLM predictor achieve state-of-the-art performance on unseen datasets and tasks compared to other methods using LLMs as predictors. Our code is available at <https://github.com/W-rudder/TEA-GLM>.

# 1 Introduction

Graph Neural Networks (GNNs) have emerged as a pivotal framework in graph machine learning, harnessing the ability to capture intricate message-passing patterns for robust graph representation. These advancements have yielded various GNN architectures, including the Graph Convolution Network (GCN) [\[20\]](#page-10-0), Graph Attention Network (GAT) [\[31\]](#page-11-0), and GraphSAGE [\[11\]](#page-10-1). Despite their efficacy, GNNs often exhibit limited generalization capabilities, struggling to maintain consistent performance when transitioning across different datasets or downstream tasks [\[19\]](#page-10-2). This limitation underscores the necessity for more adaptable and universally applicable models in the graph learning domain.

To mitigate the dependency on labeled data and enhance the resilience of graph models, selfsupervised learning has been widely adopted in GNN training. Techniques such as Deep Graph Infomax (DGI) [\[32\]](#page-11-1) and GraphCL [\[44\]](#page-12-0) have demonstrated effectiveness by leveraging mutual information maximization and contrastive learning, respectively. However, these methods typically require fine-tuning task-specific heads for downstream applications, which can be resource-intensive and limit their practicality in diverse scenarios. Moreover, graph prompt learning enhances GNN generalization by using unified task templates and meta-learning to adapt to various downstream applications [\[25;](#page-11-2) [29\]](#page-11-3), but it often requires extensive fine-tuning and is constrained by the specificity of task types.

<sup>∗</sup>Corresponding author.

In recent years, the remarkable generalization capabilities of Large Language Models (LLMs) have spurred interest in their potential applications within graph machine learning. Some methods attempt to encode graph structures into text for LLM input [\[3;](#page-9-0) [10;](#page-10-3) [33;](#page-11-4) [23\]](#page-10-4), but these approaches often lead to suboptimal outcomes [\[18\]](#page-10-5). Alternatively, using LLMs as enhancers to generate data or node text representations [\[43;](#page-12-1) [48;](#page-12-2) [39;](#page-12-3) [4;](#page-9-1) [24\]](#page-11-5) has shown promise but remains constrained by the inherent reliance on GNNs for prediction. Recent efforts [\[30;](#page-11-6) [2\]](#page-9-2) to use LLMs as predictors have demonstrated potential. However, their performance often remains unstable due to the challenge of producing transferable graph representations that work effectively for LLMs across diverse tasks and datasets.

In light of these challenges, we propose a novel framework named Token Embedding-Aligned Graph Language Model (TEA-GLM). Inspired by the zero-shot capabilities of instruction-fine-tuned LLMs [\[34\]](#page-11-7), TEA-GLM leverages LLMs as cross-dataset and cross-task zero-shot predictors for graph machine learning. The core idea is to pretrain a GNN and align its representations with the token embeddings of an LLM. This alignment enables the GNN to effectively utilize the LLM's pretrained knowledge, allowing it to generalize across different datasets and tasks without task-specific finetuning. Additionally, we train a linear projector to convert graph representations into a fixed number of token embeddings, which are then incorporated into a unified instruction designed for various graph tasks at different levels. Experiments show TEA-GLM achieves superior performance in zero-shot scenarios and when encountering unseen tasks, offering a more generalized and efficient solution for graph zero-shot learning. Our contributions are summarized as follows:

- We introduce TEA-GLM, a novel framework that aligns GNN representations with LLM token embeddings, enabling cross-dataset and cross-task zero-shot learning for graph machine learning.
- We propose a linear projector that maps graph representations into a fixed number of graph token embeddings. These embeddings are incorporated into a unified instruction designed for various graph tasks at different levels, enhancing the model's generalization capabilities.
- Our extensive experiments demonstrate that TEA-GLM significantly outperforms state-of-the-art methods on unseen datasets and tasks.

# 2 Methodology

In this section, we introduce TEA-GLM, a novel framework designed for cross-dataset and cross-task zero-shot graph machine learning. TEA-GLM consists of two main components: a Graph Neural Network (GNN) to derive node representations from the graph, and a Large Language Model (LLM) to perform zero-shot tasks such as node classification and link prediction. Our methodology involves two key stages: enhanced self-supervised learning of the GNN, where feature-wise contrastive learning with LLM's token embeddings is proposed, and training a linear projector to map graph representations into a fixed number of graph token embeddings by designing an instruction that is suitable for various graph tasks at different levels. The framework of our proposed method is illustrated in Fig. [1.](#page-2-0)

#### 2.1 Notations

Formally, a graph is denoted as G = (V, E, A, X), where V = v1, v2, . . . , v|V| with |V| = N indicating the total number of nodes and E = e1, e2, . . . , e|E| representing the sets of nodes and edges, respectively. The adjacency matrix is denoted as A ∈ R <sup>N</sup>×<sup>N</sup> , with Aij = 1 iff (v<sup>i</sup> , v<sup>j</sup> ) ∈ E. The feature matrix X ∈ R <sup>N</sup>×F<sup>N</sup> contains the attribute or feature information associated with each node, where x<sup>i</sup> ∈ R <sup>F</sup><sup>N</sup> is the feature of v<sup>i</sup> , and F<sup>N</sup> represents the dimensionality of features.

#### 2.2 Token embeddings-aligned graph self-supervised learning

Given the increasing model sizes and data volumes in recent years, self-supervised learning has become a prominent research focus due to the scarcity of labeled data. In this context, we propose a contrastive learning method to obtain more transferable node representations suitable for use with large language models (LLMs). Our approach leverages instance-wise contrastive learning and introduces a feature-wise contrastive learning method that maps node representations to the textual embedding space of the LLM.

<span id="page-2-0"></span>Figure 1: Framework of TEA-GLM

#### 2.2.1 Instance-wise contrastive learning with structural information

To alleviate the need for labeled data and enhance model generalization capability, we employ self-supervised learning for pre-training. To better extract structural information from the graph, we follow the work of [\[52\]](#page-12-4) to generate two views of G, denoted as G<sup>1</sup> and G2, for contrastive learning. Specifically, we adopt the Removing Edges (RE) and Masking Node Features (MF) methods to generate different views. The RE strategy samples a random masking matrix <sup>R</sup><sup>e</sup> ∈ {0, <sup>1</sup>} N×N to mask the raw adjacency matrix, computed as:

$$\widetilde{\mathbf{A}} = \mathbf{A} \circ \widetilde{\mathbf{R}},\tag{1}$$

where ◦ denotes the Hadamard product. The MF strategy samples a random mask vector <sup>m</sup><sup>f</sup> ∈ {0, <sup>1</sup>} F . The generated node features <sup>X</sup><sup>e</sup> are computed by:

$$\widetilde{\mathbf{X}} = [x_1 \circ \widetilde{m}; x_2 \circ \widetilde{m}; \dots; x_N \circ \widetilde{m}].$$
 (2)

Thus, we obtain two views of G, denoted as G<sup>1</sup> = <sup>X</sup><sup>e</sup> <sup>1</sup>, <sup>A</sup><sup>e</sup> <sup>1</sup> and G<sup>2</sup> = <sup>X</sup><sup>e</sup> <sup>2</sup>, <sup>A</sup><sup>e</sup> <sup>2</sup> . Then, we use a graph encoder to derive node representations:

$$\mathbf{U}_* = f_{\text{GNN}}\left(\widetilde{\mathbf{X}}_*, \widetilde{\mathbf{A}}_*\right) \in \mathbb{R}^{N \times F_U}, \tag{3}$$

Where F<sup>U</sup> is the dimension size of node representations. Here, ∗ ∈ {1, 2} represents different views of the graph.

We employ a contrastive objective to distinguish the embeddings of the same node in these two different views from other node embeddings. For node v<sup>i</sup> , its node embedding generated in one view, ui, is treated as the anchor, while the embedding generated in the other view, u<sup>i</sup> ′ , forms the positive sample. Embeddings of other nodes in the same view are regarded as intra-view negative samples, while embeddings of other nodes in the other view are regarded as inter-view negative samples. The contrastive loss is defined as:

<span id="page-2-1"></span>
$$\ell\left(\boldsymbol{u_{i}},\boldsymbol{u_{i}}'\right) = \log \frac{e^{\theta\left(\boldsymbol{u_{i}},\boldsymbol{u_{i}}'\right)/\tau}}{\underbrace{e^{\theta\left(\boldsymbol{u_{i}},\boldsymbol{u_{i}}'\right)/\tau}}_{\text{the positive pair}} + \underbrace{\sum_{j=1}^{N} 1_{[j\neq i]} e^{\theta\left(\boldsymbol{u_{i}},\boldsymbol{u_{j}}\right)/\tau}}_{\text{intra-view negative pairs}} + \underbrace{\sum_{j=1}^{N} 1_{[j\neq i]} e^{\theta\left(\boldsymbol{u_{i}},\boldsymbol{u_{j}}'\right)/\tau}}_{\text{intra-view negative pairs}},$$
(4)

where 1[j̸=i] ∈ {0, 1} is an indicator function that equals 1 iff j ̸= i, θ (·, ·) is the cosine similarity function, and τ is a temperature parameter. The loss for the other view is similarly defined, and the overall objective Lins is the average of all instances:

$$\mathcal{L}_{ins} = \frac{1}{2N} \sum_{i=1}^{N} \left[ \ell \left( \boldsymbol{u_i}, \boldsymbol{u_i}' \right) + \ell \left( \boldsymbol{u_i}', \boldsymbol{u_i} \right) \right]. \tag{5}$$

To enhance the scalability of our method for large-scale graphs, we employ the subsampling approach proposed by [\[11\]](#page-10-1). Both the RE and MF methods, along with the loss function described in Equation [4,](#page-2-1) are seamlessly adaptable to the sampled subgraphs.

#### 2.2.2 Feature-wise contrastive learning with token embeddings

Instance-wise contrastive learning relies heavily on individual instances, which can cause transfer issues when transitioning to other datasets. Moreover, there is a significant gap between the obtained node representations and the semantic space of LLMs. To address these issues, we propose featurewise contrastive learning with token embeddings.

Feature-wise contrastive loss breaks the independence between instances. For the feature matrix U∗, we denote the columns in different views as m<sup>i</sup> ∈ U<sup>⊤</sup> 1 and n<sup>i</sup> ∈ U<sup>⊤</sup> 2 . Here, mi, n<sup>i</sup> ∈ R <sup>N</sup> . The loss is denoted as Lf ea, and is calculated as:

<span id="page-3-0"></span>
$$\mathcal{L}_{fea} = \frac{1}{F_U} \sum_{i=1}^{F_U} \log \frac{e^{\theta(\boldsymbol{m_i}, \boldsymbol{n_i})/\tau}}{\sum_{j=1}^{F_U} \left[ e^{\theta(\boldsymbol{m_i}, \boldsymbol{m_j})/\tau} + e^{\theta(\boldsymbol{m_i}, \boldsymbol{n_j})/\tau} \right]}.$$
 (6)

To map node representations to the semantic space of LLMs, we use the principal components of the token embeddings of LLMs as coordinate axes. This approach ensures that the representations of similar instances are closely aligned in the textual embedding space. This helps alleviate the inconsistency in optimization objectives during graph self-supervised learning due to the gap between node representations and the text embedding space.

Specifically, we first use principal component analysis (PCA) to obtain the P principal components, denoted as C ∈ R <sup>P</sup> <sup>×</sup>F<sup>L</sup> , where F<sup>L</sup> is the dimension size of token embeddings of LLM. Then, we map node representations by:

$$\widetilde{\mathbf{U}}_* = \mathbf{U}_* \times \mathbf{C}^\top. \tag{7}$$

To map the node representations obtained from the GNN using principal components, we set the output dimension of the GNN to be equal to the token embeddings' dimension (i.e., F<sup>U</sup> = FL). The columns of the mapped feature matrix <sup>U</sup><sup>e</sup> <sup>∗</sup>, denoted as <sup>m</sup>f<sup>i</sup> and <sup>n</sup>e<sup>i</sup> , are fed into Lf ea. Therefore, the final contrastive loss for graph self-supervised learning is the average of Equation [4](#page-2-1) and Equation [6:](#page-3-0)

<span id="page-3-1"></span>
$$\mathcal{L} = \frac{1}{2} \left( \mathcal{L}_{ins} + \mathcal{L}_{fea} \right). \tag{8}$$

*Remark:* The introduction of feature-wise contrastive learning with token embeddings successfully addresses the semantic space discrepancy between graph node representations and LLM token embeddings. Our method enables the direct and simple use of graph structural and text information obtained by GNN in LLMs, thereby avoiding the significant generalization loss associated with complex modality alignment training during the fine-tuning process. Its role in fine-tuning will be further described in Sec. [2.3.2](#page-4-0) and validated by experiments. Additionally, the feature-wise contrastive method itself exhibits stronger generalization, allowing it to perform well on unseen instances (or tasks) rather than relying on trained instances (or tasks).

#### 2.3 Alignment tuning

The development of LLMs has introduced a new paradigm for graph machine learning. However, existing research [\[18\]](#page-10-5) indicates that LLMs alone cannot fully comprehend graph structures and their underlying information. To enable LLMs to more effectively capture information and improve their performance in cross-dataset and cross-task zero-shot learning, it is essential to design specific methods for LLMs to incorporate graph information suitably. To this end, we propose an alignment tuning method that includes specially designed instructions for various graph tasks at different levels, as well as a graph representation to graph token embeddings mechanism to integrate graph information.

#### <span id="page-3-2"></span>2.3.1 Instructions design

The instruction we designed can be divided into two parts: one part provides graph information, and the other part describes the task. Here, we take a citation graph as an example, where nodes are papers, and relations are citations, to introduce the instruction.

Graph information provision The graph information provision in the instructions for node, edge, and graph-level tasks is presented as follows: *Given the representation of a paper/two papers/a paper set:* ⟨graph⟩*, with the following information:\nTitle: First Paper:* {title1} *...\n*, where ⟨graph⟩ is the placeholder for graph inputs (see Sect. [2.3.2\)](#page-4-0), and {title1} is the node text information.

Note that, different from most work which use LLM as a predictor, the instruction we designed uses only the title of a paper node, excluding more extensive textual information such as its abstract or description. In fact, reducing the amount of input text not only does not decrease the model's performance but actually improves it. [\[18\]](#page-10-5) confirmed through experiments that LLMs benefit from structural information only when the target node lacks sufficient phrases for reasonable predictions. Therefore, using only titles as text input can help LLMs extract more critical information from graph information. The complete instruction for the tasks of node classification and link prediction in citation networks is shown in Appendix [D.](#page-16-0)

Task description To achieve cross-dataset capability, where the model can be trained on one graph dataset and then perform reasoning on any other dataset, the instruction is designed to include not only the task description itself but also the set of alternative answers. Using the node classification task on the Arxiv dataset (see Sect. [3.1\)](#page-5-0) as an example, the instruction is structured as follows: *Which arXiv CS sub-category does this paper belong to? Please directly give the most likely answer from the following sub-categories:* {ans}, where {ans} represents the set of alternative answers, which varies across datasets. Including alternative answers enables the model to learn the task of "reasoning the answer from a given set according to the task" rather than memorizing answers for a particular dataset, thus facilitating reasoning across datasets.

#### <span id="page-4-0"></span>2.3.2 Graph token embeddings

The token embeddings of graph mentioned previously, *i.e.*, ⟨graph⟩, are crucial for incorporating graph information and enabling the model's generalization. We use a projector to map central node representations into K graph token embeddings and replace ⟨graph⟩ with these tokens. Kindly note that, we map the representations to fixed number of token embeddings regardless of the task type. For example, for node-level tasks, we map the central node representation to K token embeddings; for edge-level tasks, we pool the representations of the two nodes of the target edge and then map this pooled representation to K token embeddings; for graph-level tasks, similar approach can be applied. In this way, we unify the instruction of graph tasks at different levels. Thanks to the text-aligned contrastive learning, a linear projector is enough to capture the map relationship without tuning LLM:

$$\mathbf{H}_{token} = f_{\text{Linear}} \left( \mathbf{u_i} \right) \tag{9}$$

where u<sup>i</sup> ∈ U, Htoken ∈ R <sup>K</sup>×F<sup>L</sup> , F<sup>L</sup> is the dimension size of token embedding of LLM, and fLinear(·) is a linear layer.

*Remark:* This approach offers three primary advantages: (i) When handling tasks at different levels, the changes to the instructions are minimal. This consistency facilitates the transfer of knowledge learned during training to unseen tasks in large language models (LLMs); (ii) The fixed number of token embeddings can be seen as a conditional soft prompt. Unlike traditional soft prompts, learning at the instance level reduces the risk of overfitting to specific datasets or tasks, thereby enhancing generalization to unseen datasets and tasks; (iii) Different from current work which intends to include the representations of all nodes in the subgraph, we only map the representations of the central node to tokens, since there has enough information carried by message passing of GNN. This method is more efficient, and it offers greater generalizability and practicality.

#### 2.3.3 Training and evaluation strategy

To ensure compatibility and facilitate comparisons across various datasets, we map the node features into a consistent vector space. Specifically, we employ a pretrained BERT model [\[8\]](#page-9-3) to encode the raw text associated with each node, thereby generating the node features. We then pretrain the graph model using contrastive learning with the loss function defined in Equation [8](#page-3-1) on a single dataset. After pretraining, the model parameters are fixed. We utilize the pretrained model to obtain node representations and follow the instructions in Section [2.3.1](#page-3-2) to train the linear projector on specific tasks within the same dataset. Finally, we evaluate the performance of our model on unseen datasets and tasks. Throughout all phases, the parameters of the language model remain fixed. We use GraphSAGE [\[11\]](#page-10-1) as our graph encoder and Vicuna-7B-v1.5 [\[7\]](#page-9-4) as the foundational language model.

# 3 Experimental results

In this section, comprehensive experiments are conducted to validate the effectiveness of TEA-GLM. These experiments aim to investigate the following research questions:

RQ1: How effective is TEA-GLM in handling the cross-dataset zero-shot learning problem?

RQ2: How well does TEA-GLM transfer knowledge when adapted to an unseen task and dataset in a zero-shot setting?

RQ3: What is the contribution of the feature-wise contrastive learning and graph token embeddings to the zero-shot learning ability of TEA-GLM?

#### <span id="page-5-0"></span>3.1 Experimental setup

Datasets We test TEA-GLM across eight widely used datasets spanning two distinct domains. Within the citation domain, we employ Arxiv [\[17\]](#page-10-6), Pubmed [\[13\]](#page-10-7), and an expanded version of Cora [\[35\]](#page-11-8) with an increased range of classes and larger scale. In these datasets, each node represents an individual paper, with edges indicating citation relationships. In the e-commerce domain, we utilize datasets from the TAG benchmark [\[41\]](#page-12-5), including Children (Book-Children), History (Book-History), Computer (Ele-Computer), Photo (Ele-Photo), and Sports (Sports-Fitness). Here, nodes represent distinct products, while edges denote co-viewing or co-purchasing between two products. Appendix [A](#page-14-0) presents the statistics for these datasets.

Baselines We conduct a comprehensive comparison of TEA-GLM with various categories of baseline methods: (i) Non-graph neural network approaches, such as MLP, which employs a Multilayer Perceptron for node representation; (ii) Supervised methods, including GCN [\[20\]](#page-10-0), GraphSAGE [\[11\]](#page-10-1), and GAT [\[31\]](#page-11-0); (iii) Self-supervised methods like DGI [\[32\]](#page-11-1), which maximizes mutual information to learn node representations without relying on ground truth labels; (iv) Graph knowledge distillation frameworks: GKD [\[42\]](#page-12-6), which distills knowledge from a teacher GNN trained on a complete graph to a student GNN operating on a smaller or sparser graph; GLNN [\[51\]](#page-12-7), a method combining the advantages of graph neural networks and MLPs using knowledge distillation, aimed at reducing dependency on the inference graph; (v) Graph transformer networks, including NodeFormer [\[36\]](#page-11-9) and DIFFormer [\[37\]](#page-11-10); (vi) Large language models, such as Vicuna-7B-v1.5; (vii) The latest models equipped with transfer and zero-shot capabilities, such as OFA [\[24\]](#page-11-5), GraphGPT [\[30\]](#page-11-6), and LLaGA [\[2\]](#page-9-2).

Implementation details For datasets within the citation domain, we follow the data split methodology outlined in GraphGPT [\[30\]](#page-11-6). For those within the e-commerce domain, we utilize scripts provided by the TAG benchmark [\[41\]](#page-12-5) to generate data splits. To ensure comparability among different methods, identical data splits are applied to all models. To assess the performance of TEA-GLM, we employ three commonly adopted evaluation metrics: Accuracy and Macro F1 for node classification, and AUC (Area Under the Curve) for link prediction. To ensure result robustness, we conduct five experiments with random seed values ranging from 0 to 4 and report the mean and standard deviation of the results. Due to the limited number of pages, several experimental results, such as Macro F1 results of node classification (Appendix [B.2\)](#page-14-1), legality rate of valid answers produced by the LLM (Appendix [B.1\)](#page-14-2), and parameter sensitivity analysis (Appendix [C\)](#page-15-0), are reported in Appendix.

In the pre-training phase of the GNN, we set the GNN layers to 2. We use a batch size of 512 for 60 epochs and a learning rate of 2 × 10<sup>−</sup><sup>2</sup> . During the training of the linear projector, we configure a batch size of 2 per GPU for one epoch, with a learning rate of 1 × 10<sup>−</sup><sup>3</sup> . The Adam optimizer is employed for all approaches. For baseline models, we adjust hyperparameters and utilize the optimal settings. All experiments are conducted on 2 NVIDIA A100 GPUs with 80GB memory each, using CUDA version 11.7.

#### 3.2 Cross-dataset zero-shot ability (RQ1)

We train all methods on the Arxiv and Computer, respectively, followed by an evaluation of their zero-shot performance on datasets from the same domain. Zero-shot learning presents challenges for GNN-based models, particularly regarding variations in the number of classes across different datasets. To address this, we adopt the setting outlined in GraphGPT [\[30\]](#page-11-6). For each target dataset, we utilize the GNN backbone trained on the source dataset along with a classifier trained with target data, typically a linear layer. Due to the considerable time cost associated with training and evaluating

<span id="page-6-0"></span>Table 1: Zero-shot accuracy on citation and e-commerce datasets (bold highlights the best result across all methods, while underline highlights the second-best results)

| Model type | Model                      |             | Citation                            | E-commerce                          |             |             |             |  |
|------------|----------------------------|-------------|-------------------------------------|-------------------------------------|-------------|-------------|-------------|--|
|            |                            | Pubmed      | Cora                                | Children                            | History     | Photo       | Sports      |  |
|            | MLP                        | 0.323±0.027 | 0.021±0.006                         | 0.029±0.037                         | 0.080±0.041 | 0.110±0.070 | 0.042±0.021 |  |
|            | GCN                        | 0.288±0.092 | 0.017±0.004                         | 0.030±0.018                         | 0.063±0.042 | 0.103±0.047 | 0.042±0.025 |  |
|            | GraphSAGE                  | 0.316±0.058 | 0.014±0.007                         | 0.008±0.007                         | 0.195±0.206 | 0.056±0.055 | 0.051±0.015 |  |
|            | GAT                        | 0.343±0.064 | 0.016±0.004                         | 0.086±0.084                         | 0.172±0.098 | 0.050±0.027 | 0.142±0.138 |  |
| GNN as     | DGI                        | 0.329±0.103 | 0.026±0.009                         | 0.082±0.035                         | 0.218±0.168 | 0.224±0.127 | 0.049±0.017 |  |
| predictor  | GKD                        | 0.399±0.033 | 0.042±0.008                         | 0.202±0.064                         | 0.339±0.138 | 0.166±0.086 | 0.208±0.077 |  |
|            | GLNN                       | 0.390±0.011 | 0.031±0.006                         | 0.187±0.012                         | 0.283±0.021 | 0.403±0.019 | 0.317±0.048 |  |
|            | NodeFormer                 | 0.308±0.093 | 0.016±0.007                         | 0.048±0.028                         | 0.168±0.127 | 0.073±0.015 | 0.165±0.057 |  |
|            | DIFFormer                  | 0.361±0.071 | 0.029±0.014                         | 0.129±0.030                         | 0.275±0.171 | 0.321±0.055 | 0.306±0.131 |  |
|            | OFA                        | 0.314±0.059 | 0.130±0.019                         | 0.064±0.086                         | 0.052±0.049 | 0.340±0.026 | 0.101±0.071 |  |
|            | Vicuna-7B-v1.5 0.719±0.010 |             | 0.156±0.001                         | 0.270±0.001 0.363±0.001 0.378±0.004 |             |             | 0.370±0.001 |  |
| LLM as     | Vicuna-7B-SPT 0.768±0.036  |             | 0.168±0.018                         | 0.227±0.015                         | 0.281±0.088 | 0.350±0.061 | 0.230±0.018 |  |
| predictor  | GraphGPT-std               | 0.701       | 0.126                               | -                                   | -           | -           | -           |  |
|            | GraphGPT-cot               | 0.521       | 0.181                               | -                                   | -           | -           | -           |  |
|            | LLaGA                      |             | 0.793±0.036 0.168±0.032 0.199±0.007 |                                     | 0.146±0.067 | 0.276±0.069 | 0.352±0.033 |  |
|            | TEA-GLM                    | 0.848±0.010 | 0.202±0.014                         | 0.271±0.010                         | 0.528±0.058 | 0.497±0.027 | 0.404±0.010 |  |

GraphGPT on e-commerce datasets, we only report its performance on citation datasets as provided in their paper. "-std" and "-cot" denote the use of the standard procedure of dual-stage graph instruction tuning and COT instruction datasets generated by LLM, respectively. To demonstrate the difference between our work and Soft Prompt Tuning, we fine-tuned vicuna-7b-v1.5 using Soft Prompt and reported the results. The Accuracy results are presented in Table [1.](#page-6-0) As mentioned earlier, we report the Macro F1 results in Appendix [B.2](#page-14-1) and report results on two training datasets in Appendix [B.3.](#page-15-1)

The results clearly demonstrate that TEA-GLM outperforms all state-of-the-art (SOTA) models, resulting in significant improvements. Comparative analysis with baseline models across all datasets highlights the robust generalization capability of TEA-GLM. Models utilizing GNN as a predictor face challenges in achieving cross-dataset transferability with traditional supervised and self-supervised learning methods. Even recently developed robust GNN-based models, such as NodeFormer, DIF-Former, and GKD, encounter similar issues. In the case of OFA, a recent framework for cross-domain learning, strong transferability is observed between topic-related datasets such as Arxiv and Cora (both related to computer science). Nevertheless, its generalization performance notably decreases on datasets with lower topic relevance, such as those in the e-commerce domain.

LLM-based solutions, such as Vicuna-7B, demonstrate consistent performance across various datasets. Nevertheless, their predictive capabilities are confined to text information alone. Vicuna-7B-SPT also fails to achieve transferability on e-commerce datasets, indicating that soft prompt tuning alone is insufficient when relying solely on node texts. This suggests that graph tokens indeed contain transferable graph information, enabling the LLM to make more accurate predictions. In contrast, GNN-LLM-combined solutions that use LLM as a predictor demonstrate generalization ability but often face limitations. For instance, GraphGPT tends to underperform compared to Vicuna-7B, due to the lack of a graph foundation model. Instead of relying on a graph foundation model, LLaGA directly maps node representations without GNN and can generalize on citation datasets. However, it demonstrates limited generalization capability across e-commerce datasets, which are more challenging due to highly irrelevant topics. TEA-GLM, on the other hand, utilizes principal components of token embeddings of LLMs to constrain representations learned by GNN, helping the graph representations well transfer to other datasets. Experimental results validate the superior generalization capabilities of TEA-GLM, achieved with less textual data and fewer parameters.

#### 3.3 Cross-task zero-shot ability (RQ2)

We employ models trained on node classification tasks directly for link prediction tasks without any fine-tuning. We omit the comparison with models utilizing GNN as a predictor, as conducting cross-task evaluation of these models without fine-tuning poses a significant challenge, given that different tasks typically correspond to different task heads. Here, we contrast TEA-GLM with OFA, which similarly enables cross-task testing without the need for fine-tuning. Additionally, we compare TEA-GLM with Vicuna-7B and methods that utilize LLM as a predictor, such as GraphGPT and

<span id="page-7-1"></span>Table 2: AUC of link prediction (Cross-task)

<span id="page-7-0"></span>

| Model          |       | Citation |       | E-commerce |         |          |       |        |
|----------------|-------|----------|-------|------------|---------|----------|-------|--------|
|                | Arxiv | Pubmed   | Cora  | Children   | History | Computer | Photo | Sports |
| OFA            | 0.469 | 0.481    | 0.492 | 0.484      | 0.431   | 0.461    | 0.459 | 0.517  |
| Vicuna-7B-v1.5 | 0.513 | 0.543    | 0.527 | 0.500      | 0.515   | 0.502    | 0.501 | 0.502  |
| Vicuna-7B-SPT  | 0.537 | 0.535    | 0.565 | 0.544      | 0.543   | 0.509    | 0.501 | 0.508  |
| GraphGPT-std   | 0.649 | 0.501    | 0.520 | -          | -       | -        | -     | -      |
| LLaGA          | 0.570 | 0.569    | 0.537 | 0.422      | 0.449   | 0.479    | 0.478 | 0.597  |
| TEA-GLM        | 0.657 | 0.689    | 0.586 | 0.571      | 0.579   | 0.554    | 0.545 | 0.553  |

Figure 2: Ablation study results ("Seen datasets" are used to train the GNN and linear projector, while "unseen datasets" are not. "Unseen task" means the model wasn't trained for link prediction.)

LLaGA. For GraphGPT, we utilize the checkpoint released by the author trained on Arxiv and report the results on citation datasets. The results are reported in Table [2.](#page-7-0)

In the case of OFA, although this framework facilitates cross-domain and cross-task learning, it exhibits negative transfer when lacking task-relevant data, particularly on unseen tasks. Benefiting from the generalization capability of large language models, both the fine-tuned and non-fine-tuned versions of Vicuna do not experience negative transfer. However, due to the absence of graph information, its predictions often appear random. Conversely, GraphGPT shows transferability with familiar datasets, yet its performance declines when dealing with unseen datasets (Pubmed and Cora). Due to the absence of GNN for filtering and aggregating graph information, LLaGA demonstrates unstable performance. While it exhibits cross-task transferability on citation datasets, its performance is poor on most e-commerce datasets. In contrast, TEA-GLM consistently outperforms all baseline methods on both unseen datasets and tasks, except for the results on Sports, indicating the stronger generalization ability of TEA-GLM.

### 3.4 Ablation study (RQ3)

We conduct an ablation study to discuss two key components of our model: feature-wise contrastive learning and graph token embeddings. Here, we directly remove these two components from our model and then test the model's performance on cross-dataset and cross-task evaluations. The results are shown in Figure [2.](#page-7-1) "w/o FC" means that we pretrain the GNN without feature-wise contrastive learning, while "w/o GT" means predicting without graph token embeddings.

Without graph token embeddings, large language models lack crucial information from the graph, leading to a significant decline in performance on both node-level and edge-level tasks. GNNs pre-trained with feature-wise contrastive learning can obtain node representations aligned with the text space, enabling cross-dataset and cross-task generalization through a simple linear layer. When the feature-wise constraint for pre-training is absent, the model's performance on the seen datasets (Arxiv and Computer) for the training task improves slightly. However, its performance on unseen datasets declines. Although it remains relatively stable when handling tasks of the same category, its performance decreases notably when dealing with unseen tasks (link prediction). These results indicate that alignment between graph representation and LLM's token embeddings via feature-wise contrastive learning is important for cross-task zero-shot transfer.

# 4 Related work

#### 4.1 Graph neural networks

In the field of graph machine learning, Graph Neural Networks (GNNs) have garnered significant attention [\[5;](#page-9-5) [22;](#page-10-8) [28;](#page-11-11) [40;](#page-12-8) [9;](#page-10-9) [6;](#page-9-6) [46;](#page-12-9) [1\]](#page-9-7). The primary strategy of most GNNs is to capture underlying message-passing patterns for graph representation. Several effective neural network architectures have been proposed, such as Graph Attention Network (GAT) [\[31\]](#page-11-0), Graph Convolution Network (GCN) [\[20\]](#page-10-0), and GraphSAGE [\[11\]](#page-10-1). Recently, there has been a surge of interest in exploring transformer-based encoders for graph machine learning [\[49;](#page-12-10) [45;](#page-12-11) [36;](#page-11-9) [37\]](#page-11-10). However, a notable limitation of GNNs is their generalization capability. Typically, GNNs are trained on specific tasks within particular datasets, and when faced with new datasets or tasks, they often struggle to consistently perform well across different datasets or downstream tasks [\[19\]](#page-10-2).

#### 4.2 Self-supervised learning and prompt-tuning for GNNs

To alleviate the demand for labeled data and enhance the robustness of graph models, self-supervised learning is commonly employed in GNN training [\[38;](#page-12-12) [52;](#page-12-4) [12\]](#page-10-10). Methods like Deep Graph Infomax (DGI) [\[32\]](#page-11-1) utilize mutual information maximization for pre-training. Other approaches, such as GraphCL [\[44\]](#page-12-0), GCA [\[53\]](#page-13-0), GCC [\[26\]](#page-11-12), and JOAO [\[47\]](#page-12-13), learn node representations by contrasting positive and negative samples. GraphMAE [\[15;](#page-10-11) [16\]](#page-10-12), on the other hand, learns representations by generating samples that resemble the original graph structure. However, these methods typically require fine-tuning the task-specific heads for downstream applications.

Various methods have explored the use of prompt techniques to enhance the generalization of GNNs. To address the inconsistency between pre-training and downstream task objectives, GraphPrompt [\[25\]](#page-11-2) proposes a unified task template applicable to both stages. Additionally, ProG [\[29\]](#page-11-3) reformulates various task types into a unified graph-level representation and employs meta-learning techniques to enhance multi-task learning capabilities. However, whether through self-supervised learning or graph prompt methods, fine-tuning is often necessary when handling new datasets. Moreover, when confronted with datasets containing varying numbers of categories, retraining of task heads is required to achieve optimal performance.

#### 4.3 Large language models for graphs

With the rapid advancement of Large Language Models (LLMs) and their remarkable generalization capabilities, leveraging LLMs to address transferability issues in graph machine learning has garnered significant attention [\[10;](#page-10-3) [14\]](#page-10-13). Some methods represent graph structure information as text input to LLMs [\[3;](#page-9-0) [33;](#page-11-4) [23\]](#page-10-4); however, this approach often leads to suboptimal solutions [\[18\]](#page-10-5). Another paradigm involves using LLMs as enhancers [\[43;](#page-12-1) [48;](#page-12-2) [39;](#page-12-3) [4;](#page-9-1) [24\]](#page-11-5), where they generate data or node text representations. Despite this, since GNNs are ultimately used for prediction, this approach significantly limits the model's transferability. Recently, considerable efforts have been made to utilize LLMs as predictors. For instance, GraphGPT [\[30\]](#page-11-6) attempts to align LLMs with pre-trained Graph Transformer encoders through two-stage fine-tuning. However, the fine-tuning, conducted on specific datasets, might weaken the method's transferability. In light of this, LLaGA [\[2\]](#page-9-2) introduced a novel encoding method that directly translates graph data into sequences compatible with LLMs. However, this approach may compromise performance due to the lack of GNN filtering and aggregation of graph information. Inspired by these challenges, we propose a pre-training strategy that enhances GNN transferability by aligning its representations with the token embeddings of LLMs, resulting in improved performance in zero-shot tasks. Notably, similar to our method, TEST [\[27\]](#page-11-13) aligns time series representations with several selected LLM token embeddings. However, our approach differs in that we project graph representations into a feature space defined by the principal components of LLM token embeddings. This enables the LLM to function as a zero-shot learner for graph machine learning tasks, rather than just enhancing performance on specific, seen tasks.

# 5 Limitations

While our TEA-GLM framework demonstrates considerable promise in enhancing zero-shot learning for graph-based tasks, it does have some limitations. Although the framework we designed can

be easily applied to graph-level tasks, we have not yet explored the model's performance through specific experiments. This will be addressed in our future work.

# 6 Conclusion

This paper introduces TEA-GLM, a framework that enhances zero-shot learning in graph machine learning by aligning GNN representations with LLM token embeddings. TEA-GLM uses a linear projector to map graph representations into graph token embeddings and incorporates a unified instruction design to handle various graph tasks at different levels. This approach enables consistent performance across various datasets and tasks without task-specific fine-tuning. Extensive experiments show that TEA-GLM outperforms state-of-the-art methods in accuracy and generalization, demonstrating its effectiveness and efficiency in zero-shot learning for graph tasks.

# 7 Acknowledgement

This work was supported by the National Key R&D Program of China (2023YFC3304700). The work of Yuan Zuo was supported by the National Natural Science Foundation of China (NSFC) under Grant 71901012. Dr. Junjie Wu's work was partially supported by the National Natural Science Foundation of China (72242101, 72031001) and Outstanding Young Scientist Program of Beijing Universities (JWZQ20240201002).

# References

- <span id="page-9-7"></span>[1] Jie Chen, Tengfei Ma, and Cao Xiao. FastGCN: Fast learning with graph convolutional networks via importance sampling. In *International Conference on Learning Representations*, 2018. URL <https://openreview.net/forum?id=rytstxWAW>.
- <span id="page-9-2"></span>[2] Runjin Chen, Tong Zhao, Ajay Jaiswal, Neil Shah, and Zhangyang Wang. Llaga: Large language and graph assistant. In *ICML*, 2024.
- <span id="page-9-0"></span>[3] Zhikai Chen, Haitao Mao, Hang Li, Wei Jin, Hongzhi Wen, Xiaochi Wei, Shuaiqiang Wang, Dawei Yin, Wenqi Fan, Hui Liu, and Jiliang Tang. Exploring the potential of large language models (LLMs) in learning on graph. In *NeurIPS 2023 Workshop: New Frontiers in Graph Learning*, 2023. URL <https://openreview.net/forum?id=ScNNo7v4t0>.
- <span id="page-9-1"></span>[4] Zhikai Chen, Haitao Mao, Hongzhi Wen, Haoyu Han, Wei Jin, Haiyang Zhang, Hui Liu, and Jiliang Tang. Label-free node classification on graphs with large language models (LLMs). In *The Twelfth International Conference on Learning Representations*, 2024. URL [https:](https://openreview.net/forum?id=hESD2NJFg8) [//openreview.net/forum?id=hESD2NJFg8](https://openreview.net/forum?id=hESD2NJFg8).
- <span id="page-9-5"></span>[5] Jiashun Cheng, Man Li, Jia Li, and Fugee Tsung. Wiener graph deconvolutional network improves graph self-supervised learning. In *AAAI*, 2023. URL [https://doi.org/10.1609/](https://doi.org/10.1609/aaai.v37i6.25870) [aaai.v37i6.25870](https://doi.org/10.1609/aaai.v37i6.25870).
- <span id="page-9-6"></span>[6] Wei-Lin Chiang, Xuanqing Liu, Si Si, Yang Li, Samy Bengio, and Cho-Jui Hsieh. Cluster-gcn: An efficient algorithm for training deep and large graph convolutional networks. In *Proceedings of the 25th ACM SIGKDD international conference on knowledge discovery & data mining*, pages 257–266, 2019.
- <span id="page-9-4"></span>[7] Wei-Lin Chiang, Zhuohan Li, Zi Lin, Ying Sheng, Zhanghao Wu, Hao Zhang, Lianmin Zheng, Siyuan Zhuang, Yonghao Zhuang, Joseph E. Gonzalez, Ion Stoica, and Eric P. Xing. Vicuna: An open-source chatbot impressing gpt-4 with 90%\* chatgpt quality, 2023. URL [https:](https://lmsys.org/blog/2023-03-30-vicuna/) [//lmsys.org/blog/2023-03-30-vicuna/](https://lmsys.org/blog/2023-03-30-vicuna/).
- <span id="page-9-3"></span>[8] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)*, pages 4171–4186, 2019. URL <https://aclanthology.org/N19-1423>.

- <span id="page-10-9"></span>[9] Hongyang Gao, Zhengyang Wang, and Shuiwang Ji. Large-scale learnable graph convolutional networks. In *Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, page 1416–1424, 2018. URL [https://doi.org/10.1145/](https://doi.org/10.1145/3219819.3219947) [3219819.3219947](https://doi.org/10.1145/3219819.3219947).
- <span id="page-10-3"></span>[10] Jiayan Guo, Lun Du, and Hengyu Liu. Gpt4graph: Can large language models understand graph structured data ? an empirical evaluation and benchmarking. *ArXiv*, abs/2305.15066, 2023. URL <https://api.semanticscholar.org/CorpusID:258865990>.
- <span id="page-10-1"></span>[11] Will Hamilton, Zhitao Ying, and Jure Leskovec. Inductive representation learning on large graphs. In *Advances in Neural Information Processing Systems*, 2017. URL [https://proceedings.neurips.cc/paper\\_files/paper/2017/file/](https://proceedings.neurips.cc/paper_files/paper/2017/file/5dd9db5e033da9c6fb5ba83c7a7ebea9-Paper.pdf) [5dd9db5e033da9c6fb5ba83c7a7ebea9-Paper.pdf](https://proceedings.neurips.cc/paper_files/paper/2017/file/5dd9db5e033da9c6fb5ba83c7a7ebea9-Paper.pdf).
- <span id="page-10-10"></span>[12] Kaveh Hassani and Amir Hosein Khasahmadi. Contrastive multi-view representation learning on graphs. In *Proceedings of the 37th International Conference on Machine Learning*, 2020.
- <span id="page-10-7"></span>[13] Xiaoxin He, Xavier Bresson, Thomas Laurent, Adam Perold, Yann LeCun, and Bryan Hooi. Harnessing explanations: LLM-to-LM interpreter for enhanced text-attributed graph representation learning. In *The Twelfth International Conference on Learning Representations*, 2024. URL <https://openreview.net/forum?id=RXFVcynVe1>.
- <span id="page-10-13"></span>[14] Yufei He and Bryan Hooi. Unigraph: Learning a cross-domain graph foundation model from natural language. *arXiv preprint arXiv:2402.13630*, 2024.
- <span id="page-10-11"></span>[15] Zhenyu Hou, Xiao Liu, Yukuo Cen, Yuxiao Dong, Hongxia Yang, Chunjie Wang, and Jie Tang. Graphmae: Self-supervised masked graph autoencoders. In *Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining*, page 594–604, 2022. URL <https://doi.org/10.1145/3534678.3539321>.
- <span id="page-10-12"></span>[16] Zhenyu Hou, Yufei He, Yukuo Cen, Xiao Liu, Yuxiao Dong, Evgeny Kharlamov, and Jie Tang. Graphmae2: A decoding-enhanced masked self-supervised graph learner. In *Proceedings of the ACM Web Conference 2023*, page 737–746, 2023. URL [https://doi.org/10.1145/](https://doi.org/10.1145/3543507.3583379) [3543507.3583379](https://doi.org/10.1145/3543507.3583379).
- <span id="page-10-6"></span>[17] Weihua Hu, Matthias Fey, Marinka Zitnik, Yuxiao Dong, Hongyu Ren, Bowen Liu, Michele Catasta, and Jure Leskovec. Open graph benchmark: Datasets for machine learning on graphs. In *Advances in Neural Information Processing Systems*, pages 22118– 22133, 2020. URL [https://proceedings.neurips.cc/paper\\_files/paper/2020/](https://proceedings.neurips.cc/paper_files/paper/2020/file/fb60d411a5c5b72b2e7d3527cfc84fd0-Paper.pdf) [file/fb60d411a5c5b72b2e7d3527cfc84fd0-Paper.pdf](https://proceedings.neurips.cc/paper_files/paper/2020/file/fb60d411a5c5b72b2e7d3527cfc84fd0-Paper.pdf).
- <span id="page-10-5"></span>[18] Jin Huang, Xingjian Zhang, Qiaozhu Mei, and Jiaqi Ma. Can llms effectively leverage graph structural information: when and why. *arXiv preprint arXiv:2309.16595*, 2023.
- <span id="page-10-2"></span>[19] Mingxuan Ju, Tong Zhao, Qianlong Wen, Wenhao Yu, Neil Shah, Yanfang Ye, and Chuxu Zhang. Multi-task self-supervised graph neural networks enable stronger task generalization. In *The Eleventh International Conference on Learning Representations*, 2023. URL [https:](https://openreview.net/forum?id=1tHAZRqftM) [//openreview.net/forum?id=1tHAZRqftM](https://openreview.net/forum?id=1tHAZRqftM).
- <span id="page-10-0"></span>[20] Thomas N. Kipf and Max Welling. Semi-supervised classification with graph convolutional networks. In *International Conference on Learning Representations*, 2017. URL [https:](https://openreview.net/forum?id=SJU4ayYgl) [//openreview.net/forum?id=SJU4ayYgl](https://openreview.net/forum?id=SJU4ayYgl).
- <span id="page-10-14"></span>[21] Thomas N. Kipf and Max Welling. Semi-supervised classification with graph convolutional networks. In *International Conference on Learning Representations*, 2017. URL [https:](https://openreview.net/forum?id=SJU4ayYgl) [//openreview.net/forum?id=SJU4ayYgl](https://openreview.net/forum?id=SJU4ayYgl).
- <span id="page-10-8"></span>[22] Jia Li, Zhichao Han, Hong Cheng, Jiao Su, Pengyun Wang, Jianfeng Zhang, and Lujia Pan. Predicting path failure in time-evolving graphs. In *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, page 1279–1289, 2019. URL <https://doi.org/10.1145/3292500.3330847>.
- <span id="page-10-4"></span>[23] Chang Liu and Bo Wu. Evaluating large language models on graphs: Performance insights and comparative analysis. *arXiv preprint arXiv:2308.11224*, 2023.

- <span id="page-11-5"></span>[24] Hao Liu, Jiarui Feng, Lecheng Kong, Ningyue Liang, Dacheng Tao, Yixin Chen, and Muhan Zhang. One for all: Towards training one graph model for all classification tasks. In *The Twelfth International Conference on Learning Representations*, 2024. URL [https://openreview.](https://openreview.net/forum?id=4IT2pgc9v6) [net/forum?id=4IT2pgc9v6](https://openreview.net/forum?id=4IT2pgc9v6).
- <span id="page-11-2"></span>[25] Zemin Liu, Xingtong Yu, Yuan Fang, and Xinming Zhang. Graphprompt: Unifying pre-training and downstream tasks for graph neural networks. In *Proceedings of the ACM Web Conference 2023*, page 417–428, 2023. URL <https://doi.org/10.1145/3543507.3583386>.
- <span id="page-11-12"></span>[26] Jiezhong Qiu, Qibin Chen, Yuxiao Dong, Jing Zhang, Hongxia Yang, Ming Ding, Kuansan Wang, and Jie Tang. Gcc: Graph contrastive coding for graph neural network pre-training. In *Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, page 1150–1160, 2020. URL <https://doi.org/10.1145/3394486.3403168>.
- <span id="page-11-13"></span>[27] Chenxi Sun, Hongyan Li, Yaliang Li, and Shenda Hong. TEST: Text prototype aligned embedding to activate LLM's ability for time series. In *The Twelfth International Conference on Learning Representations*, 2024. URL <https://openreview.net/forum?id=Tuh4nZVb0g>.
- <span id="page-11-11"></span>[28] Xiangguo Sun, Hongzhi Yin, Bo Liu, Hongxu Chen, Qing Meng, Wang Han, and Jiuxin Cao. Multi-level hyperedge distillation for social linking prediction on sparsely observed networks. In *Proceedings of the Web Conference 2021*, page 2934–2945, 2021. URL [https:](https://doi.org/10.1145/3442381.3449912) [//doi.org/10.1145/3442381.3449912](https://doi.org/10.1145/3442381.3449912).
- <span id="page-11-3"></span>[29] Xiangguo Sun, Hong Cheng, Jia Li, Bo Liu, and Jihong Guan. All in one: Multi-task prompting for graph neural networks. In *Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining*, page 2120–2131, 2023. URL [https://doi.org/10.1145/](https://doi.org/10.1145/3580305.3599256) [3580305.3599256](https://doi.org/10.1145/3580305.3599256).
- <span id="page-11-6"></span>[30] Jiabin Tang, Yuhao Yang, Wei Wei, Lei Shi, Lixin Su, Suqi Cheng, Dawei Yin, and Chao Huang. Graphgpt: Graph instruction tuning for large language models. *arXiv preprint arXiv:2310.13023*, 2023.
- <span id="page-11-0"></span>[31] Petar Velickovi ˇ c, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Liò, and Yoshua ´ Bengio. Graph attention networks. In *International Conference on Learning Representations*, 2018. URL <https://openreview.net/forum?id=rJXMpikCZ>.
- <span id="page-11-1"></span>[32] Petar Velickovi ˇ c, William Fedus, William L. Hamilton, Pietro Liò, Yoshua Bengio, and R Devon ´ Hjelm. Deep graph infomax. In *International Conference on Learning Representations*, 2019. URL <https://openreview.net/forum?id=rklz9iAcKQ>.
- <span id="page-11-4"></span>[33] Heng Wang, Shangbin Feng, Tianxing He, Zhaoxuan Tan, Xiaochuang Han, and Yulia Tsvetkov. Can language models solve graph problems in natural language? In *Thirty-seventh Conference on Neural Information Processing Systems*, 2023. URL [https://openreview.net/forum?](https://openreview.net/forum?id=UDqHhbqYJV) [id=UDqHhbqYJV](https://openreview.net/forum?id=UDqHhbqYJV).
- <span id="page-11-7"></span>[34] Jason Wei, Maarten Bosma, Vincent Zhao, Kelvin Guu, Adams Wei Yu, Brian Lester, Nan Du, Andrew M. Dai, and Quoc V Le. Finetuned language models are zero-shot learners. In *International Conference on Learning Representations*, 2022. URL [https://openreview.](https://openreview.net/forum?id=gEZrGCozdqR) [net/forum?id=gEZrGCozdqR](https://openreview.net/forum?id=gEZrGCozdqR).
- <span id="page-11-8"></span>[35] Zhihao Wen and Yuan Fang. Augmenting low-resource text classification with graph-grounded pre-training and prompting. In *Proceedings of the 46th International ACM SIGIR Conference on Research and Development in Information Retrieval*, page 506–516, 2023. doi: 10.1145/ 3539618.3591641. URL <https://doi.org/10.1145/3539618.3591641>.
- <span id="page-11-9"></span>[36] Qitian Wu, Wentao Zhao, Zenan Li, David Wipf, and Junchi Yan. Nodeformer: A scalable graph structure learning transformer for node classification. In Alice H. Oh, Alekh Agarwal, Danielle Belgrave, and Kyunghyun Cho, editors, *Advances in Neural Information Processing Systems*, 2022. URL <https://openreview.net/forum?id=sMezXGG5So>.
- <span id="page-11-10"></span>[37] Qitian Wu, Chenxiao Yang, Wentao Zhao, Yixuan He, David Wipf, and Junchi Yan. DIFFormer: Scalable (graph) transformers induced by energy constrained diffusion. In *The Eleventh International Conference on Learning Representations*, 2023. URL [https://openreview.](https://openreview.net/forum?id=j6zUzrapY3L) [net/forum?id=j6zUzrapY3L](https://openreview.net/forum?id=j6zUzrapY3L).

- <span id="page-12-12"></span>[38] Jun Xia, Lirong Wu, Jintao Chen, Bozhen Hu, and Stan Z. Li. Simgrace: A simple framework for graph contrastive learning without data augmentation. In *Proceedings of the ACM Web Conference 2022*, page 1070–1079, 2022. URL <https://doi.org/10.1145/3485447.3512156>.
- <span id="page-12-3"></span>[39] Lianghao Xia, Ben Kao, and Chao Huang. Opengraph: Towards open graph foundation models. *arXiv preprint arXiv:2403.01121*, 2024.
- <span id="page-12-8"></span>[40] Keyulu Xu, Weihua Hu, Jure Leskovec, and Stefanie Jegelka. How powerful are graph neural networks? In *International Conference on Learning Representations*, 2019. URL [https:](https://openreview.net/forum?id=ryGs6iA5Km) [//openreview.net/forum?id=ryGs6iA5Km](https://openreview.net/forum?id=ryGs6iA5Km).
- <span id="page-12-5"></span>[41] Hao Yan, Chaozhuo Li, Ruosong Long, Chao Yan, Jianan Zhao, Wenwen Zhuang, Jun Yin, Peiyan Zhang, Weihao Han, Hao Sun, Weiwei Deng, Qi Zhang, Lichao Sun, Xing Xie, and Senzhang Wang. A comprehensive study on text-attributed graphs: Benchmarking and rethinking. In *Thirty-seventh Conference on Neural Information Processing Systems Datasets and Benchmarks Track*, 2023. URL <https://openreview.net/forum?id=m2mbfoSuJ1>.
- <span id="page-12-6"></span>[42] Chenxiao Yang, Qitian Wu, and Junchi Yan. Geometric knowledge distillation: Topology compression for graph neural networks. In *Advances in Neural Information Processing Systems*, 2022. URL <https://openreview.net/forum?id=7WGNT3MHyBm>.
- <span id="page-12-1"></span>[43] Ruosong Ye, Caiqi Zhang, Runhui Wang, Shuyuan Xu, and Yongfeng Zhang. Natural language is all a graph needs. *arXiv preprint arXiv:2308.07134*, 2023.
- <span id="page-12-0"></span>[44] Chengxuan Ying, Tianle Cai, Shengjie Luo, Shuxin Zheng, Guolin Ke, Di He, Yanming Shen, and Tie-Yan Liu. Do transformers really perform badly for graph representation? In *Advances in Neural Information Processing Systems*, pages 28877– 28888, 2021. URL [https://proceedings.neurips.cc/paper\\_files/paper/2021/](https://proceedings.neurips.cc/paper_files/paper/2021/file/f1c1592588411002af340cbaedd6fc33-Paper.pdf) [file/f1c1592588411002af340cbaedd6fc33-Paper.pdf](https://proceedings.neurips.cc/paper_files/paper/2021/file/f1c1592588411002af340cbaedd6fc33-Paper.pdf).
- <span id="page-12-11"></span>[45] Chengxuan Ying, Tianle Cai, Shengjie Luo, Shuxin Zheng, Guolin Ke, Di He, Yanming Shen, and Tie-Yan Liu. Do transformers really perform badly for graph representation? In *Advances in Neural Information Processing Systems*, pages 28877– 28888, 2021. URL [https://proceedings.neurips.cc/paper\\_files/paper/2021/](https://proceedings.neurips.cc/paper_files/paper/2021/file/f1c1592588411002af340cbaedd6fc33-Paper.pdf) [file/f1c1592588411002af340cbaedd6fc33-Paper.pdf](https://proceedings.neurips.cc/paper_files/paper/2021/file/f1c1592588411002af340cbaedd6fc33-Paper.pdf).
- <span id="page-12-9"></span>[46] Y. You, T. Chen, Z. Wang, and Y. Shen. L2-gcn: Layer-wise and learned efficient training of graph convolutional networks. In *2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 2124–2132, 2020. URL [https://doi.ieeecomputersociety.](https://doi.ieeecomputersociety.org/10.1109/CVPR42600.2020.00220) [org/10.1109/CVPR42600.2020.00220](https://doi.ieeecomputersociety.org/10.1109/CVPR42600.2020.00220).
- <span id="page-12-13"></span>[47] Yuning You, Tianlong Chen, Yang Shen, and Zhangyang Wang. Graph contrastive learning automated. In *ICML*, 2021. URL <https://arxiv.org/abs/2106.07594>.
- <span id="page-12-2"></span>[48] Jianxiang Yu, Yuxiang Ren, Chenghua Gong, Jiaqi Tan, Xiang Li, and Xuecang Zhang. Empower text-attributed graphs learning with large language models (llms). *arXiv preprint arXiv:2310.09872*, 2023.
- <span id="page-12-10"></span>[49] Seongjun Yun, Minbyul Jeong, Raehyun Kim, Jaewoo Kang, and Hyunwoo J Kim. Graph transformer networks. In *Advances in Neural Information Processing Systems*, 2019. URL [https://proceedings.neurips.cc/paper\\_files/paper/2019/file/](https://proceedings.neurips.cc/paper_files/paper/2019/file/9d63484abb477c97640154d40595a3bb-Paper.pdf) [9d63484abb477c97640154d40595a3bb-Paper.pdf](https://proceedings.neurips.cc/paper_files/paper/2019/file/9d63484abb477c97640154d40595a3bb-Paper.pdf).
- <span id="page-12-14"></span>[50] Mengmei Zhang, Mingwei Sun, Peng Wang, Shen Fan, Yanhu Mo, Xiaoxiao Xu, Hong Liu, Cheng Yang, and Chuan Shi. Graphtranslator: Aligning graph model to large language model for open-ended tasks. In *Proceedings of the ACM Web Conference 2023*, 2024.
- <span id="page-12-7"></span>[51] Shichang Zhang, Yozen Liu, Yizhou Sun, and Neil Shah. Graph-less neural networks: Teaching old MLPs new tricks via distillation. In *International Conference on Learning Representations*, 2022. URL [https://openreview.net/forum?id=4p6\\_5HBWPCw](https://openreview.net/forum?id=4p6_5HBWPCw).
- <span id="page-12-4"></span>[52] Yanqiao Zhu, Yichen Xu, Feng Yu, Qiang Liu, Shu Wu, and Liang Wang. Deep graph contrastive representation learning. *arXiv preprint arXiv:2006.04131*, 2020.

<span id="page-13-0"></span>[53] Yanqiao Zhu, Yichen Xu, Feng Yu, Qiang Liu, Shu Wu, and Liang Wang. Graph contrastive learning with adaptive augmentation. In *Proceedings of the Web Conference 2021*, page 2069–2080, 2021. URL <https://doi.org/10.1145/3442381.3449802>.

# <span id="page-14-0"></span>A Dataset description

Table 3: Dataset statistics

| Domain     | Dataset        | #Nodes  | #Edges    | #Classes |
|------------|----------------|---------|-----------|----------|
|            | Arxiv          | 169,343 | 1,166,243 | 40       |
| Citation   | Pubmed         | 19,717  | 44,338    | 3        |
|            | Cora           | 25,120  | 91,140    | 70       |
|            | Ele-Computer   | 87,229  | 721,081   | 10       |
|            | Ele-Photo      | 48,362  | 500,928   | 12       |
| E-commerce | Book-Children  | 76,875  | 1,554,578 | 24       |
|            | Book-History   | 41,551  | 358,574   | 12       |
|            | Sports-Fitness | 173,055 | 1,773,500 | 13       |

Citation datasets The Arxiv dataset [\[17\]](#page-10-6) represents a directed citation network among Computer Science (CS) papers from the arXiv preprint server. Each node in this graph corresponds to a paper, while edges represent citation links. The PubMed dataset [\[13\]](#page-10-7) comprises 19,717 scientific publications from the PubMed database related to diabetes, which are categorized into three distinct classes: Experimentally induced diabetes, Type 1 diabetes, and Type 2 diabetes. This classification reflects the focus of each publication within the broader context of diabetes research. Lastly, the Cora dataset [\[35\]](#page-11-8), formally known as the "Cora Research Paper Classification Dataset", provides a comprehensive network for analyzing research paper classifications in machine learning. It is an extended version of the dataset commonly referred to in other studies [\[21\]](#page-10-14), featuring detailed categorizations.

E-commmerce datasets All e-commerce datasets are provided in the TAG benchmark [\[41\]](#page-12-5). The Books-Children and Books-History datasets are extracted from the Amazon-Books dataset. Books-Children includes items with the second-level label "Children", while Books-History includes items with the second-level label "History". Each dataset's label corresponds to the three-level label of the book. The Ele-Computers dataset comprises items with the second-level label "Computers", and Ele-Photo includes items with the second-level label "Photo". Each of these datasets is labeled at the third level for electronic products. The Sports-Fitness dataset, sourced from the Amazon-Sports dataset, contains items with the second-level label "Fitness". Nodes in this dataset represent fitness-related items, and an edge between two items indicates they are frequently co-purchased or co-viewed.

# B More experimental results

#### <span id="page-14-2"></span>B.1 Legality rate

<span id="page-14-3"></span>Table 4: Legality rate of LLM-backbone model (The worst results are marked in gray )

| Dataset                            | Arxiv                  | Computer               | Pubmed                 | Cora                 | Children             | History              | Photo                | Sports               |
|------------------------------------|------------------------|------------------------|------------------------|----------------------|----------------------|----------------------|----------------------|----------------------|
| Model                              |                        |                        |                        | Legality rate(%)     |                      |                      |                      |                      |
| Vicuna-7B-v1.5<br>LLaGA<br>TEA-GLM | 99.3<br>100.0<br>100.0 | 96.7<br>100.0<br>100.0 | 100.0<br>98.9<br>100.0 | 95.8<br>79.9<br>92.6 | 99.2<br>93.1<br>97.0 | 98.9<br>92.4<br>99.6 | 94.1<br>77.8<br>99.2 | 99.6<br>94.3<br>98.5 |

After training on specific datasets or tasks, large language models (LLMs) may produce invalid or incorrect answers to given questions. For instance, when handling unseen datasets or tasks, LLMs may generate responses that fall outside the set of acceptable answer candidates. To evaluate the impact of the training process on LLM performance, we follow the approach in [\[50\]](#page-12-14) and use the legality rate to measure the proportion of valid answers produced by the model.

<span id="page-14-1"></span>Table [4](#page-14-3) demonstrates that the illegality rate of the LLaGA model significantly increases when exposed to datasets it has not previously encountered, suggesting a substantial impact of training methodologies on both the acquisition of knowledge and the model's ability to generalize. Conversely, our model exhibits a notably stable performance across diverse unseen datasets, achieving higher legality rates in several cases.

#### B.2 F1 score on node classification task

<span id="page-15-3"></span>Table 5: Macro F1 of node classification task (bold highlights the best result across all methods, while underline highlights the second-best results)

| Model type | Model                      |             | Citation                            |                         | E-commerce  |             |                                                 |
|------------|----------------------------|-------------|-------------------------------------|-------------------------|-------------|-------------|-------------------------------------------------|
|            |                            | Pubmed      | Cora                                | Children                | History     | Photo       | Sports                                          |
|            | MLP                        | 0.246±0.042 | 0.009±0.004                         | 0.007±0.007             | 0.023±0.008 | 0.041±0.023 | 0.019±0.005                                     |
|            | GCN                        | 0.187±0.021 | 0.007±0.001                         | 0.006±0.004             | 0.024±0.013 | 0.034±0.007 | 0.017±0.009                                     |
|            | GraphSAGE                  | 0.257±0.084 | 0.007±0.003                         | 0.005±0.003             | 0.029±0.024 | 0.020±0.011 | 0.021±0.004                                     |
|            | GAT                        | 0.259±0.065 | 0.006±0.001                         | 0.063±0.067             | 0.159±0.117 | 0.036±0.035 | 0.091±0.090                                     |
| GNN as     | DGI                        | 0.213±0.127 | 0.004±0.002                         | 0.012±0.004             | 0.038±0.015 | 0.045±0.015 | 0.018±0.005                                     |
| predictor  | GKD                        | 0.247±0.039 | 0.004±0.001                         | 0.028±0.003             | 0.060±0.008 | 0.049±0.015 | 0.050±0.008                                     |
|            | GLNN                       | 0.221±0.033 | 0.006±0.001                         | 0.021±0.003             | 0.064±0.007 | 0.057±0.002 | 0.052±0.003                                     |
|            | NodeFormer                 | 0.232±0.089 | 0.008±0.003                         | 0.019±0.008             | 0.046±0.031 | 0.055±0.006 | 0.049±0.009                                     |
|            | DIFFormer                  | 0.187±0.007 | 0.007±0.002                         | 0.002±0.002             | 0.050±0.019 | 0.069±0.010 | 0.045±0.007                                     |
|            | OFA                        | 0.287±0.059 | 0.091±0.013                         | 0.017±0.010             | 0.026±0.007 | 0.103±0.007 | 0.043±0.021                                     |
|            | Vicuna-7B-v1.5 0.629±0.024 |             | 0.109±0.002                         |                         |             |             | 0.279±0.002 0.349±0.003 0.383±0.001 0.410±0.002 |
| LLM as     | GraphGPT-std               | 0.649       | 0.082                               | -                       | -           | -           | -                                               |
| predictor  | GraphGPT-cot               | 0.482       | 0.127                               | -                       | -           | -           | -                                               |
|            | LLaGA                      |             | 0.778±0.056 0.108±0.014 0.163±0.029 |                         | 0.144±0.025 | 0.362±0.039 | 0.446±0.035                                     |
|            | TEA-GLM                    | 0.839±0.012 | 0.148±0.015                         | 0.252±0.005 0.365±0.011 |             | 0.421±0.032 | 0.430±0.009                                     |

Due to the absence of a metric to calculate the F1 score while considering the illegality rate, we adopt the methodology used in [\[50\]](#page-12-14). For the LLM-backbone models, we only calculate the Macro F1 score for legally permissible responses provided by the model. This calculation method may not accurately reflect the model's performance fully. Therefore, we also report the illegality rate in Table [4.](#page-14-3) Please note that the accuracy metric is unaffected by illegal responses, which are considered error responses.

#### <span id="page-15-1"></span>B.3 Supervised results

<span id="page-15-2"></span>Table 6: Accuracy and macro F1 on training datasets (bold highlights the best result across all methods, while underline highlights the second-best results)

| Model type | Model                      |             | Arxiv                               | Computer    |                         |  |
|------------|----------------------------|-------------|-------------------------------------|-------------|-------------------------|--|
|            |                            | Acc         | F1                                  | Acc         | F1                      |  |
|            | MLP                        | 0.546±0.004 | 0.295±0.007                         | 0.420±0.006 | 0.267±0.005             |  |
|            | GCN                        | 0.545±0.005 | 0.317±0.006                         | 0.424±0.012 | 0.386±0.014             |  |
|            | GraphSAGE                  | 0.556±0.006 | 0.315±0.008                         | 0.534±0.037 | 0.347±0.036             |  |
|            | GAT                        | 0.561±0.003 | 0.339±0.005                         | 0.609±0.035 | 0.598±0.039             |  |
| GNN as     | DGI                        | 0.342±0.024 | 0.336±0.011                         | 0.594±0.004 | 0.452±0.008             |  |
| predictor  | GKD                        | 0.393±0.085 | 0.164±0.029                         | 0.351±0.031 | 0.155±0.016             |  |
|            | GLNN                       | 0.602±0.004 | 0.362±0.008                         | 0.393±0.005 | 0.243±0.007             |  |
|            | NodeFormer                 | 0.544±0.016 | 0.297±0.029                         | 0.434±0.012 | 0.288±0.012             |  |
|            | DIFFormer                  | 0.616±0.025 | 0.356±0.024                         | 0.629±0.012 | 0.467±0.022             |  |
|            | OFA                        |             | 0.682±0.006 0.495±0.006 0.753±0.004 |             | 0.687±0.006             |  |
|            | Vicuna-7B-v1.5 0.347±0.000 |             | 0.164±0.001                         | 0.372±0.010 | 0.304±0.002             |  |
| LLM as     | GraphGPT-std               | 0.626       | 0.262                               | -           | -                       |  |
| predictor  | GraphGPT-cot               | 0.576       | 0.228                               | -           | -                       |  |
|            | LLaGA                      | 0.749±0.001 | 0.575±0.003                         |             | 0.642±0.004 0.562±0.001 |  |
|            | TEA-GLM                    | 0.655±0.001 | 0.445±0.002                         | 0.578±0.002 | 0.496±0.010             |  |

<span id="page-15-0"></span>We report the supervised learning results in Table [6.](#page-15-2) The GNN-backbone models continue to demonstrate robust performance in fitting training data. Similarly, the LLaGA model shows its efficacy in supervised learning scenarios. However, despite their strong performance on training datasets, these models exhibit limited generalization capabilities on unseen datasets as shown in Table [1](#page-6-0) and Table [5.](#page-15-3)

# C Parameter sensitivity analysis

<span id="page-16-1"></span>Figure 3: Impact of number of graph token embeddings (Macro F1)

<span id="page-16-2"></span>Figure 4: Impact of number of principal components (Macro F1)

Number of graph token embeddings To discuss the impact of the number of graph token embeddings, we set K ∈ {1, 3, 5, 10} and report the results on node classification task in Figure [3.](#page-16-1) In the context of training datasets and unseen datasets, we observe two distinct patterns. With an increase in the number of graph token embeddings in the training dataset, there is a slight improvement in the model's performance on that dataset. This suggests that in a supervised learning scenario, enhancing the model's performance can be achieved by increasing the quantity of graph token embeddings. Conversely, for unseen datasets, our model requires only a minimal number of graph token embeddings to achieve satisfactory performance, indicating that the number of learnable parameters in our model is significantly less than concurrent works.

<span id="page-16-0"></span>Number of principal components We define P ∈ {0, 100, 1000, 2000, 3000} and discuss the results of the node classification task in Figure [4.](#page-16-2) In supervised learning scenarios, omitting contrastive learning with principal components can lead to a slight increase in accuracy. However, this often makes the model more prone to overfitting on training datasets. When the number of principal components is too small, it adversely affects the model's learning capability. Remarkably, when P = 1000, the model demonstrates satisfactory performance. At this level, the principal components capture 50% of the variance of LLM's token embeddings.

# D Complete instructions

Given the representation of a paper: **<Token 1> <Token 2> … <Token K>,** with the following information: Title: {title}.

Question: Which arXiv CS sub-category does this paper belong to? Please directly give the most likely answer from the following sub-categories: {answer candidates}.

Node Classification

Given the representation of two papers: **<Token 1> <Token 2> … <Token K>,** with the following information: Title: First Paper: {title\_1}. Second Paper: {title\_2}.

Question: What kind of relationship exists between these two papers? Please choose the most likely answer from the following options: "These two papers have citation relationships" or "These two papers may not have citation relationships". Link Prediction

Figure 5: Instructions for node classification and link prediction

In node classification tasks, we provide candidate labels to facilitate the model's learning process, focusing on discovering the correct answers rather than merely memorizing them. For link prediction, we structure the instructions in a format similar to that of node classification. This approach is designed to enhance the model's ability to transfer learned knowledge effectively across different tasks.

# <span id="page-17-0"></span>E Cross-task zero-shot results with different pooling methods

Table 7: AUC of link prediction (Cross-task) with different pooling methods

| Model          | Citation |        |       |  |  |
|----------------|----------|--------|-------|--|--|
|                | Arxiv    | Pubmed | Cora  |  |  |
| OFA            | 0.469    | 0.481  | 0.492 |  |  |
| Vicuna-7B-v1.5 | 0.513    | 0.543  | 0.527 |  |  |
| Vicuna-7B-SPT  | 0.537    | 0.535  | 0.565 |  |  |
| GraphGPT-std   | 0.649    | 0.501  | 0.520 |  |  |
| LLaGA          | 0.570    | 0.569  | 0.537 |  |  |
| TEA-GLM (max)  | 0.639    | 0.650  | 0.566 |  |  |
| TEA-GLM (sum)  | 0.657    | 0.689  | 0.586 |  |  |
| TEA-GLM (mean) | 0.659    | 0.690  | 0.588 |  |  |

Considering that different pooling methods may impact cross-task performance, we conducted experiments using three common pooling methods separately, and the results are shown in the Table [7.](#page-17-0)