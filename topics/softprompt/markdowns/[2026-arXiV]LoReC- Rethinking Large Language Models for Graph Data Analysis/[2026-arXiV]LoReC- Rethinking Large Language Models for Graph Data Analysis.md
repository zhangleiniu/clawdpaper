# LoReC: Rethinking Large Language Models for Graph Data Analysis

Hongyu Zhan1, Qixin Wang2, Yusen Tan1, Haitao Yu1, Jingbo Zhou3 Shuai Chen4, Jia Li1, Xiao Tan4*†* , Jun Xia1,5,*†*

1The Hong Kong University of Science and Technology (Guangzhou) 2Tongji University, 3Westlake University, 4Ant Group 5The Hong Kong University of Science and Technology {hzhan701, ytan277, hyu382}@connect.hkust-gz.edu.cn 2450850@tongji.edu.cn, zhoujingbo@westlake.edu.cn {shuai.cs, alex.tx}@ant-intl.com {jialee, junxia}@hkust-gz.edu.cn

# Abstract

The advent of Large Language Models (LLMs) has fundamentally reshaped the way we interact with graphs, giving rise to a new paradigm called GraphLLM. As revealed in recent studies, graph learning can benefit from LLMs. However, we observe limited benefits when we directly utilize LLMs to make predictions for graph-related tasks within GraphLLM paradigm, which even yields suboptimal results compared to conventional GNN-based approaches. Through in-depth analysis, we find this failure can be attributed to LLMs' limited capability for processing graph data and their tendency to overlook graph information. To address this issue, we propose LoReC (Look, Remember, and Contrast), a novel plug-and-play method for GraphLLM paradigm, which enhances LLM's understanding of graph data through three stages: (1) Look: redistributing attention to graph; (2) Remember: re-injecting graph information into the Feed-Forward Network (FFN); (3) Contrast: rectifying the vanilla logits produced in the decoding process. Extensive experiments demonstrate that LoReC brings notable improvements over current GraphLLM methods and outperforms GNNbased approaches across diverse datasets. The implementation is available at <https://github.com/Git-King-Zhan/LoReC>.

# 1 Introduction

Recently, the integration of Graph Neural Networks (GNNs) with Large Language Models (LLMs) has catalyzed a new paradigm termed GraphLLM, empowering LLMs to understand complex graph data and conduct downstream graph tasks [1–3]. In many cases, existing works have practically demonstrated that LLMs can effectively facilitate graph learning. For example, GraphGPT [4] aligns graph structural knowledge with LLMs for graph-related tasks, and Dr.E [5] utilizes LLMs to comprehend graph data. Nevertheless, we observe minor improvements or even significant performance degradation when directly utilizing LLMs for predictions in graph-related tasks within GraphLLM paradigm. Previous work [6] also observed unsatisfactory performance when utilizing LLMs to make predictions on graphs, but did not delve into this issue.

To explain these phenomena, we conduct several experiments as shown in Fig. 1. As depicted in Fig. 1a and Fig. 1b, attention to text tokens increases while attention to graph tokens decreases as more tokens are generated, impeding LLMs' understanding of graph data. This issue worsens in

*<sup>†</sup>*Corresponding authors.

deeper layers, where over 90% of attention is allocated to text tokens. To investigate the respective contributions of graph-structured data and textual context to predictions, we proportionally scale text and graph feature values. As shown in Fig. 1c, performance degradation from scaling text features is more pronounced than from scaling graph features, indicating that GraphLLM predictions are predominantly driven by textual features. Moreover, as demonstrated in Fig. 1d, text-only LLM achieves performance comparable to GraphLLM model despite the absence of graph inputs, revealing that predictions are primarily driven by textual priors rather than graph inputs. Additional evidence across more datasets is provided in the Appendix A.

As a consequence, performance degradation in GraphLLM models stems from two interrelated factors: *diluted attention allocated to graph tokens* and *overconfidence in textual priors*. Specifically, certain text tokens with minimal predictive utility receive disproportionately high attention weights during decoding, which intensifies as decoding proceeds stepwise. Furthermore, the higher information density inherent in graph-structured data impedes GraphLLM models from effectively comprehending graph inputs, causing these models excessively rely on textual priors. This naturally motivates the following question: *Can we enhance LLMs' understanding of graph data as well as mitigate their over-reliance on textual priors?*

To answer this question, we propose LoReC (Look, Remember, and Contrast), a novel training-free decoding framework for the GraphLLM models, inspired by the natural human cognition process: *when attempting to understand complex information, people instinctively redistribute attention to overlooked evidence, calibrate their memory, and rectify con-*

Figure 1: (a-b) Attention distribution change between graph and text tokens across decoding layers as generation length increases. (c) Model performance under different scaling ratios applied to graph and text features. (d) Performance comparison of three approaches on the Citeseer dataset: text-only LLM baseline (Qwen3- 8b), GraphPrompter, and LoReC-enhanced Graph-Prompter.

*flicting information before committing to an answer*. Following this principle, we employs a threestage pipeline: (*i*) attention redistribution to ensure the model "looks" at graph tokens, (*ii*) memory calibration via graph information reinjection to ensure it "remembers" graph evidence, and (*iii*) dual-contrastive decoding to ensure it "contrasts" away false priors. The main contributions can be summarized as follows:

- We conduct comprehensive and in-depth investigation demonstrating why GraphLLM models exhibit suboptimal performance.
- We propose LoReC, a three-stage training-free decoding framework that enhances GraphLLM models' understanding of graph data.
- Extensive experiments across diverse datasets demonstrate that LoReC brings consistent and notable improvements over state-of-the-art GraphLLM methods and outperforms conventional GNN-based approaches.

# 2 Related Work

#### 2.1 Large Language Models

The emergence of Large Language Models (LLMs) has revolutionized deep learning across multiple domains, demonstrating remarkable capabilities in understanding and generation. Leading models, notably ChatGPT [7] and Gemini [8], have pushed the frontier of artificial intelligence with advanced capabilities in multimodality, long-context processing and agentic reasoning. Concurrently, the opensource ecosystem has thrived, with powerful foundation models such as Llama [9], Qwen [10] and Gemma [11]. A significant trend is the enhancement of complex reasoning. For instance, DeepSeek-R1 [12] demonstrates that reasoning capabilities can be effectively incentivized through reinforcement

learning, complementing prompting strategies like Chain of Thought [13] and Tree of Thoughts [14]. Underpinning these successes are foundational techniques such as In-Context Learning [15] for fewshot generalization and Reinforcement Learning from Human Feedback(RLHF) [16] for instruction alignment. Despite these remarkable strides in text processing and logical reasoning, LLMs exhibit inherent limitations when interpreting complex structural data. A recent benchmark [17] investigates how LLMs understand graph patterns and reveals that LLMs struggle to understand graph topologies and structural patterns. This critical gap has motivated the development of GraphLLM paradigm, which aims to equip LLMs with graph comprehension capabilities.

### 2.2 GraphLLM

Recently, the convergence of Graph Neural Networks (GNNs) and Large Language Models (LLMs) has established the nascent field of GraphLLM. This paradigm fundamentally transforms graph interaction by enabling the alignment between graph structures and natural languages. Initial efforts addressed the gap by projecting graph components into the LLM's token space via instruction tuning, as exemplified by GraphGPT [4] and LLaGA [2], soft prompting strategies like GNP [18] and Graph-Prompter [19], or efficient adapter modules as seen in GraphAdapter [1]. To achieve finer granularity and broader generalization, subsequent research introduced token-level quantization techniques, such as Dr.E [5], and developed unified graph foundation models. Additionally, GOFA [20] interleaves GNN layers with LLMs, while Unigraph [3] leverages text-attributed graphs for cross-domain transfer. Furthermore, to address the context window limitations inherent in large-scale graphs, GraphChain [21] innovates by treating the LLM as an intelligent agent that performs analysis via logical tool chaining. However, benchmarks including GLBench [6] and GraCoRe [22] indicate that despite promising performance in semantic understanding and zero-shot scenarios, the misalignment between graph topology and text semantics often impedes accuracy in downstream tasks.

# 3 Background

## 3.1 Preliminaries

Graph-Structure Data. A graph is defined as *G* = (*V, E,* A*,* X), where *V* is the set of *N* nodes and *<sup>E</sup>* represents the edges. The topological structure is encoded by an adjacency matrix <sup>A</sup> <sup>→</sup> *{*0*,* <sup>1</sup>*}<sup>N</sup>*→*<sup>N</sup>* , where A*ij* = 1 indicates a connection between nodes *v<sup>i</sup>* and *v<sup>j</sup>* . Each node *v<sup>i</sup>* is associated with a feature vector <sup>x</sup>*<sup>i</sup>* <sup>→</sup> <sup>R</sup>*<sup>F</sup>* , forming the feature matrix <sup>X</sup> <sup>→</sup> <sup>R</sup>*<sup>N</sup>*→*<sup>F</sup>* .

Graph Neural Networks (GNNs). GNNs learn node representations by recursively aggregating information from local neighborhoods. This process, referred to as the *message-passing paradigm*, distinguishes graph representation learning from architectures designed for regular modalities such as images or text. The layer-wise update for a node *v*'s embedding h(*l*) *<sup>v</sup>* is formally defined as:

$$\mathbf{h}_v^{(l+1)} = \psi^{(l)} \left( \mathbf{h}_v^{(l)}, \phi^{(l)} \left( \left\{ \mathbf{h}_u^{(l)} : u \in \mathcal{N}(v) \right\} \right) \right), \tag{1}$$

where *N* (*v*) denotes the neighbors of *v*. Here, ε(*·*) serves as the aggregation function (pooling messages from neighbors), and ω(*·*) acts as the update function to fuse the aggregated context with the node's current state. After *L* layers, the final representations h(*L*) are utilized for downstream tasks such as classification or link prediction.

Autoregressive Language Models. LLMs are typically instantiated as autoregressive transformer decoders trained via Causal Language Modeling (CLM). Formally, given a sequence of tokens s = (*s*1*, s*2*,...,sR*), the model estimates the joint probability *p*(s) by decomposing it into a sequence of conditional probabilities:

$$p(\mathbf{s}) = \prod_{t=1}^{R} p(s_t \mid s_{< t}), \tag{2}$$

where *s<t* denotes the preceding context. The core mechanism driving this estimation is *masked self-attention*, which allows the model to attend to historical tokens while preventing information leakage from future tokens. For a specific attention head *h*, the output O*<sup>h</sup>* is computed as:

$$\mathbf{O}_h = \operatorname{softmax} \left( \frac{\mathbf{Q}_h \mathbf{K}_h^{\top}}{\sqrt{d_k}} \right) \mathbf{V}_h, \tag{3}$$

Figure 2: The overall framework of our proposed LoReC.

where Q*h,* K*h,* V*<sup>h</sup>* serve as the query, key, and value matrices projected from the input embeddings, and *d<sup>k</sup>* is the scaling factor. The final probability distribution over the vocabulary is obtained by applying a softmax function to the projected hidden states of the last layer.

#### 3.2 Problem Formulation

Given a GraphLLM model *M*<sup>ω</sup> parameterized by ϑ, with a general architecture consisting of a text embedding layer, a graph encoder, a graph-text interface module, a text decoder with *L* transformer layers, and an affine layer ϖ(*·*) that predicts the next-token distribution. For a graph-grounded task with textual query *q* and input graph *G*, GraphLLM models first utilize the graph encoder *fG*(*·*) to transform the raw graph structure into a sequence of latent embeddings <sup>Z</sup>*<sup>G</sup>* <sup>=</sup> *<sup>f</sup>G*(*G*) <sup>→</sup> <sup>R</sup>*<sup>N</sup>*→*d<sup>g</sup>* , where *N* is the number of nodes and *d<sup>g</sup>* is the embedding dimension. The graph embeddings Z*<sup>G</sup>* are then projected into the LLM's word embedding space R*<sup>d</sup>llm* as graph context tokens C*G*, which are concatenated with the textual instruction tokens C*<sup>T</sup>* and autoregressively decoded into the textual response Y = *{y*1*, y*2*,...,ymax}*:

$$p(\mathbf{Y} \mid \mathcal{G}, \mathbf{H}_{\mathcal{T}}) = \prod_{t=1}^{max} p(y_t \mid \mathbf{H}_{\mathcal{G}}, \mathbf{H}_{\mathcal{T}}, y_{< t}; \theta), \tag{4}$$

where *y<t* denotes previously generated tokens and ϑ represents the model parameters. This paradigm enables GraphLLM models to perform graph-related tasks.

# 4 Methodology

Building on the background outlined in Sec. 3, we propose LoReC, a framework containing three major components: (*i*) attention redistribution to ensure the model "looks" at graph tokens, (*ii*) Graph Re-injection via graph information reinjection to ensure it "remembers" graph evidence, and (*iii*) dual-contrastive decoding to ensure it "contrasts" away false priors. We present the framework overview in Fig. 2 and all details are listed below.

### 4.1 *Look*: Attention Redistribution

As demonstrated in Fig. 1, GraphLLM models allocate progressively less attention to graph tokens in deeper layers as the generation process proceeds. This phenomenon causes models to overlook the graph tokens C*G*, preventing them from effectively "looking" at the graph data during inference. To counteract this graph attention dilution problem, we propose a mechanism dubbed Attention Redistribution that dynamically amplifies attention to graph tokens based on predictive uncertainty. The overall procedure is outlined in the Appendix D.

Uncertainty-Aware Trigger. We employ the Shannon entropy of the next-token distribution as a proxy for model uncertainty, which is computed by a vocabulary head ϖ(*·*) on each layer during decoding [23]. Formally, let *P*ω(*i |* x*<t, G*) denote the probability distribution over the top *N*

candidates at time step *t*, conditioned on the preceding context x*<t* and the graph input *G*. The predictive uncertainty *<sup>H</sup>*(*l*) *<sup>t</sup>* at layer *l* is calculated as:

$$\mathcal{H}_{t}^{(l)} = -\frac{1}{\log N} \sum_{i=1}^{N} P_{\theta}(i \mid \mathbf{x}_{< t}, \mathcal{G}) \log P_{\theta}(i \mid \mathbf{x}_{< t}, \mathcal{G}). \tag{5}$$

A low *H<sup>l</sup>* suggests a sharply peaked distribution, indicating that the model is confident in its prediction. Conversely, a high *H<sup>l</sup>* signifies a flat distribution, which suggests that the model exhibits high uncertainty regarding its prediction. In practice, we consider that uncertainty exceeding the pre-defined threshold ϱ at a given layer warrants intervention to recalibrate attention allocation.

Pay Attention to Graph. To mitigate GraphLLM models' tendency to overlook graph evidence, we intervene directly in the attention layers to enforce a "*Look*" operation. Unlike rigid masking or post-hoc probability scaling, our Attention Redistribution mechanism explicitly reallocates attention weights to graph tokens.

We first extract the graph token attention weights from the pre-softmax attention logits e˜*<sup>t</sup>* for the currently generated token. When the model exhibits high uncertainty—as indicated by the layer-wise entropy *<sup>H</sup>*(*l*) (defined in Eq. (5))—we adaptively rectify the attention distribution to allocate more weight to graph tokens. The rectified attention logits are formulated as follows:

$$\tilde{e}_{t,j} = e_{t,j} + \Gamma(\mathcal{H}^{(l)} > \gamma) \cdot \eta \cdot |e_{t,j}|,$$
subject to  $j \in \Omega_{\mathcal{G}},$  (6)

where ς is a tunable hyperparameter controlling the rectification strength, and !(*·*) denotes the gating function. The amplification is applied uniformly to all graph tokens *j* → "*G*. Since the model's final vocabulary probability distribution is derived directly from the last token's hidden state projection, we extract the last token's attention weights over the graph tokens by indexing *e*˜*t,j* .

Following the attention intervention, we apply softmax function to redistribute attention weights across tokens when reassigning encoded hidden states. This procedure repeats autoregressively for each subsequent token prediction. Furthermore, this approach is mathematically principled as it is topology-preserving by amplifying attention proportionally to graph's intrinsic relevance.

#### 4.2 *Remember*: Graph Re-injection

Simply directing the model's attention to graph tokens through the "*Look*" mechanism is not enough to ensure the model's understanding of graph data. To fully enhance graph comprehension, we must extend our intervention from the attentional surface to the parametric depth, ensuring the model can "*Remember*" graph information. Specifically, we propose Graph Re-injection, a mechanism that dynamically injects graph information into the FFN layers based on predictive uncertainty. The overall procedure is outlined in the Appendix D.

Memory Retrieval Formulation. The Feed-Forward Network (FFN) layers constitute approximately two-thirds of the parameters in Transformer-based architectures, serving as the primary repository for factual knowledge [24]. Consider the input hidden state *<sup>x</sup>* <sup>→</sup> <sup>R</sup>*<sup>d</sup>* for a given layer, the vanilla FFN can be formulated as:

$$FFN(x) = \phi(xW_1)W_2, \tag{7}$$

where <sup>ε</sup>(*·*) denotes the activation function (e.g., ReLU or SiLU), *<sup>W</sup>*<sup>1</sup> <sup>→</sup> <sup>R</sup>*<sup>d</sup>*→*d<sup>m</sup>* and *<sup>W</sup>*<sup>2</sup> <sup>→</sup> <sup>R</sup>*<sup>d</sup>m*→*<sup>d</sup>* represent the up-projection and down-projection weight matrices, respectively, with *d<sup>m</sup>* being the intermediate dimension. Specifically, the weight matrices *W*<sup>1</sup> and *W*<sup>2</sup> can be explicitly decomposed into sets of vectors as:

$$\mathbf{W_1} = [\mathbf{k}_1, \dots, \mathbf{k}_{d_m}], \mathbf{W_2} = [\mathbf{v}_1, \dots, \mathbf{v}_{d_m}]^\top, \tag{8}$$

where *<sup>k</sup><sup>i</sup>* <sup>→</sup> <sup>R</sup>*<sup>d</sup>* and *<sup>v</sup><sup>i</sup>* <sup>→</sup> <sup>R</sup>*<sup>d</sup>* are entries of key and value, respectively. As a consequence, FFN can be reformulated as a weighted aggregation of memory slots [25]:

$$FFN(x) = \sum_{i=1}^{d_m} \phi(\langle x, k_i \rangle) \cdot v_i, \tag{9}$$

where *m<sup>i</sup>* = ε(↔*x, ki*↗) serves as the *memory coefficient*, quantifying the relevance of the *i*-th memory slot to the current input. Considering the formulation, FFN essentially performs a "soft retrieval" operation: the input *x* queries the parameter space to activate relevant patterns (*ki*) and retrieves the associated knowledge (*vi*).

Re-inject Graph Information. Motivated by the findings above, we intervene in the FFN layers to implement a "*Remember*" operation following the "*Look*" stage. Specifically, we propose a *Graph Re-injection* mechanism that treats graph tokens as keys and values (in Eq. (9)) and re-injects them into specific FFN layers based on uncertainty triggers.

Let <sup>C</sup>*<sup>G</sup>* = (g1*,...,* <sup>g</sup>*<sup>J</sup>* ) <sup>→</sup> <sup>R</sup>*d*→*<sup>J</sup>* denote the set of graph token embeddings, and let *<sup>x</sup>* <sup>→</sup> <sup>R</sup>*<sup>d</sup>* represent the current hidden state of the language model. We reinterpret the FFN as a key-value memory retrieval mechanism, where *x* serves as a query vector and graph tokens act as auxiliary memory slots encoding rich graph structural context. Once the model exhibits high unertainty (i.e., *<sup>H</sup>*(*l*) *<sup>&</sup>gt;* <sup>ϱ</sup>, as defined in Eq. (5)), graph information is explicitly re-injected into selected FFN layers. The operation can be expressed as:

$$\Delta(\mathcal{G} \mid x) = \sum_{j=1}^{J} \phi(\langle x, \mathbf{g}_j \rangle) \mathbf{g}_j.$$
 (10)

To integrate this information, we treat the retrieved graph information as supplementary evidence that operate concurrently with the original FFN output. The calibrated output, FFN+(*x*), is derived by fusing the vanilla FFN output with the graph-based correction term:

$$\widehat{\text{FFN}}(x) = \underbrace{(1 - \alpha) \cdot \phi(x\mathbf{W}_1)\mathbf{W}_2}_{\text{Original Memory}} + \underbrace{\alpha \cdot \phi(x\mathbf{W}_1^g)\mathbf{W}_2^g}_{\text{Auxiliary Graph Memory}}.$$
 (11)

Here, Original Memory represents the vanilla FFN output, while the Auxiliary Graph Memory represents the output of our Graph Re-injection Module (defined in Eq. (10)). The parameters W*<sup>g</sup>* 1 and W*<sup>g</sup>* <sup>2</sup> are derived from graph tokens and encode supplementary graph-related information in the hidden states. The scalar φ → [0*,* 1] controls the magnitude of the graph intervention.

Through *Attention Redistribution* that enables the model to "*Look*" at graph information and *Graph Reinjection* that enables it to "*Remember*", LoReC enhances the model's perception and understanding of the input graph structure.

## 4.3 *Contrast*: Logit Rectification

While the "*Look*" and "*Remember*" modules successfully enhance GraphLLM models' perception and understanding of graph data in latent space, the predictions may still inherit false priors. Standard decoding algorithms greedily select tokens with maximum probability, often polluted by the model's pre-training distribution rather than the specific context. In GraphLLM paradigm, this issue is further compounded by graph-specific prior biases originating from message-passing mechanisms and inductive biases inherent in graph encoders.

To eliminate these biases and enable models to yield less biased predictions, we rectify the models' vanilla logits, ensuring they can "*Contrast*" away false priors. Specifically, we introduce Logit Rectification, a mechanism that directly rectifies the final next-token distribution using the divergence between the vanilla output logits and two types of negative logits: text-only logit and augmented graph logit, thereby producing more faithful predictions.

Adaptive Topological Perturbation. To mitigate the negative prior that stems primarily from the recursive aggregation of high-degree "hub nodes", which dominate the message-passing trajectory and enforce a rigid homophily prior, we require the augmented graph view *<sup>G</sup>*˜ that preserves dominant hub structures while stochastically pruning sparse, peripheral connections that often contain fine-grained evidence. Naive uniform edge dropout is insufficient as it fails to account for the heterogeneous importance of nodes. Following [26], we employ an adaptive augmentation strategy based on degree centrality to generate *<sup>G</sup>*˜. Formally, let ↼(*v*) = log(deg(*v*) + ↽) denote the degree centrality of node *<sup>v</sup>*. The connectivity strength of edge (*u, v*) → *E* is defined as *suv* and normalized to *s*˜*uv*:

$$s_{uv} = \frac{\varphi(u) + \varphi(v)}{2}, \quad \tilde{s}_{uv} = \frac{s_{\text{max}} - s_{uv}}{s_{\text{max}} - s_{avg}}, \tag{12}$$

where *s*max and *savg* denote the maximum and average strength values in the graph. We further introduce an overall edge drop rate *µ* and a truncation threshold ⇀ (effectively preventing structural collapse). The final edge dropout distribution is formulated as:

$$w_{uv} = \min\left(\tau, \ \mu \cdot (1 - \tilde{s}_{uv})\right). \tag{13}$$

Note that the augmented graph logits (\$aug) will be subtracted from the original logits (Eq. (14)). Therefore, the augmented graph view *<sup>G</sup>*˜ should maximally preserve and amplify the graph inductive bias, so that the contrastive subtraction can effectively remove this bias.

Dual-Contrastive Decoding. To rectify text and graph biases in the original logits \$orig, we obtain text-only logits \$text and perturbed-graph logits \$aug that amplify these biases, respectively. Specifically, we calculate \$text by masking all graph tokens before decoding, and calculate \$aug use the adaptively augmented graph *<sup>G</sup>*˜ as input. In practice, we use a gating function <sup>I</sup>gate that prevents invalid perturbations (when no edges are dropped or when cutting edges would remove vital information from sparse graphs). The dual-contrastive decoding process is formulated as:

$$\Psi_{\text{final}} = \Psi_{\text{orig}} + \omega \underbrace{(\Psi_{\text{orig}} - \Psi_{\text{text}})}_{\Delta_{\text{Text} de-biasing}} + \beta \cdot \mathbb{I}_{\text{gate}} \underbrace{(\Psi_{\text{orig}} - \Psi_{\text{aug}})}_{\Delta_{\text{Graph de-biasing}}}, \tag{14}$$

where ⇁ and β are hyperparameters controlling the suppression magnitude. #Text de-biasing penalizes text bias in \$text deviating from ground truth, while #Graph de-biasing penalizes graph bias in \$aug.

In practice, we define a dynamic candidate set *Z*head that selectively contains only tokens with high probability under the unperturbed prediction distribution, thereby ensuring the coherence and semantic validity of the generated sequence. The complete formulation is as follows:

$$y_{t} \sim \text{Softmax} \left[ \Psi_{\text{orig}} + \omega \cdot (\Psi_{\text{orig}} - \Psi_{\text{text}}) + \beta \cdot (\Psi_{\text{orig}} - \Psi_{\text{aug}}) \right],$$

$$subject \ to \quad y_{t} \in \mathcal{Z}_{\text{head}}(y_{< t}).$$
(15)

Overall, the three-stage LoReC framework, comprising "*Look*", "*Remember*" and "*Contrast*", empowers GraphLLMs with enhanced graph understanding and debiased prediction capabilities, similar to human cognitive processes. The computational costs analysis is provided in Appendix B, and the complete LoReC pseudo code is outlined in Appendix D.

# 5 Experiments

#### 5.1 Experimental Setup

Datasets and Evaluation Protocols. To evaluate the performance of our proposed LoReC, we conduct experiments on five widely recognized graph datasets: PubMed [27], Cora [28, 29], Citeseer [28], Ogbn-arxiv and Ogbn-products [30]. The statistics of these datasets are summarized in Table 1. We randomly partition all datasets into training, validation, and testing sets with a ratio of 3:1:1. Note that for

Table 1: Statistics of datasets.

| DATASET  | # NODES   | # EDGES    | # CLASSES |
|----------|-----------|------------|-----------|
| CORA     | 2,708     | 10,556     | 7         |
| CITESEER | 3,327     | 9,228      | 6         |
| PUBMED   | 19,717    | 44,338     | 3         |
| ARXIV    | 169,343   | 1,166,243  | 40        |
| PRODUCTS | 2,449,029 | 61,859,140 | 47        |

experiments in GraphGPT, we adhere to the its vanilla split setting with a training, validation, and testing ratio of 6:2:3. Performance is reported using Accuracy for balanced tasks and Micro-F1 for multi-label settings.

Baseline Models. We compare our proposed method against three distinct categories of baselines to ensure a comprehensive evaluation: (1) GNN-based models, specifically GCN [28], GAT [31], GKD [32], and GLNN [33]; (2) LLM-only approaches, including Baichuan-7b, Llama2-7b [34], Vicuna-7b [35] and Qwen3-8b [10] , which serve as semantic-centric baselines that rely solely on node text while ignoring graph topology; and (3) GraphLLM models, such as GraphGPT [4] and GraphPrompter [19] , representing state-of-the-art hybrid paradigm against which we benchmark our specific improvements.

Table 2: Performance comparison based on GraphGPT. We highlight the performance of LoReC with gray background. The highest performances across different datasets are highlighted in bold. The results of GNN-based models and general LLMs are taken from published reports in GraphGPT.

| Model               | Arxiv-Arxiv |          |          | Arxiv-Pubmed |                      | (Arxiv+Pubmed)-Arxiv | (Arxiv+Pubmed)-Cora |          |
|---------------------|-------------|----------|----------|--------------|----------------------|----------------------|---------------------|----------|
|                     | Accuracy    | Macro-F1 | Accuracy | Macro-F1     | Accuracy<br>Macro-F1 |                      | Accuracy            | Macro-F1 |
| GNN-based Models    |             |          |          |              |                      |                      |                     |          |
| GCN                 | 0.5267      | 0.3202   | 0.3940   | 0.1884       | 0.0122               | 0.0008               | 0.0187              | 0.0032   |
| GAT                 | 0.5332      | 0.3118   | 0.3940   | 0.1884       | 0.1707               | 0.0285               | 0.0161              | 0.0057   |
| GKD                 | 0.5570      | 0.1595   | 0.3645   | 0.2561       | 0.2089               | 0.0179               | 0.0406              | 0.0037   |
| GLNN                | 0.6088      | 0.3757   | 0.4298   | 0.3182       | 0.3373               | 0.1115               | 0.0182              | 0.0092   |
| General LLMs        |             |          |          |              |                      |                      |                     |          |
| Baichuan-7b         | 0.0946      | 0.0363   | 0.4642   | 0.3876       | 0.0946               | 0.0363               | 0.0405              | 0.0469   |
| Vicuna-7b-v1.5      | 0.4962      | 0.1853   | 0.6351   | 0.5231       | 0.4962               | 0.1853               | 0.1489              | 0.1213   |
| GraphLLM Models     |             |          |          |              |                      |                      |                     |          |
| GraphGPT-std        | 0.6134      | 0.2607   | 0.6770   | 0.6283       | 0.6173               | 0.2594               | 0.1259              | 0.0773   |
| GraphGPT-cot        | 0.5630      | 0.2483   | 0.5213   | 0.4816       | 0.6476               | 0.2854               | 0.1459              | 0.1287   |
| Ours                |             |          |          |              |                      |                      |                     |          |
| LoReC(GraphGPT-std) | 0.6312      | 0.2831   | 0.7018   | 0.6523       | 0.6428               | 0.2753               | 0.1278              | 0.0785   |
| LoReC(GraphGPT-cot) | 0.5826      | 0.2720   | 0.5437   | 0.5175       | 0.6734               | 0.3278               | 0.1643              | 0.1394   |

Table 3: Performance comparison based on GraphPrompter. We highlight the performance of LoReC with gray background. The highest performances across different datasets are highlighted in bold.

| Model                        | Cora     |          | Citeseer |          | Arxiv    |          | Products |          |
|------------------------------|----------|----------|----------|----------|----------|----------|----------|----------|
|                              | Accuracy | Macro-F1 | Accuracy | Macro-F1 | Accuracy | Macro-F1 | Accuracy | Macro-F1 |
| General LLMs                 |          |          |          |          |          |          |          |          |
| Llama2-7b                    | 0.3764   | 0.3002   | 0.3846   | 0.4731   | 0.0909   | 0.0304   | 0.1117   | 0.0474   |
| Qwen3-8b                     | 0.6568   | 0.5647   | 0.6591   | 0.6786   | 0.6204   | 0.2162   | 0.1761   | 0.1461   |
| GraphLLM Models              |          |          |          |          |          |          |          |          |
| GraphPrompter (Llama2-7b)    | 0.7915   | 0.7134   | 0.7029   | 0.6555   | 0.7008   | 0.4153   | 0.7720   | 0.3833   |
| GraphPrompter (Qwen3-8b)     | 0.8026   | 0.7727   | 0.6652   | 0.6430   | 0.7331   | 0.3891   | 0.7422   | 0.3675   |
| Ours                         |          |          |          |          |          |          |          |          |
| LoReC (GraphPrompter-Llama2) | 0.8137   | 0.7931   | 0.7119   | 0.6418   | 0.7094   | 0.4348   | 0.7767   | 0.3854   |
| LoReC (GraphPrompter-Qwen3)  | 0.8026   | 0.7762   | 0.7164   | 0.6804   | 0.7437   | 0.4674   | 0.7459   | 0.3772   |

Implementation Details. We utilize GraphGPT and GraphPrompter as base models. Following their original setups, we employ Vicuna-7B and Llama2-7B as backbones, respectively. Additionally, we evaluate both GraphPrompter and LoReC-GraphPrompter using a more recent and powerful backbone, Qwen3-8B. Experiments are conducted on 4 ≃ H100 GPUs (80GB) for GraphGPT and 2 ≃ A800 GPUs (80GB) for GraphPrompter.

Configuration. For our "*Look*" and "*Remember*" modules, we employ the Shannon entropy of the next-token distribution to trigger attention amplification and graph re-injection, with a shared entropy threshold of ϱ. Specifically, we apply attention amplification across layers 15-22 with an amplification factor of ς. Graph re-injection is applied to layers 8-16 with a fusion ratio of φ. For our "*Contrast*" module, we set the text-only contrast weight ⇁ to 0.5 and the augmented graph contrast weight β to 1.0 by default. The adaptive plausibility constraint parameter is set to 1.0 to filter out unlikely tokens. For graph view generation, we employ a degree-based edge dropout strategy with a default rate of *µ* = 0*.*2, which varies across datasets and selectively removes edges connected to low-degree nodes to create structurally valid contrastive views. The detailed parameter configurations can be found in the Appendix C.1.

#### 5.2 Comparison with State-of-the-art Results

We compare our proposed method against three categories of baselines: (1) GNN-based models (GCN, GAT, GKD, GLNN), (2) General LLMs (Llama2-7b, Vicuna-7b, Baichuan-7b, Qwen3-8b), and (3) GraphLLM models (GraphGPT, GraphPrompter). Note that LoReC is not trained from scratch but rather applied as a plug-and-play decoding method; thus, its performance depends on the

underlying GraphLLM models. We present performance comparisons on the benchmarks utilized by GraphGPT and GraphPrompter, with results summarized in Tables 2 and 3.

Overall Performance. As shown in Tables 2 and 3, our method consistently outperforms all baselines across all datasets. Note that following GraphGPT's setup, we evaluate our method in two settings: (1) supervised learning, where models are trained and tested on the same dataset (e.g., Arxiv), and (2) zero-shot transfer, where models trained on one dataset (e.g., Arxiv) are tested on another (e.g., PubMed). In Table 2, "-v1.5-" represents version of the base Vicuna model. "-std" and "cot" denote the use of the standard and generated COT instruction datasets, respectively. While state-of-the-art GraphLLM models (GraphGPT and GraphPrompter) integrate graph features, their standard decoding mechanism overlooks graph information and inherits false textual priors. In contrast, our method achieves accuracy improvements of up to 2.58% and 5.12% over GraphGPT and GraphPrompter, respectively, with macro-F1 gains of up to 4.24% and 7.97%, demonstrating its effectiveness in enhancing graph understanding.

## 5.3 Ablation Study

To validate the effectiveness of three modules and the hyper-parameters we introduced in LoReC, we conducted in-depth ablation experiments as detailed below. All ablation experiments are conducted based on GraphGPT. More details can be found in the Appendix C.

Effect of Individual Components. To validate our three-stage design, we conduct ablation studies by enabling "*Look*", "*Remember*", and "*Contrast*" modules individually and in pairs. As illustrated in Figure 3, each individual module provides performance gains over the baseline GraphLLM model, demonstrating its independent contribution. Pairwise combinations consistently outperform individual modules, indicating synergistic effects. However, only the complete LoReC framework—integrating all three stages—achieves optimal performance, surpass-

Figure 3: Impact of LoReC's components on the Arxiv dataset.

ing all partial configurations. These results validate our core design philosophy: "*Look*" strengthens model's perception to graph data at the attention layer, "*Remember*" extends the intervention from the attentional surface to the parametric depth by re-injecting graph evidence into FFN layers, and "*Contrast*" finally rectifies false priors through dual-contrastive decoding. The complementary nature of these three stages is essential for comprehensively enhancing GraphLLM models' understanding of graph data.

Effect of Amplification Factor and Injection Ratio. As shown in Figure 4, we analyze the impact of amplification factors ς and injection ratios φ on both accuracy and macro-F1 scores. For ς, values between 0.05 and 0.45 consistently improve model performance, with the optimal setting observed at approximately 0.20. Similarly, injection ratio φ in the moderate range of 15% to 35% yields positive effects, peaking at around 25%. Notably, performance degrades when φ exceeds 35%, indicating that excessive graph information injection can be detrimental.

Figure 4: Ablation studies on the Arxiv dataset: (Left) Results under different amplification factors ς; (Right) Results under different injection ratios φ. Both use GraphGPT as the base model.

# 6 Conclusion

In this paper, we explain why LLMs struggle in GraphLLM paradigm and propose LoReC, a novel decoding method that comprehensively enhances LLMs' understanding of graph data through three stages: "*Look*", "*Remember*", and "*Contrast*". LoReC operates as a plug-and-play method requiring no additional fine-tuning, enabling seamless integration with existing GraphLLM models. Extensive experiments across multiple datasets demonstrate its effectiveness.

# References

- [1] X. Huang, K. Han, Y. Yang, D. Bao, Q. Tao, Z. Chai, and Q. Zhu, "Can gnn be good adapter for llms?" in *Proceedings of the ACM Web Conference 2024*, 2024, pp. 893–904.
- [2] R. Chen, T. Zhao, A. K. JAISWAL, N. Shah, and Z. Wang, "LLaGA: Large language and graph assistant," in *Forty-first International Conference on Machine Learning*, 2024.
- [3] Y. He, Y. Sui, X. He, and B. Hooi, "Unigraph: Learning a unified cross-domain foundation model for text-attributed graphs," in *Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 1*, 2025, pp. 448–459.
- [4] J. Tang, Y. Yang, W. Wei, L. Shi, L. Su, S. Cheng, D. Yin, and C. Huang, "Graphgpt: Graph instruction tuning for large language models," in *Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval*, 2024, pp. 491–500.
- [5] Z. Liu, L. Wu, M. He, Z. Guan, H. Zhao, and N. Feng, "Multi-view empowered structural graph wordification for language models," in *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 39, no. 23, 2025, pp. 24 714–24 722.
- [6] Y. Li, P. Wang, X. Zhu, A. Chen, H. Jiang, D. Cai, V. W. Chan, and J. Li, "Glbench: A comprehensive benchmark for graph with large language models," *Advances in Neural Information Processing Systems*, vol. 37, pp. 42 349–42 368, 2024.
- [7] J. Achiam, S. Adler, S. Agarwal, L. Ahmad, I. Akkaya, F. L. Aleman, D. Almeida, J. Altenschmidt, S. Altman, S. Anadkat *et al.*, "Gpt-4 technical report," *arXiv preprint arXiv:2303.08774*, 2023.
- [8] G. Comanici, E. Bieber, M. Schaekermann, I. Pasupat, N. Sachdeva, I. Dhillon, M. Blistein, O. Ram, D. Zhang, E. Rosen *et al.*, "Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities," *arXiv preprint arXiv:2507.06261*, 2025.
- [9] A. Grattafiori, A. Dubey, A. Jauhri, A. Pandey, A. Kadian, A. Al-Dahle, A. Letman, A. Mathur, A. Schelten, A. Vaughan *et al.*, "The llama 3 herd of models," *arXiv preprint arXiv:2407.21783*, 2024.
- [10] A. Yang, A. Li, B. Yang, B. Zhang, B. Hui, B. Zheng, B. Yu, C. Gao, C. Huang, C. Lv *et al.*, "Qwen3 technical report," *arXiv preprint arXiv:2505.09388*, 2025.
- [11] G. Team, A. Kamath, J. Ferret, S. Pathak, N. Vieillard, R. Merhej, S. Perrin, T. Matejovicova, A. Ramé, M. Rivière *et al.*, "Gemma 3 technical report," *arXiv preprint arXiv:2503.19786*, 2025.
- [12] D. Guo, D. Yang, H. Zhang, J. Song, P. Wang, Q. Zhu, R. Xu, R. Zhang, S. Ma, X. Bi *et al.*, "Deepseek-r1 incentivizes reasoning in llms through reinforcement learning," *Nature*, vol. 645, no. 8081, pp. 633–638, 2025.
- [13] J. Wei, X. Wang, D. Schuurmans, M. Bosma, F. Xia, E. Chi, Q. V. Le, D. Zhou *et al.*, "Chain-of-thought prompting elicits reasoning in large language models," *Advances in neural information processing systems*, vol. 35, pp. 24 824–24 837, 2022.
- [14] S. Yao, D. Yu, J. Zhao, I. Shafran, T. Griffiths, Y. Cao, and K. Narasimhan, "Tree of thoughts: Deliberate problem solving with large language models," *Advances in neural information processing systems*, vol. 36, pp. 11 809–11 822, 2023.
- [15] Q. Dong, L. Li, D. Dai, C. Zheng, J. Ma, R. Li, H. Xia, J. Xu, Z. Wu, B. Chang *et al.*, "A survey on in-context learning," in *Proceedings of the 2024 conference on empirical methods in natural language processing*, 2024, pp. 1107–1128.
- [16] L. Ouyang, J. Wu, X. Jiang, D. Almeida, C. Wainwright, P. Mishkin, C. Zhang, S. Agarwal, K. Slama, A. Ray *et al.*, "Training language models to follow instructions with human feedback," *Advances in neural information processing systems*, vol. 35, pp. 27 730–27 744, 2022.

- [17] X. Dai, H. Qu, Y. Shen, B. Zhang, Q. Wen, W. Fan, D. Li, J. Tang, and C. Shan, "How do large language models understand graph patterns? a benchmark for graph pattern comprehension," in *The Thirteenth International Conference on Learning Representations*, 2025.
- [18] Y. Tian, H. Song, Z. Wang, H. Wang, Z. Hu, F. Wang, N. V. Chawla, and P. Xu, "Graph neural prompting with large language models," in *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 38, no. 17, 2024, pp. 19 080–19 088.
- [19] Z. Liu, X. He, Y. Tian, and N. V. Chawla, "Can we soft prompt llms for graph learning tasks?" in *Companion Proceedings of the ACM Web Conference 2024*, 2024, pp. 481–484.
- [20] L. Kong, J. Feng, H. Liu, C. Huang, J. Huang, Y. Chen, and M. Zhang, "Gofa: A generative one-for-all model for joint graph language modeling," *arXiv preprint arXiv:2407.09709*, 2024.
- [21] C. Wei, W. Hu, X. Hao, X. Wang, Y. Yang, Y. Wang, Y. Tian, and Y. Chen, "Graphchain: Large language models for large-scale graph analysis via tool chaining," in *The Thirty-ninth Annual Conference on Neural Information Processing Systems*, 2025.
- [22] Z. Yuan, M. Liu, H. Wang, and B. Qin, "Gracore: Benchmarking graph comprehension and complex reasoning in large language models," in *Proceedings of the 31st International Conference on Computational Linguistics*, 2025, pp. 7925–7948.
- [23] Y.-S. Chuang, Y. Xie, H. Luo, Y. Kim, J. R. Glass, and P. He, "Dola: Decoding by contrasting layers improves factuality in large language models," in *The Twelfth International Conference on Learning Representations*, 2024. [Online]. Available:<https://openreview.net/forum?id=Th6NyL07na>
- [24] M. Geva, R. Schuster, J. Berant, and O. Levy, "Transformer feed-forward layers are key-value memories," in *Empirical Methods in Natural Language Processing (EMNLP)*, 2021.
- [25] S. Jie, Y. Tang, N. Ding, Z.-H. Deng, K. Han, and Y. Wang, "Memory-space visual prompting for efficient vision-language fine-tuning," in *Proceedings of the 41st International Conference on Machine Learning*, 2024, pp. 22 062–22 074.
- [26] Y. Zhu, Y. Xu, F. Yu, Q. Liu, S. Wu, and L. Wang, "Graph contrastive learning with adaptive augmentation," in *Proceedings of the Web Conference 2021*, 2021, pp. 2069–2080.
- [27] X. He, X. Bresson, T. Laurent, A. Perold, Y. LeCun, and B. Hooi, "Harnessing explanations: Llm-to-lm interpreter for enhanced text-attributed graph representation learning," *arXiv preprint arXiv:2305.19523*, 2023.
- [28] T. Kipf, "Semi-supervised classification with graph convolutional networks," *arXiv preprint arXiv:1609.02907*, 2016.
- [29] Z. Wen and Y. Fang, "Augmenting low-resource text classification with graph-grounded pre-training and prompting," in *Proceedings of the 46th International ACM SIGIR Conference on Research and Development in Information Retrieval*, 2023, pp. 506–516.
- [30] W. Hu, M. Fey, M. Zitnik, Y. Dong, H. Ren, B. Liu, M. Catasta, and J. Leskovec, "Open graph benchmark: Datasets for machine learning on graphs," *Advances in neural information processing systems*, vol. 33, pp. 22 118–22 133, 2020.
- [31] P. Velickovi ˇ c, G. Cucurull, A. Casanova, A. Romero, P. Lio, and Y. Bengio, "Graph attention networks," ´ *arXiv preprint arXiv:1710.10903*, 2017.
- [32] C. Yang, Q. Wu, and J. Yan, "Geometric knowledge distillation: Topology compression for graph neural networks," in *Advances in Neural Information Processing Systems*, A. H. Oh, A. Agarwal, D. Belgrave, and K. Cho, Eds., 2022.
- [33] S. Zhang, Y. Liu, Y. Sun, and N. Shah, "Graph-less neural networks: Teaching old MLPs new tricks via distillation," in *International Conference on Learning Representations*, 2022.
- [34] H. Touvron, L. Martin, K. Stone, P. Albert, A. Almahairi, Y. Babaei, N. Bashlykov, S. Batra, P. Bhargava, S. Bhosale *et al.*, "Llama 2: Open foundation and fine-tuned chat models," *arXiv preprint arXiv:2307.09288*, 2023.
- [35] L. Zheng, W.-L. Chiang, Y. Sheng, S. Zhuang, Z. Wu, Y. Zhuang, Z. Lin, Z. Li, D. Li, E. Xing, H. Zhang, J. E. Gonzalez, and I. Stoica, "Judging LLM-as-a-judge with MT-bench and chatbot arena," in *Thirtyseventh Conference on Neural Information Processing Systems Datasets and Benchmarks Track*, 2023.

# Technical appendices and supplementary material

In the Appendix, we provide supplementary material to the main paper. The structure is as follows:

- 1. Section A presents the attention distribution across graph and text tokens on Pubmed dataset.
- 2. Section B presents computational costs analysis of LoReC.
- 3. Section C outlines the experimental settings and hyper-parameters analysis in detail.
- 4. Section D presents pseudo codes of LoReC.

# A Attention Distribution Across Graph and Text Tokens on PubMed Dataset.

Figure 5: Visualization of the attention distribution between graph and text tokens across decoding layers on the PubMed dataset. The results illustrate the dynamic evolution of attention patterns as the generation proceeds.

As illustrated in Fig. 5, our experiments using GraphGPT on the PubMed dataset reveal that attention progressively shifts from graph tokens to text tokens as generation proceeds. This phenomenon explains the suboptimal performance of GraphLLM models: due to their autoregressive nature, LLMs tend to over-rely on textual features while neglecting graph information. Notably, this attention imbalance becomes more pronounced in deeper layers, confirming our hypothesis.

# B Computational Costs Analysis

LoReC operates "Look" and "Remember" dynamically based on uncertainty. Specifically, when uncertainty remains low across all layers, indicating high model confidence, these operations are not triggered. This mechanism efficiently enhances model's comprehension of graph data without extra computation. Similarly, for the "Contrast" operation, we employ a gate function Igate to dynamically trigger graph-contrast logits calculation only when needed, thereby optimizing both computational time and memory consumption. Overall, while LoReC incurs a modest increase in time and memory costs, it achieves substantial performance improvements. The comparisons on latency, time cost, and memory are shown in Table 4.

Table 4: Performance comparison of different methods and LoReC in latency, time cost, memory usage, and accuracy.

| Method        | Latency<br>Memory<br>(ms/token)<br>(GB) |       | Time Cost(s) | Accuracy(%) |  |
|---------------|-----------------------------------------|-------|--------------|-------------|--|
| LoReC         | 82.69                                   | 27.93 | 280.65       | 71.64       |  |
| Qwen3-8b      | 13.67                                   | 18.22 | 259.15       | 65.91       |  |
| GraphPrompter | 45.23                                   | 18.43 | 201.11       | 66.52       |  |

# C Hyper-parameters Analysis

#### C.1 Complete Configurations

Following GraphGPT [4] and GraphPrompter [19], we adopt their reported parameter initializations and only optimize the hyperparameters specific to LoReC. For GraphGPT, the edge dropout probability *µ* ranges from 0.2 to 0.3 to maintain essential graph structural integrity. Additionally, we adaptively change the edge threshold across different datasets to avoid removing vital information from sparse graphs. All detailed dataset-specific hyperparameter configurations are summarized in Table 5.

| Base Model    | Dataset  | µ   | ω   | ε   | ϑ   | ϖ    | ϱ    | Entropy<br>Threshold | Edge<br>Threshold |
|---------------|----------|-----|-----|-----|-----|------|------|----------------------|-------------------|
| GraphGPT      | Arxiv    | 0.2 | 0.7 | 0.5 | 1.0 | 0.2  | 0.25 | 0.75                 | 10                |
|               | PubMed   | 0.2 | 0.7 | 1.0 | 1.0 | 0.1  | 0.1  | 0.75                 | 10                |
|               | Cora     | 0.3 | 0.7 | 0.8 | 1.0 | 0.15 | 0.2  | 0.75                 | 20                |
| GraphPrompter | Cora     | 0.2 | 0.7 | 1.0 | 1.0 | 0.1  | 0.1  | 0.75                 | 10                |
|               | Citeseer | 0.2 | 0.7 | 1.0 | 1.0 | 0.1  | 0.1  | 0.75                 | 10                |
|               | Arxiv    | 0.2 | 0.7 | 1.0 | 1.0 | 0.1  | 0.1  | 0.75                 | 10                |
|               | Products | 0.2 | 0.7 | 1.0 | 1.0 | 0.1  | 0.1  | 0.75                 | 10                |

Table 5: Parameter settings for LoReC across different base models and datasets.

#### C.2 Effect of Dual-contrastive Decoding Strength.

To identify optimal settings for the contrastive weights ⇁ and β, we perform a grid search over the range [0, 10.0]. As illustrated in Fig. 6b and Fig. 6d, we observe that while moderate contrastive strength enhances performance, excessive values (*>* 1*.*0) can compromise the model's original inference capability by over-correcting the logits. Specifically, the contrastive divergence terms tend to overwhelm the final logit distribution, causing severe over-correction that distorts the model's original inference capability. Therefore, we conduct a refined grid search over the range [0.1, 1.0] to determine optimal values. As demonstrated in Fig. 6a and Fig. 6c, the optimal text-contrastive magnitude is approximately 0.5, while the optimal graph-contrastive magnitude is around 1.0.

Figure 6: (a-b) Results under different text-contrastive magnitudes ⇁; (c-d) Results under different graph-contrastive magnitudes β.

#### C.3 Effect of Entropy Threshold and Edge Threshold.

Figure 7 demonstrates the impact of entropy threshold and edge threshold. For the entropy threshold, which determines when to activate the "*Look*" and "*Remember*" modules, exhibits optimal performance around 0.75 within an effective range of [0.65, 0.90]. The edge threshold serves as the gating function Igate in Eq. (14) to determine whether graph-contrastive decoding should be applied, which achieves peak performance at approximately 10 edges. Understandably, a high edge threshold makes graph-contrastive decoding hard to trigger, while a low edge threshold would remove vital information from sparse graphs.

Figure 7: (Left) Results under different entropy threshold. (Right) Results under different edge threshold. Both evaluated on the Arxiv dataset with GraphGPT as the base model.

# D Pseudo Codes of LoReC

We present the algorithm pipeline as follows. The equations mentioned in the algorithm can be seen in the main text.

#### Algorithm 1 *Look*: Attention Redistribution

```
1: Input: Graph tokens CG, Text tokens CT , Model M.
 2: At every decoding step t:
 3: Initial set trigger = False.
 4: for l = 0 to L ↓ 1 do
 5: H(l)
        t = ↓ 1
                log N
                     N
                        i=1 p
                             (l)
                             ω log p
                                     (l)
                                     ω (Eq. (5)).
 6: if H(l)
          t > ϱ then
 7: trigger = True.
 8: end if
 9: end for
10: for l = l + 1 to L ↓ 1 do
11: Select graph attention logits e(l)
                                    j at layer l.
12: Execute e˜
                (l)
                j = e
                       (l)
                       j + ς |e
                                (l)
                                j | (Eq. (6)).
13: Recalculate attention weights A˜(l) = Softmax(e˜(l)
                                                         ).
14: end for
15: Output: Redistributed attention weights A˜.
```

#### Algorithm 2 *Remember*: Graph Re-injection

```
1: Input: Input embedding x(0), Graph Tokens CG.
2: Initial set trigger = False.
3: for l = 0 to L ↓ 1 do
4: FFNbase = ε(x(l)
                      W(l)
                         1 )W(l)
                               2 ;
5: H(l)
       t = ↓ 1
               log N
                   N
                      i=1 p
                           (l)
                           ω,i log p
                                  (l)
                                  ω,i (Eq. (5)).
6: if H(l)
         t > ϱ and trigger == False then
7: trigger = True.
8: Wg
          1 ⇐ CG, Wg
                        2 ⇐ C↑
                               G ;
9: Memgraph = ε(x(l)
                          Wg
                             1)Wg
                                  2;
10: FFNfinal = (1 ↓ φ) · FFNbase + φ · Memgraph.
11: else
12: FFNfinal = FFNbase.
13: end if
14: end for
15: Output: Final hidden state x(L)
                                 .
```

## Algorithm 3 LoReC Strategy

```
1: Input: Graph tokens CG, Text tokens CT , Model M.
2: Construct perturbed graph G˜ via Adaptive Augmentation (Eq. (13)).
3: At every decoding step t:
4: for l = 0 to L ↓ 1 do
5: Compute Uncertainty H(l)
                            t (Eq. (5)).
6: if H(l)
         t > ϱ then
7: Apply Look: Reallocate Attention (Eq. (6)).
8: Apply Remember: Inject Graph (Eq. (11)).
9: end if
10: Calculate logits vorig = M(G, x<t).
11: Calculate logits vtext = M(⇒, x<t).
12: Calculate logits vaug = M(G˜, x<t).
13: Apply Contrast: vfinal ⇐ vorig, vtext, vaug (Eq. (14)).
14: Sample yt ↘ Softmax(vfinal).
15: x<t+1 ⇐ Concat(x<t, yt).
16: end for
17: Output: Model prediction yt
```