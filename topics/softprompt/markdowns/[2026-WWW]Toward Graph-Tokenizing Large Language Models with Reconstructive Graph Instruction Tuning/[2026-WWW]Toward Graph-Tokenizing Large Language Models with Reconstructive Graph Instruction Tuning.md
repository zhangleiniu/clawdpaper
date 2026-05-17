# Toward Graph-Tokenizing Large Language Models with Reconstructive Graph Instruction Tuning

Zhongjian Zhang<sup>∗</sup> zhangzj@bupt.edu.cn Beijing University of Posts and Telecommunications Beijing, China

Xiao Wang<sup>∗</sup> xiao\_wang@buaa.edu.cn Beihang University Beijing, China

Mengmei Zhang zhangmengmei@bestpay.com.cn China Telecom Bestpay Beijing, China

Jiarui Tan tanjiarui@bupt.edu.cn Beijing University of Posts and Telecommunications Beijing, China

#### Abstract

The remarkable success of large language models (LLMs) has motivated researchers to adapt them as universal predictors for various graph-related tasks, with the ultimate goal of developing a graph foundation model that generalizes diverse scenarios. The key challenge is to align graph data with language spaces so that LLMs can better comprehend graphs. As a popular paradigm, Graph-Tokenizing LLMs (GTokenLLMs) encode complex structures and lengthy texts into a graph token sequence, and then align them with text tokens via language instructions tuning. Despite their initial success, our information-theoretic analysis reveals that existing GTokenLLMs rely solely on text supervision from language instructions, which achieve only implicit graph–text alignment, resulting in a text-dominant bias that underutilizes graph context. To overcome this limitation, we first prove that the alignment objective is upper-bounded by the mutual information between the input graphs and their hidden representations in the LLM, which motivates us to improve this upper bound to achieve better alignment. To this end, we further propose a reconstructive graph instruction tuning pipeline, RGLM[1](#page-0-0) . Our key idea is to reconstruct the graph information from the LLM's graph token outputs, explicitly incorporating graph supervision to constrain the alignment process. Technically, we embody RGLM by exploring three distinct variants from two complementary perspectives: RGLM-Decoder from the input space; RGLM-Similarizer and RGLM-Denoiser from the latent space. Additionally, we theoretically analyze the alignment effectiveness of each variant. Extensive experiments on various benchmarks and task scenarios validate the effectiveness of the proposed RGLM, paving the way for new directions in GTokenLLMs' alignment research.

<span id="page-0-0"></span><sup>1</sup>The source code is available at<https://github.com/zhongjian-zhang/RGLM>

[This work is licensed under a Creative Commons Attribution 4.0 International License.](https://creativecommons.org/licenses/by/4.0) WWW '26, Dubai, United Arab Emirates.

© 2026 Copyright held by the owner/author(s). ACM ISBN 979-8-4007-2307-0/2026/04 <https://doi.org/10.1145/3774904.3792077>

Chuan Shi† shichuan@bupt.edu.cn Beijing University of Posts and Telecommunications Beijing, China

### CCS Concepts

• Mathematics of computing → Graph algorithms; • Computing methodologies → Natural language generation.

### Keywords

Graph Foundation Models; Large Language Models; Graph Mining

#### ACM Reference Format:

Zhongjian Zhang, Xiao Wang, Mengmei Zhang, Jiarui Tan, and Chuan Shi. 2026. Toward Graph-Tokenizing Large Language Models with Reconstructive Graph Instruction Tuning. In Proceedings of the ACM Web Conference 2026 (WWW '26), April 13–17, 2026, Dubai, United Arab Emirates. ACM, New York, NY, USA, [13](#page-12-0) pages.<https://doi.org/10.1145/3774904.3792077>

#### 1 Introduction

Graph data are ubiquitous in the real world, such as social networks [\[18\]](#page-8-0) and webpage networks [\[42\]](#page-8-1). Traditional graph neural networks (GNNs) [\[20,](#page-8-2) [44\]](#page-8-3) are powerful tools for modeling graph structures, but they suffer from a weak multi-task handling capability [\[3\]](#page-8-4). Recently, the success of GPT-style LLMs [\[1,](#page-8-5) [6,](#page-8-6) [33\]](#page-8-7) has motivated numerous studies to adapt them to the graph learning domain, particularly for text-attributed graphs (TAGs), where each node is associated with a text attribute. The ultimate goal is to build a graph foundation model that generalizes across diverse scenarios [\[25\]](#page-8-8), in which LLMs are typically employed as predictors to accomplish various graph tasks, e.g., node classification, exhibiting promising potential and attracting considerable attention [\[5,](#page-8-9) [40,](#page-8-10) [56,](#page-8-11) [61\]](#page-9-0).

A central challenge in this endeavor lies in aligning graph data with the natural language embedding space, so that LLMs can better comprehend graphs. To address this challenge, existing efforts mainly fall into two categories: Graph-Textualizing LLMs (GTextLLMs) [\[5,](#page-8-9) [8,](#page-8-12) [10,](#page-8-13) [37,](#page-8-14) [59\]](#page-9-1) and Graph-Tokenizing LLMs (GToken-LLMs) [\[3,](#page-8-4) [22,](#page-8-15) [32,](#page-8-16) [36,](#page-8-17) [55\]](#page-8-18). The GTextLLMs utilize natural language to describe graphs via manually crafted prompt templates, directly aligning them with text. However, such strategies often suffer from redundancy and imprecise characterization [\[3,](#page-8-4) [5\]](#page-8-9). In contrast, GTokenLLMs construct various language instructions around graph tasks to perform tuning alignment, demonstrating superior performance while maintaining cost-effective training schemes. As shown

<sup>∗</sup>Both authors contributed equally to this research.

<sup>†</sup>Corresponding author.

<span id="page-1-0"></span>**(a) Existing Pipeline**

**(b) Our Pipeline**

Figure 1: (a) Typical graph instruction tuning methods follow an LLM-centric design that solely leverages text supervision. (b) RGLM designs extra reconstructive graph tasks to explicitly incorporate graph supervision into the tuning process.

in Figure [1\(](#page-1-0)a), GTokenLLMs typically adopt a TAG encoder to encode the complex structures and lengthy texts into a graph token sequence. This sequence is then aligned with the LLM embedding space via a projector, and subsequently used as prefix tokens for querying LLMs. However, this pipeline: TAG encoder → projector → LLM ⇐ language instructions (where "⇐" denotes supervision), is predominantly LLM-centric: (i) graph comprehension largely depends on graph-text alignment and the selected TAG encoder, and (ii) supervision derives exclusively from text data. This naturally raises a question: Can language instructions alone effectively support graph–text alignment? Answering this question is essential for advancing more effective and principled alignment strategies.

Here, we analyze the relationship between language instruction tuning and graph–text alignment from an information-theoretic perspective. In GTokenLLMs, the ideal optimization objective is to maximize the contribution of graph tokens to generating the current text token, given the preceding text context, which can be realized by maximizing the Conditional Graph–Text Mutual Information (C-GTMI). We prove that C-GTMI can be decomposed into two main terms (see Theorem [3.1\)](#page-2-0): (i) a graph–text alignment term and (ii) a textual autoregressive dependency term. However, we find that the current GTokenLLMs [\[3,](#page-8-4) [32,](#page-8-16) [52\]](#page-8-19) primarily optimize the second term, but neglect the explicit optimization of the first term, which achieves only implicit graph-text alignment. This leads to a bias toward textual information, potentially diminishing the significance of graph context in graph comprehension, yielding a suboptimal C-GTMI and limited alignment. Therefore, another question naturally arises: How can we more effectively optimize C-GTMI to achieve better alignment? Considering that LLMs' semantic space is high-dimensional, designing a stable and effective optimization mechanism for this purpose remains a significant challenge.

In this paper, we first prove that the C-GTMI is upper-bounded by the mutual information between the input graph and its hidden representations in the LLM (see Lemma [3.1\)](#page-2-1). This result motivates us to improve this upper bound to achieve better alignment, and this improvement can be realized through reconstruction. To this end, we further propose a novel alignment pipeline, RGLM, termed reconstructive graph instruction tuning. Our key idea is to reconstruct the graph information from the LLM's graph token outputs, which are largely ignored in current GTokenLLMs. As illustrated in

<span id="page-1-1"></span>Figure 2: Neighbor detail template for graph serialization [\[3\]](#page-8-4).

Figure 1(b), this pipeline explicitly incorporates graph supervision to constrain the alignment process. Technically, we embody RGLM by exploring three variants from two complementary perspectives: RGLM-Decoder, defined from the input space; RGLM-Similarizer and -Denoiser, defined from the latent space. Additionally, we theoretically analyze how each RGLM variant optimizes the upper bound of the C-GTMI. Our main contributions are as follows:

- We are the first to theoretically reveal that current GTokenLLMs using language instructions tuning achieve only implicit graph-text alignment, and prove that the alignment objective is upper-bounded by the mutual information between the input graphs and their hidden representations in the LLM.
- We propose a reconstructive graph instruction tuning pipeline, called RGLM, and explore three distinct variants: RGLM-Decoder from the input space, RGLM-Similarizer and RGLM-Denoiser from the latent spaces. Additionally, we theoretically analyze the alignment effectiveness of each variant.
- Experimental results on four datasets demonstrate that the proposed RGLM, which introduces different reconstructive graph losses, achieves substantial improvements in supervised learning, multidataset generalization, and zero-shot capability, highlighting its potential as a graph foundation model.

#### 2 Preliminary

#### 2.1 Text-attributed Graphs (TAGs)

We define a TAG as Gfull =(Vfull, Efull, Sfull), where Vfull ={ } |Vfull | =1 Efull ={ } | Efull | =1 , Sfull ={ } |Sfull | =1 denote the node, edge, and text set, respectively. The text set Sfull is typically encoded into node features Zfull = {z1, . . . , z|Vfull <sup>|</sup> } using pre-trained language models [\[7,](#page-8-20) [30\]](#page-8-21). To efficiently process node-level tasks with LLMs, e.g., node classification, it is common to sample a subgraph centered at a node to reduce computational cost and irrelevant information [\[3,](#page-8-4) [32\]](#page-8-16). Formally, we denote G ℎ sub ()=(V<sup>ℎ</sup> , E ℎ , Z ℎ ) as the ℎ-hop subgraph centered at node , where V<sup>ℎ</sup> includes all nodes within ℎ hops of , E ℎ contains their interconnecting edges, and Z ℎ is the corresponding feature matrix. For simplicity, we use G ={V, E, Z} to denote such subgraphs when clear from context.

### 2.2 Graph-Tokenizing LLMs (GTokenLLMs)

Generally, a -parameterized LLM models the canonical causal distribution over a text token sequence 1: = (1, . . . , ) of length as () = Î =1 ( |<). To enable LLMs to understand graph content, GTokenLLMs encode complex structures and lengthy texts into a graph token sequence, and treat them as prefix tokens for querying LLMs. As illustrated in Figure [3\(](#page-4-0)a), a graph G is first encoded as a token sequence via a TAG encoder F, where F can be a predefined GNN [\[14,](#page-8-22) [22,](#page-8-15) [55\]](#page-8-18) or a graph serialization template [\[3,](#page-8-4) [32,](#page-8-16) [52\]](#page-8-19). These tokens are subsequently projected into the LLM's

input space via a -parameterized projector P. Thus, the canonical causal distribution is reformulated as:

$$p_{\Theta}(\mathbf{x}) = \prod_{i=1}^{T} p_{\Theta}(\mathbf{x}_{i} | \mathbf{v}, \mathbf{x}_{< i}), \quad \mathbf{v} = \mathcal{P}_{\phi} \circ \mathcal{F}(\mathcal{G}),$$
 (1)

where Θ = {, } is the parameters, 1: = (1, . . . , ) is the graph token sequence of length . In this paper, we adopt the stateof-the-art graph serialization Neighbor Detail Template [\[3\]](#page-8-4) as F, owing to its elaborate descriptions of a node and its surrounding neighborhood, which is more suitable for our subsequent reconstruction task. As illustrated in Figure [2,](#page-1-1) given a central node , we construct a fixed-size computational tree rooted at to represent its ℎ-hop subgraph. In this tree, serves as the root, its 1-hop neighbors are assigned as its children, 2-hop neighbors as the children of 1-hop neighbors, and so on. When a node has more neighbors than the predefined size, we randomly sample a subset; if it has fewer neighbors, we insert placeholder nodes to maintain structural consistency. The tree is then traversed in level-order to produce a fixed-length graph token sequence, where each token corresponds to a node and is represented by its feature z. This process effectively transforms the graph structure into a sequence while preserving the hierarchical neighborhood information.

Typically, GTokenLLMs are trained with supervised instruction tuning, where the model parameters Θ are optimized by minimizing an autoregressive loss on language supervision (e.g., textual labels of node classification). In this setting, the autoregressive loss enforces next-token prediction, i.e., each input token yields one output conditioned on the preceding context. The overall objective is to maximize the log-likelihood of the supervised textual outputs.

$$\mathcal{L}_{\text{text}} (\Theta = \{\theta, \phi\}, \mathcal{G}, \mathbf{x}) = \frac{-1}{|\mathcal{S}|} \sum_{i \in \mathcal{S}} \log p_{\Theta}(\mathbf{x}_i | \mathbf{v}, \mathbf{x}_{< i}), \qquad (2)$$

where S ⊆ { + 1, . . . , } denotes the index set of textual label tokens in the input sequence. As indicated in Equation [\(2\)](#page-2-2), only the text outputs ∈S are supervised.

### 3 Motivation Analysis

### 3.1 Implicit Graph-Text Alignment of Existing GTokenLLMs

Given an input token sequence of length , consisting of a prefix graph token sequence 1: = (1, . . . , ) and a text token sequence 1: = (1, . . . , ), where = − . At decoding step , GTokenLLMs predict conditioned on and < . We denote entropy by H (·) and mutual information by I (·; ·). The ideal optimization objective of GTokenLLMs is to maximize the contribution of graph tokens to generating the current text token, given the preceding text context. To formalize it, we first give the definition:

Definition 3.1 (Conditional Graph-Text Mutual Information (C-GTMI)). At decoding step , let and < denote the LLM's hidden representation of the graph tokens and the preceding text tokens, respectively. The C-GTMI is defined as I ( ; | < ), which measures how much the graph tokens contribute to generating the current text token given the preceding text context.

Based on the above definition, the optimization objective of GTokenLLMs can be realized by maximizing the C-GTMI.

<span id="page-2-0"></span>Theorem 3.1 (Implicit Graph-Text Alignment via Autoregressive Loss). The C-GTMI can be decomposed as:

$$I(x_t; s^G | s_{< t}^T) = I(x_t; s^G) + I(x_t; s_{< t}^T | s^G) - I(x_t; s_{< t}^T),$$
 (3)

where I ( ; ) reflects graph-text alignment, I ( ; < | ) captures textual autoregressive dependencies, and I ( ; < ) depends only on the textual data distribution.

Theorem [3.1](#page-2-0) reveals that the autoregressive loss on language supervision primarily optimizes the textual autoregressive dependency, but only implicitly encourages graph-text alignment, namely that I ( ; ) is not explicitly optimized. Consequently, the model tends to overly rely on textual information, potentially diminishing the significance of graph context in graph comprehension, yielding a suboptimal C-GTMI and limited performance.

Proof. In practice, the autoregressive training objective of GTokenLLMs is the cross-entropy loss between the true distribution and the model distribution . Equivalently, at step , this can be written as the negative log-likelihood:

<span id="page-2-3"></span>
$$\mathcal{L}_{CE} = -\mathbb{E} \left[ \log q_{\theta} \left( \mathbf{x}_{t} | \mathbf{v}, \mathbf{x}_{< t} \right) \right]$$

$$= \mathcal{H}(\mathbf{x}_{t} | \mathbf{v}, \mathbf{x}_{< t}) + \mathbb{E} \left[ KLp(\mathbf{x}_{t} | \cdot) \parallel q_{\theta}(\mathbf{x}_{t} | \cdot) \right]$$

$$\geq \mathcal{H} \left( \mathbf{x}_{t} | \mathbf{v}, \mathbf{x}_{< t} \right).$$

$$(4)$$

Since decoder-only LLMs generate tokens based on their internal hidden states rather than directly on raw input tokens, the conditional probability of the next text token can be equivalently expressed in terms of these hidden representations. Thus, we have:

$$q_{\theta}(\mathbf{x}_t | \mathbf{v}, \mathbf{x}_{< t}) = q_{\theta}(\mathbf{x}_t | \mathbf{s}^G, \mathbf{s}_{< t}^T).$$
 (5)

<span id="page-2-2"></span>This formulation highlights that the prediction of the next token depends solely on the internal hidden representations of both modalities, providing a foundation for analyzing alignment at the level of hidden states. Substituting this into Equation [\(4\)](#page-2-3) yields:

$$\mathcal{L}_{CE} = -\mathbb{E}[\log q_{\theta}(\mathbf{x}_t | \mathbf{s}^G, \mathbf{s}_{< t}^T)] \ge \mathcal{H}(\mathbf{x}_t | \mathbf{s}^G, \mathbf{s}_{< t}^T). \tag{6}$$

According to the mutual information identity:

$$\mathcal{H}(\mathbf{x}_t | \mathbf{s}^G, \mathbf{s}_{< t}^T) = \mathcal{H}(\mathbf{x}_t | \mathbf{s}_{< t}^T) - \mathcal{I}(\mathbf{x}_t; \mathbf{s}^G | \mathbf{s}_{< t}^T). \tag{7}$$

Intuitively, H ( | < ) is determined by the data distribution, and minimizing H ( | , < ) is equivalent to maximizing the C-GTMI I ( ; | < ). By the chain rule of mutual information, we have:

$$I(x_t; \mathbf{s}^G | \mathbf{s}_{< t}^T) = I(x_t; \mathbf{s}^G) + I(x_t; \mathbf{s}_{< t}^T | \mathbf{s}^G) - I(x_t; \mathbf{s}_{< t}^T).$$
(8)

## 3.2 Towards Explicit Graph–Text Alignment

To achieve better alignment by more effectively optimizing C-GTMI, we first theoretically establish an upper bound for C-GTMI:

<span id="page-2-1"></span>Lemma 3.1 (Upper Bound of C-GTMI). Given an input graph G, the C-GTMI is upper-bounded by the mutual information between the graph G and its hidden representations in the LLM, i.e.,

$$I(\mathbf{x}_t; \mathbf{s}^G | \mathbf{s}_{< t}^T) \le I(\mathcal{G}; \mathbf{s}^G). \tag{9}$$

Lemma [3.1](#page-2-1) motivates us to optimize the lower bound of I (G; ), and this improvement can be further realized through reconstruction [\[4,](#page-8-23) [15,](#page-8-24) [38,](#page-8-25) [39\]](#page-8-26), which in turn improves the attainable upper bound of C-GTMI. This not only explicitly optimizes the graph–text

alignment term I ( ; ), but also enhances autoregressive dependency modeling I ( ;< | ), thereby achieving better alignment.

Proof. Based on the chain rule of mutual information, we first analyze the I (G, , ) under the condition < and have:

$$I(\mathcal{G}; \mathbf{s}^{G}, \mathbf{x}_{t} | \mathbf{s}^{T}_{< t}) = I(\mathcal{G}; \mathbf{s}^{G} | \mathbf{s}^{T}_{< t}) + I(\mathcal{G}; \mathbf{x}_{t} | \mathbf{s}^{G}, \mathbf{s}^{T}_{< t})$$

$$= I(\mathcal{G}; \mathbf{x}_{t} | \mathbf{s}^{T}_{< t}) + I(\mathcal{G}; \mathbf{s}^{G} | \mathbf{x}_{t}, \mathbf{s}^{T}_{< t}).$$

$$(10)$$

By equating the two expressions and rearranging terms, and then applying the symmetry of mutual information, we obtain:

$$I(\mathcal{G}; \mathbf{s}^{G} | \mathbf{s}_{< t}^{T}) - I(\mathcal{G}; \mathbf{s}^{G} | \mathbf{x}_{t}, \mathbf{s}_{< t}^{T})$$

$$= I(\mathcal{G}; \mathbf{x}_{t} | \mathbf{s}_{< t}^{T}) - I(\mathcal{G}; \mathbf{x}_{t} | \mathbf{s}^{G}, \mathbf{s}_{< t}^{T})$$

$$= I(\mathbf{x}_{t}; \mathcal{G} | \mathbf{s}_{< t}^{T}) - I(\mathbf{x}_{t}; \mathcal{G} | \mathbf{s}^{G}, \mathbf{s}_{< t}^{T})$$

$$= I(\mathbf{x}_{t}; \mathbf{s}^{G} | \mathbf{s}_{< t}^{T}) - I(\mathbf{x}_{t}; \mathbf{s}^{G} | \mathcal{G}, \mathbf{s}_{< t}^{T}).$$
(11)

Given that graph tokens are typically input as prefix tokens into decoder-only LLMs, the are deterministically derived from G, thus we have I ( ; | G, < ) = 0, yielding the identity:

$$I(\mathbf{x}_{t}; \mathbf{s}^{G} | \mathbf{s}_{< t}^{T}) = I(\mathcal{G}; \mathbf{s}^{G} | \mathbf{s}_{< t}^{T}) - I(\mathcal{G}; \mathbf{s}^{G} | \mathbf{x}_{t}, \mathbf{s}_{< t}^{T})$$

$$= \mathcal{H}(\mathbf{s}^{G} | \mathbf{s}_{< t}^{T}) - I(\mathcal{G}; \mathbf{s}^{G} | \mathbf{x}_{t}, \mathbf{s}_{< t}^{T}) \qquad (12)$$

$$\leq \mathcal{H}(\mathbf{s}^{G} | \mathbf{s}_{< t}^{T}).$$

Since I ( ; < ) = H ( ) − H ( | < ) ≥ 0, it follows:

$$\mathcal{H}(\mathbf{s}^G | \mathbf{s}_{< t}^T) \le \mathcal{H}(\mathbf{s}^G). \tag{13}$$

Moreover, since is a deterministic function of G:

$$I(\mathcal{G}; \mathbf{s}^G) = \mathcal{H}(\mathbf{s}^G) - \mathcal{H}(\mathbf{s}^G | \mathcal{G}) = \mathcal{H}(\mathbf{s}^G). \tag{14}$$

Combining the inequalities yields the final result:

$$I(\mathbf{x}_t; \mathbf{s}^G | \mathbf{s}_{< t}^T) \le I(\mathcal{G}; \mathbf{s}^G). \tag{15}$$

□

#### 4 Methodology

#### 4.1 Overview

Motivated by Lemma [3.1,](#page-2-1) we propose a reconstructive graph instruction tuning pipeline, called RGLM, which explicitly optimizes the lower bound of I (G; ) through extra reconstructive graph tasks. As shown in Figure [3\(](#page-4-0)a), a graph G is first serialized into a token sequence using the neighbor detail template F. These tokens are aligned with the text space via a -parameterized projector, and then used as prefix tokens to query the -parameterized LLM. Our RGLM aims to reconstruct graph information from the LLMgenerated graph token representation . Since may contain multiple tokens for the same node (e.g., node appears four times in Figure [2\)](#page-1-1), we apply mean aggregation over these tokens to obtain the reconstruction token representation H = {h1, · · · , h|V | }:

$$\mathbf{h}_{v} = \frac{1}{|\Gamma(v)|} \sum_{i \in \Gamma(v)} \mathbf{s}_{i}^{G}, \quad \forall v \in \mathcal{V},$$
 (16)

where Γ() ⊆ {1, . . . , } denotes the index set of tokens associated with node in . Here, to reduce computational cost and avoid catastrophic forgetting [\[21\]](#page-8-27), we adopt LoRA [\[16\]](#page-8-28) for fine-tuning the LLM. The training objective comprises two components:

<span id="page-3-1"></span>
$$\mathcal{L}_{\text{RGLM}} = \mathcal{L}_{\text{text}} + \mathcal{L}_{\text{graph}},$$
 (17)

where Ltext is the textual autoregressive loss defined in Equation [\(2\)](#page-2-2), and Lgraph is an extra reconstruction term on graph data. The Lgraph is defined using a customized metric M that measures the discrepancy between the reconstruction tokens H and a predefined target derived from the graph G. Formally, this loss is expressed as:

$$\mathcal{L}_{\text{graph}}(\Theta = \{\phi, \theta, \pi\}, \mathcal{G}, \mathbf{x}) = \mathcal{M}\left(\mathcal{J}_{\pi}\left(\mathbf{H}\right), \mathcal{R}\left(\mathcal{G}\right)\right), \tag{18}$$

where J is a -parameterized post-projection function, which maps H to be consistent with the predefined target. The function R constructs the reconstruction target from G, which may include any observable graph signals. Evidently, the choice of R and M yields different variants. In the following, we explore three variants with alignment guarantees from two complementary perspectives. In the input space, we consider a variant that directly reconstructs the raw node features and topology. In the latent space of pre-trained GNNs, we examine two semantic variants that reconstruct latent node representations: one uses a similarity-based objective while the other employs a denoising strategy.

## 4.2 Raw Graph Reconstruction in Input Space

In the input space, we introduce RGLM-Decoder, which reconstructs the raw graph information from H. As shown in Figure [3\(](#page-4-0)b), we train a feature decoder and a structure decoder to reconstruct the node features and the adjacency, respectively. In this setting, J is instantiated by and , while R consists of a pretrained language model for text encoding and an adjacency matrix extractor. The metric M is defined as the mean squared error (MSE) for feature reconstruction and the binary cross entropy (BCE) for structure reconstruction. The objective function is formulated as:

$$\mathcal{L}_{\text{graph}} = \lambda_f \cdot \mathcal{L}_{\text{feat}} + \lambda_s \cdot \mathcal{L}_{\text{topo}}, \tag{19}$$

$$\mathcal{L}_{\text{feat}} = \frac{1}{|\mathcal{V}|} \sum_{i=1}^{|\mathcal{V}|} \left\| d_f(\mathbf{h}_i) - \mathbf{z}_i \right\|_2^2, \tag{20}$$

$$\mathcal{L}_{\text{topo}} = -\frac{1}{|\mathcal{E}|} \sum_{(i,j) \in \mathcal{E}} \log \sigma (d_s(\mathbf{h}_i, \mathbf{h}_j))$$
$$-\frac{1}{|\hat{\mathcal{E}}|} \sum_{(i,j') \in \hat{\mathcal{E}}} \log (1 - \sigma(d_s(\mathbf{h}_i, \mathbf{h}_{j'}))), \tag{21}$$

where E and Eˆ represent sets of existing and non-existing connections in G, respectively, and z denotes the node feature. (·) is the sigmoid function, and balance the feature and structural reconstruction losses, respectively.

<span id="page-3-0"></span>Proposition 4.1 (Lower Bound via RGLM-Decoder). Given a graph G = (Z, A), where Z denotes the node feature matrix and A the adjacency matrix, minimizing the reconstruction losses Lfeat and Ltopo provides a variational lower bound of I (G; ):

$$I(\mathcal{G}; \mathbf{s}^G) \ge \mathcal{H}(\mathbf{Z}) + \mathcal{H}(\mathbf{A}) - \frac{1}{\lambda_f} \mathcal{L}_{feat} - \frac{1}{\lambda_s} \mathcal{L}_{topo}.$$
 (22)

The proof is given in Appendix [B.1.](#page-10-0) Proposition [4.1](#page-3-0) indicates minimizing the raw graph reconstruction loss maximizes a computable lower bound of I (G; ), which directly improves the upper bound of optimization objective C-GTMI I ( ; | < ).

<span id="page-4-0"></span>Figure 3: (a) Overview of RGLM. Given an input TAG, RGLM aims to reconstruct the graph information from the LLM's graph token outputs, explicitly incorporating graph supervision to constrain the alignment process. (b) Decoder variant directly reconstructs the raw node features and topology in the input space. (c) Similarizer and (d) Denoiser variants reconstruct latent node representations of pre-trained GNNs via the cosine-similarity and denoising strategy, respectively.

### 4.3 Node Representation Reconstruction in Latent Space

Unlike reconstructing the raw graph information in the input space, this subsection focuses on reconstructing node representation in the latent space of pre-trained GNNs. Specifically, we first pretrain an LM-based GNN encoder to obtain fine-grained node representations, and then train a lightweight module, Similarizer or Denoiser, to reconstruct node-level semantics from the H.

LM-based Pre-trained GNN Encoder. To obtain fine-grained node representations that effectively capture discrete graph structures and multi-level feature information (i.e., node-, edge-, and graph-level), we pretrain an LM-based GNN encoder within an autoencoder framework [\[50,](#page-8-29) [60\]](#page-9-2). Specifically, given a full TAG Gfull = (Vfull, Efull, Sfull), we first encode the textual attributes Sfull using Sentence-BERT [\[30\]](#page-8-21) to extract the initial node features Zfull. Following [\[29,](#page-8-30) [60\]](#page-9-2), to further enhance structural awareness, we incorporate learnable edge embeddings by treating absent edges as a special edge type, while introducing LapPE and RWSE positional encodings. We adopt the combination of DeeperGCN [\[23\]](#page-8-31) and GAT [\[35\]](#page-8-32) as the backbone of the encoder. Since the latent space is already powerful, the decoder can be a relatively simple linear layer. In the training stage, we randomly mask node labels of the training set for prediction, which can be regarded as a special case of graph reconstruction. The objective function is defined as follows:

$$\mathcal{L}_{pretrain} = \mathcal{L}_{mask} + \mathcal{L}_{reg},$$
 (23)

where Lmask denotes the loss for masked label prediction, and Lreg is a regularization term, implemented as a KL-penalty to push the learned latent representations towards a standard normal distribution [\[50\]](#page-8-29). Once the encoder is well trained, it is used to encode each subgraph G and produce the target token representations E, where corresponds to the reconstruction function R in Equation [\(18\)](#page-3-1).

RGLM-Similarizer. As shown in Figure [3\(](#page-4-0)c), RGLM-Similarizer trains a lightweight multilayer perceptron , referred to as the Similarizer, to directly regress the reconstruction token representations H onto the fine-grained target token representations E. In this setting, M is defined as the cosine similarity loss, and J corresponds to the . The objective function is formulated as:

$$\mathcal{L}_{\text{graph}} = \lambda_l \cdot \mathcal{L}_{\text{sim}}, \quad \mathcal{L}_{\text{sim}} = 1 - \frac{\langle s(\mathbf{H}), \mathbf{E} \rangle}{\|s(\mathbf{H})\|_2 \|\mathbf{E}\|_2},$$
 (24)

where is a scaling factor that balances the reconstruction losses.

<span id="page-4-1"></span>Proposition 4.2 (Lower Bound via RGLM-Similarizer). Given the latent node representations E of a graph G obtained from a pretrained GNN , minimizing the cosine similarity loss Lsim provides a variational lower bound of I (G; ):

$$I(\mathcal{G}; \mathbf{s}^G) \ge \mathcal{H}(\mathbf{E}) - (\kappa \cdot \lambda_l \cdot \mathcal{L}_{sim} + \mathbf{C}).$$
 (25)

where > 0 and C is a constant independent of . The proof is given in Appendix [B.2.](#page-10-1)

RGLM-Denoiser. RGLM-Similarizer is a result-oriented reconstruction, which directly regresses H onto E. In contrast, RGLM-Denoiser is a process-oriented reconstruction by leveraging a denoising objective. As illustrated in Figure [3\(](#page-4-0)d), RGLM-Denoiser trains a denoiser that conditions on the reconstruction tokens H to recover clean latent tokens E from their noisy tokens E . The denoiser is implemented as a stack of transformer blocks, each equipped with three additional projection layers for the conditions H, the noisy inputs E , and the timesteps , respectively. In this setting, M is defined as the MSE loss between the predicted and true noise, and J corresponds to the . The training procedure follows a standard diffusion process:

$$\mathcal{L}_{\text{graph}} = \lambda_l \cdot \mathcal{L}_{\text{diff}}, \quad \mathcal{L}_{\text{diff}} = \mathbb{E}_{t,\epsilon} \left[ \| f(\mathbf{E}_t, \mathbf{H}, t) - \epsilon \|_2^2 \right],$$
 (26)

| Method     | Dataset          | Cora  |       | Pubmed |       | OGBN-Arxiv |       | Reddit |       | Rank |    |
|------------|------------------|-------|-------|--------|-------|------------|-------|--------|-------|------|----|
|            | Metric           | Acc   | F1    | Acc    | F1    | Acc        | F1    | Acc    | F1    | Acc  | F1 |
|            | GCN              | 89.30 | 87.95 | 89.48  | 89.04 | 73.83      | 54.97 | 63.19  | 62.49 | 5    | 6  |
|            | GraphSAGE        | 87.82 | 86.77 | 90.54  | 90.51 | 74.47      | 56.41 | 58.51  | 58.41 | 10   | 8  |
|            | GAT              | 87.08 | 86.32 | 88.11  | 87.60 | 74.39      | 57.71 | 61.78  | 65.38 | 9    | 5  |
|            | DIFFormer        | 85.60 | 84.31 | 81.60  | 81.94 | 58.80      | 42.44 | 55.30  | 55.09 | 15   | 14 |
| GNNs       | UniMP            | 87.82 | 86.32 | 90.34  | 90.17 | 70.96      | 53.24 | 59.55  | 59.53 | 11   | 10 |
|            | NodeFormer       | 87.30 | 85.03 | 89.92  | 89.63 | 68.69      | 50.64 | 68.06  | 67.89 | 7    | 7  |
|            | GraphCL          | 86.53 | 84.50 | 90.39  | 90.28 | OOM        | OOM   | 57.67  | 57.67 | 12   | 12 |
|            | GRACE            | 89.11 | 88.12 | 86.89  | 86.58 | 72.00      | 50.79 | 65.39  | 65.39 | 8    | 9  |
|            | LGD              | 85.61 | 84.61 | 90.77  | 90.65 | 72.88      | 50.06 | 65.92  | 62.00 | 6    | 11 |
| GTextLLMs  | GraphText-ICL    | 82.29 | 81.16 | 56.72  | 52.55 | 68.67      | 51.67 | 56.50  | 52.23 | 16   | 16 |
| GTokenLLMs | GraphText-SFT    | 84.69 | 83.77 | 87.80  | 87.68 | 49.88      | 19.46 | 62.20  | 62.07 | 14   | 15 |
|            | GraphGPT         | 83.92 | 82.72 | 81.76  | 80.99 | 71.59      | 54.58 | 62.11  | 62.39 | 13   | 13 |
|            | LLaGA            | 88.75 | 87.87 | 90.34  | 90.25 | 74.61      | 56.48 | 66.38  | 66.38 | 4    | 4  |
|            | RGLM-Decoder     | 89.85 | 89.39 | 91.15  | 91.07 | 75.00      | 56.92 | 68.64  | 68.54 | 1    | 1  |
|            | RGLM-Similarizer | 89.67 | 88.96 | 91.61  | 91.51 | 75.14      | 57.74 | 66.79  | 66.77 | 3    | 2  |

RGLM-Denoiser 90.22 89.35 90.95 90.90 75.10 56.84 67.64 67.50 2 3

<span id="page-5-0"></span>Table 1: Node classification results under supervised settings. Best are bolded, and runner-up are underlined. "OOM" indicates out-of-memory, exceeding the A800's 80 GB limit. "Rank" represents the overall ranking on all datasets.

where is a scaling factor that balances the reconstruction losses. E is sampled from N (√︁ 1 − E−1, I), and E−<sup>1</sup> can be reparameterized directly from E by letting ¯ = Î =1 (1 − ):

$$\mathbf{E}_{t} = \sqrt{\bar{\alpha}_{t}}\mathbf{E} + \sqrt{1 - \bar{\alpha}_{t}}\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}). \tag{27}$$

<span id="page-5-2"></span>Proposition 4.3 (Lower Bound via RGLM-Denoiser). Given the latent node representations E of a graph G obtained from a pretrained GNN , minimizing the diffusion noise prediction loss Ldiff provides a variational lower bound of I (G; ):

$$I(\mathcal{G}; \mathbf{s}^G) \ge \mathcal{H}(\mathbf{E}) - (\lambda_l \cdot \mathcal{L}_{diff} + \mathbf{C}).$$
 (28)

where C is a constant independent of . Proof see Appendix [B.3.](#page-11-0)

### 5 Experiment

### 5.1 Experiment Setup

Datasets. We conduct experiments on four widely-used datasets: Cora [\[51\]](#page-8-33), Pubmed [\[51\]](#page-8-33) and OGBN-Arxiv [\[17\]](#page-8-34) from citation networks, as well as Reddit [\[18\]](#page-8-0) from a social network. Following [\[3,](#page-8-4) [24\]](#page-8-35), we select two widely adopted metrics: accuracy (Acc(↑)) and macro-F1 (F1(↑)). More dataset details refer to Appendix [C.1.](#page-11-1)

Baselines. We compare five categories of representative baselines: (i) Traditional GNNs, GCN [\[20\]](#page-8-2), GAT [\[35\]](#page-8-32) and GraphSAGE [\[13\]](#page-8-36); (ii) Graph transformer models, UniMP [\[31\]](#page-8-37), DIFFormer [\[43\]](#page-8-38) and Node-Former [\[44\]](#page-8-3); (iii) Pretrain-finetune GNNs, GraphCL [\[53\]](#page-8-39), GRACE [\[62\]](#page-9-3) and LGD [\[60\]](#page-9-2); (iv) The GTextLLMs, GraphText-ICL [\[59\]](#page-9-1); (v) The GTokenLLMs, GraphText-SFT [\[59\]](#page-9-1), GraphGPT [\[32\]](#page-8-16) and LLaGA [\[3\]](#page-8-4). We adopt Sentence-BERT [\[30\]](#page-8-21) to extract node features from the raw textual attributes, and all GTokenLLMs use Vicuna-7B-v1.5-16K [\[6\]](#page-8-6) as the base LLM. More baseline introduction and implementation details refer to Appendix [C.2](#page-12-1) and Appendix [C.3,](#page-12-2) respectively.

#### 5.2 Main Results

5.2.1 Performance on Node Classification. We mainly focus on the supervised node classification task. In Table [1,](#page-5-0) we find: (1)

<span id="page-5-1"></span>Table 2: Link prediction results under supervised settings. Best are bolded, and runner-up are underlined.

| Method    | Dataset          | Cora  |             |       | Pubmed | Reddit      |             |
|-----------|------------------|-------|-------------|-------|--------|-------------|-------------|
|           | Metric           | Acc   | F1          | Acc   | F1     | Acc         | F1          |
|           | GCN              | 84.26 | 83.91       | 90.00 | 89.98  | 74.38       | 73.85       |
| Baselines | UniMP            | 71.62 | 70.92       | 80.76 | 80.54  | 73.09       | 72.53       |
|           | GRACE            | 70.44 | 69.19       | 81.74 | 81.56  | 61.68       | 60.88       |
|           | GraphGPT         | 59.85 | 59.85       | 73.60 | 73.39  | 56.69       | 27.19       |
|           | LLaGA            | 82.21 | 79.66       | 91.78 | 91.88  | 79.73       | 76.60       |
| Ours      | RGLM-Decoder     | 88.97 | 87.96       | 94.84 | 94.91  | 81.90 77.97 |             |
|           | RGLM-Similarizer |       | 89.85 88.82 | 94.67 | 94.72  |             | 81.83 78.10 |
|           | RGLM-Denoiser    |       | 89.71 88.92 | 94.67 | 94.74  | 81.86       | 77.93       |
|           |                  |       |             |       |        |             |             |

RGLM consistently outperforms all baselines. It highlights RGLM's emergent ability to tackle complex graph tasks beyond traditional GNNs. Compared to existing GTokenLLMs, RGLM introduces explicit graph supervision, which yields more effective alignment, leading to superior performance. (2) Among the three RGLM variants, Decoder achieves the overall best performance. A possible reason is that reconstructing both the node features and the graph topology in the input space provides more comprehensive supervision for alignment. (3) Although we follow the pretraining framework of LGD for learning node latent representations, the performance of Similarizer/Denoiser is not upper-bounded by it. This is because graph reconstruction serves as a regularization term, aiming to enhance the attainable performance ceiling of the model.

5.2.2 Performance on Link Prediction. We also evaluate RGLM on the supervised link prediction task. Following works [\[3,](#page-8-4) [32\]](#page-8-16), we randomly select node pairs from the node classification training set for training and from the test set for evaluation, ensuring the edge-level training sets match the size of the node-level. As shown in Table [2,](#page-5-1) RGLM consistently outperforms all baselines in the link prediction task. Compared to GraphGPT and LLaGA, which solely

<span id="page-6-2"></span><span id="page-6-3"></span>Figure 4: Ablation study on the node classification task across different datasets, where accuracy is reported for each variant.

Figure 5: Ablation study on the link prediction task across different datasets, where accuracy is reported for each variant.

<span id="page-6-0"></span>Table 3: Node classification results under multi-dataset training. Best are bolded, and runner-up are underlined.

|           | Training set     | Cora+Pubmed |       |        |       |  |  |  |
|-----------|------------------|-------------|-------|--------|-------|--|--|--|
| Method    | Test set         |             | Cora  | Pubmed |       |  |  |  |
|           | Metric           | Acc         | F1    | Acc    | F1    |  |  |  |
|           | GCN              | 85.61       | 84.16 | 85.07  | 84.29 |  |  |  |
|           | GraphSAGE        | 86.35       | 86.21 | 89.27  | 89.12 |  |  |  |
|           | GAT              | 83.03       | 82.29 | 86.51  | 85.99 |  |  |  |
| Baselines | UniMP            | 86.35       | 85.21 | 89.20  | 89.14 |  |  |  |
|           | NodeFormer       | 87.30       | 85.44 | 88.44  | 88.22 |  |  |  |
|           | GRACE            | 88.56       | 87.55 | 86.21  | 85.92 |  |  |  |
|           | GraphGPT         | 81.59       | 79.83 | 78.21  | 77.45 |  |  |  |
|           | LLaGA            | 88.53       | 87.28 | 89.60  | 89.46 |  |  |  |
| Ours      | RGLM-Decoder     | 89.67       | 88.14 | 90.37  | 90.32 |  |  |  |
|           | RGLM-Similarizer | 88.93       | 87.49 | 91.18  | 91.07 |  |  |  |
|           | RGLM-Denoiser    | 90.04       | 88.94 | 90.34  | 90.36 |  |  |  |

leverage text supervision, RGLM explicitly incorporates graph supervision into the alignment process, resulting in an accuracy improvement of 2.1 to 30 points. This highlights the critical role of explicit graph supervision in supporting graph–text alignment.

5.2.3 Multi-dataset Generalization Ability. Typically, training a model on multiple datasets may lead to catastrophic forgetting [\[21\]](#page-8-27), resulting in degraded performance. Here, we examine the multi-dataset generalization capability of RGLM across multiple datasets. In our study, the models are first trained on node classification tasks using both the Cora and Pubmed, and then evaluated on each dataset. As reported in Table [3,](#page-6-0) RGLM remains robust when trained across different datasets, achieving superior performance and demonstrating its capability in cross-dataset learning.

5.2.4 Zero-Shot Ability. We investigate the zero-shot capability of RGLM, where the model is trained on a source dataset and evaluated on a target dataset without any access to the target data

<span id="page-6-1"></span>Figure 6: Zero-shot accuracy on node classification and link prediction tasks, where models are trained on the OGBN-Arxiv and evaluated on unseen Cora and Pubmed.

during training. Following LLaGA [\[3\]](#page-8-4), we train the model on the node description and link prediction tasks with OGBN-Arxiv, and evaluate it on node classification and link prediction using Cora and Pubmed, respectively. As shown in Figure [6,](#page-6-1) the three RGLM variants have robust zero-shot capabilities across both tasks. By introducing the additional graph reconstruction tasks, the knowledge can be more effectively transferred across different scenarios.

#### 5.3 Model Analysis

5.3.1 Ablation Study. We first evaluate the importance of key components through an ablation study. Figures [4](#page-6-2) and [5](#page-6-3) present the ablation results of the three RGLM variants on node classification and link prediction, respectively. Specifically, "Vanilla" denotes the setting without any reconstruction loss, where LLMs are tuned solely through text supervision. "w/o Lfeat" and "w/o Ltopo" correspond to removing the feature decoder and the structure decoder, respectively. "w/o PreGNN" refers to removing the pre-trained GNN, which is equivalent to reconstructing the input features while ignoring structural information on the graph. Based on the results, we observe: (1) Explicitly incorporating graph supervision into the instruction tuning process consistently improves performance compared with pure text supervision, demonstrating the effectiveness of RGLM. (2) For Decoder, introducing both feature reconstruction

<span id="page-7-0"></span>Figure 7: Attention distribution over graph tokens for different methods, where the attention scores are log-scaled.

<span id="page-7-2"></span>Figure 8: Time complexity (left) and resource cost (right) analysis of different RGLM variants.

and structure reconstruction consistently improves performance, with the best results achieved when both are applied together. (3) For Similarizer and Denoiser, even without the pre-trained GNN, RGLM still yields performance gains in most cases, which is because they approximately degenerate into input feature reconstruction.

- 5.3.2 Attention Analysis. We compute the attention scores of the last token with respect to all graph tokens, excluding the placeholder tokens, on the test set of Cora and Pubmed. Figure [7](#page-7-0) illustrates the attention distribution over graph tokens for LLaGA and RGLM. The results reveal that RGLM yields significantly higher attention scores than LLaGA, indicating that incorporating the graph reconstruction objective effectively guides the LLM to focus on input graphs and enhances its ability to comprehend graphs.
- 5.3.3 Compatibility Analysis. We separately adopt LLaMA3- 8B [\[33\]](#page-8-7) and Vicuna-13B [\[6\]](#page-8-6) as base LLMs to evaluate RGLM's compatibility. We report the accuracy of various LLMs under two settings: without the reconstruction loss ("Vanilla") and with the proposed RGLM. As shown in Figure [9,](#page-7-1) introducing reconstructive graph loss consistently improves the performance of various LLMs compared with pure text supervision, demonstrating that RGLM is compatible with diverse LLMs and serves as a universal pipeline.
- 5.3.4 Complexity Analysis. We further evaluate the time and space complexity of RGLM. Since the graph reconstruction loss does not affect the inference stage of the LLM, here we focus on the instruction tuning phase. Figure [8](#page-7-2) reports the training time and GPU memory overhead of the three variants on the Cora and Pubmed datasets. The results indicate that the reconstruction process introduces only a negligible increase in training time and resources, while the performance gains clearly outweigh this minor overhead.
- 5.3.5 Hyper-parameter Analysis. Finally, we conduct sensitivity analysis on the reconstruction loss coefficients: and for Decoder, for Similarizer and Denoiser. As shown in Figure [10](#page-7-3) and Figure [11,](#page-7-4) RGLM's performance increases at first and then decreases

<span id="page-7-1"></span>Figure 9: Compatibility analysis of different RGLM variants on base LLMs, where accuracy is reported for each variant.

<span id="page-7-3"></span>Figure 10: Analysis of the hyper-parameter and in the RGLM-Decoder variant.

<span id="page-7-4"></span>Figure 11: Analysis of the hyper-parameter in the RGLM-Similarizer and RGLM-Denoiser variants.

as the reconstruction loss weight grows. This trend stems from the role of reconstruction objectives as regularization terms: when the weight is too small, the explicit graph supervision becomes insufficient, leading to under-utilization of graph information; when the weight is too large, the reconstruction loss dominates training and interferes with language modeling, degrading the performance.

#### 6 Conclusion

In this work, we theoretically reveal the limitations of existing GTokenLLMs that rely solely on text supervision from language instructions, resulting in implicit graph–text alignment. To overcome it, we prove that the alignment objective is upper-bounded by the mutual information between the input graphs and their hidden representations in the LLM, and further propose a reconstructive graph instruction tuning pipeline, RGLM, to improve this upper bound. The RGLM is embodied through three distinct variants: Decoder from the input space; Similarizer and Denoiser from the latent space. Extensive experiments validate RGLM's effectiveness.

### Acknowledgments

This work is supported in part by the National Natural Science Foundation of China (No. 62550138, 62192784, 62572064, 62472329, 62322203, 62172052), and the BUPT Excellent Ph.D. Students Foundation (No. CX20251005).

#### References

- <span id="page-8-5"></span>[1] Josh Achiam, Steven Adler, Sandhini Agarwal, et al. 2023. Gpt-4 technical report. arXiv preprint arXiv:2303.08774 (2023).
- <span id="page-8-41"></span>[2] Jinwen Chen, Hao Miao, Dazhuo Qiu, et al. 2025. Sustainability-Oriented Task Recommendation in Spatial Crowdsourcing. In ICDE.
- <span id="page-8-4"></span>[3] Runjin Chen, Tong Zhao, Ajay Kumar Jaiswal, et al. 2024. LLaGA: Large Language and Graph Assistant. In International Conference on Machine Learning. PMLR.
- <span id="page-8-23"></span>[4] Xi Chen, Yan Duan, Rein Houthooft, et al. 2016. Infogan: Interpretable representation learning by information maximizing generative adversarial nets. Advances in neural information processing systems 29 (2016).
- <span id="page-8-9"></span>[5] Zhikai Chen, Haitao Mao, et al. 2024. Exploring the potential of large language models (llms) in learning on graphs. ACM SIGKDD Explorations Newsletter (2024).
- <span id="page-8-6"></span>[6] Wei-Lin Chiang, Zhuohan Li, Ziqing Lin, et al. 2023. Vicuna: An open-source chatbot impressing gpt-4 with 90%\* chatgpt quality. See https://vicuna. lmsys. org (accessed 14 April 2023) 2, 3 (2023), 6.
- <span id="page-8-20"></span>[7] Jacob Devlin, Ming-Wei Chang, et al. 2019. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. In North American Chapter of the Association for Computational Linguistics.
- <span id="page-8-12"></span>[8] Bahare Fatemi, Jonathan Halcrow, and Bryan Perozzi. 2024. Talk like a Graph: Encoding Graphs for Large Language Models. In The Twelfth International Conference on Learning Representations.
- <span id="page-8-55"></span>[9] Matthias Fey and Jan Eric Lenssen. 2019. Fast graph representation learning with PyTorch Geometric. arXiv preprint arXiv:1903.02428 (2019).
- <span id="page-8-13"></span>[10] Jiayan Guo, Lun Du, Hengyu Liu, et al. 2023. Gpt4graph: Can large language models understand graph structured data? an empirical evaluation and benchmarking. arXiv preprint arXiv:2305.15066 (2023).
- <span id="page-8-44"></span>[11] Yuxin Guo, Deyu Bo, Cheng Yang, Zhiyuan Lu, Zhongjian Zhang, Jixi Liu, Yufei Peng, and Chuan Shi. 2024. Data-centric graph learning: A survey. IEEE Transactions on Big Data 11, 1 (2024), 1–20.
- <span id="page-8-50"></span>[12] Zeyuan Guo, Enmao Diao, Cheng Yang, and Chuan Shi. [n. d.]. Graph Tokenization for Bridging Graphs and Transformers. In The Fourteenth International Conference on Learning Representations.
- <span id="page-8-36"></span>[13] Will Hamilton, Zhitao Ying, and Jure Leskovec. 2017. Inductive representation learning on large graphs. Advances in neural information processing systems (2017).
- <span id="page-8-22"></span>[14] Yufei He, Yuan Sui, Xiaoxin He, et al. 2025. Unigraph: Learning a unified crossdomain foundation model for text-attributed graphs. In Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 1.
- <span id="page-8-24"></span>[15] R Devon Hjelm, Alex Fedorov, Samuel Lavoie-Marchildon, et al. 2019. Learning deep representations by mutual information estimation and maximization. In International Conference on Learning Representations.
- <span id="page-8-28"></span>[16] Edward J Hu, Yelong Shen, Phillip Wallis, et al. 2022. Lora: Low-rank adaptation of large language models. ICLR 1, 2 (2022), 3.
- <span id="page-8-34"></span>[17] Weihua Hu, Matthias Fey, Marinka Zitnik, et al. 2020. Open graph benchmark: Datasets for machine learning on graphs. Advances in neural information processing systems (2020).
- <span id="page-8-0"></span>[18] Xuanwen Huang, Kaiqiao Han, Yang Yang, et al. 2024. Can gnn be good adapter for llms?. In Proceedings of the ACM Web Conference 2024.
- <span id="page-8-53"></span>[19] Bowen Jin, Gang Liu, et al. 2024. Large language models on graphs: A comprehensive survey. IEEE Transactions on Knowledge and Data Engineering (2024).
- <span id="page-8-2"></span>[20] Thomas N. Kipf and Max Welling. 2017. Semi-Supervised Classification with Graph Convolutional Networks. In International Conference on Learning Representations.
- <span id="page-8-27"></span>[21] James Kirkpatrick, Razvan Pascanu, Neil Rabinowitz, et al. 2017. Overcoming catastrophic forgetting in neural networks. Proceedings of the national academy of sciences (2017).
- <span id="page-8-15"></span>[22] Lecheng Kong, Jiarui Feng, Hao Liu, et al. 2025. GOFA: A Generative One-For-All Model for Joint Graph Language Modeling. In The Thirteenth International Conference on Learning Representations.
- <span id="page-8-31"></span>[23] Guohao Li, Chenxin Xiong, Ali Thabet, et al. 2020. Deepergcn: All you need to train deeper gcns. arXiv preprint arXiv:2006.07739 (2020).
- <span id="page-8-35"></span>[24] Yuhan Li, Peisong Wang, Xiao Zhu, et al. 2024. Glbench: A comprehensive benchmark for graph with large language models. Advances in Neural Information Processing Systems 37 (2024), 42349–42368.
- <span id="page-8-8"></span>[25] Jiawei Liu, Cheng Yang, Zhiyuan Lu, et al. 2025. Graph foundation models: Concepts, opportunities and challenges. IEEE Transactions on Pattern Analysis and Machine Intelligence (2025).
- <span id="page-8-42"></span>[26] Yinghui Liu, Hao Miao, Guojiang Shen, et al. 2025. SPOT-Trip: Dual-Preference Driven Out-of-Town Trip Recommendation. In NeurIPS.
- <span id="page-8-47"></span>[27] Renqiang Luo, Huafei Huang, Ivan Lee, et al. 2025. FairGP: A Scalable and Fair Graph Transformer Using Graph Partitioning. In Proceedings of the 39th Annual AAAI Conference on Artificial Intelligence.
- <span id="page-8-48"></span>[28] Renqiang Luo, Huafei Huang, Shuo Yu, et al. 2024. FairGT: A Fairness-aware Graph Transformer. In Proceedings of the 32nd International Joint Conference on Artificial Intelligence.
- <span id="page-8-30"></span>[29] Ladislav Rampášek, Michael Galkin, et al. 2022. Recipe for a general, powerful, scalable graph transformer. Advances in Neural Information Processing Systems (2022).

- <span id="page-8-21"></span>[30] Nils Reimers and Iryna Gurevych. 2019. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. In Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP).
- <span id="page-8-37"></span>[31] Yunsheng Shi, Zhengjie Huang, Shikun Feng, et al. 2021. Masked Label Prediction: Unified Message Passing Model for Semi-Supervised Classification. International Joint Conferences on Artificial Intelligence Organization.
- <span id="page-8-16"></span>[32] Jiabin Tang, Yuhao Yang, Wei Wei, et al. 2024. Graphgpt: Graph instruction tuning for large language models. In Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval.
- <span id="page-8-7"></span>[33] Hugo Touvron, Thibaut Lavril, Gautier Izacard, et al. 2023. Llama: Open and efficient foundation language models. arXiv preprint arXiv:2302.13971 (2023).
- <span id="page-8-46"></span>[34] Ashish Vaswani, Noam Shazeer, Niki Parmar, et al. 2017. Attention is all you need. Advances in neural information processing systems (2017).
- <span id="page-8-32"></span>[35] Petar Veličković, Guillem Cucurull, Arantxa Casanova, et al. 2018. Graph Attention Networks. In International Conference on Learning Representations.
- <span id="page-8-17"></span>[36] Duo Wang, Yuan Zuo, Fengzhi Li, et al. 2024. Llms as zero-shot graph learners: Alignment of gnn representations with llm token embeddings. Advances in Neural Information Processing Systems 37 (2024), 5950–5973.
- <span id="page-8-14"></span>[37] Heng Wang, Shangbin Feng, Tianxing He, et al. 2023. Can language models solve graph problems in natural language? Advances in Neural Information Processing Systems 36 (2023), 30840–30861.
- <span id="page-8-25"></span>[38] Haochen Wang, Yucheng Zhao, Tiancai Wang, Haoqiang Fan, Xiangyu Zhang, and Zhaoxiang Zhang. 2025. Ross3d: Reconstructive visual instruction tuning with 3d-awareness. In Proceedings of the IEEE/CVF International Conference on Computer Vision. 9275–9286.
- <span id="page-8-26"></span>[39] Haochen Wang, Anlin Zheng, Yucheng Zhao, Tiancai Wang, Zheng Ge, Xiangyu Zhang, and Zhaoxiang Zhang. [n. d.]. Reconstructive Visual Instruction Tuning. In The Thirteenth International Conference on Learning Representations.
- <span id="page-8-10"></span>[40] Haoyu Peter Wang, Shikun Liu, Rongzhe Wei, et al. 2025. Generalization Principles for Inference over Text-Attributed Graphs with Large Language Models. In Forty-second International Conference on Machine Learning.
- <span id="page-8-54"></span>[41] Jianing Wang, Junda Wu, Yupeng Hou, et al. 2024. Instructgraph: Boosting large language models via graph-centric instruction tuning and preference alignment. arXiv preprint arXiv:2402.08785 (2024).
- <span id="page-8-1"></span>[42] Fei Wu, Xiao-Yuan Jing, Pengfei Wei, et al. 2022. Semi-supervised multi-view graph convolutional networks with application to webpage classification. Information Sciences 591 (2022), 142–154.
- <span id="page-8-38"></span>[43] Qitian Wu, Chenxiao Yang, Wentao Zhao, et al. 2023. Difformer: Scalable (graph) transformers induced by energy constrained diffusion. arXiv preprint arXiv:2301.09474 (2023).
- <span id="page-8-3"></span>[44] Qitian Wu, Wentao Zhao, Zenan Li, et al. 2022. Nodeformer: A scalable graph structure learning transformer for node classification. Advances in Neural Information Processing Systems (2022).
- <span id="page-8-45"></span>[45] Zonghan Wu, Shirui Pan, Fengwen Chen, et al. 2020. A comprehensive survey on graph neural networks. IEEE transactions on neural networks and learning systems (2020).
- <span id="page-8-43"></span>[46] Bo Yan, Yang Cao, Haoyu Wang, et al. 2024. Federated heterogeneous graph neural network for privacy-preserving recommendation. In Proceedings of the ACM Web Conference 2024.
- <span id="page-8-40"></span>[47] Bo Yan, Sihao He, Cheng Yang, et al. 2025. Federated graph condensation with information bottleneck principles. In Proceedings of the AAAI Conference on Artificial Intelligence.
- <span id="page-8-51"></span>[48] Bo Yan, Zhongjian Zhang, Huabin Sun, Mengmei Zhang, Yang Cao, and Chuan Shi. 2025. Data-centric federated graph learning with large language models. arXiv preprint arXiv:2503.19455 (2025).
- <span id="page-8-52"></span>[49] Jinyu Yang, Ruijia Wang, et al. 2025. Harnessing Language Model for Cross-Heterogeneity Graph Knowledge Transfer. In Proceedings of the AAAI Conference on Artificial Intelligence.
- <span id="page-8-29"></span>[50] Ling Yang, Ye Tian, Minkai Xu, et al. 2024. VQGraph: Rethinking Graph Representation Space for Bridging GNNs and MLPs. In The Twelfth International Conference on Learning Representations.
- <span id="page-8-33"></span>[51] Zhilin Yang, William Cohen, and Ruslan Salakhudinov. 2016. Revisiting semisupervised learning with graph embeddings. In International conference on machine learning.
- <span id="page-8-19"></span>[52] Ruosong Ye, Caiqi Zhang, Runhui Wang, et al. 2024. Language is All a Graph Needs. In EACL (Findings).
- <span id="page-8-39"></span>[53] Yuning You, Tianlong Chen, Yongduo Sui, et al. 2020. Graph contrastive learning with augmentations. Advances in neural information processing systems (2020).
- <span id="page-8-49"></span>[54] Chaohao Yuan, Kangfei Zhao, Ercan Engin Kuruoglu, et al. 2025. A survey of graph transformers: Architectures, theories and applications. arXiv preprint arXiv:2502.16533 (2025).
- <span id="page-8-18"></span>[55] Mengmei Zhang, Mingwei Sun, Peng Wang, et al. 2024. Graphtranslator: Aligning graph model to large language model for open-ended tasks. In Proceedings of the ACM Web Conference 2024. 1003–1014.
- <span id="page-8-11"></span>[56] Zhongjian Zhang, Xiao Wang, et al. 2025. Can large language models improve the adversarial robustness of graph neural networks?. In Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 1.

- <span id="page-9-4"></span>[57] Zhongjian Zhang, Mengmei Zhang, et al. 2024. Endowing pre-trained graph models with provable fairness. In Proceedings of the ACM Web Conference 2024.
- <span id="page-9-5"></span>[58] Zhongjian Zhang, Mengmei Zhang, Xiao Wang, et al. 2025. Rethinking Byzantine Robustness in Federated Recommendation from Sparse Aggregation Perspective. In Proceedings of the AAAI Conference on Artificial Intelligence.
- <span id="page-9-1"></span>[59] Jianan Zhao, Le Zhuo, Yikang Shen, et al. 2024. GraphText: Graph Reasoning in Text Space. In Adaptive Foundation Models: Evolving AI for Personalized and Efficient Learning.
- <span id="page-9-2"></span>[60] Cai Zhou, Xiyuan Wang, and Muhan Zhang. 2024. Unifying generation and prediction on graphs with latent graph diffusion. Advances in Neural Information Processing Systems (2024).
- <span id="page-9-0"></span>[61] Huachi Zhou, Jiahe Du, et al. 2025. Each graph is a new language: Graph Learning with LLMs. In Findings of the Association for Computational Linguistics: ACL 2025. Association for Computational Linguistics.
- <span id="page-9-3"></span>[62] Yanqiao Zhu, Yichen Xu, et al. 2020. Deep Graph Contrastive Representation Learning. In ICML Workshop on Graph Representation Learning and Beyond.

#### A Related Work

### A.1 Learning on Graphs

Graph data are ubiquitous in the real world, including social networks [\[18,](#page-8-0) [57\]](#page-9-4), webpage networks [\[42\]](#page-8-1), citation networks [\[47,](#page-8-40) [51\]](#page-8-33), and e-commerce networks [\[2,](#page-8-41) [26,](#page-8-42) [46,](#page-8-43) [58\]](#page-9-5). However, due to their inherent irregularity and complex connectivity patterns, effectively modeling graph structure is a fundamental challenge. Graph Neural Networks (GNNs) have emerged as powerful tools to address this issue by leveraging the message-passing mechanism to aggregate information from local neighborhoods [\[11,](#page-8-44) [45\]](#page-8-45). Representative models such as GCN [\[20\]](#page-8-2), GAT [\[35\]](#page-8-32) and GraphSAGE [\[13\]](#page-8-36) have shown notable success in node classification and link prediction tasks. Concurrently, there is a growing interest in adapting transformerbased architectures [\[34\]](#page-8-46) to graph domains [\[27,](#page-8-47) [28,](#page-8-48) [43,](#page-8-38) [44,](#page-8-3) [54\]](#page-8-49). These models aim to capture global dependencies and richer structural semantics, providing a complementary perspective to traditional local aggregation schemes. Despite these successes, a critical limitation of existing GNNs lies in their poor task generalization. Most existing models are trained in a task-specific and dataset-dependent manner, which hampers their performance when transferred to different distributions or tasks.

### A.2 Large Language Models for Graphs

Recently, the remarkable success of large language models (LLMs) [\[1,](#page-8-5) [6,](#page-8-6) [33\]](#page-8-7) has motivated researchers to adapt them to the graph learning domain, with the ultimate goal of developing a graph foundation model that generalizes across diverse scenarios [\[12,](#page-8-50) [25,](#page-8-8) [48,](#page-8-51) [49\]](#page-8-52). Typically, LLMs are employed as predictors to accomplish various graph tasks, attracting considerable attention [\[19\]](#page-8-53). A key challenge lies in aligning graph data with the natural language embedding space, so that LLMs can better comprehend graphs. To address this challenge, existing efforts mainly fall into Graph-Textualizing LLMs (GTextLLMs) and Graph-Tokenizing LLMs (GTokenLLMs).

GTextLLMs [\[5,](#page-8-9) [8,](#page-8-12) [10,](#page-8-13) [37,](#page-8-14) [41,](#page-8-54) [59\]](#page-9-1) utilize natural language to describe graphs via manually crafted prompt templates, directly aligning them with text. For instance, NLGraph [\[37\]](#page-8-14) represents graphs as node and edge lists embedded in textual templates. GraphText [\[59\]](#page-9-1) converts graphs into tree-based textual formats using syntactic graph parsing. However, such strategies often suffer from redundancy and imprecise characterization [\[3,](#page-8-4) [5,](#page-8-9) [32\]](#page-8-16). In contrast, GTokenLLMs [\[3,](#page-8-4) [22,](#page-8-15) [32,](#page-8-16) [36,](#page-8-17) [55\]](#page-8-18) encode complex structures and lengthy texts into a graph token sequence, and treat them as prefix tokens for querying LLMs. To align graph tokens with the text embedding space, they typically construct various language instructions related to graph tasks, and learn a projector to facilitate modalities alignment. For example, GraphGPT [\[32\]](#page-8-16) builds language instructions around the graph matching task, while LLaGA [\[3\]](#page-8-4) builds them by node classification, link prediction, and node description tasks. Despite these successes, their alignment process follows an LLMcentric design that relies solely on text supervision, resulting in only implicit graph-text alignment and thus limiting performance.

#### B Proofs

### <span id="page-10-0"></span>B.1 Proof of Proposition [4.1](#page-3-0)

Proof. Since H is a deterministic function of (i.e., mean pooling), the data processing inequality ensures that I (G; ) ≥ I (G; H). By decoding H back into node features Z and adjacency matrix A, where A = 1 if nodes and are connected, otherwise A = 0, the reconstruction loss can be expressed as:

$$\mathcal{L}_{\text{graph}} = \lambda_f \, \mathbb{E} \big[ -\log q_f(\mathbf{Z} | \mathbf{H}) \big] + \lambda_s \, \mathbb{E} \big[ -\log q_s(\mathbf{A} | \mathbf{H}) \big]. \tag{29}$$

Assume (Z| H) = N ( (H), <sup>2</sup> I), which corresponds to MSE loss over features; and (A | H) = Î < Bernoulli( (h , h)), which corresponds to BCE loss over edges. By the Barber–Agakov identity, for any conditional model we have:

$$\mathbb{E}[-\log q_f(\mathbf{Z}|\mathbf{H})] = \mathcal{H}(\mathbf{Z}|\mathbf{H}) + \mathbb{E}[\mathrm{KL}(p(\mathbf{Z}|\cdot) || q_f(\mathbf{Z}|\cdot))]$$

$$\geq \mathcal{H}(\mathbf{Z}|\mathbf{H}), \tag{30}$$

$$\mathbb{E}[-\log q_s(\mathbf{A}|\mathbf{H})] = \mathcal{H}(\mathbf{A}|\mathbf{H}) + \mathbb{E}[\mathrm{KL}(p(\mathbf{A}|\cdot) || q_s(\mathbf{A}|\cdot))]$$

$$\geq \mathcal{H}(\mathbf{A}|\mathbf{H}). \tag{31}$$

Thus,

$$\mathcal{L}_{\text{graph}} \geq \lambda_f \mathcal{H}(\mathbf{Z}|\mathbf{H}) + \lambda_s \mathcal{H}(\mathbf{A}|\mathbf{H}). \tag{32}$$

Here, we assume the graph as a pair of independent random variables (Z, A). The mutual information can be decomposed as:

$$I(\mathcal{G}; \mathbf{H}) = I(\mathbf{Z}; \mathbf{H}) + I(\mathbf{A}; \mathbf{H})$$
  
=  $\mathcal{H}(\mathbf{Z}) - \mathcal{H}(\mathbf{Z}|\mathbf{H}) + \mathcal{H}(\mathbf{A}) - \mathcal{H}(\mathbf{A}|\mathbf{H}).$  (33)

Since H (Z) and H (A) are parameter-independent, combining the above inequality and dropping non-negative KL terms yields:

$$I(\mathcal{G}; \mathbf{s}^G) \geq \mathcal{H}(\mathbf{Z}) + \mathcal{H}(\mathbf{A}) - \frac{1}{\lambda_f} \mathcal{L}_{\text{feat}} - \frac{1}{\lambda_s} \mathcal{L}_{\text{topo}}.$$
 (34)

The proof indicates that minimizing the raw graph reconstruction loss maximizes a computable lower bound of I (G; ), which directly improves the upper bound of optimization objective C-GTMI I ( ; | < ).

#### <span id="page-10-1"></span>B.2 Proof of Proposition [4.2](#page-4-1)

Proof. Given a subgraph G, let E = (G) denote the latent node representation matrix extracted by the pre-trained GNN . The reconstruction tokens H are mapped to E by a lightweight MLP (·), with normalization ensuring ∥E∥ = ∥(H) ∥ = 1. The reconstruction loss is defined as the cosine similarity:

$$\mathcal{L}_{\text{sim}} = \mathbb{E}[1 - \cos(s(\mathbf{H}), \mathbf{E})]. \tag{35}$$

On the unit sphere, we assume that E conditioned on H follows a von Mises–Fisher (vMF) distribution:

$$q_s(\mathbf{E}|\mathbf{H}) = \text{vMF}(\mathbf{E}; \ \mu(\mathbf{H}), \kappa) \propto \exp\left(\kappa \cdot \lambda_l \cdot \cos(\mu(\mathbf{H}), \mathbf{E})\right), \quad (36)$$

where (H) := (H) <sup>∥</sup> (H) ∥ , <sup>&</sup>gt; 0, is a scaling factor. It follows that:

$$-\log q_s(\mathbf{E}|\mathbf{H}) = -\kappa \cdot \lambda_l \cdot \cos(s(\mathbf{H}), \mathbf{E}) + \log C_d(\kappa), \quad (37)$$

where log () is a constant independent of H. Therefore,

$$\mathbb{E}[-\log q_s(\mathbf{E}|\mathbf{H})] = \operatorname{const} + \kappa \cdot \lambda_l \cdot \mathbb{E}[1 - \cos(s(\mathbf{H}), \mathbf{E})]$$

$$= \operatorname{const} + \kappa \cdot \lambda_l \cdot \mathcal{L}_{\text{sim}}.$$
(38)

For any conditional model (E | H), we have:

$$\mathbb{E}[-\log q_s(\mathbf{E}|\mathbf{H})] = \mathcal{H}(\mathbf{E}|\mathbf{H}) + \mathbb{E}[\mathrm{KL}(p(\mathbf{E}|\cdot) || q_s(\mathbf{E}|\cdot))]$$

$$\geq \mathcal{H}(\mathbf{E}|\mathbf{H}). \tag{39}$$

Thus, we obtain:

$$\mathcal{L}_{\text{sim}} \ge \frac{1}{\kappa \cdot \lambda_{l}} \mathcal{H}(\mathbf{E} | \mathbf{H}) - \text{const} \Rightarrow \mathcal{H}(\mathbf{E} | \mathbf{H}) \le \kappa \cdot \lambda_{l} \cdot \mathcal{L}_{\text{sim}} + \text{const.}$$
(40)

Since I (E; H) = H (E) − H (E | H), we obtain:

$$I(E; H) \ge \mathcal{H}(E) - (\kappa \cdot \lambda_l \cdot \mathcal{L}_{sim} + const).$$
 (41)

Moreover, is frozen so that E = (G) is a deterministic function of G, and H is a deterministic function of , thus we have:

$$I(\mathcal{G}; \mathbf{s}^G) \ge I(\mathcal{G}; \mathbf{H}) \ge I(\mathbf{E}; \mathbf{H}) \ge \mathcal{H}(\mathbf{E}) - (\kappa \cdot \lambda_l \cdot \mathcal{L}_{\text{sim}} + \text{const}).$$
 (42)

The proof indicates that minimizing the similarity loss between H and E maximizes a computable lower bound of I (G; ), which in turn improves the attainable upper bound of C-GTMI I ( ; | < ).

### <span id="page-11-0"></span>B.3 Proof of Proposition [4.3](#page-5-2)

Proof. Given a subgraph G, let E = (G) denote the latent node representation matrix extracted by the pre-trained GNN . The reconstruction tokens H are projected into a condition matrix C = Ψ(H). The objective is to model a conditional distribution (E−<sup>1</sup> | E , C), such that the clean embeddings E can be recovered from their noisy counterparts E under the condition C. The forward diffusion process is formulated as a Markov chain that gradually perturbs the clean embeddings E by adding Gaussian noise, thereby constructing noisy embeddings E

$$p(\mathbf{E}_{t} | \mathbf{E}) = \mathcal{N}(\sqrt{\bar{\alpha}_{t}} \mathbf{E}, (1 - \bar{\alpha}_{t}) \mathbf{I}),$$

$$\mathbf{E}_{t} = \sqrt{\bar{\alpha}_{t}} \mathbf{E} + \sqrt{1 - \bar{\alpha}_{t}} \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),$$

$$(43)$$

where N (, ) denotes a Gaussian distribution, indicates discrete timesteps, = 1 − , ¯ = Î =1 , and ∈ (0, 1) is a predefined variance schedule. A latent diffusion model learns to reverse this progressive noise addition process. Specifically, to iteratively generate clean embeddings E from pure noise E conditioned on C, the reverse process is parameterized as

$$q_f(\mathbf{E}_{t-1}|\mathbf{E}_t, \mathbf{C}) = \mathcal{N}\left(\boldsymbol{\mu}_f(\mathbf{E}_t, \mathbf{C}, t), \ \sigma_t^2 \mathbf{I}\right),$$

$$\boldsymbol{\mu}_f = \frac{1}{\sqrt{\alpha_t}} \left(\mathbf{E}_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}} \ \epsilon_f(\mathbf{E}_t; \mathbf{C}, t)\right).$$
(44)

The marginal conditional likelihood is then given by

$$\log q_f(\mathbf{E}|\mathbf{H}) = \log \int q_f(\mathbf{E}_T) \prod_{t=1}^T q_f(\mathbf{E}_{t-1}|\mathbf{E}_t, \mathbf{C})$$

$$\times q_f(\mathbf{E}|\mathbf{E}_1, \mathbf{C}) d\mathbf{E}_{1:T}.$$
(45)

By introducing the forward distribution (E1: | E) as a variational approximation, the standard variational lower bound (ELBO) can be derived:

$$\log q_f(\mathbf{E} \mid \mathbf{H}) \ge -KL \left( p(\mathbf{E}_T \mid \mathbf{E}) \parallel q_f(\mathbf{E}_T) \right)$$

$$- \sum_{t=2}^T \mathbb{E} \left[ KL \left( p(\mathbf{E}_{t-1} \mid \mathbf{E}_t, \mathbf{E}) \parallel q_f(\mathbf{E}_{t-1} \mid \mathbf{E}_t, \mathbf{C}) \right) \right]$$

$$+ \mathbb{E} \left[ \log q_f(\mathbf{E} \mid \mathbf{E}_1, \mathbf{C}) \right].$$
(46)

Under a variance-preserving schedule and Gaussian parameterization, each KL term can be rewritten as a mean-squared error

(MSE) on the noise prediction, up to a constant independent of the parameters:

$$\begin{split} \text{KL}\big(p(\mathbf{E}_{t-1}|\mathbf{E}_t,\mathbf{E})\|q_f(\mathbf{E}_{t-1}|\mathbf{E}_t,\mathbf{C})\big) &= \tilde{\lambda}_t \mathbb{E}_{\epsilon \sim \mathcal{N}(\mathbf{0},\mathbf{I})} \|\boldsymbol{\epsilon}_f(\mathbf{E}_t;\mathbf{C},t) - \boldsymbol{\epsilon}\|_2^2 \\ &+ \text{const}_t, \end{split}$$

where ˜ <sup>&</sup>gt; 0 depends on the noise schedule. Substituting back into the ELBO and aggregating constants yields the diffusion loss, which is equivalent to the negative ELBO up to a constant:

$$\mathcal{L}_{\text{diff}} = \sum_{t=1}^{T} \lambda_t \, \mathbb{E}_{(\mathbf{E},\mathbf{H}),\,\boldsymbol{\epsilon}} \left\| \boldsymbol{\epsilon}_f \left( \sqrt{\bar{\alpha}_t} \mathbf{E} + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon}; \, \mathbf{C}, t \right) - \boldsymbol{\epsilon} \right\|_2^2, \quad (48)$$

where > 0 absorbs the constants into the weights. This equivalence leads to the upper bound on the negative log-likelihood:

$$\mathbb{E}[-\log q_f(\mathbf{E}|\mathbf{H})] \leq \text{const} + \lambda_l \cdot \mathcal{L}_{\text{diff}}, \tag{49}$$

where is a scaling factor. Moreover, for any conditional model (E | H) we have:

$$\mathbb{E}[-\log q_f(\mathbf{E}|\mathbf{H})] = \mathcal{H}(\mathbf{E}|\mathbf{H}) + \mathbb{E}[\mathrm{KL}(p(\mathbf{E}|\mathbf{H}) \parallel q_f(\mathbf{E}|\mathbf{H}))]$$

$$\geq \mathcal{H}(\mathbf{E}|\mathbf{H}). \tag{50}$$

Discarding the non-negative KL term yields the following upper bound on the conditional entropy:

$$\mathcal{H}(\mathbf{E}|\mathbf{H}) \leq \text{const} + \lambda_l \cdot \mathcal{L}_{\text{diff}}.$$
 (51)

By the definition I (E; H) = H (E) − H (E | H), we obtain:

$$I(E; H) \ge \mathcal{H}(E) - (const + \lambda_l \cdot \mathcal{L}_{diff}).$$
 (52)

Finally, since E = (G) is a deterministic function of G and H is deterministically obtained from by mean pooling, we have:

$$I(\mathcal{G}; \mathbf{s}^G) \ge I(\mathbf{E}; \mathbf{s}^G) \ge I(\mathbf{E}; \mathbf{H}) \ge \mathcal{H}(\mathbf{E}) - (\text{const} + \lambda_l \cdot \mathcal{L}_{\text{diff}}).$$
 (53)

The proof indicates that minimizing the diffusion noise prediction loss Ldiff maximizes a computable lower bound of I (G; ), which in turn improves the attainable upper bound of C-GTMI I ( ; | < ).

### C Experiment Details

### <span id="page-11-1"></span>C.1 Dataset Descriptions

We conduct experiments on four widely-used datasets: Cora [\[51\]](#page-8-33), Pubmed [\[51\]](#page-8-33) and OGBN-Arxiv [\[17\]](#page-8-34) from citation networks, as well as Reddit [\[18\]](#page-8-0) from a social network. The dataset statistics are in Table [4,](#page-12-3) and the detailed descriptions are listed as follows:

- Cora is a citation network in which each node denotes a research paper in the field of computer science, and the associated raw text features include the title and abstract of the paper. Edges represent citation relationships between papers. Each node is assigned a label indicating the paper's category.
- Pubmed is a citation network consisting of research papers in the biomedical domain, where each node corresponds to a paper and each edge denotes a citation relationship between two papers.
- OGBN-Arxiv is a citation network comprising research papers and their citation relationships, collected from the arXiv repository. Each node represents a paper, and each edge indicates a citation link between two papers.
- Reddit is a social network in which each node represents a user,

Table 4: Statistics of experiment datasets.

<span id="page-12-3"></span><span id="page-12-0"></span>

| Dataset    | # Nodes | # Edges   | # Class | Splitting | Domain         |
|------------|---------|-----------|---------|-----------|----------------|
| Cora       | 2,708   | 5,429     | 7       | 6:2:2     | citation       |
| Pubmed     | 19,717  | 44,338    | 3       | 6:2:2     | citation       |
| OGBN-Arxiv | 169,343 | 1,166,243 | 40      | 6:2:3     | citation       |
| Reddit     | 33,434  | 198,448   | 2       | 1:1:8     | social network |

and edges indicate whether two users have interacted by replying to each other. The raw text associated with each node comprises the content from the user's previously published subreddit posts, limited to the most recent three entries. Each node is labeled to indicate whether the user is categorized as popular or normal.

### <span id="page-12-1"></span>C.2 Baseline Descriptions

The traditional GNN models include:

- GCN [\[20\]](#page-8-2) is a popular graph convolutional network based on spectral theory.
- GAT [\[35\]](#page-8-32) is composed of multiple attention layers, which can learn different weights for different neighborhood nodes.
- GraphSAGE [\[13\]](#page-8-36) inductively learns node embeddings by utilizing ego-node features along with a fixed number of neighboring node features.

The transformer-based graph models include:

- UniMP [\[31\]](#page-8-37) employs a Graph Transformer network to integrate both feature and label propagation during training and inference.
- NodeFormer [\[44\]](#page-8-3) filters out dissimilar neighbors using a fixed threshold and aggregates multi-view neighborhood information to address graph inconsistency.
- DIFFormer [\[43\]](#page-8-38) introduces an energy-constrained, diffusionbased graph transformer designed to encode a batch of instances into evolutionary states by incorporating contextual information from other instances.

The pretrain-finetune GNNs include:

- GraphCL [\[53\]](#page-8-39) employs diverse graph augmentation techniques to generate multiple views of a graph and learns node representations by maximizing feature consistency across these views.
- GRACE [\[62\]](#page-9-3) proposes to augment the graph structure by both random edge dropout and random node feature dropping, and uses the corrupted graphs as the contrastive views.
- LGD [\[60\]](#page-9-2) LGD pretrains an autoencoder to embed graphs into a powerful latent space and then trains a diffusion model in this space to unify graph generation and prediction tasks.

The GTextLLMs include:

• GraphText-ICL [\[59\]](#page-9-1) is the in-context learning variant of Graph-Text, which eliminates the tuning process. GraphText decouples depth and scope by encapsulating node attributes and relationships in the graph syntax tree and processing it with an LLM.

The GTokenLLMs include:

• GraphText-SFT [\[59\]](#page-9-1) is a supervised fine-tuning variant of Graph-Text, which employs an MLP projector to map node continuous features into the textual input space for querying LLMs.

- GraphGPT [\[32\]](#page-8-16) encodes graph data using a pre-trained GNN and introduces a dual-stage instruction tuning to align graph representations with natural language.
- LLaGA [\[3\]](#page-8-4) designs two graph description templates to serialize graph data and instruction-tuning LLMs with three different tasks, including node description, node classification, and link prediction tasks.

### <span id="page-12-2"></span>C.3 Implementation Details

First, RGLM aims to explicitly incorporate graph supervision into the tuning process, rather than designing a new instruction dataset. Therefore, we utilize the instruction datasets from LLaGA [\[3\]](#page-8-4) to train the model. In the tuning stage, we train our model for one epoch with the AdamW optimizer, set the batch size to 4 per device, and set the projector learning rate to 2e-3. Following LLaGA [\[3\]](#page-8-4), to compensate for the limited data size, we replicate the training samples from the smallest dataset, Cora and Reddit, three times. The warmup ratio is set to 3e-2, and the maximum input length of LLMs is 4096. For the Neighbor Detail Template, we sample two-hop neighbors around each node, setting the sample size to 10 for each hop. We adopt LoRA [\[16\]](#page-8-28) for efficient fine-tuning, with the learning rate, dropout rate, rank, and set to 5e-4, 0.1, 8, and 32, respectively. In the inference stage, we set the temperature of the LLM to 0.001 to ensure reproducibility of the results. We uniformly set the learning rate to 5e-4 for all three RGLM variants and configure the hyperparameters as follows: For RGLM-Decoder, the hyperparameter is selected from {0.1, 0.2, 0.4, 0.6, 0.8, 1.0}, and is selected from {1, 2, 4, 6, 8, 10}. For RGLM-Similarizer and RGLM-Denoiser, is chosen from 0.2 to 2.0 with a step size of 0.2.

For the LM-based pre-trained GNN encoder, following [\[29,](#page-8-30) [60\]](#page-9-2), we use the combination of DeeperGCN [\[23\]](#page-8-31) and GAT [\[35\]](#page-8-32) as the backbone, with 7 layers and 96 hidden dimensions. We use LapPE and RWSE. We train the model for 500 epochs with a masked label ratio of 0.8, and a cosine learning rate with 50 warm-up epochs and an initial value of 1e-3.

To facilitate fair comparisons, we adopt a unified text encoder, Sentence-BERT [\[30\]](#page-8-21), to extract node features from the raw textual attributes. All GTokenLLMs use Vicuna-7B-v1.5-16K [\[6\]](#page-8-6) as the base LLM. For these baseline models, we implement them with the source code provided by the authors. Unless otherwise specified, we adopt the default parameter setting in the author's implementation. For datasets not included in the released baseline code, we tune all baselines using a grid search strategy. For all experiments, we select the optimal hyperparameters on the validation set and apply them to the test set. The implementation of all models uses PyG [\[9\]](#page-8-55).

### C.4 Computing Environment and Resources

The experiments are conducted in a computing environment with the following specifications:

- OS: Linux ubuntu 5.15.0-102-generic.
- CPU: Intel(R) Xeon(R) Platinum 8358 CPU @ 2.60GHz.
- GPU: NVIDIA A800 80GB.