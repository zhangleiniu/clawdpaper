# MolCA: Molecular Graph-Language Modeling with Cross-Modal Projector and Uni-Modal Adapter

Zhiyuan Liu† Sihang Li‡ Yanchen Luo‡ Hao Fei† Yixin Cao§ Kenji Kawaguchi† Xiang Wang‡∗ Tat-Seng Chua† †National University of Singapore, ‡University of Science and Technology of China §Singapore Management University

{acharkq,sihang0520,luoyc0830,caoyixin2011,xiangwang1223}@gmail.com haofei37@nus.edu.sg, {kenji,chuats}@comp.nus.edu.sg

### Abstract

Language Models (LMs) have demonstrated impressive molecule understanding ability on various 1D text-related tasks. However, they inherently lack 2D graph perception — a critical ability of human professionals in comprehending molecules' topological structures. To bridge this gap, we propose MolCA: Molecular Graph-Language Modeling with Cross-Modal Projector and Uni-Modal Adapter. MolCA enables an LM (*i.e.,* Galactica) to understand both text- and graph-based molecular contents via the cross-modal projector. Specifically, the cross-modal projector is implemented as a Q-Former to connect a graph encoder's representation space and an LM's text space. Further, MolCA employs a uni-modal adapter (*i.e.,* LoRA) for the LM's efficient adaptation to downstream tasks. Unlike previous studies that couple an LM with a graph encoder via cross-modal contrastive learning, MolCA retains the LM's ability of open-ended text generation and augments it with 2D graph information. To showcase its effectiveness, we extensively benchmark MolCA on tasks of molecule captioning, IUPAC name prediction, and molecule-text retrieval, on which MolCA significantly outperforms the baselines. Our codes and checkpoints can be found at [https:](https://github.com/acharkq/MolCA) [//github.com/acharkq/MolCA](https://github.com/acharkq/MolCA).

### 1 Introduction

Language Models (LMs) have demonstrated significant achievements across various domains [\(Devlin](#page-9-0) [et al.,](#page-9-0) [2019;](#page-9-0) [Zhao et al.,](#page-10-0) [2023\)](#page-10-0). Notably, the wealth of biochemical literature in LMs' pretraining data has enabled LMs to obtain a high-level understanding of biochemical concepts and molecule properties. This can be reflected by their promising performances in biochemical and medical questionanswering benchmarks [\(Taylor et al.,](#page-10-1) [2022;](#page-10-1) [Ope-](#page-9-1) [nAI,](#page-9-1) [2023\)](#page-9-1). Therefore, it becomes increasingly urgent to incorporate these LMs to augment research in chemistry and biology.

For this purpose, we aim to utilize LMs for molecule understanding. As shown in Figure [1a](#page-1-0), most existing LMs [\(Touvron et al.,](#page-10-2) [2023;](#page-10-2) [Zhang](#page-10-3) [et al.,](#page-10-3) [2022;](#page-10-3) [Zeng et al.,](#page-10-4) [2022\)](#page-10-4) represent molecules by their 1D Simplified Molecular Input Line Entry System (SMILES) strings [\(Weininger,](#page-10-5) [1988\)](#page-10-5) and process them in a manner similar to texts. While convenient, treating molecules as strings overlooks the molecules' 2D graph representations, which are crucial to human professionals in comprehending the molecule structures [\(Wells,](#page-10-6) [2012\)](#page-10-6). To combat that, recent works [\(Su et al.,](#page-10-7) [2022;](#page-10-7) [Liu et al.,](#page-9-2) [2022b\)](#page-9-2) represent molecules as graphs and use a Graph Neural Network (GNN; [Xu et al.,](#page-10-8) [2019\)](#page-10-8) as the molecular graph encoder. The graph encoder is trained jointly with an LM through cross-modal contrastive learning [\(Radford et al.,](#page-10-9) [2021;](#page-10-9) [Li et al.,](#page-9-3) [2022\)](#page-9-3), as illustrated in Figure [1b](#page-1-0). However, the application scope of cross-modal contrastive learning is limited [\(Alayrac et al.,](#page-8-0) [2022\)](#page-8-0): it is suitable for retrieval tasks, but is insufficient for open-ended molecule-to-text generation tasks, such as molecule captioning [\(Edwards et al.,](#page-9-4) [2022\)](#page-9-4) and molecule's IUPAC name prediction [\(Taylor et al.,](#page-10-1) [2022\)](#page-10-1). This is because molecule-to-text generation is a conditional generation task [\(Keskar et al.,](#page-9-5) [2019;](#page-9-5) [Raffel](#page-10-10) [et al.,](#page-10-10) [2020\)](#page-10-10). It requires the LM to understand 2D graphs as the generation conditions, which contrastive learning cannot achieve. [Su et al.](#page-10-7) [\(2022\)](#page-10-7) attempt to directly input 2D graphs' representations into LMs, however showing limited improvement.

To bridge this gap, we devise MolCA: Molecular Graph-Language Modeling with Cross-Modal Projector and Uni-Modal Adapter. MolCA enables the LM to understand 2D graphs as inputs, therefore effectively conditioning the molecule-to-text gener-

<sup>∗</sup> [Corresponding author. Xiang Wang is also affiliated](#page-9-1) [with Institute of Artificial Intelligence, Institute of Dataspace,](#page-9-1) [Hefei Comprehensive National Science Center.](#page-9-1)

<span id="page-1-0"></span>Figure 1: Comparison of molecular language modeling methods.

<span id="page-1-1"></span>Figure 2: MolCA's three-stage training pipeline.

ation process. To enable the LM to understand 2D graphs, we identify that the key challenge is crossmodal alignment [\(Li et al.,](#page-9-6) [2023;](#page-9-6) [Merullo et al.,](#page-9-7) [2023;](#page-9-7) [Alayrac et al.,](#page-8-0) [2022\)](#page-8-0): translating the representations of 2D graphs into 1D soft prompts [\(Li](#page-9-8) [and Liang,](#page-9-8) [2021\)](#page-9-8) in the text space so that the LM can understand. This translation is facilitated by the cross-modal projector, bridging the gap between the graph encoder's representation space and the LM's input space, as illustrated in Figure [1.](#page-1-0) Specifically, we implement the cross-modal projector as a Q-Former [\(Li et al.,](#page-9-6) [2023\)](#page-9-6) due to its effectiveness in vision-language tasks. With an effective cross-modal projector, we can harness the power of existing large LMs [\(Taylor et al.,](#page-10-1) [2022;](#page-10-1) [Tou](#page-10-2)[vron et al.,](#page-10-2) [2023\)](#page-10-2) for molecule-to-text generation. However, given a large LM with billion scale parameters, its efficiency of downstream fine-tuning arises as a new problem. Therefore, we integrate the LM with a uni-modal adapter, *i.e.,* LoRA [\(Hu](#page-9-9) [et al.,](#page-9-9) [2022\)](#page-9-9), to enable its efficient adaptation.

As Figure [2](#page-1-1) illustrates, MolCA uses a three-stage training pipeline to integrate its components. The two pretrain stages aim to develop the cross-modal alignment ability of the cross-modal projector. In pretrain stage 1, the projector and the encoder are trained to extract the molecule features that are the most relevant to the text. This stage endows the resulting model with powerful molecule-text retrieval ability. In pretrain stage 2, the cross-modal projector is connected to a frozen LM and trained for molecule captioning. This task forces the crossmodal projector to produce soft prompts that the LM can understand. In the final stage, MolCA is

fine-tuned for downstream generation tasks. Our contributions can be summarized as follows:

- We propose MolCA, a pioneering method for molecular language modeling. MolCA enables an LM to perceive 2D molecular graphs, thereby facilitating molecule-to-text generation tasks.
- MolCA sets new state-of-the-arts in a variety of benchmarks. It surpasses the baselines by 2.1 and 7.6 BLEU-2 for molecule captioning on CheBI-20 [\(Edwards et al.,](#page-9-4) [2022\)](#page-9-4) and our curated PubChem324k dataset, respectively. Moreover, in predicting IUPAC names, MolCA shows a significant advantage of 10.0 BLEU-2 over the baselines. For molecule-text retrieval, MolCA outperforms the baselines by 20% retrieval accuracy in PubChem324k and achieves the best performances in PCDes [\(Zeng et al.,](#page-10-4) [2022\)](#page-10-4) and MoMu datasets [\(Su et al.,](#page-10-7) [2022\)](#page-10-7).
- We conduct ablation studies to show MolCA's effectiveness of incorporating 2D graphs into LMs for molecule-related tasks. Additionally, our quantitative analysis shows that incorporating 2D graphs helps improve the LM's ability to count functional groups inside molecules.

### 2 Model Architecture

Here we introduce three key components of MolCA's architecture: 1) a graph encoder for 2D structure understanding, 2) an LM for text generation, and 3) a cross-modal projector to connect the graph encoder and the LM. We describe the uni-modal adapter in Section [3.3.](#page-4-0)

Graph Encoder. Given the rich structural patterns in molecules, we leverage a GNN-based encoder to encode molecular graphs. Specifically, we employ a five-layer GINE [\(Hu et al.,](#page-9-10) [2020\)](#page-9-10) that is pretrained on 2 million molecules from the ZINC15 [\(Sterling and Irwin,](#page-10-11) [2015\)](#page-10-11) dataset by contrastive learning [\(You et al.,](#page-10-12) [2020\)](#page-10-12). Given a molecular graph g, the graph encoder f can generate

<span id="page-2-0"></span>Figure 3: MolCA's pretrain stage 1. The graph encoder and the cross-modal projector (*i.e.,* Q-Former) are jointly optimized using three cross-modal tasks. Modules of the same color share weights.

structure-aware features for every node of g:

$$f(g) = \mathbf{Z} \in \mathbb{R}^{|g| \times d},\tag{1}$$

where |g| denotes the number of nodes in g.

Language Model. To achieve effective text generation performance, we employ Galactica [\(Tay](#page-10-1)[lor et al.,](#page-10-1) [2022\)](#page-10-1) as the base LM. Galactica is pretrained on a large collection of scientific literature, which encompasses fields like chemistry, biology, and medicine. Its promising performance in text-based science question-answering benchmarks [\(Hendrycks et al.,](#page-9-11) [2021;](#page-9-11) [Jin et al.,](#page-9-12) [2019\)](#page-9-12) underscores its understanding of high-level biochemical concepts. Notably, Galactica can process 1D SMILES of molecules, which can potentially benefit our downstream tasks. Galactica is a decoderonly transformer LM based on the OPT [\(Zhang](#page-10-3) [et al.,](#page-10-3) [2022\)](#page-10-3) architecture.

Cross-Modal Projector. We implement the cross-modal projector as a Querying-Transformer (Q-Former) [\(Li et al.,](#page-9-6) [2023\)](#page-9-6) to map the graph encoder's outputs to the LM's input text space. As shown in Figure [3,](#page-2-0) Q-former has different procedures for processing 2D molecular graphs and 1D texts. Given text inputs, Q-Former inserts [CLS] tokens at the beginning and processes the texts by N layers of self-attention modules and feed-forward networks. The self-attention modules adopt causal masks [\(Raffel et al.,](#page-10-10) [2020\)](#page-10-10) when the pretraining task is text generation. On the other hand, given a molecular graph g, Q-Former works as a molecule feature extractor. Specifically, it maintains a set of learnable query tokens {qk} Nq k=1 as inputs. These query tokens can interact with the graph encoder's output Z through the crossattention modules [\(Vaswani et al.,](#page-10-13) [2017\)](#page-10-13) and extract molecule features. The cross-attention modules are added every two layers. Additionally, the query

tokens can interact with the text inputs through the same self-attention modules. Note that, the query tokens and text inputs are processed by different feed-forward networks, in order to maintain capacities for processing molecules and texts.

We initialize Q-Former from Sci-BERT [\(Belt](#page-8-1)[agy et al.,](#page-8-1) [2019\)](#page-8-1), an encoder-only transformer pretrained on scientific publications. Q-Former's cross-attention modules are randomly initialized.

### 3 Training Pipeline

This section delves into the details of MolCA's three-stage training pipeline (*cf.* Figure [2\)](#page-1-1). The two pretrain stages leverage a dataset of moleculetext pairs D = {(g1, y<sup>1</sup> ),(g2, y<sup>2</sup> ), ...} to train the cross-modal projector and the graph encoder. The goal of pretraining is to translate 2D molecular graphs into soft prompts that a frozen LM can understand. The fine-tune stage focuses on efficient adaptation to downstream generation tasks.

### 3.1 Pretrain Stage 1: Learning to Extract Text Relevant Molecule Representations

In this stage, we aim to optimize the cross-modal projector (*i.e.,* Q-Former) to extract the molecule features most relevant to the text input. This stage serves as a "warmup" training for the cross-modal projector before connecting to the LM. Inspired by BLIP2 [\(Li et al.,](#page-9-6) [2023\)](#page-9-6), we simultaneously apply three cross-modal pretraining tasks that are tailored for Q-Former's architecture: molecule-text contrasting, molecule-text matching, and molecule captioning. These pretraining tasks endow the Q-Former with a strong molecule-text retrieval ability. Therefore, we save the resulting model from this stage for downstream retrieval tasks. We now elaborate on the three pretraining tasks.

Molecule-Text Contrasting (MTC). We apply

cross-modal contrastive learning [\(Radford et al.,](#page-10-9) [2021\)](#page-10-9) to train the Q-Former to extract text-revelant molecule features. In this task, query tokens and text inputs are fed into the Q-Former separately (left of Figure [3\)](#page-2-0) to obtain Q-Former's molecule representations and text representations.

Formally, let {(g1, y<sup>1</sup> ), ...,(gB, yB)} be a batch of molecule-text pairs. We denote gi's Q-Former representations as {mik} Nq <sup>k</sup>=1 (each element for one query token), and denote y<sup>i</sup> 's Q-Former representation as t<sup>i</sup> (representation of the [CLS] token). For arbitrary i, j ∈ [1, B], we measure the similarity between t<sup>i</sup> and {mjk} Nq <sup>k</sup>=1 by computing the maximum similarity between t<sup>i</sup> and every element in {mjk} Nq <sup>k</sup>=1. The MTC loss ℓMTC can be written as:

$$\ell_{g2t} = \sum_{i=1}^{B} \log \frac{\exp(\max_{k} \cos(\boldsymbol{m}_{ik}, \boldsymbol{t}_{i})/\tau)}{\sum_{j=1}^{B} \exp(\max_{k} \cos(\boldsymbol{m}_{ik}, \boldsymbol{t}_{j})/\tau)},$$

$$\ell_{t2g} = \sum_{i=1}^{B} \log \frac{\exp(\max_{k} \cos(\boldsymbol{t}_{i}, \boldsymbol{m}_{ik})/\tau)}{\sum_{j=1}^{B} \exp(\max_{k} \cos(\boldsymbol{t}_{i}, \boldsymbol{m}_{jk})/\tau)},$$

$$\ell_{MTC} = -\frac{1}{B} \ell_{g2t} - \frac{1}{B} \ell_{t2g}, \qquad (2)$$

where cos(·, ·)/τ is the temperature-scaled cosine similarity. Temperature τ is empirically set to 0.1.

Molecule-Text Matching (MTM). MTM is a binary classification task, aiming to predict whether a molecule-text pair is matched (positive) or unmatched (negative). As Figure [3](#page-2-0) illustrates, MTM allows the queries and the texts to interact through the same self-attention module. In this way, the queries can extract multi-modal information from both molecules and texts. For MTM prediction, we attach a linear classifier after the mean pooling of all queries' Q-Former representations. Let ρ(g, y) denotes MTM's predicted probability that (g, y) is matched. MTM loss ℓMTM can be written as:

$$\ell_{\text{MTM}} = \frac{1}{B} \mathbb{E}_{j,k \sim \text{U}(1,B)} \left[ \sum_{i=1}^{B} -\log \rho(g_i, \boldsymbol{y}_i) + \log \rho(g_i, \boldsymbol{y}_j) + \log \rho(g_k, \boldsymbol{y}_i) \right], \tag{3}$$

where U(1, B) is a uniform distribution; y<sup>j</sup> and g<sup>k</sup> are random negative samples in batch.

Similar to MTC, MTM also computes the similarity between molecule-text pairs. The difference is that MTM can capture more fine-grained similarity between a molecule and a text through the self-attention and cross-attention modules, compared to the simple cosine similarity used by MTC. Therefore, in retrieval experiments, we use MTC to first retrieve the top k samples and use MTM for re-ranking, thereby improving the performance.

Molecule Captioning (MCap). MCap aims to generate the molecule's text description based on the molecule representations. For this task, we adopt a special masking strategy in self-attention modules to ensure that the queries learn to extract molecule features that correspond to the text descriptions. Specifically, we employ the bidirectional self-attention masks for queries, allowing them to see each other but not the text tokens. Further, we apply causal masks for texts on the same self-attention module to perform autoregressive decoding of text descriptions. Each text token can see the queries and the preceding text, but not the subsequent text tokens. Since the text tokens cannot directly interact with the graph encoder, they must obtain molecule information from the queries, forcing the queries to extract molecule information through the cross-attention modules. Let p1(y|g) be the probability of Q-Former generating text y for a graph g. We use the following loss function:

$$\ell_{\text{MCap}} = -\frac{1}{B} \sum_{i=1}^{B} \log p_1(\boldsymbol{y}_i|g_i)$$
 (4)

## 3.2 Pretrain Stage 2: Aligning 2D Molecular Graphs to Texts via Language Modeling

In this stage, we aim to align the cross-modal projector's outputs to the text space of a frozen LM. As Figure [4](#page-4-1) illustrates, we feed the cross-modal projector's representations of 2D molecular graphs to the frozen LM as inputs, and train the model to generate molecules' text descriptions. This process encourages the cross-modal projector to provide representations that the LM can understand, so as to prompt the text generation. Additionally, we also use a molecule's 1D SMILES to guide the generation (*cf.* Figure [4\)](#page-4-1). This is because most LMs [\(Taylor et al.,](#page-10-1) [2022;](#page-10-1) [Touvron et al.,](#page-10-2) [2023;](#page-10-2) [Zhang et al.,](#page-10-3) [2022\)](#page-10-3) use SMILES during pretraining. Therefore, these LMs have established some correlations between SMILES and their text contexts. Thus, including SMILES can potentially prompt the corresponding biochemical knowledge. On the other hand, incorporating 2D graphs can help capture structural patterns that are hard to learn from 1D SMILES. We will show later in experiments that combining 2D graphs and 1D SMILES can boost performance.

<span id="page-4-1"></span>Figure 4: MolCA's pretrain stage 2 by molecule captioning.

Figure 5: MolCA's fine-tune stage for molecule-to-text generation. The example shows the prediction of a molecule's IUPAC name.

Formally, consider a molecule-text pair (g, y) and g's SMILES repsentation s, The cross-modal projector representations of g are denoted as {mk} Nq <sup>k</sup>=1. We define p2(·) as the text distribution parameterized by the frozen LM. We optimize the cross-modal projector and the graph encoder by minimizing the following loss function:

$$-\log p_2(\boldsymbol{y}|\{\boldsymbol{m}_k\}_{k=1}^{N_q}, \boldsymbol{s})$$

$$= -\sum_{l=1}^{L} \log p_2(y_l|y_1, ..., y_{l-1}, \{\boldsymbol{m}_k\}_{k=1}^{N_q}, \boldsymbol{s}). (5)$$

### <span id="page-4-0"></span>3.3 Fine-tune Stage: Uni-Modal Adapter for Efficient Downstream Adaptation

In this stage, we fine-tune MolCA for downstream generation tasks. As Figure [5](#page-4-1) illustrates, we append a text prompt of the task description after the molecule representations. Then, we apply language modeling loss to fine-tune MolCA for generation tasks, such as molecule's IUPAC name prediction.

Uni-Modal Adapter. In MolCA, the LM is accounted for a large portion of computation overhead: it can have ∼1B parameters, while the crossmodal projector and graph encoder only have a total of ∼0.1B parameters. Therefore, we employ a uni-modal adapter for the LM's efficient adaptation to downstream tasks. Specifically, we employ the LoRA [\(Hu et al.,](#page-9-9) [2022\)](#page-9-9) adapter due to its simple implementation and promising performances [\(Liu](#page-9-13) [et al.,](#page-9-13) [2022a\)](#page-9-13). As shown in Figure [5,](#page-4-1) for selected weight matrices (*e.g.,* W ∈ R d1×d<sup>2</sup> ) in the LM, LoRA adds pairs of rank decomposition matrices (*e.g.,* BA, B ∈ R d1×r , A ∈ R r×d<sup>2</sup> ) in parallel to them. The original h = Wx layer is changed to:

$$h = \mathbf{W}x + \mathbf{B}\mathbf{A}x, \tag{6}$$

where W is kept frozen and the newly added BA is trained during adaptation. Given a small r ≪

<span id="page-4-3"></span>

| Subset   | Size   | Avg mol len | Min text len | Avg text len |
|----------|--------|-------------|--------------|--------------|
| Pretrain | 298083 | 35          | 1            | 16           |
| Train    | 12000  | 32          | 20           | 60           |
| Valid    | 1000   | 32          | 20           | 61           |
| Test     | 2000   | 31          | 20           | 60           |

Table 1: Statistics of the PubChem324k dataset. We count the text length by splitting the text at spaces.

min(d1, d2), LoRA can effectively adapt the LM to downstream tasks while requiring little memory overhead for storing gradients.

### 4 Experiments

### 4.1 Experimental Setting

Here we briefly present the experimental settings. More details can be found in Appendix [B.](#page-11-0)

PubChem324k Dataset. We collect PubChem-324k – a dataset containing 324k molecule-text pairs from the PubChem website[1](#page-4-2) . Table [1](#page-4-3) presents the dataset statistics. Notice that, the dataset includes many uninformative texts, such as "The molecule is a peptide". Therefore, we sample a high-quality subset of 15k pairs with text longer than 19 words for downstream tasks. This highquality subset is further randomly divided into the train/valid/test sets. The remaining dataset, which is more noisy, is used for pretraining. Additionally, we filter our pretrain subset to exclude molecules from the valid/test sets of other downstream datasets, including CheBI-20 [\(Edwards](#page-9-4) [et al.,](#page-9-4) [2022\)](#page-9-4), PCDes [\(Zeng et al.,](#page-10-4) [2022\)](#page-10-4), and MoMu [\(Su et al.,](#page-10-7) [2022\)](#page-10-7) datasets. The dataset after filtering includes totally 313k molecule-text pairs.

Baselines. For generation tasks, we compare MolCA with the following baselines: T5 [\(Raffel](#page-10-10) [et al.,](#page-10-10) [2020\)](#page-10-10), MolT5 [\(Edwards et al.,](#page-9-4) [2022\)](#page-9-4), and MoMu [\(Su et al.,](#page-10-7) [2022\)](#page-10-7). For molecule-text retrieval,

<span id="page-4-2"></span><sup>1</sup> <https://pubchem.ncbi.nlm.nih.gov>

<span id="page-5-0"></span>

| Model              | #Trainable params    | BLEU-2 | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR |  |  |  |
|--------------------|----------------------|--------|--------|---------|---------|---------|--------|--|--|--|
| 1D SMILES          |                      |        |        |         |         |         |        |  |  |  |
| MolT5-Small        | 80M, full ft         | 14.8   | 8.5    | 26.5    | 13.5    | 23.6    | 18.5   |  |  |  |
| MolT5-Base         | 250M, full ft        | 30.1   | 20.9   | 40.3    | 25.1    | 33.8    | 35.6   |  |  |  |
| MolT5-Large        | 780M, full ft        | 30.2   | 22.2   | 41.5    | 25.9    | 34.8    | 36.6   |  |  |  |
|                    | 1D SMILES + 2D Graph |        |        |         |         |         |        |  |  |  |
| MoMu-Small         | 82M, full ft         | 19.1   | 12.0   | 29.7    | 16.3    | 26.7    | 21.8   |  |  |  |
| MoMu-Base          | 252M, full ft        | 30.2   | 21.5   | 40.5    | 25.1    | 34.4    | 34.2   |  |  |  |
| MoMu-Large         | 782M, full ft        | 31.1   | 22.8   | 41.8    | 25.7    | 36.7    | 36.2   |  |  |  |
| MolCA, MolT5-Large | 877M, full ft        | 32.9   | 26.3   | 49.8    | 35.7    | 44.2    | 42.4   |  |  |  |
| MolCA, Galac125M   | 222M, full ft        | 31.9   | 24.3   | 47.3    | 33.9    | 43.2    | 41.6   |  |  |  |
| MolCA, Galac1.3B   | 100M, LoRA ft*       | 38.7   | 30.3   | 50.2    | 35.9    | 44.5    | 45.6   |  |  |  |

(a) PubChem324k dataset. Baseline performances are reproduced using their source codes [\(Edwards et al.,](#page-9-4) [2022;](#page-9-4) [Su et al.,](#page-10-7) [2022\)](#page-10-7).

| Model                | #Trainable params | BLEU-2 | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR |
|----------------------|-------------------|--------|--------|---------|---------|---------|--------|
| 1D SMILES            |                   |        |        |         |         |         |        |
| T5-Small             | 80M, full ft      | 50.1   | 41.5   | 60.2    | 44.6    | 54.5    | 53.2   |
| T5-Base              | 250M, full ft     | 51.1   | 42.3   | 60.7    | 45.1    | 55.0    | 53.9   |
| T5-Large             | 780M, full ft     | 55.8   | 46.7   | 63.0    | 47.8    | 56.9    | 58.6   |
| MolT5-Small          | 80M, full ft      | 51.9   | 43.6   | 62.0    | 46.9    | 56.3    | 55.1   |
| MolT5-Base           | 250M, full ft     | 54.0   | 45.7   | 63.4    | 48.5    | 57.8    | 56.9   |
| MolT5-Large          | 780M, full ft     | 59.4   | 50.8   | 65.4    | 51.0    | 59.4    | 61.4   |
| 1D SMILES + 2D Graph |                   |        |        |         |         |         |        |
| MoMu-Small           | 82M, full ft      | 53.2   | 44.5   | -       | -       | 56.4    | 55.7   |
| MoMu-Base            | 252M, full ft     | 54.9   | 46.2   | -       | -       | 57.5    | 57.6   |
| MoMu-Large           | 782M, full ft     | 59.9   | 51.5   | -       | -       | 59.3    | 59.7   |
| MolCA, Galac125M     | 222M, full ft     | 61.2   | 52.6   | 67.4    | 52.1    | 60.6    | 63.6   |
| MolCA, Galac1.3B     | 110M, LoRA ft*    | 62.0   | 53.1   | 68.1    | 53.7    | 61.8    | 65.1   |

<sup>(</sup>b) CheBI-20 dataset. Baseline performances are borrowed from their original papers [\(Edwards et al.,](#page-9-4) [2022;](#page-9-4) [Su et al.,](#page-10-7) [2022\)](#page-10-7).

Table 2: Performances (%) of molecule captioning on the PubChem324k and CheBI-20 datasets. Bold indicates the best performance and underline indicates the second best performance. Full ft denotes full parameter fine-tuning. \*The LoRA configurations for PubChem324k and CheBI-20 datasets are different. Details are in Appendix [B.](#page-11-0)

we also include these methods: MoleculeSTM [\(Liu](#page-9-2) [et al.,](#page-9-2) [2022b\)](#page-9-2), KV-PLM [\(Zeng et al.,](#page-10-4) [2022\)](#page-10-4), and Sci-BERT [\(Beltagy et al.,](#page-8-1) [2019\)](#page-8-1).

### 4.2 Molecule Captioning

We evaluate MolCA for molecule captioning on the datasets of PubChem324k and CheBI-20 [\(Edwards](#page-9-4) [et al.,](#page-9-4) [2022\)](#page-9-4). Specifically, we implement MolCA with the base LMs of Galactica1.3B, Galactica125M, and MolT5-Large. We employ full parameter finetuning for Galactica125M and MolT5-Large due to their smaller scales. We fine-tune MolCA and baselines on the dataset's training set and report the test set performance selected by the valid set. Following [\(Edwards et al.,](#page-9-4) [2022\)](#page-9-4), we adopt BLEU [\(Pap](#page-10-14)[ineni et al.,](#page-10-14) [2002\)](#page-10-14), ROUGE [\(Lin,](#page-9-14) [2004\)](#page-9-14), and ME-TEOR [\(Banerjee and Lavie,](#page-8-2) [2005\)](#page-8-2) as the evaluation metrics. As shown in Table [2,](#page-5-0) we observe that:

1. MolCA consistently outperforms the baselines by a large margin. Specifcally, MolCA, Galac1.3B achieves the highest performance on all metrics. It outperforms the baselines by 7.6 BLEU-2 on PubChem324k and 2.1 BLEU-2 on CheBI-20.

2. MolCA, Galac125M outperforms baselines of larger sizes across all metrics, showing that MolCA's advantage is not limited to model scale.

### 4.3 IUPAC Name Prediction

The International Union of Pure and Applied Chemistry (IUPAC) has established a standardized naming system for chemical compounds, known as IU-PAC names [\(Favre and Powell,](#page-9-15) [2013\)](#page-9-15). Notably, this naming system relies on identifying specific molecule structures, including hydrocarbon chains and double/triple bonds. Therefore, correctly predicting IUPAC names indicates a model's proficiency to understand molecule structures. We fine-tune MolCA and baselines using the Pub-Chem324k's training set to generate a molecule's IUPAC name. As shown in Table [3,](#page-6-0) MolCA consistently outperforms the baselines by a large margin of 10.0 BLEU-2, highlighting MolCA's advantage in comprehending molecule structures.

### <span id="page-5-1"></span>4.4 Molecule-Text Retrieval

We evaluate MolCA for molecule-text retrieval on the datasets of PubChem324k, PCDes [\(Zeng et al.,](#page-10-4)

<span id="page-6-0"></span>

| Model                                | #Trainable params              | BLEU-2       | BLEU-4       | ROUGE-1      | ROUGE-2      | ROUGE-L      | METEOR       |
|--------------------------------------|--------------------------------|--------------|--------------|--------------|--------------|--------------|--------------|
| 1D SMILES                            |                                |              |              |              |              |              |              |
| MolT5-Small                          | 80M, full ft                   | 48.6         | 35.2         | 40.0         | 16.1         | 34.3         | 42.5         |
| MolT5-Base                           | 250M, full ft                  | 52.7         | 41.5         | 50.7         | 26.0         | 44.3         | 53.2         |
| MolT5-Large                          | 780M, full ft                  | 59.4         | 49.7         | 55.9         | 33.3         | 49.1         | 58.5         |
| 1D SMILES + 2D Graph                 |                                |              |              |              |              |              |              |
| MolCA, Galac125M<br>MolCA, Galac1.3B | 222M, full ft<br>100M, LoRA ft | 73.9<br>75.0 | 66.3<br>66.6 | 69.0<br>69.6 | 47.8<br>48.2 | 63.2<br>63.4 | 71.8<br>72.1 |

Table 3: Performances (%) of predicting molecule's IUPAC names on the PubChem324k dataset. Baseline performances are obtained by running their source codes [\(Edwards et al.,](#page-9-4) [2022\)](#page-9-4).

<span id="page-6-1"></span>

|               |      | M2T  | T2M  |      |  |
|---------------|------|------|------|------|--|
| Model         | Acc  | R@20 | Acc  | R@20 |  |
| 1D SMILES     |      |      |      |      |  |
| Sci-BERT      | 39.7 | 85.8 | 37.5 | 85.2 |  |
| KV-PLM        | 38.8 | 86.0 | 37.7 | 85.5 |  |
| 2D Graph      |      |      |      |      |  |
| MoMu-S*       | 11.5 | 41.2 | 12.6 | 43.6 |  |
| MoMu-K*       | 11.3 | 41.0 | 12.4 | 39.9 |  |
| MoMu-S        | 40.9 | 86.2 | 40.8 | 86.1 |  |
| MoMu-K        | 41.8 | 87.5 | 41.6 | 87.8 |  |
| MoleculeSTM   | 45.8 | 88.4 | 44.3 | 90.3 |  |
| MolCA w/o MTM | 58.3 | 92.3 | 56.0 | 90.6 |  |
| MolCA         | 66.6 | 94.6 | 66.0 | 93.5 |  |

| (a) Performances (%) in the PubChem324k dataset. |  |  |  |  |
|--------------------------------------------------|--|--|--|--|
|--------------------------------------------------|--|--|--|--|

|               |      | PCDes dataset | MoMu dataset |      |  |
|---------------|------|---------------|--------------|------|--|
| Model         | M2T  | T2M           | M2T<br>T2M   |      |  |
| 1D SMILES     |      |               |              |      |  |
| Sci-BERT†     | 60.7 | 60.8          | 0.3          | 0.3  |  |
| KV-PLM†       | 75.9 | 64.3          | 0.5          | 0.3  |  |
| 2D Graph      |      |               |              |      |  |
| MoMu-S†       | 79.1 | 75.5          | 43.3         | 43.4 |  |
| MoMu-K†       | 80.2 | 79.0          | 43.7         | 43.5 |  |
| MoleculeSTM   | 80.4 | 77.0          | 70.5         | 66.9 |  |
| MolCA w/o MTM | 80.6 | 76.5          | 68.5         | 64.8 |  |
| MolCA         | 85.6 | 82.3          | 76.8         | 73.3 |  |

<sup>(</sup>b) Recall@20 (%) in the PCDes and MoMu datasets.

Table 4: Molecule-text retrieval performances. We report performances of using molecule to retrieve text (M2T) and using text to retrieve molecule (T2M). \* denotes performance evaluated on the baseline's released checkpoint. † denotes result borrowed from [\(Su et al.,](#page-10-7) [2022\)](#page-10-7). Other models are trained on PubChem324k's pretrain subset. The complete results are in Appendix [C](#page-13-0)

[2022\)](#page-10-4) and MoMu [\(Su et al.,](#page-10-7) [2022\)](#page-10-7). Specifically, we evaluate MolCA's checkpoint from pretrain stage 1 without further fine-tuning. For all experiments, MolCA first retrieves the top 128 candidates using MTC, then employs the MTM module for reranking. We select Accuracy (Acc) and Recall@20 (R@20) as the evaluation metrics, and report the performances of retrieval in the entire test set. As shown in Table [4,](#page-6-1) we observe that:

1. MolCA demonstrates superior performance

over baselines. Specifically, in PubChem324k, MolCA improves the accuracy by more than 20% over the baselines. In PCDes and MoMu, MolCA also consistently outperforms the baselines, demonstrating its effectiveness for molecule-text retrieval.

- 2. Incorporating MTM significantly improves MolCA's performance. This can be attributed to MTM's ability to model long-range interactions between molecule features and texts, achieved by the cross-attention and self-attention modules.
- 3. MolCA's good performances can be partially attributed to our larger pretrain dataset – Pub-Chem324k. As shown in Table [4a,](#page-6-1) we compare the performances of MoMu's original checkpoint (pretrained on 15k molecule-text pairs) with our reproduced MoMu using PubChem324k. The latter improves the retrieval accuracy by over 25%.

### 4.5 Ablation Study on Representation Types

Here we ablate the two representations types of molecules: 1D SMILES and 2D graphs. We compare MolCA with its two variants: 1) 1D SMILES: an LM that uses only 1D SMILES for pretraining and fine-tuning. For a fair comparison, we pretrain this variant on PubChem324k's pretrain subset for molecule captioning before its downstream adaptation; 2) 2D Graph: this variant follows the original MolCA's training pipeline, except not using 1D SMILES in pretrain stage 2 and fine-tune stage.

End Task Ablation. Table [5](#page-7-0) presents the results for molecule-to-text generation and molecule property prediction [\(Hu et al.,](#page-9-10) [2020\)](#page-9-10) tasks. We can observe that combing 2D graphs and 1D SMILES leads to improved performance in all the compared tasks. This demonstrates MolCA's effectiveness in incorporating molecules' 2D graph representations.

Counting Functional Groups (FGs). We ablate MolCA's capability of counting 85 types of FGs inside molecules. An FG is a molecule's subgraph that exhibits consistent chemical behaviors across different molecules [\(Rong et al.,](#page-10-15) [2020\)](#page-10-15). Correctly

<span id="page-7-0"></span>

| Representation type                | BLEU-2 | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR |  |  |  |  |  |
|------------------------------------|--------|--------|---------|---------|---------|--------|--|--|--|--|--|
| Molecule Captioning, PubChem324k   |        |        |         |         |         |        |  |  |  |  |  |
| 1D SMILES                          | 34.6   | 26.9   | 46.3    | 32.3    | 41.5    | 41.1   |  |  |  |  |  |
| 2D Graph                           | 34.5   | 26.2   | 46.4    | 31.6    | 41.2    | 40.9   |  |  |  |  |  |
| 1D SMILES + 2D Graph               | 38.7   | 30.3   | 50.2    | 35.9    | 44.5    | 45.6   |  |  |  |  |  |
| Molecule Captioning, CheBI-20      |        |        |         |         |         |        |  |  |  |  |  |
| 1D SMILES                          | 55.3   | 45.8   | 64.3    | 48.8    | 58.0    | 60.3   |  |  |  |  |  |
| 1D SMILES + 2D Graph               | 62.0   | 53.1   | 68.1    | 53.7    | 61.8    | 65.1   |  |  |  |  |  |
| IUPAC Name Prediction, PubChem324k |        |        |         |         |         |        |  |  |  |  |  |
| 1D SMILES                          | 71.0   | 60.6   | 68.4    | 45.8    | 61.5    | 71.5   |  |  |  |  |  |
| 1D SMILES + 2D Graph               | 75.0   | 66.6   | 69.6    | 48.2    | 63.4    | 72.1   |  |  |  |  |  |

(a) Ablating the representation type on tasks of molecule captioning and IUPAC name prediction.

| Representation type               | Bace                 | BBBP                 | ClinTox              | ToxCast              | Sider                | Tox21<br>Mean                        |
|-----------------------------------|----------------------|----------------------|----------------------|----------------------|----------------------|--------------------------------------|
| 1D SMILES<br>1D SMILES + 2D Graph | 79.3±0.8<br>79.8±0.5 | 70.8±0.6<br>70.0±0.5 | 89.0±1.7<br>89.5±0.7 | 56.2±0.7<br>64.5±0.8 | 61.1±1.2<br>63.0±1.7 | 76.0±0.5<br>72.1<br>77.2±0.5<br>74.0 |

(b) ROC-AUC (%) scores on six molecule property prediction datasets from MoleculeNet [\(Wu et al.,](#page-10-16) [2018\)](#page-10-16). We use scaffold split following [\(Hu et al.,](#page-9-10) [2020\)](#page-9-10). We report the performance's mean values and standard deviations across three random seeds.

Table 5: Ablating molecule's representation types. All compared models fine-tune the base LM of Galactica1.3B.

<span id="page-7-1"></span>Figure 6: Ablating MolCA for counting FGs inside molecules from PubChem324k. We plot average values across three random seeds. Blue shades indicate the range of ± one standard deviation. Evaluation metric is Root Mean Square Error (RMSE). Lower value indicates better performance.

counting FGs can help understand a molecule's properties. As shown in Figure [6,](#page-7-1) incorporating 2D graphs significantly improves MolCA's performance in counting FGs, thereby enhancing its ability in understanding molecule structures.

### 5 Related Works

Here we briefly review the molecule-related literature. We discuss MolCA's relations to visionlanguage pretraining methods in Appendix [A.](#page-11-1)

Molecule Understanding via 1D Language Modeling. Due to the extensive biochemical literature in their training corpus, some open-domain LMs [\(Zhang et al.,](#page-10-3) [2022;](#page-10-3) [Touvron et al.,](#page-10-2) [2023;](#page-10-2) [Chowdhery et al.,](#page-8-3) [2022\)](#page-8-3) have obtained a high-level understanding of molecular and chemical concepts. This is demonstrated through their promising performances in text-related biochemical and medical question-answering benchmarks [\(Hendrycks et al.,](#page-9-11)

[2021;](#page-9-11) [Jin et al.,](#page-9-12) [2019\)](#page-9-12). Among these LMs, Galactica [\(Taylor et al.,](#page-10-1) [2022\)](#page-10-1) shows competitive performances for using a corpus that is primarily composed of scientific literature. Focusing on the chemistry domain, KV-PLM [\(Zeng et al.,](#page-10-4) [2022\)](#page-10-4) models molecules by applying masked language modeling loss on 1D SMILES. [Vaucher et al.](#page-10-17) [\(2021\)](#page-10-17) propose to predict the chemistry experiment actions by reading chemical reaction equations. MolT5 [\(Ed](#page-9-4)[wards et al.,](#page-9-4) [2022\)](#page-9-4) presents several T5-based [\(Raf](#page-10-10)[fel et al.,](#page-10-10) [2020\)](#page-10-10) LMs for SMILES-to-text and textto-SMILES translations. Further, [Christofidellis](#page-8-4) [et al.](#page-8-4) [\(2023\)](#page-8-4) propose to fine-tune T5 for chemical reaction prediction and retrosynthesis tasks. MolCA is different from these methods that exclusively utilize 1D SMILES to represent molecules. Instead, MolCA aims to enable LMs to perceive molecules' 2D graph representations.

Molecule-Text Contrastive Learning. Driven by the demand of a molecule-text retrieval system, Text2Mol [\(Edwards et al.,](#page-9-16) [2021\)](#page-9-16) employs crossmodal contrastive learning to train a molecular graph encoder of GCNs [\(Kipf and Welling,](#page-9-17) [2017\)](#page-9-17) and a text encoder of Sci-BERT [\(Beltagy et al.,](#page-8-1) [2019\)](#page-8-1). Subsequent works [\(Su et al.,](#page-10-7) [2022;](#page-10-7) [Liu](#page-9-2) [et al.,](#page-9-2) [2022b;](#page-9-2) [Seidl et al.,](#page-10-18) [2023\)](#page-10-18) have proposed enhancements, including the addition of inter-modal contrastive learning loss [\(Su et al.,](#page-10-7) [2022\)](#page-10-7) and applying the model for text-based molecule editing [\(Liu](#page-9-2) [et al.,](#page-9-2) [2022b\)](#page-9-2). However, cross-modal contrastive learning is unsuitable for open-ended conditional generation task [\(Alayrac et al.,](#page-8-0) [2022\)](#page-8-0), because of its

focus on learning a similarity function. To resolve the problem, we propose MolCA to enable the LM's understanding of 2D molecular graphs, facilitating MolCA's capability of open-ended moleculeto-text generation.

### 6 Conclusion and Future Works

In this work, we propose MolCA, a novel molecular language modeling method. MolCA aims to enable LMs to perceive 2D graphs for molecule-totext generation. For this purpose, MolCA features a cross-modal projector to map representations of 2D graphs into the text space of LMs. It also employs a uni-modal adapter for efficient downstream adaptation. MolCA achieves state-of-the-art performances on molecule captioning and molecule-text retrieval benchmarks. Looking forward, we are interested in exploring LMs for 3D molecular modeling and drug discovery tasks.

### Limitations

This work focuses on utilizing LMs' generation ability for molecule-text tasks. Other interesting abilities of LMs, like in-context learning and chainof-thought reasoning, are beyond the scope of this research. We leave that to future exploration.

While MolCA offers improvements over baselines, we observe that the current performance in molecule captioning is not yet sufficient for practical application. This can be attributed to the scale of pretraining data. To our knowledge, our PubChem324k dataset is the largest dataset of molecule-text pairs. However, compared to the ∼10M scale dataset [\(Changpinyo et al.,](#page-8-5) [2021\)](#page-8-5) for vision-language pretraining, our dataset, consists of 324k data points, is comparatively smaller and limits the model's performance. Remedy solutions may include mining weakly supervised data from biochemical literature.

### Broader Impacts

Our work has established new state-of-the-art performances in molecule captioning and moleculetext retrieval. It has broader impacts in two aspects: 1) for chemistry professionals, our method of molecule captioning and molecule-text retrieval could be useful tools, potentially speeding up their research process; 2) for individuals without specialized chemistry knowledge, our method could provide a more affordable way to access the basic chemical information of molecules.

Our model shares the risks of most LMs. It can generate inaccurate information and can potentially be abused to produce biased content. Further, considering the limited scale of our training data, we strongly advise strictly testing our model before applying it in real applications.

### Acknowledgement

This research is supported by the National Natural Science Foundation of China (92270114) and the University Synergy Innovation Program of Anhui Province (GXXT-2022-040). This material is based upon work supported by the Google Cloud Research Credit program with the award (6NW8- CF7K-3AG4-1WH1). This research is supported by NExT Research Center.

### References

<span id="page-8-0"></span>Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katherine Millican, Malcolm Reynolds, Roman Ring, Eliza Rutherford, Serkan Cabi, Tengda Han, Zhitao Gong, Sina Samangooei, Marianne Monteiro, Jacob L. Menick, Sebastian Borgeaud, Andy Brock, Aida Nematzadeh, Sahand Sharifzadeh, Mikolaj Binkowski, Ricardo Barreira, Oriol Vinyals, Andrew Zisserman, and Karén Simonyan. 2022. Flamingo: a visual language model for few-shot learning. In *NeurIPS*.

<span id="page-8-2"></span>Satanjeev Banerjee and Alon Lavie. 2005. METEOR: an automatic metric for MT evaluation with improved correlation with human judgments. In *IEEvaluation@ACL*, pages 65–72. Association for Computational Linguistics.

<span id="page-8-1"></span>Iz Beltagy, Kyle Lo, and Arman Cohan. 2019. Scibert: A pretrained language model for scientific text. In *EMNLP/IJCNLP (1)*, pages 3613–3618. Association for Computational Linguistics.

<span id="page-8-5"></span>Soravit Changpinyo, Piyush Sharma, Nan Ding, and Radu Soricut. 2021. Conceptual 12m: Pushing webscale image-text pre-training to recognize long-tail visual concepts. In *CVPR*, pages 3558–3568. Computer Vision Foundation / IEEE.

<span id="page-8-3"></span>Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, et al. 2022. Palm: Scaling language modeling with pathways. *arXiv preprint arXiv:2204.02311*.

<span id="page-8-4"></span>Dimitrios Christofidellis, Giorgio Giannone, Jannis Born, Ole Winther, Teodoro Laino, and Matteo Manica. 2023. Unifying molecular and textual representations via multi-task language modelling. In *ICML*.

- <span id="page-9-24"></span>Wenliang Dai, Junnan Li, Dongxu Li, Anthony Meng Huat Tiong, Junqi Zhao, Weisheng Wang, Boyang Li, Pascale Fung, and Steven Hoi. 2023. Instructblip: Towards general-purpose vision-language models with instruction tuning. In *NeurIPS*.
- <span id="page-9-0"></span>Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. 2019. BERT: pre-training of deep bidirectional transformers for language understanding. In *NAACL-HLT*, pages 4171–4186. Association for Computational Linguistics.
- <span id="page-9-19"></span>Ning Ding, Yujia Qin, Guang Yang, Fuchao Wei, Zonghan Yang, Yusheng Su, Shengding Hu, Yulin Chen, Chi-Min Chan, Weize Chen, et al. 2022. Delta tuning: A comprehensive study of parameter efficient methods for pre-trained language models. *arXiv preprint arXiv:2203.06904*.
- <span id="page-9-4"></span>Carl Edwards, Tuan Manh Lai, Kevin Ros, Garrett Honke, Kyunghyun Cho, and Heng Ji. 2022. Translation between molecules and natural language. In *EMNLP*, pages 375–413. Association for Computational Linguistics.
- <span id="page-9-16"></span>Carl Edwards, ChengXiang Zhai, and Heng Ji. 2021. Text2mol: Cross-modal molecule retrieval with natural language queries. In *EMNLP (1)*, pages 595–607. Association for Computational Linguistics.
- <span id="page-9-15"></span>Henri A Favre and Warren H Powell. 2013. *Nomenclature of organic chemistry: IUPAC recommendations and preferred names 2013*. Royal Society of Chemistry.
- <span id="page-9-23"></span>Chaoyou Fu, Peixian Chen, Yunhang Shen, Yulei Qin, Mengdan Zhang, Xu Lin, Zhenyu Qiu, Wei Lin, Jinrui Yang, Xiawu Zheng, et al. 2023. Mme: A comprehensive evaluation benchmark for multimodal large language models. *arXiv preprint arXiv:2306.13394*.
- <span id="page-9-11"></span>Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. 2021. Measuring massive multitask language understanding. In *ICLR*. OpenReview.net.
- <span id="page-9-9"></span>Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. 2022. Lora: Low-rank adaptation of large language models. In *ICLR*. OpenReview.net.
- <span id="page-9-10"></span>Weihua Hu, Bowen Liu, Joseph Gomes, Marinka Zitnik, Percy Liang, Vijay Pande, and Jure Leskovec. 2020. Strategies for pre-training graph neural networks. In *ICLR*.
- <span id="page-9-12"></span>Qiao Jin, Bhuwan Dhingra, Zhengping Liu, William W. Cohen, and Xinghua Lu. 2019. Pubmedqa: A dataset for biomedical research question answering. In *EMNLP/IJCNLP (1)*, pages 2567–2577. Association for Computational Linguistics.
- <span id="page-9-5"></span>Nitish Shirish Keskar, Bryan McCann, Lav R Varshney, Caiming Xiong, and Richard Socher. 2019. Ctrl: A conditional transformer language model for controllable generation. *arXiv preprint arXiv:1909.05858*.

- <span id="page-9-22"></span>Sunghwan Kim, Jie Chen, Tiejun Cheng, Asta Gindulyte, Jia He, Siqian He, Qingliang Li, Benjamin A. Shoemaker, Paul A. Thiessen, Bo Yu, Leonid Zaslavsky, Jian Zhang, and Evan Bolton. 2021. Pubchem in 2021: new data content and improved web interfaces. *Nucleic Acids Res.*, 49(Database-Issue):D1388–D1395.
- <span id="page-9-17"></span>Thomas N Kipf and Max Welling. 2017. Semisupervised classification with graph convolutional networks. In *ICLR*.
- <span id="page-9-21"></span>Greg Landrum. 2013. Rdkit documentation. *Release*, 1(1-79):4.
- <span id="page-9-6"></span>Junnan Li, Dongxu Li, Silvio Savarese, and Steven C. H. Hoi. 2023. BLIP-2: bootstrapping language-image pre-training with frozen image encoders and large language models. *CoRR*, abs/2301.12597.
- <span id="page-9-8"></span>Xiang Lisa Li and Percy Liang. 2021. Prefix-tuning: Optimizing continuous prompts for generation. In *ACL/IJCNLP (1)*, pages 4582–4597. Association for Computational Linguistics.
- <span id="page-9-3"></span>Yangguang Li, Feng Liang, Lichen Zhao, Yufeng Cui, Wanli Ouyang, Jing Shao, Fengwei Yu, and Junjie Yan. 2022. Supervision exists everywhere: A data efficient contrastive language-image pre-training paradigm. In *ICLR*. OpenReview.net.
- <span id="page-9-14"></span>Chin-Yew Lin. 2004. Rouge: A package for automatic evaluation of summaries. In *Text summarization branches out*, pages 74–81.
- <span id="page-9-13"></span>Haokun Liu, Derek Tam, Mohammed Muqeeth, Jay Mohta, Tenghao Huang, Mohit Bansal, and Colin Raffel. 2022a. Few-shot parameter-efficient fine-tuning is better and cheaper than in-context learning. In *NeurIPS*.
- <span id="page-9-25"></span>Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. 2023. Visual instruction tuning. *arXiv preprint arXiv:2304.08485*.
- <span id="page-9-2"></span>Shengchao Liu, Weili Nie, Chengpeng Wang, Jiarui Lu, Zhuoran Qiao, Ling Liu, Jian Tang, Chaowei Xiao, and Anima Anandkumar. 2022b. Multi-modal molecule structure-text model for text-based retrieval and editing. *CoRR*, abs/2212.10789.
- <span id="page-9-18"></span>Ilya Loshchilov and Frank Hutter. 2019. Decoupled weight decay regularization. In *ICLR (Poster)*. Open-Review.net.
- <span id="page-9-20"></span>Sourab Mangrulkar, Sylvain Gugger, Lysandre Debut, Younes Belkada, and Sayak Paul. 2022. Peft: Stateof-the-art parameter-efficient fine-tuning methods. <https://github.com/huggingface/peft>.
- <span id="page-9-7"></span>Jack Merullo, Louis Castricato, Carsten Eickhoff, and Ellie Pavlick. 2023. Linearly mapping from image to text space. In *ICLR*.
- <span id="page-9-1"></span>OpenAI. 2023. GPT-4 technical report. *CoRR*, abs/2303.08774.

- <span id="page-10-14"></span>Kishore Papineni, Salim Roukos, Todd Ward, and Wei-Jing Zhu. 2002. Bleu: a method for automatic evaluation of machine translation. In *ACL*, pages 311–318. ACL.
- <span id="page-10-9"></span>Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. 2021. Learning transferable visual models from natural language supervision. In *ICML*, volume 139 of *Proceedings of Machine Learning Research*, pages 8748–8763. PMLR.
- <span id="page-10-10"></span>Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J. Liu. 2020. Exploring the limits of transfer learning with a unified text-to-text transformer. *J. Mach. Learn. Res.*, 21:140:1–140:67.
- <span id="page-10-15"></span>Yu Rong, Yatao Bian, Tingyang Xu, Weiyang Xie, Ying Wei, Wenbing Huang, and Junzhou Huang. 2020. Self-supervised graph transformer on largescale molecular data. In *NeurIPS*.
- <span id="page-10-18"></span>Philipp Seidl, Andreu Vall, Sepp Hochreiter, and Günter Klambauer. 2023. Enhancing activity prediction models in drug discovery with the ability to understand human language. *arXiv preprint arXiv:2303.03363*.
- <span id="page-10-11"></span>Teague Sterling and John J. Irwin. 2015. ZINC 15 ligand discovery for everyone. *J. Chem. Inf. Model.*, 55(11):2324–2337.
- <span id="page-10-7"></span>Bing Su, Dazhao Du, Zhao Yang, Yujie Zhou, Jiangmeng Li, Anyi Rao, Hao Sun, Zhiwu Lu, and Ji-Rong Wen. 2022. A molecular multimodal foundation model associating molecule graphs with natural language. *CoRR*, abs/2209.05481.
- <span id="page-10-1"></span>Ross Taylor, Marcin Kardas, Guillem Cucurull, Thomas Scialom, Anthony Hartshorn, Elvis Saravia, Andrew Poulton, Viktor Kerkez, and Robert Stojnic. 2022. Galactica: A large language model for science. *CoRR*, abs/2211.09085.
- <span id="page-10-2"></span>Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, Aurélien Rodriguez, Armand Joulin, Edouard Grave, and Guillaume Lample. 2023. Llama: Open and efficient foundation language models. *CoRR*, abs/2302.13971.
- <span id="page-10-20"></span>Maria Tsimpoukelli, Jacob Menick, Serkan Cabi, S. M. Ali Eslami, Oriol Vinyals, and Felix Hill. 2021. Multimodal few-shot learning with frozen language models. In *NeurIPS*, pages 200–212.
- <span id="page-10-13"></span>Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. In *NIPS*, pages 5998–6008.

- <span id="page-10-17"></span>Alain C Vaucher, Philippe Schwaller, Joppe Geluykens, Vishnu H Nair, Anna Iuliano, and Teodoro Laino. 2021. Inferring experimental procedures from textbased representations of chemical reactions. *Nature communications*, 12(1):2573.
- <span id="page-10-5"></span>David Weininger. 1988. Smiles, a chemical language and information system. 1. introduction to methodology and encoding rules. *J. Chem. Inf. Comput. Sci.*, 28(1):31–36.
- <span id="page-10-6"></span>Alexander Frank Wells. 2012. *Structural inorganic chemistry*. Oxford university press.
- <span id="page-10-16"></span>Zhenqin Wu, Bharath Ramsundar, Evan N Feinberg, Joseph Gomes, Caleb Geniesse, Aneesh S Pappu, Karl Leswing, and Vijay Pande. 2018. Moleculenet: a benchmark for molecular machine learning. *Chemical science*, 9(2):513–530.
- <span id="page-10-8"></span>Keyulu Xu, Weihua Hu, Jure Leskovec, and Stefanie Jegelka. 2019. How powerful are graph neural networks? In *ICLR*.
- <span id="page-10-19"></span>Lewei Yao, Runhui Huang, Lu Hou, Guansong Lu, Minzhe Niu, Hang Xu, Xiaodan Liang, Zhenguo Li, Xin Jiang, and Chunjing Xu. 2022. FILIP: finegrained interactive language-image pre-training. In *ICLR*. OpenReview.net.
- <span id="page-10-12"></span>Yuning You, Tianlong Chen, Yongduo Sui, Ting Chen, Zhangyang Wang, and Yang Shen. 2020. Graph contrastive learning with augmentations. In *NeurIPS*.
- <span id="page-10-4"></span>Zheni Zeng, Yuan Yao, Zhiyuan Liu, and Maosong Sun. 2022. A deep-learning system bridging molecule structure and biomedical text with comprehension comparable to human professionals. *Nature communications*, 13(1):862.
- <span id="page-10-3"></span>Susan Zhang, Stephen Roller, Naman Goyal, Mikel Artetxe, Moya Chen, Shuohui Chen, Christopher Dewan, Mona T. Diab, Xian Li, Xi Victoria Lin, Todor Mihaylov, Myle Ott, Sam Shleifer, Kurt Shuster, Daniel Simig, Punit Singh Koura, Anjali Sridhar, Tianlu Wang, and Luke Zettlemoyer. 2022. OPT: open pre-trained transformer language models. *CoRR*, abs/2205.01068.
- <span id="page-10-0"></span>Wayne Xin Zhao, Kun Zhou, Junyi Li, Tianyi Tang, Xiaolei Wang, Yupeng Hou, Yingqian Min, Beichen Zhang, Junjie Zhang, Zican Dong, Yifan Du, Chen Yang, Yushuo Chen, Zhipeng Chen, Jinhao Jiang, Ruiyang Ren, Yifan Li, Xinyu Tang, Zikang Liu, Peiyu Liu, Jian-Yun Nie, and Ji-Rong Wen. 2023. A survey of large language models. *CoRR*, abs/2303.18223.
- <span id="page-10-21"></span>Deyao Zhu, Jun Chen, Xiaoqian Shen, Xiang Li, and Mohamed Elhoseiny. 2023. Minigpt-4: Enhancing vision-language understanding with advanced large language models. *arXiv preprint arXiv:2304.10592*.

### <span id="page-11-1"></span>A Complete Related Works

We present the complete literature review. In addition to the molecule-related literature, as addressed in the main body of the paper, we also discuss MolCA's relation to vision-language pretraining.

Molecule Understanding via 1D Language Modeling. Due to the extensive biochemical literature in their training corpus, some open-domain LMs [\(Zhang et al.,](#page-10-3) [2022;](#page-10-3) [Touvron et al.,](#page-10-2) [2023;](#page-10-2) [Chowdhery et al.,](#page-8-3) [2022\)](#page-8-3) have obtained a high-level understanding of molecular and chemical concepts. This is demonstrated through their promising performances in text-related biochemical and medical question-answering benchmarks [\(Hendrycks et al.,](#page-9-11) [2021;](#page-9-11) [Jin et al.,](#page-9-12) [2019\)](#page-9-12). Among these LMs, Galactica [\(Taylor et al.,](#page-10-1) [2022\)](#page-10-1) shows competitive performances for using a corpus that is primarily composed of scientific literature. Focusing on the chemistry domain, KV-PLM [\(Zeng et al.,](#page-10-4) [2022\)](#page-10-4) models molecules by applying masked language modeling loss on 1D SMILES. [Vaucher et al.](#page-10-17) [\(2021\)](#page-10-17) propose to predict the chemistry experiment actions by reading chemical reaction equations. MolT5 [\(Ed](#page-9-4)[wards et al.,](#page-9-4) [2022\)](#page-9-4) presents several T5-based [\(Raf](#page-10-10)[fel et al.,](#page-10-10) [2020\)](#page-10-10) LMs for SMILES-to-text and textto-SMILES translations. Further, [Christofidellis](#page-8-4) [et al.](#page-8-4) [\(2023\)](#page-8-4) propose to fine-tune T5 for chemical reaction prediction and retrosynthesis tasks. MolCA is different from these methods that exclusively utilize 1D SMILES to represent molecules. Instead, MolCA aims to enable LMs to perceive molecules' 2D graph representations.

Molecule-Text Contrastive Learning. Driven by the demand of a molecule-text retrieval system, Text2Mol [\(Edwards et al.,](#page-9-16) [2021\)](#page-9-16) employs crossmodal contrastive learning to train a molecular graph encoder of GCNs [\(Kipf and Welling,](#page-9-17) [2017\)](#page-9-17) and a text encoder of Sci-BERT [\(Beltagy et al.,](#page-8-1) [2019\)](#page-8-1). Subsequent works [\(Su et al.,](#page-10-7) [2022;](#page-10-7) [Liu](#page-9-2) [et al.,](#page-9-2) [2022b;](#page-9-2) [Seidl et al.,](#page-10-18) [2023\)](#page-10-18) have proposed improvements, including the addition of inter-modal contrastive learning loss [\(Su et al.,](#page-10-7) [2022\)](#page-10-7) and applying the model for text-based molecule editing [\(Liu](#page-9-2) [et al.,](#page-9-2) [2022b\)](#page-9-2). However, cross-modal contrastive learning is unsuitable for open-ended conditional generation task [\(Alayrac et al.,](#page-8-0) [2022\)](#page-8-0), because of its focus on learning a similarity function. To resolve the problem, we propose MolCA to enable the LM's understanding of 2D molecular graphs, facilitating MolCA's capability of open-ended moleculeto-text generation.

Vision-Language Pretraining (VLP). Both VLP and Molecular Language Modeling aim to bridge the gap between text and another modality. Notably, VLP methods of CLIP [\(Radford et al.,](#page-10-9) [2021\)](#page-10-9) and others [\(Li et al.,](#page-9-3) [2022;](#page-9-3) [Yao et al.,](#page-10-19) [2022\)](#page-10-19) use contrastive learning to connect a visual encoder and a text encoder. These methods can be applied for tasks like image-text retrieval and zero-shot image classification. Recently, a series of VLP works [\(Tsimpoukelli et al.,](#page-10-20) [2021;](#page-10-20) [Merullo et al.,](#page-9-7) [2023;](#page-9-7) [Li et al.,](#page-9-6) [2023;](#page-9-6) [Alayrac et al.,](#page-8-0) [2022\)](#page-8-0) show that visual features can be aligned to the text space of LMs. This cross-modal alignment allows LMs to utilize their language generation and few-shot learning abilities for multi-modal tasks. MolCA draws inspiration from these findings. To the best of our knowledge, we are the first to align 2D molecular graphs to the text space of LMs. Furthermore, we incorporate a uni-modal adapter to improve the adaptation efficiency on downstream tasks.

### <span id="page-11-0"></span>B Experimental Settings

Pretrain Settings. MolCA's pretrain stage 1 has 50 epochs and pretrain stage 2 has 10 epochs. Q-Former has 8 query tokens (N<sup>q</sup> = 8). Our optimizer's configuration follows [\(Li et al.,](#page-9-6) [2023\)](#page-9-6). We use the AdamW optimizer [\(Loshchilov and Hut](#page-9-18)[ter,](#page-9-18) [2019\)](#page-9-18) with a weight-decay of 0.05. The learning rate is scheduled by a combination of linear warmup and cosine decay. The peak learning rate is 1e-4 and the warmup has 1000 steps.

Molecule Captioning. MolCA is fine-tuned for 100 epochs using the same configuration of optimizer and learning rate scheduler. LoRA is implemented using the OpenDelta library [\(Ding](#page-9-19) [et al.,](#page-9-19) [2022\)](#page-9-19) and the PEFT library [\(Mangrulkar](#page-9-20) [et al.,](#page-9-20) [2022\)](#page-9-20). For the PubChem324k dataset, we set LoRA's rank r to 8 and apply LoRA to Galactica's modules of [q\_proj, v\_proj]. This configuration yields a LoRA adapter with 2M parameters, which constitutes 0.12% of the parameters in the Galactica1.3B. For the CheBI-20 dataset, we set LoRA's rank r to 16 and apply LoRA to Galactica's modules of [q\_proj, v\_proj, out\_proj, fc1, fc2]. This configuration yields a LoRA adapter with 12M parameters, which constitutes 0.94% of the parameters in the Galactica1.3B.

IUPAC Name Prediction. We collect IUPAC names for molecules in the train/valid/test sets of PubChem324k using the PubChemPy library[2](#page-11-2) . The

<span id="page-11-2"></span><sup>2</sup> <https://github.com/mcs07/PubChemPy>

<span id="page-12-0"></span>

| Subset   | Size   | Usage                 | Avg mol len | Avg text len | Min text len | Max text len |
|----------|--------|-----------------------|-------------|--------------|--------------|--------------|
| Pretrain | 298083 | Pretrain stage 1 & 2  | 35          | 16           | 1            | 1305         |
| Train    | 12000  | Downstream fine-tune  | 32          | 60           | 20           | 937          |
| Valid    | 1000   | Downstream validation | 32          | 61           | 20           | 1197         |
| Test     | 2000   | Downstream test       | 31          | 60           | 20           | 879          |

Table 6: Statistics of the PubChem324k dataset.

<span id="page-12-1"></span>

|               |      | Retrieval in batch |      |         | Retrieval in test set |         |         |      |
|---------------|------|--------------------|------|---------|-----------------------|---------|---------|------|
|               |      | M2T (%)            |      | T2M (%) |                       | M2T (%) | T2M (%) |      |
| Model         | Acc  | R@20               | Acc  | R@20    | Acc                   | R@20    | Acc     | R@20 |
| 1D SMILES     |      |                    |      |         |                       |         |         |      |
| Sci-BERT      | 83.2 | 97.6               | 82.4 | 97.2    | 39.7                  | 85.8    | 37.5    | 85.2 |
| KV-PLM        | 83.2 | 97.8               | 82.7 | 97.5    | 38.8                  | 86.0    | 37.7    | 85.5 |
| 2D Graph      |      |                    |      |         |                       |         |         |      |
| MoMu-S*       | 42.3 | 90.1               | 43.7 | 90.1    | 11.5                  | 41.2    | 12.6    | 43.6 |
| MoMu-K*       | 43.3 | 90.4               | 45.8 | 89.0    | 11.3                  | 41.0    | 12.4    | 39.9 |
| MoMu-S        | 83.5 | 98.5               | 83.0 | 98.7    | 40.9                  | 86.2    | 40.8    | 86.1 |
| MoMu-K        | 83.8 | 98.7               | 83.5 | 98.6    | 41.8                  | 87.5    | 41.6    | 87.8 |
| MoleculeSTM   | 85.9 | 98.2               | 85.6 | 98.4    | 45.8                  | 88.4    | 44.3    | 90.3 |
| MolCA w/o MTM | 85.5 | 98.3               | 83.8 | 98.2    | 58.3                  | 92.3    | 56.0    | 90.6 |
| MolCA         | 89.9 | 99.7               | 88.8 | 99.3    | 66.6                  | 94.6    | 66.0    | 93.5 |

#### (a) Molcule-text retrieval performances in the PubChem324k dataset.

|               | Retrieval in batch<br>M2T (%)<br>T2M (%) |      |      | Retrieval in test set<br>M2T (%) |      |      | T2M (%) |      |
|---------------|------------------------------------------|------|------|----------------------------------|------|------|---------|------|
| Model         | Acc                                      | R@20 | Acc  | R@20                             | Acc  | R@20 | Acc     | R@20 |
| 1D SMILES     |                                          |      |      |                                  |      |      |         |      |
| Sci-BERT†     | 62.6                                     |      | 61.8 |                                  |      | 60.7 |         | 60.8 |
| KV-PLM†       | 77.9                                     |      | 65.0 |                                  |      | 75.9 |         | 64.3 |
| 2D Graph      |                                          |      |      |                                  |      |      |         |      |
| MoMu-S†       | 80.6                                     |      | 77.0 |                                  |      | 79.1 |         | 75.5 |
| MoMu-K†       | 81.1                                     |      | 80.2 |                                  |      | 80.2 |         | 79.0 |
| MoleculeSTM   | 81.4                                     | 98.5 | 78.9 | 97.5                             | 39.5 | 80.4 | 35.8    | 77.0 |
| MolCA w/o MTM | 80.9                                     | 98.1 | 77.9 | 97.5                             | 37.7 | 80.6 | 35.3    | 76.5 |
| MolCA         | 86.4                                     | 99.8 | 84.8 | 98.5                             | 48.1 | 85.6 | 46.0    | 82.3 |

(b) Molecule-text retrieval performances in the PCDes dataset.

|               | Retrieval in batch |         |         | Retrieval in test set |         |      |         |      |
|---------------|--------------------|---------|---------|-----------------------|---------|------|---------|------|
|               |                    | M2T (%) | T2M (%) |                       | M2T (%) |      | T2M (%) |      |
| Model         | Acc                | R@20    | Acc     | R@20                  | Acc     | R@20 | Acc     | R@20 |
| 1D SMILES     |                    |         |         |                       |         |      |         |      |
| Sci-BERT†     | 1.4                |         | 1.6     |                       |         | 0.3  |         | 0.3  |
| KV-PLM†       | 1.5                |         | 1.3     |                       |         | 0.5  |         | 0.3  |
| 2D Graph      |                    |         |         |                       |         |      |         |      |
| MoMu-S†       | 45.7               |         | 40.0    |                       |         | 43.3 |         | 43.4 |
| MoMu-K†       | 46.2               |         | 38.5    |                       |         | 43.7 |         | 43.5 |
| MoleculeSTM*  | 67.6               | 96.2    | 64.1    | 96.3                  | 24.0    | 70.5 | 23.7    | 66.9 |
| MolCA w/o MTM | 65.0               | 95.9    | 63.3    | 95.9                  | 22.5    | 68.5 | 21.1    | 64.8 |
| MolCA         | 73.4               | 98.5    | 72.8    | 97.5                  | 30.6    | 76.8 | 29.8    | 73.3 |

<sup>(</sup>c) Molecule-text retrieval performances in the MoMu dataset.

Table 7: Complete molecule-text retrieval performances on the datasets of PubChem324k, PCDes and MoMu. \* denotes performance evaluated on the baseline's released checkpoint. † denotes result borrowed from [\(Su et al.,](#page-10-7) [2022\)](#page-10-7). Other models are trained on PubChem324k's pretrain subset.

experiment uses the same hyperparameters as the molecule captioning experiment. We append a text prompt "The molecule's IUPAC name is" after the molecule representations as the task description (*cf.*

<span id="page-13-1"></span>

| Model            | Pretrain Stage 1 | Pretrain Stage 2 | BLEU-2 | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR |
|------------------|------------------|------------------|--------|--------|---------|---------|---------|--------|
| MolCA, Galac1.3B | ✗                | ✗                | 35.8   | 27.6   | 47.4    | 33.0    | 42.1    | 42.2   |
| MolCA, Galac1.3B | ✓                | ✗                | 36.7   | 28.3   | 48.6    | 34.1    | 43.3    | 43.5   |
| MolCA, Galac1.3B | ✓                | ✓                | 38.7   | 30.3   | 50.2    | 35.9    | 44.5    | 45.6   |

Table 8: Ablating MolCA's two pretrain stages by the task of molecule captioning in the PubChem324k dataset.

<span id="page-13-2"></span>

| Cross-Modal Projector | Representation Type               | BLEU-2       | BLEU-4       | ROUGE-1      | ROUGE-2      | ROUGE-L      | METEOR       |
|-----------------------|-----------------------------------|--------------|--------------|--------------|--------------|--------------|--------------|
| -<br>Linear           | 1D SMILES<br>1D SMILES + 2D Graph | 33.7<br>35.2 | 26.0<br>28.1 | 45.4<br>48.2 | 31.6<br>33.0 | 40.7<br>42.1 | 40.3<br>43.5 |
| Q-Former              | 1D SMILES + 2D Graph              | 39.8         | 31.7         | 51.7         | 37.3         | 46.2         | 46.8         |

Table 9: Comparing different cross-modal projectors for molecule captioning on the PubChem324k dataset. All the compared methods apply LoRA fine-tuning on Galactica1.3B.

<span id="page-13-3"></span>

| Molecule | Ground truth                                                                                                                               | MolCA                                                                                                                                                       | Molecule | Ground truth                            | MolCA                                             |
|----------|--------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|----------|-----------------------------------------|---------------------------------------------------|
|          | The molecule is an amino disaccharide consisting of<br>alpha-() joined in sequence by a (1->4) glycosidic                                  | The molecule is a disaccharide that consists of<br>2-O-() residues joined in sequence by a (1-                                                              |          | (2S)-2,4-diamino-4-<br>oxobutanoic acid | (2S)-2,4-diamino-4-oxo<br>butanoic acid           |
|          | bond. It is a disaccharide derivative, an<br>oligosaccharide sulfate, a member of sulfamic acids,<br>a monocarboxylic acid ()              | >4) glycosidic bond. It is a disaccharide, an<br>amino disaccharide, and a member of sulfamic<br>acids.                                                     |          | 2-chloro-5,6-diox<br>opyridin-3-olate   | 4-chloro-2,5-dioxo-cycl<br>ohexa-2,5-dien-1-olate |
|          | The molecule is a long-chain fatty acid that is<br>behenic acid substituted at position 2 by a hydroxy                                     | The molecule is a 2-hydroxy fatty acid that is<br>hexacosanoic acid substituted at position 2 by a                                                          |          | thiomorpholine-3-<br>carboxylic acid    | 1,3-thiazolidine-4-<br>carboxylic acid            |
|          | group. It is a 2-hydroxy fatty acid. It is functionally<br>related to a docosanoic acid. It is a conjugate acid of<br>a 2-hydroxybehenate. | hydroxy group. It is a long-chain fatty acid. It is<br>functionally related to an hexacosanoic acid. It is<br>a conjugate acid of a 2-hydroxyhexacosanoate. |          | 2-(3,4-dichlorophe<br>noxy)acetic acid  | 2-(2,4-dichloropheno<br>xy)acetic acid            |

(a) Samples of molecule captioning.

(b) Samples of IUPAC name prediction.

Figure 7: Examples of MolCA's molecule-to-text generation results. We highlight text snippets in blue that correctly describe the molecule structures in the predicted texts. To save space, some parts of texts are replaced by (...).

Figure [5\)](#page-4-1).

Molecule-Text Retrieval. We use MolCA's checkpoint from pretrain stage 1 for retrieval without fine-tuning on any other datasets. This is similar to the setting of zero-shot retrieval in [\(Su et al.,](#page-10-7) [2022;](#page-10-7) [Liu et al.,](#page-9-2) [2022b\)](#page-9-2).

Molecule Property Prediction. Following [\(Hu](#page-9-10) [et al.,](#page-9-10) [2020\)](#page-9-10), we fine-tune the models for 100 epochs and report the test performance selected by the valid set. For molecule classification, we attach a linear classifier after the mean pooling of the LM's hidden states of the last layer. We use the AdamW optimizer with a constant learning rate of 1e-4 and weight decay of 0.05. This experiment uses the same LoRA configuration as the molecule captioning experiment in the Pub-Chem324k dataset.

Counting Functional Groups (FGs). We use the molecules in PubChem324k's train set for finetuning and use the molecules in the valid set for evaluation. Following [\(Rong et al.,](#page-10-15) [2020\)](#page-10-15), we use RDkit [\(Landrum,](#page-9-21) [2013\)](#page-9-21) to obtain the ground truth counts of FGs in every molecule. For each FG type, we employ a separate linear classifier to regress its numbers. Our model is trained using the Mean Square Error (MSE) loss function. Other settings, including optimizer and LoRA, are the same as the Molecule Property Prediction experiment.

Galactica. Following the instructions in [\(Tay](#page-10-1)[lor et al.,](#page-10-1) [2022\)](#page-10-1), we wrap SMILES sequences with special tokens of [START\_I\_SMILES] and [END\_I\_SMILES] before feeding them into Galactica.

PubChem324k Dataset. Our dataset collection process follows the procedures described in [\(Liu](#page-9-2) [et al.,](#page-9-2) [2022b\)](#page-9-2). The resulting dataset is larger due to the frequent updates made to the PubChem database [\(Kim et al.,](#page-9-22) [2021\)](#page-9-22). For each molecule in this website, we use the "description" field in its webpage as the corresponding text description. To avoid information leakage, we replace any common name or IUPAC name of the molecule at the beginning of texts with a text template (*i.e.,* "The molecule"). Detailed statistics of PubChem324k are presented in Table [6.](#page-12-0)

### <span id="page-13-0"></span>C More Experimental Results

Molecule-Text Retrieval. Here we present MolCA's complete molecule-text retrieval performance on the PubChem324k, PCDes, and MoMu datasets. Following [\(Su et al.,](#page-10-7) [2022\)](#page-10-7), we report the performance of retrieval in a batch of 64 random

<span id="page-14-0"></span>

| Sample 1             | SMILES:<br>C([C@@H]1[C@H]([C@@H]([C@H](C(O1)O)NS(=O)(=O)O)O)O[C@H]2<br>[C@@H]([C@H](C(=C(O2)C(=O)O)O)O)O)OS(=O)(=O)O                                                                                                                                        |
|----------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Ground truth         | The molecule is an amino disaccharide consisting of alpha-() joined in sequence by a (1->4)<br>glycosidic bond. It is a disaccharide derivative, an oligosaccharide sulfate, a member of sulfamic<br>acids, a monocarboxylic acid ()                        |
| 1D SMILES            | The molecule is a disaccharide sulfate consisting of 2-acetamido-() joined in sequence by a<br>(1->4) glycosidic bond. It is functionally related to a N-acetyl-D-glucosamine and a N-acetyl-D<br>galactosamine.                                            |
| 1D SMILES + 2D Graph | The molecule is a disaccharide that consists of 2-O-() residues joined in sequence by a (1->4)<br>glycosidic bond. It is a disaccharide, an amino disaccharide, and a member of sulfamic acids.                                                             |
| Sample 2             | SMILES: CCCCCCCCCCCCCCCCCCCCC(C(=O)O)O                                                                                                                                                                                                                      |
| Ground truth         | The molecule is a long-chain fatty acid that is behenic acid substituted at position 2 by a hydroxy<br>group. It is a 2-hydroxy fatty acid. It is functionally related to a docosanoic acid. It is a conjugate<br>acid of a 2-hydroxybehenate.              |
| 1D SMILES            | The molecule is a 2-hydroxy fatty acid that is the 2-hydroxy derivative of tetracosanoic acid. It is<br>functionally related to a tetracosanoic acid. It is a conjugate acid of a 2-hydroxytetracosanoate.                                                  |
| 1D SMILES + 2D Graph | The molecule is a 2-hydroxy fatty acid that is hexacosanoic acid substituted at position 2 by a<br>hydroxy group. It is a long-chain fatty acid. It is functionally related to an hexacosanoic acid. It<br>is a conjugate acid of a 2-hydroxyhexacosanoate. |

Table 10: Molecule captioning samples of MolCA (*i.e.,* 1D SMILES + 2D Graph) and its variant of using only 1D SMILES. We highlight text snippets in blue that correctly describe the molecule structures in the predicted texts. To save space, some parts of texts are replaced by (...).

samples and the performance of retrieval in the entire test set. As shown in Table [7,](#page-12-1) our conclusions align with those from Section [4.4:](#page-5-1) 1) MolCA consistently outperforms the baselines for moleculetext retrieval; 2) applying the MTM module for re-ranking is crucial for MolCA's molecule-text retrieval performances.

Ablating the Pretrain Stages. We conduct ablation studies on MolCA's two pretrain stages. As shown in Table [8,](#page-13-1) both the two pretrain stages have significant contributions to MolCA's molecule captioning performances.

Ablating the Cross-Modal Projector. We compare the performances of our selected cross-modal projector Q-Former and a linear cross-modal projector. For the linear cross-modal projector, we feed the node representations from the graph encoder to the base LM after the linear projector layer. We tune the weights of the graph encoder, linear projector, and the base LM's LoRA adapter. The experimental setting and hyperparameters are the same as those of MolCA. Table [9](#page-13-2) shows the results. We can observe that: 1) Linear cross-modal projector underperforms Q-Former. We conjecture that a linear layer is suboptimal to bridge the modality gap between 2D molecules and 1D texts. This aligns with findings in the MME benchmark [\(Fu](#page-9-23) [et al.,](#page-9-23) [2023\)](#page-9-23), where Q-Former-based methods (*e.g.,* BLIP-2, InstructBLIP [\(Dai et al.,](#page-9-24) [2023\)](#page-9-24), MiniGPT-

4 [\(Zhu et al.,](#page-10-21) [2023\)](#page-10-21)) outperform linear cross-modal projector based method (*e.g.,* LLaVA [\(Liu et al.,](#page-9-25) [2023\)](#page-9-25)). 2) Linear cross-modal projector slightly outperforms the SMILES-only baseline. We attribute this improvement to the usage of 2D molecular graphs, but the gains are limited because the linear projector is less effective.

MolCA's Generation Results. Figure [7](#page-13-3) shows MolCA's molecule-to-text generation results. The two samples of molecule captioning is also presented in Table [10.](#page-14-0) Specifically, we compare MolCA (*i.e.,* 1D SMILES + 2D Graph) and its variant that is pretrained and fine-tuned using only 1D SMILES. We can observe that using both 1D SMILES and 2D graph leads to more accurate descriptions of molecule structures.

Computational Cost. We present the real-world training time of MolCA's three training stages in Table [11.](#page-15-0) All experiments are conducted on two NVIDIA A100 40 GB GPUs. Notably, we observe that the fine-tuning stage is affordable in terms of computational resources.

<span id="page-15-0"></span>

| Stage            | Base LM            | Dataset                     | Epochs | Time  |
|------------------|--------------------|-----------------------------|--------|-------|
| Pretrain stage 1 | -                  | PubChem324k pretrain subset | 50     | 18.0h |
| Pretrain stage 2 | Galac1.3B, freeze  | PubChem324k pretrain subset | 10     | 9.0h  |
| Pretrain stage 2 | Galac125M, freeze  | PubChem324k pretrain subset | 10     | 3.0h  |
| Fine-tune stage  | Galac1.3B, LoRA ft | PubChem324k train subset    | 100    | 6.0h  |
| Fine-tune stage  | Galac125M, full ft | PubChem324k train subset    | 100    | 1.5h  |

Table 11: Compuational cost for MolCA's three stages.