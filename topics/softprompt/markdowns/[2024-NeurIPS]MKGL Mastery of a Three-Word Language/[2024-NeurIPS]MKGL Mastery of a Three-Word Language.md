# MKGL: Mastery of a Three-Word Language

Lingbing Guo1,<sup>2</sup> , Zhongpu Bo<sup>3</sup> , Zhuo Chen1,<sup>2</sup> , Yichi Zhang1,<sup>2</sup> , Jiaoyan Chen<sup>4</sup> , Yarong Lan1,<sup>2</sup> , Mengshu Sun<sup>3</sup> , Zhiqiang Zhang<sup>3</sup> , Yangyifei Luo<sup>5</sup> , Qian Li<sup>6</sup> , Qiang Zhang1,<sup>2</sup> , Wen Zhang7,2<sup>∗</sup> and Huajun Chen1,2<sup>∗</sup>

<sup>1</sup>College of Computer Science and Technology, Zhejiang University <sup>2</sup>Zhejiang University - Ant Group Joint Laboratory of Knowledge Graph <sup>3</sup>Ant Group

Department of Computer Science, The University of Manchester School of Computer Science and Engineering, Beihang University School of Computer Science, Beijing University of Posts and Telecommunications School of Software Technology, Zhejiang University

# Abstract

Large language models (LLMs) have significantly advanced performance across a spectrum of natural language processing (NLP) tasks. Yet, their application to knowledge graphs (KGs), which describe facts in the form of triplets and allow minimal hallucinations, remains an underexplored frontier. In this paper, we investigate the integration of LLMs with KGs by introducing a specialized KG Language (KGL), where a sentence precisely consists of an entity noun, a relation verb, and ends with another entity noun. Despite KGL's unfamiliar vocabulary to the LLM, we facilitate its learning through a tailored dictionary and illustrative sentences, and enhance context understanding via real-time KG context retrieval and KGL token embedding augmentation. Our results reveal that LLMs can achieve fluency in KGL, drastically reducing errors compared to conventional KG embedding methods on KG completion. Furthermore, our enhanced LLM shows exceptional competence in generating accurate three-word sentences from an initial entity and interpreting new unseen terms out of KGs.

# 1 Introduction

Knowledge graphs (KGs) are important resources for many data-driven applications, offering structured repositories of factual information that empower a variety of intelligent tasks [\[1,](#page-9-0) [2\]](#page-9-1). Yet, the strides made through the rapid advancement of large language models (LLMs) have challenged the conventional reliance on KGs. Nonetheless, LLMs are often critiqued for their susceptibility to generating factually incorrect or nonsensical outputs–a phenomenon known as the "hallucination problem" [\[3,](#page-9-2) [4\]](#page-9-3). Many recent studies propose to resort KGs to mitigate this problem [\[5](#page-9-4)[–8\]](#page-9-5).

In this paper, we investigate the capacity of LLMs to assimilate and generate knowledge graph facts proficiently. For example, the natural language sentence, "Wendee Lee is an actor in Mighty Morphin Power Rangers," translates into a KG triplet format as *(Wendee Lee, actor of, Mighty Morphin Power Rangers)*. It is worth noting that, English names such as *Wendee Lee* and *Mighty Morphin Power Rangers*, while can serve as identifiers for entities, are perceived as atomic elements within the KG framework. They are indivisible and distinct from their constituent words or characters.

When the LLMs interpret these text identifiers as mere sequences of tokens, they risk producing output that misrepresents entities or relations, therefore compromising the integrity of KG-based tasks. Consequently, existing research that integrates LLMs with KGs tends to limit its scope to relatively straightforward tasks. Examples of these limitations include validating the correctness of

<sup>∗</sup>Correspondence to: {zhang.wen, huajunsir}@zju.edu.cn

<span id="page-1-0"></span>Figure 1: A workflow of MKGL (from bottom to top). The instruction to the LLM includes a dictionary exemplifying the entity e<sup>i</sup> and relation rk. The task is to construct new KG sentences initialized with eirk. The tokenizer first tokenizes the input text, where the entities and relations are represented as special tokens out of the original vocabulary. (a) To process these special tokens, MKGL collects the embeddings of their constituting text tokens; (b) Then, a retriever performs a 4-step process to aggregate textual and relational information into KGL token embeddings. The first and the last steps are LoRA-like down-scaling and up-scaling operations [\[12\]](#page-10-0); (c) The output is assigned as the embeddings of these special KGL tokens; (d) Similar to the context retriever, we design a score retriever to retriever the score information. (f) The output is in a form of probability distribution among candidate entities.

fully-formed triplets [\[9\]](#page-9-6), or picking an appropriate entity from a limited set of options [\[10\]](#page-9-7). Given the sheer volume of entities in a KG, such narrow applications fall short in addressing more complicated tasks like KG completion, wherein a model predicts missing components of a provided incomplete triplet, e.g., identifying the unknown tail entities in *(Wendee Lee, actor of, ?)* against thousands of candidates. While these methods may lean on pretrained KG embedding models to narrow down possible candidates, the process remains inefficient.

To transcend the limitations on predictive scope, we propose a novel approach, named *MKGL*, to instruct an LLM in the lexicon of the unique *KG language (KGL)*. KGL sentences are strictly threeword sentences, starting with an entity noun, followed by a relation verb, and ending with another entity noun. The vocabulary of KGL does not immediately resonate with the machines. A common triplet like *(Wendee Lee, actor of, Mighty Morphin Power Rangers)* is encoded abstractly as eirke<sup>j</sup> , with e<sup>i</sup> , e<sup>j</sup> symbolizing the entity nouns and r<sup>j</sup> denoting the relation verb. For an LLM such as Llama-2 [\[11\]](#page-10-1), these symbols are entirely alien, absent from its pretraining corpus. Our investigation thus centers on how an LLM can navigate and master this specialized, atomic language of KGs.

As illustrated in Figure [1,](#page-1-0) to bridge this comprehension gap, we introduce an English-KGL dictionary, and the LLM is supposed to assemble new KG sentences using the provided linguistic building blocks. The basic elements of KGL, while different from our natural language, are familiar to the LLM as they are constructed from the pretrained token embeddings. We leverage a context retriever to retrieve the text information and relational information of a KGL token, which transforms the sequential token embeddings of its name into an embedding vector. Subsequently, we update the LLM token embedding layer with new KGL token embeddings. In the scoring layer, we also employ a KG score retriever to supplement the LLM with extra KG relational information for prediction.

Instructing an LLM in KGL offers three main advantages over prompt-based methods [\[10,](#page-9-7) [13\]](#page-10-2) or conventional KG embedding methods [\[14,](#page-10-3) [15\]](#page-10-4): (1) Broadened applicability. KGL tokens originate from textual tokens of an LLM, thus our method does not mandate that all entities be observed during training. (2) End-to-end framework. Unlike recent LLM-based methods that necessitate pre-sorted results from conventional KG embedding methods, our approach can rapidly rank all candidate entities at one-step. (3) High efficiency. The representations of KG tokens are derived from pretrained token embeddings rather than learned from scratch. The proposed KGL context and score retrievers also leverage a LoRA-like adaption. Using Llama-2-7b [\[11\]](#page-10-1) as the base LLM, the number of training parameters is less than 0.3%.

However, instructing an LLM in KGL also has its limitations, as it demands more computational resources compared with conventional methods. For instance, fine-tuning MKGL (Llama-2-7b) on the FB15k-237 dataset [\[16\]](#page-10-5) to outperform most conventional methods requires only 1 epoch. Nevertheless, with 8 A100 GPUs, it still takes half an hour, which is comparable to training a TransE model from scratch with a single GPU.

## 2 Related Works

We category the related works into two groups:

Knowledge Graph Completion KG completion can be regarded as a classification problem like many NLP tasks [\[17–](#page-10-6)[21\]](#page-10-7), such as node classification and semantic role labeling. However, its label space is significantly larger than most NLP tasks. For example, the WN18RR [\[22\]](#page-10-8) dataset contains over 40,000 different entities, making it impractical to simply feed them all as possible results and let the LLM select one as output. Most conventional KG completion methods are embedding-based methods, including the triplet-based methods [\[23–](#page-10-9)[27\]](#page-10-10), e.g, TransE [\[23\]](#page-10-9), ComplEx [\[25\]](#page-10-11), RotatE [\[26\]](#page-10-12); the GNN-based methods [\[15,](#page-10-4) [28](#page-10-13)[–32\]](#page-11-0), e.g., DAN [\[15\]](#page-10-4), CompGCN [\[28\]](#page-10-13), CoKE [\[29\]](#page-11-1); and other neuralbased methods [\[22,](#page-10-8) [33](#page-11-2)[–35\]](#page-11-3), e.g., ConvE [\[22\]](#page-10-8) and RSN [\[34\]](#page-11-4). Despite differences in their neural methods and input forms, all these methods focus on relational information and are not good at utilizing other types of information such as textual attributes.

Pretrained Language Models for Knowledge Graphs Leveraging Pretrained language models for KG completion has been explored for many years [\[36\]](#page-11-5). Some works treat BERT as a GNN model to encode graph features [\[30,](#page-11-6) [37\]](#page-11-7), while others consider the textual information of KGs and use pretrained BERT to encode the textual labels of entities and relations [\[14,](#page-10-3) [38–](#page-11-8)[40\]](#page-11-9). The resulting outputs are regarded as the entity and relation embeddings or their concatenations.

With the rapid advancements in leveraging LLMs for KG completion, recent works have begun designing prompts or instructions to guide LLMs in this task. Initially, the results were not promising [\[41\]](#page-11-10), as it appeared that even state-of-the-art LLMs without context information could not outperform basic KG embedding models like TransE. However, subsequent works such as KGLlama [\[42\]](#page-11-11) and KoPA [\[13\]](#page-10-2) discovered that LLMs might perform better in triplet classification, i.e., estimating the correctness of a given triplet.

More recently, KICGPT [\[10\]](#page-9-7) has proposed leveraging in-context learning [\[43,](#page-11-12) [44\]](#page-11-13) to provide explicit instructions and guide the behavior of LLMs. This involves a triplet-based KG embedding model to generate the initial rankings of the top-k entities, followed by a multi-round interaction with the LLM, providing textual information and triplet demonstrations for the query entity and relation. The LLM should then re-rank the initial list. KICGPT has achieved state-of-the-art results on KG completion tasks. However, its performance not only depends on the LLM and the instructions but also on the pretrained KG embedding model. Additionally, KICGPT cannot be deployed offline due to the demand of commercial LLMs [\[45\]](#page-11-14). It also cannot provide embeddings for downstream tasks.

In contrast, the proposed MKGL has an embedding module based on the LLM token embeddings and KG relational information, which overcomes the weaknesses of existing KG embedding methods that cannot provide embeddings for unseen entities. The context information is implicitly encoded into the KGL token embeddings and efficiently captured by the LLM during fine-tuning.

### 3 Mastery of KG Language

In this section, we discuss the details of MKGL. We first introduce the general architecture of an LLM and how to convert a KG triplet into a fine-tuning instruction. Then, we present the details of constructing KGL token embeddings and scores. Finally, we illustrate how to train an MKGL and analyze its complexity.

#### 3.1 Preliminaries

We start by a brief introduction to KGs and LLMs.

Knowledge Graph and Knowledge Graph Language Knowledge graphs are conceptualized as directed, multi-relational graphs. We describe a knowledge graph by G = (T , E, R), where T , E, R are the sets of triplets, entities, and relations, respectively. KG language (KGL) is construed as a rigorously defined three-word construct, mirroring the structure of a simple sentence. Specifically, a KGL sentence eirke<sup>j</sup> invariably commences with an entity noun e<sup>i</sup> ∈ E, proceeds with a relation verb r<sup>k</sup> ∈ R, and culminates with another entity noun e<sup>j</sup> ∈ E. Analogous to the syntactic conventions in Chinese, KGL sentences eschew the use of spaces or commas to demarcate KGL terms.

Knowledge Graph Completion KG completion is one of the most important tasks in the KG area. The target of KG completion is to predict the head entity e<sup>i</sup> given the relation and tail entity (?, r<sup>j</sup> , ek), or predict the tail entity e<sup>k</sup> given (e<sup>i</sup> , r<sup>j</sup> , ?). In the scenario of KGL, this task is equivalent to completing the KG sentence ?r<sup>j</sup> e<sup>k</sup> or ekr<sup>j</sup> ?.

The inductive KG completion focus on completing an unobserved KG Gind = (Tind, Eind, Rind). Specifically, the relation set Rind is identical to the original set R, but the inductive entity set Eind shares no elements with E, i.e., Eind ∩ E = ∅. The triplet set Tind is further split into the fact set Tind-fact and test set Tind-test. We train a model on the original triplet set T and use the fact set Tind-fact as context to evaluate it on the test set Tind-test.

Large Language Models As depicted on the left side of Figure [1,](#page-1-0) the architecture of a typical LLM can be divided into four main components:

- Tokenizer, which breaks down the input sequence of words w0, w1, ..., w<sup>m</sup> into tokens t0, t1, ..., tn;
- Token embedding, which maps the input tokens t0, t1, ..., t<sup>n</sup> to a sequence of low-dimensional vectors t0, t1, ..., tn;
- Transformer M, the core of the LLM, which consists of multiple attention-based blocks that process the input token embeddings into hidden states:

$$\mathbf{h}_0, \mathbf{h}_1, ..., \mathbf{h}_n = \mathcal{M}(\mathbf{t}_0, \mathbf{t}_1, ..., \mathbf{t}_n);$$
 (1)

• Score layer, which features a weight matrix S ∈ R <sup>N</sup>×<sup>d</sup> with an identical shape to the token embedding matrix T ∈ R N×d , where N, d denote the vocabulary size and hidden size, respectively. The score layer projects the output of Transformer at the n-th step to a probability distribution pn+1 for predicting the next token tn+1:

<span id="page-3-1"></span>
$$\mathbf{p}_{n+1} = \mathbf{h}_n \mathbf{S},\tag{2}$$

#### 3.2 Instruct an LLM in KG Language

Recent studies reveal that LLMs harbor the potential to acquire unfamiliar natural languages [\[46,](#page-11-15) [47\]](#page-12-0). Given this premise, it is of particular interest to investigate how LLMs might interpret and operate within our KGL. We first design a prototype instructional text for this purpose. For a given triplet *(Wendee Lee, actor of, Mighty Morphin Power Rangers)*, suppose that the task is to predict the tail entity *Mighty Morphin Power Rangers*, the instructional text is formatted as follows:

<span id="page-3-0"></span>Instruction 3.1. *Supposed that you are a linguist versed in an esoteric three-word knowledge graph language. Given the following dictionary comprising two words from this language, please kindly*

| Word                           | Type          | Translation | Example                                                                                             |
|--------------------------------|---------------|-------------|-----------------------------------------------------------------------------------------------------|
| <kgl: lee="" wendee=""></kgl:> | entity noun   | Wendee Lee  | <kgl: lee="" wendee=""><kgl: profession=""><kgl: actor=""></kgl:></kgl:></kgl:>                     |
| <kgl: actor="" of=""></kgl:>   | relation verb | actor of    | <kgl: o'toole="" peter=""><kgl: actor="" of=""><kgl: gulliver's="" travels=""></kgl:></kgl:></kgl:> |

Table 1: An illustrative KGL-to-English dictionary.

*complete the following sentence:* <*kgl: Wendee Lee*><*kgl: actor of*>

Here, <kgl: Wendee Lee> denotes the definitive KGL token (corresponding to e<sup>i</sup> in previous sections and Figure [1\)](#page-1-0) assigned to the entity *Wendee Lee*. We enrich the tokenizer's vocabulary with all pertinent KGL tokens, thereby enabling it to translate these KGL tokens into token IDs, which append sequentially to the LLM's original vocabulary range. It is worth noting that we only provide at most one example KGL sentence for each KGL word. Our intention is to introduce the schematics of KGL sentences to the LLM, rather than leveraging augmented KG data for in-context learning. To mitigate potential biases, the example sentences are sampled randomly.

<span id="page-4-0"></span>Figure 2: Illustration of LoRA-based KGL Context Retriever. (a) The token embeddings are first scaled down to lower-dimensional vectors; (b) For each input KGL token, their constituting textual token embeddings are aggregated by a PNA encoder; (c) The output embeddings are further aggregated by multi-layered PNA encoders to retrieve neighboring information within KG; (e) The final embeddings are assigned to the KGL tokens.

#### 3.3 In-Context Learning versus Special Token Embedding

The practice of incorporating supplementary context information alongside instructional prompts, known as in-context learning (ICL), has proven effective in enhancing performance across many NLP tasks [\[43,](#page-11-12) [44\]](#page-11-13). However, the concatenation of retrieved context on KGs with the input text can easily exceed the input length constraints of LLMs. Processing such long input sequences remains computationally intensive even with truncation. To address these constraints, we propose an alternative approach to encode context information into compact vector representations. Our experiments in Section [4.6](#page-8-0) also demonstrate its superiority in terms of both efficiency and performance.

#### 3.4 LoRA-based KGL Context Retriever

We propose the low-rank adaption (LoRA)-based KGL context Retriever Rcontext to effectively aggregate textual and KG information into KGL token embeddings. Typically, the vocabulary scope of a KG (comprising both entities and relations) usually surpasses that of an LLM. For instance, WN18RR is a KG completion dataset set sampled from WordNet [\[48\]](#page-12-1). It has over 40,000 unique entities, while the vocabulary size of Llama-2-7b is 32,000. Therefore, initializing new token embeddings for each KG elements and optimizing them from scratch would be prohibitively resource-intensive.

Moreover, the dynamic nature of real-world KGs consistently introduces new entities. This is analogous to the evolution of human language, where new words are often synthesized or derived from existing ones. Drawing inspiration from this linguistic adaptability, we propose leveraging existing textual tokens to generate new KGL tokens, thereby avoiding the computational burden of learning unique embeddings for every KG element.

Scale Down As illustrated in Figure [2,](#page-4-0) the first step is to reduce the dimensionality of LLM token embeddings to lower computational demands during text and KG context aggregation. Inspired by LoRA [\[12\]](#page-10-0), we leverage a projection matrix W<sup>T</sup> ∈ R d×r to transform the token embedding matrix T ∈ R N×d into a reduced space R N×r :

<span id="page-4-1"></span>
$$\mathbf{T}_r = \mathbf{T}W_T,\tag{3}$$

where T<sup>r</sup> ∈ R N×r represents the compact token embedding matrix.

Retrieve Text Information We leverage a text encoder to encode the textual token embeddings of each KGL token into a unified vector. For example, the entity name "Mighty Morphin Power Rangers" would be converted into individual token embeddings t<sup>e</sup>i,0, t<sup>e</sup>i,1, ..., t<sup>e</sup>i,n, which are then aggregated into a single vector for the entity e<sup>i</sup> :

$$\mathbf{t}_{e_i} = \mathcal{E}_{\text{text}}(\mathbf{t}_{e_i,0}, \mathbf{t}_{e_i,1}, ..., \mathbf{t}_{e_i,n}), \tag{4}$$

where te<sup>i</sup> is the textual token embedding for e<sup>i</sup> . The choice of the encoder Etext is free. In this paper, we leverage principal neighbourhood aggregation (PNA) [\[49\]](#page-12-2), which can be roughly understood as applying multiple pooling operations (including max, min, mean, std etc.) on the token embedding sequences. A detailed introduction to PNA can be found in Appendix [C.](#page-14-0)

Retrieve KG Information We employ a multi-layered PNA encoder Ekg to aggregate the KG information of e<sup>i</sup> and its adjacent entities, which can be formulated as:

$$\mathbf{t}'_{e_i} = \mathcal{E}_{kg}(\mathbf{t}_{e_i}, \mathcal{N}(e_i)), \tag{5}$$

where N (ei) denotes the neighboring entities to e<sup>i</sup> . The adoption of PNA for encoding both textual and relational data of KGL tokens is due to its parameter efficiency and superior performance compared to attention-based alternatives like GAT [\[50\]](#page-12-3). An empirical comparison of different encoders can be found in Appendix [F.](#page-16-0)

Scale Up To finalize, we adjust the dimensionality of the output embeddings to align with the LLM input requirements:

<span id="page-5-0"></span>
$$\mathbf{t}_{e_i}^{\prime\prime} = \mathbf{t}_{e_i}^{\prime} \mathbf{W}_B \tag{6}$$

For the sake of clarity, we will continue to use te<sup>i</sup> to represent the KGL token embedding in subsequent discussions. For efficiency, we retrieve the KG information only for entities. This operation also make the embeddings of entities and relations distinguishable.

### 3.5 Reconstructing Vocabulary or Constraining the Output Space

While recent studies have adapted LLMs to various tasks by either restricting the output space or reformulating tasks into multiple-choice questions [\[9,](#page-9-6) [10,](#page-9-7) [51–](#page-12-4)[53\]](#page-12-5), such strategies pose challenges for KG completion. Specifically, the existing methods are inapplicable to entity constrastive learning as their main objective is optimized against text tokens instead of entities. Also, they incur significantly slow inference times, as the LLM must traverse to the output tree's leaf nodes to generate predictions. Even then, the generation of top-k results, dependent on beam search parameters, may not accurately reflect the true likelihoods of entities.

In contrast, in this paper we propose a new approach to reconstruct the KGL scores through LLM's score layer and hidden states, providing a one-shot probability distribution for all candidates. Our method seamlessly integrates with contrastive loss and negative sampling techniques [\[54\]](#page-12-6), making it highly compatible with prevalent KG completion frameworks. This compatibility also ensures that MKGL has the potential of being applied for downstream KG embedding tasks [\[32,](#page-11-0) [55\]](#page-12-7).

#### 3.6 LoRA-based KGL Score Retriever

We propose a LoRA-based KGL score retriever Rscore to produce the probability distribution of KGL tokens, which can be formulated as follows:

$$\mathbf{S}' = \mathbf{S}W_S, \quad \mathbf{h}'_n = \mathbf{h}_n \mathbf{W}_H$$
 (Down Scaling)

<span id="page-5-2"></span><span id="page-5-1"></span>
$$\mathbf{s}'_{j} = \mathcal{S}_{\text{text}}(\mathbf{s}'_{j,0}, \mathbf{s}'_{j,1}, ..., \mathbf{s}_{j,n}),$$
 (Text Information Retrieval) (8)

$$\mathbf{s}_{e_{j}|e_{i},r_{k}}^{\prime\prime} = \mathcal{S}_{kg}([\mathbf{h}_{n}^{\prime},\mathbf{s}_{j}^{\prime}],\mathcal{N}(e_{j})) \tag{Conditioned Retrieval}$$

$$p_{e_j|e_i,r_k} = \mathbf{s}''_{e_j|e_i,r_k} \mathbf{W}_O$$
 (Score Estimation) (10)

The score retriever also starts from a down-scaling layer to reduce the dimensionality of the score matrix S ∈ R N×d to S<sup>R</sup> ∈ R <sup>N</sup>×<sup>r</sup> with WS, and similarly scales down the LLM's output hidden vector h<sup>n</sup> with WH. Subsequently, the text information (i.e., the token score vectors s ′ j,0 , s ′ j,1 , ..., sj,n) associated with target entity e<sup>j</sup> is fed to the score text encoder Stext to construct the KGL score vector s ′ j . It is then concatenated with the LLM hidden state h ′ n to obtain the conditioned input [h ′ n , s ′ j ]. Upon gathering the neighboring information of the target entities via a multi-layered PNA Skg, an output matrix W<sup>O</sup> ∈ R r×1 is employed to map the result s ′′ e<sup>j</sup> |ei,r<sup>k</sup> ∈ R r to the 1-d probability estimate p<sup>e</sup><sup>j</sup> <sup>|</sup>ei,r<sup>k</sup> ∈ R.

<span id="page-6-0"></span>

| Table 2: The KG completion results on FB15k-237 and WN18RR. The best and second-best results            |
|---------------------------------------------------------------------------------------------------------|
| are boldfaced and underlined, respectively. ↑: higher is better; ↓: lower is better: unavailable entry. |

| Model              |      |         | FB15k-237 |          | WN18RR |         |         |          |  |  |
|--------------------|------|---------|-----------|----------|--------|---------|---------|----------|--|--|
|                    | MRR↑ | Hits@1↑ | Hits@3↑   | Hits@10↑ | MRR↑   | Hits@1↑ | Hits@3↑ | Hits@10↑ |  |  |
| TransE [23]        | .310 | .218    | .345      | .495     | .232   | .061    | .366    | .522     |  |  |
| RotatE [26]        | .338 | .241    | .375      | .533     | .476   | .428    | .492    | .571     |  |  |
| TuckER [56]        | .358 | .266    | .394      | .544     | .470   | .443    | .526    | .526     |  |  |
| CompGCN [28]       | .355 | .264    | .390      | .535     | .479   | .443    | .494    | .546     |  |  |
| DAN [15]           | .354 | .261    | -         | .544     | .458   | .422    | -       | .537     |  |  |
| CoKE [29]          | .364 | .272    | .400      | .549     | .484   | .450    | .496    | .553     |  |  |
| KG-BERT [14]       | -    | -       | -         | .420     | .216   | .041    | .302    | .524     |  |  |
| StAR [38]          | .296 | .205    | .322      | .482     | .401   | .243    | .491    | .709     |  |  |
| KGLM [40]          | .289 | .200    | .314      | .468     | .467   | .330    | .538    | .741     |  |  |
| FTL-LM [39]        | .348 | .253    | .386      | .521     | .543   | .452    | .637    | .773     |  |  |
| DET [30]           | .376 | .281    | -         | .560     | .507   | .465    | -       | .585     |  |  |
| KG-Llama-7b [42]   | -    | -       | -         | -        | -      | .242    | -       | -        |  |  |
| GPT 3.5 Turbo [41] | -    | .267    | -         | -        | -      | .212    | -       | -        |  |  |
| KICGPT [10]        | .412 | .327    | .448      | .554     | .549   | .474    | .585    | .641     |  |  |
| MKGL               | .415 | .325    | .454      | .591     | .552   | .500    | .577    | .656     |  |  |

Optimization With the above score retriever, estimating the probability for any candidate entity becomes straightforward at a single step. To refine MKGL, we consider a contrastive loss leveraged in most existing KG embedding methods [\[22,](#page-10-8) [23,](#page-10-9) [28,](#page-10-13) [34\]](#page-11-4), expressed as:

<span id="page-6-1"></span>
$$\mathcal{L} = \sum_{(e_i, r_k, e_j) \in \mathcal{T}_{train}} \left[ -\log(p_{e_j|e_i, r_k}) + \frac{1}{|\mathcal{N}_{neg}(e_j)|} \sum_{e_{neg} \in \mathcal{N}_{neg}(e_j)} \log(1 - p_{e_{neg}|e_i, r_k}) \right], \quad (11)$$

where Nneg(e<sup>j</sup> ) = {eneg|eneg ̸= e<sup>j</sup> , eneg ∈ E} is the sampled negative entity set for the target entity e<sup>j</sup> . The loss function L is in a form of a binary cross-entropy, contrasting the likelihood of correctly predicting the relation pe<sup>j</sup> <sup>|</sup>ei,r<sup>k</sup> as positive example, against the probabilities of erroneously predicting relations (e<sup>i</sup> , rk, eneg) as negative examples. We also present an algorithm to demonstrate the step-by-step fine-tuning process, please refer to Appendix [D](#page-14-1) for details.

### 3.7 Complexity

It is clear that the primary computational cost for MKGL lies in the LLM. By employing LoRA-based KGL retrievers to retrieve context vectors instead of texts, we can significantly reduce the major expenditure. For instance, our retrievers can reduce the average input lengths from 811.2 to 91.4 on the FB15k-237 dataset, compared to using one-hop neighbors for in-context learning. All operations within the LoRA-based retrievers are performed under low dimensionality. Furthermore, the token embeddings and score matrix of the LLM are frozen during fine-tuning, thus ignoring their gradient computation. In the worst case, the complexity of text information retrieval is O(NkglLkglr), where Nkgl, Lkgl, r are the number of KGL tokens, maximum text token lengths of KGL tokens, and the reduced dimensionality, respectively. Subsequently, the complexity of KG information retrieval in the worst case is linear to the number of triplets, i.e., O(|T |Nlayerr), where |T |, Nlayer denote the number of triplets in the KG and the number of PNA layer, respectively.

## 4 Experiments

In this section, we evaluate the performance of the proposed MKGL through extensive experiments, comparing it against both LLM-based and KG embedding methods. The source code and datasets are available at github.com/zjukg/MKGL.

### 4.1 Datasets

We evaluate MKGL on the FB15k-237 and WN18RR datasets, which are widely used by most KG completion methods [\[22,](#page-10-8) [23,](#page-10-9) [26,](#page-10-12) [28,](#page-10-13) [34,](#page-11-4) [56,](#page-12-8) [57\]](#page-12-9). We also evaluate MKGL on the inductive version of

<span id="page-7-0"></span>Table 3: The inductive KG completion results on FB15k-237-ind and WN18RR-ind (v1). The results on other subsets can be found in Appendix [F.](#page-16-0)

| Model                  |      | FB15k-237-ind |          | WN18RR-ind |         |          |  |  |
|------------------------|------|---------------|----------|------------|---------|----------|--|--|
|                        | MRR↑ | Hits@1↑       | Hits@10↑ | MRR↑       | Hits@1↑ | Hits@10↑ |  |  |
| RuleN [60]             | .363 | .309          | .446     | .668       | .635    | .730     |  |  |
| NeuralLP [33]          | .325 | .243          | .468     | .649       | .592    | .772     |  |  |
| DRUM [61]              | .333 | .247          | .474     | .666       | .613    | .777     |  |  |
| GraIL [58]             | .279 | .205          | .429     | .627       | .554    | .760     |  |  |
| RED-GNN[59]            | .369 | .302          | .483     | .701       | .653    | .799     |  |  |
| ChatGPT 3.5 Turbo [41] | -    | .288          | -        | -          | .279    | -        |  |  |
| MKGL                   | .475 | .400          | .595     | .746       | .700    | .822     |  |  |

<span id="page-7-1"></span>Figure 3: Illustration of KGL modeling. The left shows the performance degradation (in lighter shades) from consecutive predictions of relations and entities. The right presents sentences generated by MKGL, with deeper hues indicating higher probabilities. In the final column, colors grey, green, yellow, and red represent existing, valid, valid but not within the KG, and invalid, respectively.

these two datasets [\[58\]](#page-12-12). We follow REDGNN [\[59\]](#page-12-13) to evaluate MKGL on all entities rather than 50 sampled candidates. Please refer to Appendix [E](#page-15-0) for dataset statistics.

### 4.2 Settings

For our experiments, we employ Llama-2-7b [\[11\]](#page-10-1) as the base LLM and train MKGL using 8 A100 GPUs. A standard LoRA adaptation is applied to the query and value layers of the LLM. Full hyper-parameter details are available in Appendix [D.](#page-14-1) We evaluate performance using MRR (mean reciprocal rank of target entities) and Hits@k (percentage of target entities ranked in the top k).

Our baselines include conventional KG embedding methods such as TransE [\[23\]](#page-10-9), RotatE [\[26\]](#page-10-12), and TuckER [\[56\]](#page-12-8); GNN-based methods like CompGCN [\[28\]](#page-10-13), DAN [\[15\]](#page-10-4), and CoKE [\[29\]](#page-11-1); methods that integrate language models including KG-BERT [\[14\]](#page-10-3), StAR [\[38\]](#page-11-8), KGLM [\[40\]](#page-11-9), FTL-LM [\[39\]](#page-11-16), and DET [\[30\]](#page-11-6); and LLM-based methods: KG-Llama [\[42\]](#page-11-11), GPT 3.5 [\[41\]](#page-11-10), and KICGPT [\[10\]](#page-9-7). In the inductive scenario, we compare against rule-based reasoning methods such as RuleN [\[60\]](#page-12-10), NeuralLP [\[33\]](#page-11-2), DRUM [\[61\]](#page-12-11), GraIL [\[58\]](#page-12-12) and RED-GNN [\[59\]](#page-12-13), acknowledging that standard methods fail to predict relations without entity embeddings.

#### 4.3 Knowledge Graph Completion

The knowledge graph completion results are presented in Table [2.](#page-6-0) MKGL outperforms other baselines in nearly all metrics. Notably, MKGL and KICGPT significantly surpass other LLM-based methods, demonstrating the importance of KG relational information. Contrarily, many BERT-based methods fall short against GNN-based methods, suggesting that merely incorporating text information may not yield the anticipated benefits. In summary, the proposed MKGL clearly outshines its counterparts, particularly those founded on commercial LLMs.

To our knowledge, existing LLM-based methods have not addressed the inductive KG completion challenge. We benchmark MKGL against the state-of-the-art inductive methods. Although we can Table 4: Ablation studies on FB15k-237 and WN18RR.

<span id="page-8-1"></span>

|      | Score Retriever |             | Context Retriever | FB15K-237                            |                                      |                                      | WN18RR                               |                                      |                                      |
|------|-----------------|-------------|-------------------|--------------------------------------|--------------------------------------|--------------------------------------|--------------------------------------|--------------------------------------|--------------------------------------|
| Text | KG              | Text        | KG                | MRR↑                                 | Hits@1↑                              | Hits@10↑                             | MRR↑                                 | Hits@1↑                              | Hits@10↑                             |
| √    | √<br>√          | √<br>√<br>√ | √<br>√<br>√<br>√  | .415<br>.382<br>.365<br>.359<br>.335 | .325<br>.294<br>.272<br>.260<br>.247 | .591<br>.556<br>.550<br>.546<br>.535 | .552<br>.541<br>.512<br>.492<br>.466 | .500<br>.482<br>.470<br>.437<br>.376 | .656<br>.649<br>.622<br>.615<br>.574 |

<span id="page-8-2"></span>Figure 4: A comprehensive comparison between the methods with randomly-initialized new entity token embeddings (denoted by NewToken) and MKGL on FB15k-237. 1-hop and 2-hop are the versions leveraging the 1-hop and 2-hop KG neighboring information. MKGL w/o SR denotes MKGL without the score retriever.

not assess KICGPT [\[10\]](#page-9-7) due to unavailable source code, it is worth mentioning that our MKGL could potentially augment KICGPT by supplying a candidate list, facilitating seamless integration between the two methods. We present the results in Table [3.](#page-7-0) MKGL significantly outperforms all the baseline methods across metrics. As most inductive reasoning methods do not have an embedding module for entities, the proposed MKGL represents the first embedding-based method to deliver state-of-the-art results in inductive KG completion.

#### 4.4 Knowledge Graph Language Modeling

Beyond its capability as a KG completion tool, MKGL also serves as a language model for KG languages. To evaluate its proficiency in generating KGL sentences, we employ a sequence generation loss and remove the relation context from the input prompts. We leverage the second-to-last output of the LLM for relation prediction.

The results are shown in Figure [3.](#page-7-1) The left section contrasts the sequence prediction results against standard KG completion, revealing only a modest loss in performance. MKGL still outperforms many conventional methods, especially on WN18RR dataset. The right panel displays sample sentences generated by MKGL, illustrating its potential to discover legitimate KGL sentences absent from the existing KG. We observe that WN18RR is more difficult than anticipated as it contains many plausible entities that challenge even an LLM's discernment.

#### 4.5 Ablation Study

We conduct ablation studies to assess the importance of each module, as detailed in Table [4.](#page-8-1) The unmarked cells indicate that we either substitute the text retrieval module with a learnable embedding module or remove the KG retrieval module. Clearly, the method with complete features achieves best results, while replacing or removing either module significantly impacts performance. Notably, removing the KG retrieval module yields more performance loss on WN18RR, as many entities in this dataset have similar names. For example, there are 14 different entities named "call". In this case, incorporating with KG information becomes necessary.

### <span id="page-8-0"></span>4.6 Computational Cost

We examine the computational efficiency of our method (MKGL) relative to "in-context" baselines. Specifically, we develop several variants: LLM randomly-initialized new entity token embeddings (NewToken), LLM with KGL context from 1-hop neighbors (NewToken (1-hop)), LLM with KGL context from 2-hop neighbors (NewToken (2-hop)), and MKGL without score retriever (MKGL w/o

SR). The results are shown in Figure [4.](#page-8-2) MKGL surpasses all alternatives in performance. NewToken variants slightly lag behind MKGL w/o SR, but notably, our proposed methods demand fewer trainable parameters than NewToken variants. By encoding all context information within KGL token embeddings, the average input length is significantly reduced, which decreases training time considerably. Moreover, MKGL supports larger batch sizes during both training and inference phases, enhancing computational efficiency.

### 5 Conclusion and Future Work

In this paper, we propose MKGL to instruct the LLM in the language of KGs. MKGL employs a context retriever that efficiently provides LLMs with pertinent textual and relational context, markedly reducing input lengths relative to in-context-learning and supervised fine-tuning methods. Meanwhile, MKGL also leverages a score retriever to supply score information and aid in KGL inference. Extensive experiments confirm the superiority of MKGL in terms of both performance and computational efficiency. The proposed context and score retrievers point out a new direction in incorporating LLMs with semantic data, such as question answering and entity linking. They may also shed lights on a more broaden area where the input cannot be precisely represented by text, e.g., node classification and protein representation learning. Furthermore, the construction of KGL vocabulary enables contrastive learning not only limited on tokens, which may provide insights on general machine learning. Therefore, there are plenty of future directions. We would like to pretrain LLM using the mixture corpora of KG and natural languages, such that the LLM could understand and create responses with linked data.

# References

- <span id="page-9-0"></span>[1] Shaoxiong Ji, Shirui Pan, Erik Cambria, Pekka Marttinen, and Philip S. Yu. A survey on knowledge graphs: Representation, acquisition and applications. *CoRR*, abs/2002.00388, 2020.
- <span id="page-9-1"></span>[2] Andrea Rossi, Donatella Firmani, Antonio Matinata, Paolo Merialdo, and Denilson Barbosa. Knowledge graph embedding for link prediction: A comparative analysis. *CoRR*, abs/2002.00819, 2020.
- <span id="page-9-2"></span>[3] Ziwei Ji, Nayeon Lee, Rita Frieske, Tiezheng Yu, Dan Su, Yan Xu, Etsuko Ishii, Ye Jin Bang, Andrea Madotto, and Pascale Fung. Survey of hallucination in natural language generation. *ACM Computing Surveys*, 55(12):1–38, 2023.
- <span id="page-9-3"></span>[4] Vipula Rawte, Amit Sheth, and Amitava Das. A survey of hallucination in large foundation models. *arXiv preprint arXiv:2309.05922*, 2023.
- <span id="page-9-4"></span>[5] Linyao Yang, Hongyang Chen, Zhao Li, Xiao Ding, and Xindong Wu. Chatgpt is not enough: Enhancing large language models with knowledge graphs for fact-aware language modeling. *arXiv preprint arXiv:2306.11489*, 2023.
- [6] Xinyan Guan, Yanjiang Liu, Hongyu Lin, Yaojie Lu, Ben He, Xianpei Han, and Le Sun. Mitigating large language model hallucinations via autonomous knowledge graph-based retrofitting. In *AAAI*, pages 18126–18134, 2024.
- [7] Shirui Pan, Linhao Luo, Yufei Wang, Chen Chen, Jiapu Wang, and Xindong Wu. Unifying large language models and knowledge graphs: A roadmap. *IEEE Transactions on Knowledge and Data Engineering*, 2024.
- <span id="page-9-5"></span>[8] Jeff Z Pan, Simon Razniewski, Jan-Christoph Kalo, Sneha Singhania, Jiaoyan Chen, Stefan Dietze, Hajira Jabeen, Janna Omeliyanenko, Wen Zhang, Matteo Lissandrini, et al. Large language models and knowledge graphs: Opportunities and challenges. *arXiv preprint arXiv:2308.06374*, 2023.
- <span id="page-9-6"></span>[9] Yichi Zhang, Zhuo Chen, Wen Zhang, and Huajun Chen. Making large language models perform better in knowledge graph completion. *arXiv preprint arXiv:2310.06671*, 2023.
- <span id="page-9-7"></span>[10] Yanbin Wei, Qiushi Huang, James T Kwok, and Yu Zhang. Kicgpt: Large language model with knowledge in context for knowledge graph completion. *arXiv preprint arXiv:2402.02389*, 2024.

- <span id="page-10-1"></span>[11] Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, et al. Llama 2: Open foundation and fine-tuned chat models. *arXiv preprint arXiv:2307.09288*, 2023.
- <span id="page-10-0"></span>[12] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. Lora: Low-rank adaptation of large language models. *arXiv preprint arXiv:2106.09685*, 2021.
- <span id="page-10-2"></span>[13] Yichi Zhang, Zhuo Chen, Wen Zhang, and Huajun Chen. Making large language models perform better in knowledge graph completion. *arXiv preprint arXiv:2310.06671*, 2023.
- <span id="page-10-3"></span>[14] Liang Yao, Chengsheng Mao, and Yuan Luo. Kg-bert: Bert for knowledge graph completion. *arXiv preprint arXiv:1909.03193*, 2019.
- <span id="page-10-4"></span>[15] Lingbing Guo, Zhuo Chen, Jiaoyan Chen, Yichi Zhang, Zequn Sun, Zhongpu Bo, Yin Fang, Xiaoze Liu, Huajun Chen, and Wen Zhang. Distributed representations of entities in open-world knowledge graphs. *Knowledge-Based Systems*, page 111582, 2024.
- <span id="page-10-5"></span>[16] Kurt D. Bollacker, Colin Evans, Praveen Paritosh, Tim Sturge, and Jamie Taylor. Freebase: A collaboratively created graph database for structuring human knowledge. In *SIGMOD*, pages 1247–1250, 2008.
- <span id="page-10-6"></span>[17] Aditya Grover and Jure Leskovec. node2vec: Scalable feature learning for networks. In *KDD*, pages 855–864, 2016.
- <span id="page-10-14"></span>[18] William L. Hamilton, Zhitao Ying, and Jure Leskovec. Inductive representation learning on large graphs. In *NIPS*, pages 1024–1034, 2017.
- [19] Chaoyi Ai and Kewei Tu. Frame semantic role labeling using arbitrary-order conditional random fields. In *AAAI*, pages 17638–17646. AAAI Press, 2024.
- [20] Roberto Navigli, Marco Pinto, Pasquale Silvestri, Dennis Rotondi, Simone Ciciliano, and Alessandro Scirè. Nounatlas: Filling the gap in nominal semantic role labeling. In *ACL (1)*, pages 16245–16258. Association for Computational Linguistics, 2024.
- <span id="page-10-7"></span>[21] Jinan Zou, Maihao Guo, Yu Tian, Yuhao Lin, Haiyao Cao, Lingqiao Liu, Ehsan Abbasnejad, and Javen Qinfeng Shi. Semantic role labeling guided out-of-distribution detection. In *LREC/COLING*, pages 14641–14651. ELRA and ICCL, 2024.
- <span id="page-10-8"></span>[22] Tim Dettmers, Pasquale Minervini, Pontus Stenetorp, and Sebastian Riedel. Convolutional 2D knowledge graph embeddings. In *AAAI*, pages 1811–1818, 2018.
- <span id="page-10-9"></span>[23] Antoine Bordes, Nicolas Usunier, Alberto Garcia-Durán, Jason Weston, and Oksana Yakhnenko. Translating embeddings for modeling multi-relational data. In *NIPS*, pages 2787–2795, 2013.
- [24] Bishan Yang, Wen-tau Yih, Xiaodong He, Jianfeng Gao, and Li Deng. Embedding entities and relations for learning and inference in knowledge bases. In *ICLR*, 2015. URL [http:](http://arxiv.org/abs/1412.6575) [//arxiv.org/abs/1412.6575](http://arxiv.org/abs/1412.6575).
- <span id="page-10-11"></span>[25] Théo Trouillon, Johannes Welbl, Sebastian Riedel, Éric Gaussier, and Guillaume Bouchard. Complex embeddings for simple link prediction. In *ICML*, pages 2071–2080, 2016.
- <span id="page-10-12"></span>[26] Zhiqing Sun, Zhi-Hong Deng, Jian-Yun Nie, and Jian Tang. Rotate: Knowledge graph embedding by relational rotation in complex space. In *ICLR*, 2019. URL [https://openreview.](https://openreview.net/forum?id=HkgEQnRqYQ) [net/forum?id=HkgEQnRqYQ](https://openreview.net/forum?id=HkgEQnRqYQ).
- <span id="page-10-10"></span>[27] Zequn Sun, Jiacheng Huang, Wei Hu, Muhao Chen, Lingbing Guo, and Yuzhong Qu. Transedge: Translating relation-contextualized embeddings for knowledge graphs. In *ISWC*, volume 11778 of *Lecture Notes in Computer Science*, pages 612–629. Springer, 2019.
- <span id="page-10-13"></span>[28] Shikhar Vashishth, Soumya Sanyal, Vikram Nitin, and Partha P. Talukdar. Composition-based multi-relational graph convolutional networks. In *ICLR*, 2020. URL [https://openreview.](https://openreview.net/forum?id=BylA_C4tPr) [net/forum?id=BylA\\_C4tPr](https://openreview.net/forum?id=BylA_C4tPr).

- <span id="page-11-1"></span>[29] Quan Wang, Pingping Huang, Haifeng Wang, Songtai Dai, Wenbin Jiang, Jing Liu, Yajuan Lyu, Yong Zhu, and Hua Wu. Coke: Contextualized knowledge graph embedding. *arXiv preprint arXiv:1911.02168*, 2019.
- <span id="page-11-6"></span>[30] Lingbing Guo, Qiang Zhang, and Huajun Chen. Unleashing the power of transformer for graphs. *CoRR*, abs/2202.10581, 2022.
- [31] Yichi Zhang, Zhuo Chen, Lingbing Guo, Yajing Xu, Binbin Hu, Ziqi Liu, Wen Zhang, and Huajun Chen. Native: Multi-modal knowledge graph completion in the wild. In *SIGIR*, pages 91–101. ACM, 2024.
- <span id="page-11-0"></span>[32] Zhuo Chen, Jiaoyan Chen, Wen Zhang, Lingbing Guo, Yin Fang, Yufeng Huang, Yuxia Geng, Jeff Z Pan, Wenting Song, and Huajun Chen. Meaformer: Multi-modal entity alignment transformer for meta modality hybrid. *arXiv preprint arXiv:2212.14454*, 2022.
- <span id="page-11-2"></span>[33] Fan Yang, Zhilin Yang, and William W Cohen. Differentiable learning of logical rules for knowledge base reasoning. In *NIPS*, pages 2319–2328, 2017.
- <span id="page-11-4"></span>[34] Lingbing Guo, Zequn Sun, and Wei Hu. Learning to exploit long-term relational dependencies in knowledge graphs. In *ICML*, pages 2505–2514, 2019.
- <span id="page-11-3"></span>[35] Mingyang Chen, Wen Zhang, Wei Zhang, Qiang Chen, and Huajun Chen. Meta relational learning for few-shot link prediction in knowledge graphs. In *EMNLP*, pages 4216–4225, 2019.
- <span id="page-11-5"></span>[36] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. BERT: pre-training of deep bidirectional transformers for language understanding. In *NAACL-HLT*, pages 4171–4186, 2019.
- <span id="page-11-7"></span>[37] Sanxing Chen, Xiaodong Liu, Jianfeng Gao, Jian Jiao, Ruofei Zhang, and Yangfeng Ji. Hitter: Hierarchical transformers for knowledge graph embeddings. In *EMNLP*, pages 10395–10407, 2021.
- <span id="page-11-8"></span>[38] Bo Wang, Tao Shen, Guodong Long, Tianyi Zhou, Ying Wang, and Yi Chang. Structureaugmented text representation learning for efficient knowledge graph completion. In *The Web Conference*, pages 1737–1748, 2021.
- <span id="page-11-16"></span>[39] Qika Lin, Rui Mao, Jun Liu, Fangzhi Xu, and Erik Cambria. Fusing topology contexts and logical rules in language models for knowledge graph completion. *Information Fusion*, 90: 253–264, 2023.
- <span id="page-11-9"></span>[40] Jason Youn and Ilias Tagkopoulos. Kglm: Integrating knowledge graph structure in language models for link prediction. *arXiv preprint arXiv:2211.02744*, 2022.
- <span id="page-11-10"></span>[41] Yuqi Zhu, Xiaohan Wang, Jing Chen, Shuofei Qiao, Yixin Ou, Yunzhi Yao, Shumin Deng, Huajun Chen, and Ningyu Zhang. Llms for knowledge graph construction and reasoning: Recent capabilities and future opportunities. *arXiv preprint arXiv:2305.13168*, 2023.
- <span id="page-11-11"></span>[42] Liang Yao, Jiazhen Peng, Chengsheng Mao, and Yuan Luo. Exploring large language models for knowledge graph completion. *arXiv preprint arXiv:2308.13916*, 2023.
- <span id="page-11-12"></span>[43] Qingxiu Dong, Lei Li, Damai Dai, Ce Zheng, Zhiyong Wu, Baobao Chang, Xu Sun, Jingjing Xu, and Zhifang Sui. A survey on in-context learning. *arXiv preprint arXiv:2301.00234*, 2022.
- <span id="page-11-13"></span>[44] Noam Wies, Yoav Levine, and Amnon Shashua. The learnability of in-context learning. *NeurIPS*, 36, 2024.
- <span id="page-11-14"></span>[45] Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, et al. Gpt-4 technical report. *arXiv preprint arXiv:2303.08774*, 2023.
- <span id="page-11-15"></span>[46] Zoltan Csaki, Bo Li, Jonathan Li, Qiantong Xu, Pian Pawakapan, Leon Zhang, Yun Du, Hengyu Zhao, Changran Hu, and Urmish Thakker. Sambalingo: Teaching large language models new languages. *arXiv preprint arXiv:2404.05829*, 2024.

- <span id="page-12-0"></span>[47] Xuan-Phi Nguyen, Wenxuan Zhang, Xin Li, Mahani Aljunied, Qingyu Tan, Liying Cheng, Guanzheng Chen, Yue Deng, Sen Yang, Chaoqun Liu, et al. Seallms–large language models for southeast asia. *arXiv preprint arXiv:2312.00738*, 2023.
- <span id="page-12-1"></span>[48] George A. Miller. WordNet: An electronic lexical database. *Communications of the ACM*, 38, 1995.
- <span id="page-12-2"></span>[49] Gabriele Corso, Luca Cavalleri, Dominique Beaini, Pietro Liò, and Petar Velickovi ˇ c. Principal ´ neighbourhood aggregation for graph nets. *NeurIPS*, 33:13260–13271, 2020.
- <span id="page-12-3"></span>[50] Petar Velickovic, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Liò, and Yoshua Bengio. Graph attention networks. In *ICLR*, 2018. URL [https://openreview.net/forum?](https://openreview.net/forum?id=rJXMpikCZ) [id=rJXMpikCZ](https://openreview.net/forum?id=rJXMpikCZ).
- <span id="page-12-4"></span>[51] Senbao Shi, Zhenran Xu, Baotian Hu, and Min Zhang. Generative multimodal entity linking. *arXiv preprint arXiv:2306.12725*, 2023.
- [52] Nicola De Cao, Gautier Izacard, Sebastian Riedel, and Fabio Petroni. Autoregressive entity retrieval. In *ICLR*. OpenReview.net, 2021. URL [https://openreview.net/forum?id=](https://openreview.net/forum?id=5k8F6UU39V) [5k8F6UU39V](https://openreview.net/forum?id=5k8F6UU39V).
- <span id="page-12-5"></span>[53] Nicola De Cao, Ledell Wu, Kashyap Popat, Mikel Artetxe, Naman Goyal, Mikhail Plekhanov, Luke Zettlemoyer, Nicola Cancedda, Sebastian Riedel, and Fabio Petroni. Multilingual autoregressive entity linking. *Transactions of the Association for Computational Linguistics*, 10: 274–290, 2022.
- <span id="page-12-6"></span>[54] Michael Gutmann and Aapo Hyvärinen. Noise-contrastive estimation: A new estimation principle for unnormalized statistical models. In *AISTAS*, pages 297–304, 2010.
- <span id="page-12-7"></span>[55] Semih Yavuz, Kazuma Hashimoto, Yingbo Zhou, Nitish Shirish Keskar, and Caiming Xiong. Modeling multi-hop question answering as single sequence prediction. In *ACL*, pages 974–990, 2022.
- <span id="page-12-8"></span>[56] Ivana Balazevic, Carl Allen, and Timothy M. Hospedales. Tucker: Tensor factorization for knowledge graph completion. In *EMNLP-IJCNLP*, pages 5184–5193, 2019.
- <span id="page-12-9"></span>[57] Farahnaz Akrami, Lingbing Guo, Wei Hu, and Chengkai Li. Re-evaluating embedding-based knowledge graph completion methods. In *CIKM*, pages 1779–1782. ACM, 2018.
- <span id="page-12-12"></span>[58] Komal Teru, Etienne Denis, and Will Hamilton. Inductive relation prediction by subgraph reasoning. In *ICML*, pages 9448–9457, 2020.
- <span id="page-12-13"></span>[59] Yongqi Zhang and Quanming Yao. Knowledge graph reasoning with relational digraph. In *Proceedings of the ACM web conference 2022*, pages 912–924, 2022.
- <span id="page-12-10"></span>[60] Christian Meilicke, Manuel Fink, Yanjie Wang, Daniel Ruffinelli, Rainer Gemulla, and Heiner Stuckenschmidt. Fine-grained evaluation of rule-and embedding-based systems for knowledge graph completion. In *ISWC*, pages 3–20, 2018.
- <span id="page-12-11"></span>[61] Ali Sadeghian, Mohammadreza Armandpour, Patrick Ding, and Daisy Zhe Wang. Drum: End-to-end differentiable rule mining on knowledge graphs. *Advances in Neural Information Processing Systems*, 32, 2019.
- <span id="page-12-14"></span>[62] Thomas N. Kipf and Max Welling. Semi-supervised classification with graph convolutional networks. In *ICLR*, 2017. URL <https://openreview.net/forum?id=SJU4ayYgl>.
- <span id="page-12-15"></span>[63] Michael Sejr Schlichtkrull, Thomas N. Kipf, Peter Bloem, Rianne van den Berg, Ivan Titov, and Max Welling. Modeling relational data with graph convolutional networks. In *ESWC*, pages 593–607, 2018.

# A Limitations

We would like to discuss the potential limitations of our method from the following three aspects:

Efficiency. As MKGL is an LLM-based fine-tuning method, it inevitably demands more computational resources. In the main experiments, MKGL significantly outperforms all the conventional and LLM-based methods. The later analysis also reveal that the trainable parameters and runtime of MKGL are less than general fine-tuning framework. Therefore, we believe that MKGL is still an efficient LLM-based method.

Robustness. MKGL leverage multiple retrievers to retrieve text and KG information for constructing both input embeddings and score estimations, which may accumulate more errors during fine-tuning. Even though, most modules are learnable with back-propagation. To avoid biased evaluation and occasional results, we also report the averaged results of multiple runs with variance statistics. Thus, we believe MKGL is a robust method.

Generality. The advances in LLMs have revolutionized many NLP tasks, and it is important for an LLM-based method where the LLM makes use of the proposed modules and whether the performance can continually improves as the LLM get promotion. We have conducted experiments to visualize the KGL embeddings and compare the performance with different base LLMs. The results empirically demonstrate the generality and potential of MKGL.

### B Broader Impacts

Our work focuses on the integration of Large Language Models (LLMs) with Knowledge Graphs (KGs) through the introduction of a specialized KG Language (KGL), has substantial broader impacts spanning technological advancements, societal implications, and educational benefits. Here, we outline the diverse and far-reaching impacts of our research.

Technological Advancements Our research contributes to the cutting-edge of artificial intelligence, pushing the boundaries of what LLMs can achieve when combined with the structured knowledge represented by KGs. This can potentially unlock new capabilities in AI, ranging from more accurate context-aware natural language understanding to enhanced machine reasoning across diverse domains such as healthcare, finance, and legal systems. Additionally, our approach of using a specialized language (KGL) and the method of contextual embedding augmentation can inspire novel AI architectures and learning paradigms that bridge the gap between unstructured and structured forms of knowledge.

Societal Implications The enhancement of AI systems with a more profound understanding of structured knowledge has broad societal implications. For one, it could lead to the development of AI assistants that provide more accurate, consistent, and reliable information, thus improving decisionmaking in critical sectors. In healthcare, for instance, AI systems equipped with our technology could offer more precise recommendations by thoroughly understanding medical knowledge graphs. Moreover, by reducing the propensity for errors and hallucinations, our approach could foster greater trust in AI technologies among the general public, paving the way for wider acceptance and integration into daily life.

Ethical Considerations As with any advancement in AI, our work prompts important ethical considerations. Ensuring our technology is used responsibly involves critical discussions around privacy, bias, and transparency, especially as AI systems become more adept at interpreting and generating human-like text. We advocate for the continued examination of these aspects in tandem with technological development to ensure AI benefits society equitably and ethically. Our work, by facilitating error reduction in AI outputs, also contributes to the broader effort of minimizing harm and bias in AI-generated content.

Educational Benefits Our integration of LLMs with KGs presents a novel avenue for educational tools and applications. AI tutors or educational platforms powered by our enhanced LLMs can offer students personalized and accurate learning experiences. Such systems could better understand and integrate complex academic content structured within knowledge graphs, from history timelines to

scientific concepts, thereby improving the quality of automated tutoring services and opening up new methods for engaging with educational material.

Future Directions This research opens up exciting avenues for future exploration, including refining the KGL for broader applicative scopes, exploring the ethical considerations of nuanced AI-generated content, and expanding our understanding of AI's potential when it deeply integrates diverse forms of knowledge. The cross-disciplinary nature of this work invites collaboration among computer scientists, ethicists, domain experts, and policymakers to harness the full potential of AI for societal benefit.

In conclusion, the integration of LLMs with KGs not only represents a significant step forward in AI capabilities but also poses thoughtful considerations for societal impact, ethical use, and educational applications. Our work underscores the importance of continuous exploration, responsible innovation, and cross-disciplinary collaboration to harness the transformative potential of AI technologies.

### <span id="page-14-0"></span>C Principal Neighborhood Aggregation

Graph Neural Networks (GNNs) have emerged as a powerful family of neural models for learning on graph-structured data [\[17,](#page-10-6) [18,](#page-10-14) [62\]](#page-12-14). Among the recent advances is the principal neighborhood aggregation (PNA) mechanism [\[49\]](#page-12-2), which enhances the representational capacity of GNNs by diversifying the aggregation functions applied to neighboring nodes.

PNA leverages a combination of multiple aggregators such as sum, mean, and standard deviation, together with a scalable degree-specific weighting scheme. This approach is designed to address the shortcomings associated with simple aggregation functions that may fail to capture the complexity and diversity of neighborhood structures in graphs.

The key component of PNA is its aggregation scheme, which is formally defined as follows:

$$a_v^{(l+1)} = \delta \left( \bigoplus_{\rho \in \mathcal{R}} AGG_\rho(\{h_u^{(l)}, \forall u \in \mathcal{N}(v)\}), W^{(l)} \right)$$
 (12)

Please note that the symbols used in describing PNA are independent to the main paper for clarity. Here, a (l+1) <sup>v</sup> is the aggregated information for node v at layer l+ 1, N (v) denotes the set of neighbors of v, h (l) <sup>u</sup> represents the hidden features of neighbor nodes at layer l, L is a concatenation operator over all aggregators in the set R, AGG<sup>ρ</sup> is an aggregation function (e.g., sum, mean, max), δ is a nonlinear activation function such as ReLU, and W(l) is a learnable weight matrix at layer l.

$$a_v^{(l+1)} = \delta \left( \bigoplus_{\rho \in \mathcal{R}} AGG_\rho(\{h_u^{(l)} \otimes h_r^{(l)}, \forall (v, r, u) \in \mathcal{T}\}), W^{(l)} \right)$$
(13)

PNA's distinctive blend of multiple aggregation functions and degree-aware weighting significantly enhances the expressive power of GNNs, allowing for more complex feature representations and, consequently, improved performance on downstream tasks. We also follow the KG embedding methods [\[15,](#page-10-4) [28,](#page-10-13) [63\]](#page-12-15) to incorporate the relation embeddings into PNA as relational PNA.

### <span id="page-14-1"></span>D Implementation Details

We introduce Algorithm [1](#page-15-1) to demonstrate the fine-tuning process of MKGL for KG completion. We first construct input instructions following Instruction [3.1](#page-3-0) and tokenize them into IDs. For those in the score of original LLM vocabulary, their embeddings can be looked up from T, while those of out of scope will be retrieved by our context retriever Rcontext. After assembling the input embeddings, we feed them to the LLM to obtain output hidden states and then obtain the scores from the score retriever Rscore. Finally, we optimize MKGL by minimizing the constrastive loss L. The main hyper-parameter settings are summarized in Table [5.](#page-15-2)

#### Algorithm 1 MKGL for KG Completion

```
1: Input: the training KG G, the language model M, the token embedding matrix T, the original
   vocabulary of the LLM Vllm, the KGL context retriever Rcontext, the KGL score retriever Rscore;
 2: for each batched data in the training set do
 3: Construct input instructions according to Instruction 3.1;
 4: Tokenize the input instructions with the tokenizer;
 5: for each input token sequence {t0, t1, t2, ...} do
 6: for each token tk do
 7: if tk ∈ Vllm then
 8: tk ← Tk; // look up embedding from the token matrix
 9: else
10: tk ← Rcontext(tk) (Equations (3-6));
11: end if
12: end for
13: end for
14: Compute the batched output hidden states of the LLM M (Equation 1);
15: Compute the batched scores with Rscore (Equations (7-10));
16: Compute and minimize the constrastive loss L (Equation (11));
17: end for
```

Table 5: Hyper-parameter settings in the main experiments.

<span id="page-15-2"></span>

| Datasets  | LLM             | LoRA<br>LoRA<br>r<br>dropout |                                    | LoRA<br>target modules           | train<br>batch size<br>per device | loss<br>criterion                | gradient<br>accumulation<br>steps | optimizer                       |
|-----------|-----------------|------------------------------|------------------------------------|----------------------------------|-----------------------------------|----------------------------------|-----------------------------------|---------------------------------|
| FB15k-237 | Llama-2-7b-chat | 32                           | 0.05                               | query, value                     | 32                                | BCE                              | 1                                 | Adam 8bit                       |
| WN18RR    | Llama-2-7b-chat | 32                           | 0.05                               | query, value                     | 16                                | BCE                              | 4                                 | Adam 8bit                       |
|           | # epoch         | # context<br>retriever<br>r  | # context<br>text encoder<br>layer | # context<br>KG encoder<br>layer | # score<br>retriever<br>r         | # score<br>text encoder<br>layer | # score<br>KG encoder<br>layer    | learning<br>rate<br>(Lora/MKGL) |
| FB15k-237 | 5               | 32                           | 1                                  | 6                                | 32                                | 1                                | 6                                 | 0.0005/0.005                    |
| WN18RR    | 2               | 32                           | 1                                  | 6                                | 32                                | 1                                | 6                                 | 0.0001/0.001                    |

### <span id="page-15-0"></span>E Dataset Details

We use the following benchmark datasets to evaluate the performance of MKGL, and summarize the statistics in Table [6:](#page-16-1)

- FB15k-237: This dataset is a subset of the original FB15k dataset [\[23\]](#page-10-9) and is created by removing inverse relations that may lead to test set leakage.
- WN18RR: This dataset is a subset of the original WN18 dataset [\[23\]](#page-10-9) and is created by removing inverse relations that may lead to test set leakage.
- FB15k-237-ind: The 'ind' suffix denotes the inductive setting adopted in FB15k-237 [\[58\]](#page-12-12). It includes new entities in the validation and test sets that are not present during training, thus requiring models to generalize beyond the transductive assumptions of previously seen entities.
- WN18RR-ind: Similarly to FB15k-237-ind, the WN18RR-ind dataset is adapted for inductive KG completion on the WordNet [\[48\]](#page-12-1).

These datasets have been instrumental in the development and benchmarking of advanced KG completion models, enabling comparison of different approaches and understanding of their effectiveness in both conventional and inductive settings.

Table 6: Dataset statistics.

<span id="page-16-1"></span>

| Dataset          | # Relation | Train    |                                       |        | Valid  |          | Test         |        |        |  |
|------------------|------------|----------|---------------------------------------|--------|--------|----------|--------------|--------|--------|--|
|                  |            | # Entity | # Triplet<br># Entity<br># Evaluation |        | # Fact | # Entity | # Evaluation | # Fact |        |  |
| FB15k-237        | 237        | 14,541   | 272,115                               | -      | 17,535 | -        | -            | 20,466 | -      |  |
| WN18RR           | 11         | 40,943   | 86,835                                | -      | 3,034  | -        | -            | 3,134  | -      |  |
| FB15k-237-ind-v1 | 180        | 1,594    | 4,245                                 | 1,594  | 489    | 4,245    | 1,093        | 205    | 1,993  |  |
| FB15k-237-ind-v2 | 200        | 2,608    | 9,739                                 | 2,608  | 1,166  | 9,739    | 1,660        | 478    | 4,145  |  |
| FB15k-237-ind-v3 | 215        | 3,668    | 17,986                                | 3,668  | 2,194  | 17,986   | 2,501        | 865    | 7,406  |  |
| FB15k-237-ind-v4 | 219        | 4,707    | 27,203                                | 4,707  | 3,352  | 27,203   | 3,051        | 1,424  | 11,714 |  |
| WN18RR-ind-v1    | 9          | 2,746    | 5,410                                 | 2,746  | 630    | 5,410    | 922          | 188    | 1,618  |  |
| WN18RR-ind-v2    | 10         | 6,954    | 15,262                                | 6,954  | 1,838  | 15,262   | 2,757        | 441    | 4,011  |  |
| WN18RR-ind-v3    | 11         | 12,078   | 25,901                                | 12,078 | 3,097  | 25,901   | 5,084        | 605    | 6,327  |  |
| WN18RR-ind-v4    | 9          | 3,861    | 7,940                                 | 3,861  | 934    | 7,940    | 7,084        | 1,429  | 12,334 |  |

<span id="page-16-2"></span>Table 7: The detailed inductive KG completion results, where v1-v4 represent four different subsets.

| Method                      |              | FB15k-237-ind-v1 |              |               | FB15k-237-ind-v2 |              |  |  |
|-----------------------------|--------------|------------------|--------------|---------------|------------------|--------------|--|--|
|                             | MRR↑         | Hits@1↑          | Hits@10↑     | MRR↑          | Hits@1↑          | Hits@10↑     |  |  |
| GraIL [58]                  | .279         | .205             | .429         | .276          | .202             | .424         |  |  |
| NeuralLP [33]               | .325         | .243             | .468         | .389          | .286             | .586         |  |  |
| DRUM [61]                   | .333         | .247             | .474         | .395          | .284             | .595         |  |  |
| RED-GNN[59]                 | .369         | .302             | .483         | .469          | .381             | .629         |  |  |
| MKGL                        | .475         | .400             | .595         | .508          | .417             | .681         |  |  |
|                             |              | FB15k-237-ind-v3 |              |               | FB15k-237-ind-v4 |              |  |  |
|                             | MRR↑         | Hits@1↑          | Hits@10↑     | MRR↑          | Hits@1↑          | Hits@10↑     |  |  |
| GraIL [58]                  | .251         | .165             | .424         | .227          | .143             | .389         |  |  |
| NeuralLP [33]               | .400         | .309             | .571         | .396          | .289             | .593         |  |  |
| DRUM [61]                   | .402         | .308             | .571         | .410          | .309             | .593         |  |  |
| RED-GNN[59]                 | .445         | .351             | .603         | .442          | .340             | .621         |  |  |
| MKGL                        | .486         | .392             | .643         | .471          | .374             | .645         |  |  |
|                             |              | WN18RR-ind-v1    |              | WN18RR-ind-v2 |                  |              |  |  |
|                             | MRR↑         | Hits@1↑          | Hits@10↑     | MRR↑          | Hits@1↑          | Hits@10↑     |  |  |
| GraIL [58]                  | .627         | .554             | .760         | .625          | .542             | .776         |  |  |
| NeuralLP [33]               | .649         | .592             | .772         | .635          | .575             | .749         |  |  |
| DRUM [61]                   | .666         | .613             | .777         | .646          | .595             | .747         |  |  |
| RED-GNN[59]                 | .701         | .653             | .799         | .690          | .633             | .780         |  |  |
| MKGL                        | .746         | .700             | .822         | .712          | .662             | .799         |  |  |
|                             |              | WN18RR-ind-v3    |              |               | WN18RR-ind-v4    |              |  |  |
|                             |              |                  |              |               |                  |              |  |  |
|                             | MRR↑         | Hits@1↑          | Hits@10↑     | MRR↑          | Hits@1↑          | Hits@10↑     |  |  |
|                             |              |                  |              |               |                  |              |  |  |
| GraIL [58]<br>NeuralLP [33] | .323<br>.361 | .278<br>.304     | .409<br>.476 | .553<br>.628  | .443<br>.583     | .687<br>.706 |  |  |
| DRUM [61]                   | .380         | .330             | .477         | .627          | .586             | .702         |  |  |
| RED-GNN[59]                 | .427         | .368             | .524         | .651          | .606             | .721         |  |  |

### <span id="page-16-0"></span>F Additional Experiment Results

#### F.1 More Examples on Knowledge Graph Language Modeling

We present additional examples of KGL modeling in Table [5,](#page-17-0) which demonstrates that MKGL can not only generate KGL sentences seen during training but also produce previously unseen triplets within the testing set.

### F.2 Details Results on Inductive Knowledge Graph Completion

We present detailed results on all inductive KG completion benchmarks in Table [7,](#page-16-2) where MKGL consistently and significantly outperforms all state-of-the-art baselines.

<span id="page-17-0"></span>Figure 5: More examples on KGL modeling.

#### F.3 Different Layer Numbers

We conduct experiments to analyze the influence of layer numbers in the KGL retrievers. The results are illustrated in Figure [6.](#page-18-0) Clearly, increasing the number of layers enhances performance across all datasets and metrics. Additionally, we observe that a small number of layers (i.e., 2) significantly impairs performance.

Figure 6: The performance of MKGL on FB15k-237 and WN18RR, with respect to the layer number of the retrievers.

<span id="page-18-1"></span><span id="page-18-0"></span>Figure 7: The performance of MKGL on FB15k-237 and WN18RR, with respect to different encoders in the retrievers.

Table 8: Detailed results of Table 2. The KG completion results on FB15k-237 and WN18RR. The best and second-best results are boldfaced and underlined, respectively. ↑: higher is better; ↓: lower is better. -: unavailable entry.

| Model              |              |           | FB15k-237 |           |           | WN18RR       |           |           |           |           |  |
|--------------------|--------------|-----------|-----------|-----------|-----------|--------------|-----------|-----------|-----------|-----------|--|
|                    | # Tr. Params | MRR↑      | Hits@1↑   | Hits@3↑   | Hits@10↑  | # Tr. Params | MRR↑      | Hits@1↑   | Hits@3↑   | Hits@10↑  |  |
| TransE [23]        | 2M           | .310      | .218      | .345      | .495      | 21M          | .232      | .061      | .366      | .522      |  |
| RotatE [26]        | 15M          | .338      | .241      | .375      | .533      | 20M          | .476      | .428      | .492      | .571      |  |
| TuckER [56]        | 11M          | .358      | .266      | .394      | .544      | 9M           | .470      | .443      | .526      | .526      |  |
| CompGCN [28]       | 10M          | .355      | .264      | .390      | .535      | 12M          | .479      | .443      | .494      | .546      |  |
| DAN [15]           | -            | .354      | .261      | -         | .544      | -            | .458      | .422      | -         | .537      |  |
| CoKE [29]          | 10M          | .364      | .272      | .400      | .549      | 17M          | .484      | .450      | .496      | .553      |  |
| KG-BERT [14]       | 110M         | -         | -         | -         | .420      | 110M         | .216      | .041      | .302      | .524      |  |
| StAR [38]          | 355M         | .296      | .205      | .322      | .482      | 355M         | .401      | .243      | .491      | .709      |  |
| KGLM [40]          | 355M         | .289      | .200      | .314      | .468      | 355M         | .467      | .330      | .538      | .741      |  |
| FTL-LM [39]        | 125M         | .348      | .253      | .386      | .521      | 125M         | .543      | .452      | .637      | .773      |  |
| DET [30]           | 16M          | .376      | .281      | -         | .560      | 24M          | .507      | .465      | -         | .585      |  |
| KG-Llama-7b [42]   | -            | -         | -         | -         | -         | 13M          | -         | .242      | -         | -         |  |
| GPT 3.5 Turbo [41] | -            | -         | .267      | -         | -         | -            | -         | .212      | -         | -         |  |
| KICGPT [10]        | -            | .412      | .327      | .448      | .554      | -            | .549      | .474      | .585      | .641      |  |
| MKGL               | 20M          | .415±.002 | .325±.004 | .454±.001 | .591±.001 | 20M          | .552±.002 | .500±.005 | .577±.003 | .656±.002 |  |

## F.4 Different Encoders

We conduct experiments to explore the impact of different encoders in the retrievers. The results are depicted in Figure [7.](#page-18-1) We find that the MKGL is not highly sensitive to the choice of encoders. The performance when using GAT [\[50\]](#page-12-3) is slightly lower than when using PNA.