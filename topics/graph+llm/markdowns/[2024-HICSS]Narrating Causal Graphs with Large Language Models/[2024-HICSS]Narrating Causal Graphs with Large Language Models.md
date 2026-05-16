# Narrating Causal Graphs with Large Language Models

Atharva Phatak Lakehead University, Thunder Bay, ON, Canada phataka@lakeheadu.ca

Ameeta Agrawal, Aravind Inbasekaran Portland State University, Portland, OR, USA {ameeta,ai23}@pdx.edu

Vijay K. Mago York University, Toronto, ON, Canada vmago@yorku.ca

Philippe J. Giabbanelli Miami University, Oxford, OH, USA giabbapj@miamioh.edu

# Abstract

*The use of generative AI to create text descriptions from graphs has mostly focused on knowledge graphs, which connect concepts using facts. In this work we explore the capability of large pretrained language models to generate text from causal graphs, where salient concepts are represented as nodes and causality is represented via directed, typed edges. The causal reasoning encoded in these graphs can support applications as diverse as healthcare or marketing. Using two publicly available causal graph datasets, we empirically investigate the performance of four GPT-3 models under various settings. Our results indicate that while causal text descriptions improve with training data, compared to fact-based graphs, they are harder to generate under zero-shot settings. Results further suggest that users of generative AI can deploy future applications faster since similar performances are obtained when training a model with only a few examples as compared to fine-tuning via a large curated dataset.*

### Keywords: Causal Map, Generative AI, GPT, Pre-Trained Large-Scale Language Model

# 1. Introduction

Large-scale pre-trained language models (LLMs) such as ChatGPT have recently been at the forefront of generative AI. By accomplishing a variety of tasks, these models save time for human users. They provide an accessible technology, as users do not require expertise in natural language processing (NLP). For example, GPT-based solutions can be integrated in information systems to create summaries (Ma et al., [2023\)](#page-8-0), which is faster than asking humans to read a large textual input and does not require expertise in abstractive summarization algorithms. There is also a strong interest in using these models to perform *causal reasoning*, as it has potential to improve both customer experience and intention to use chatbots in areas such as healthcare information systems (Yu, [2021\)](#page-9-0) or marketing (Bialkova, [2023\)](#page-7-0). In a classic example, if a user asks "What will happen to my headache if I take an aspirin?" then the chatbot needs a causal model to suggest that the headache will be gone (Bishop, [2021\)](#page-7-1). However, AI practitioners have noted that causality in LLMs is a nascent research field, so companies may currently struggle to effectively integrate LLMs by treating them over-confidently as human-level intelligence (C. Zhang et al., [2023\)](#page-9-1). This has important implications, as exemplified by a recent case in which a user found the causal reasoning of a chatbot so convincing that he followed it to the letter, even when the chatbot encouraged him to commit suicide (Atillah, [2023\)](#page-7-2). It is thus essential to assess and improve causal reasoning in LLMs (Kıcıman et al., [2023\)](#page-8-1), such that we evaluate the limitations of their application and potentially add causal information to their training set.

Given that causality focuses on connecting antecedents to their consequences, a directed graph is a frequently used structure in causal research. Commonly employed types of graphs for generative AI include the following: *ontologies* (which possess attributes, classes, and events), where edges can be labeled as a subclass or a cause; *knowledge graphs* or semantic networks as used in WebNLG (T. Wang et al., [2023\)](#page-8-2), where edges are labeled by words (see Figure [2\)](#page-1-0); and *causal maps* (Shrestha et al., [2022\)](#page-8-3), where edges are typed/labeled as positive or negative (see Figure [1\)](#page-1-1). In this paper, we assess how much (if any) data is necessary to a LLM in generating sentences with the right type of causal effect. That is, we use GPT-3 to transform causal maps into textual outputs that must have the appropriate causal increase or causal decrease.

Generating sentences from a graph is known as *graph-to-text* generation, which is a subtask of data-to-text generation. Recent studies in graph-to-text have shown that a causal graph could be transformed into fluent textual outputs (Shrestha et al., [2022\)](#page-8-3), as captured by both automatic metrics and manual assessments (both of which are also employed in the present study). However, these works also relied on many additional pairs of examples (i.e., input graph and desired text) in order to train GPT-3 both on the application domain and on the causality encoded in the graphs. By examining whether this work-intensive fine-tuning can be reduced (few-shot learning) or eliminated altogether (zero-shot), our work contributes to lessening the burden on users and thus makes it possible to turn the wide array of available causal maps (B. Wang and Giabbanelli, [2023\)](#page-8-4) into text.

The main contributions of our work are twofold:

- We evaluate the possibility of transforming causal graphs to text *without* having to specify causality. Our results are provided on two causal datasets, three different training settings (zero-shot, few-shot, and fine-tuned), and four GPT-3 models.
- We contrast results using both automatic performance metrics and human evaluations.

The remainder of this paper is organized as follows. In section [2,](#page-1-2) we succinctly review the context leading to the creation of causal maps and provide a brief background on LLMs. We present our methods and datasets in section [3.](#page-2-0) Our results are presented in section [4,](#page-5-0) including our performances and an assessment of the differences between our approach and prior works. These results are discussed in section [5](#page-6-0) to address our central question: can a large language model such as GPT-3 act as a causal learner, or do we need to manually convey causation?

# <span id="page-1-2"></span>2. Background

#### 2.1. Causal Maps

A *causal map* is a representation of a system as a graphical model (de Pinho, [2017\)](#page-7-3), where salient concepts are captured as labeled nodes (e.g., 'financial insecurity', 'homelessness'), and causality is represented via directed, typed edges (e.g., financial insecurity <sup>+</sup>−→ homelessness). While a *knowledge graph*

<span id="page-1-1"></span>Figure 1: Sample graphs from Obesity dataset. The linearized representations of instances would be: <S> <H> nutrition <POS> <T> consumption of fruits and vegetables<H> nutrition <POS> <T> nutrition education hours<H> consumption of fruits and vegetables <NEG> <T> obesity<H> consumption of fruits and vegetables <POS> <T> social support for eating fruits and vegetables<H> consumption of fruits and vegetables <NEG> <T> lack of knowledge of benefits to eating fruits and vegetables <E>.

<span id="page-1-0"></span>Figure 2: Sample graph from WebNLG dataset.

describes factual knowledge in the form of relations between entities, a causal map is a specific case in which relations can take two values and knowledge is *subjective* since it provides the perspectives of an individual. These maps are often produced in the context of *participatory modeling* (Quimby and Beresford, [2022\)](#page-8-5), where participants (e.g., stakeholders, experts, community members) share their views as individual causal maps which are then aggregated to obtain a comprehensive view. Although the method of causal mapping is often chosen because it allows to elicit perspectives in a transparent manner with participants (Voinov et al., [2018\)](#page-8-6), the *product* may no longer be transparent as participants struggle to interact with maps (Giabbanelli and Vesuvala, [2023\)](#page-8-7). This has motivated prior works in converting maps into text, as a more universally accessible format (Shrestha et al., [2022\)](#page-8-3).

### 2.2. Graph-to-text Generation

Early neural models to generate text descriptions from graphs were mostly fully supervised requiring large annotated datasets, and included architectures such as sequence-to-sequence, graph transformer (T. Wang et al., [2020\)](#page-8-8), heterogeneous graph transformer (Yao et al., [2020\)](#page-8-9), and graph encoder-decoder (Shi et al., [2020\)](#page-8-10). Recent progress on generative pre-trained language models (PLMs) has achieved impressive results in graph-to-text generation. (Mager et al., [2020\)](#page-8-11) were the first to employ a decoder-only PLM (GPT-2) to transform Abstract Meaning Representation graphs (directed trees that form whole sentences) into text (Radford et al., [2018\)](#page-8-12). This was followed by (Ribeiro et al., [2020\)](#page-8-13) who investigated the impact of different task-adaptive pretraining strategies for two encoder-decoder PLMs including the popular BART (Bidirectional and Auto-Regressive Transformer) and T5 models. In particular, they showed that approaches based on PLMs outperformed those explicitly encoding graph structure.

An emerging research area has been to control the generated text such that it expresses a set of user-desired attributes. (Hu and Li, [2021\)](#page-8-14) focus on controllable text generation from a causal perspective with the primary objective of reducing bias in the text generated by various conditional models. (Z. Li et al., [2021\)](#page-8-15) proposed causal generation models utilizing transformers. They constructed a corpus called CausalBank, which consists of 314 million cause-effect pairs. This corpus was used to train the model, enabling the generation of cause and effect relationships given initial words in a sentence. Note that there are now several studies that examine causality in generative AI and obtain seemingly contradictory results. This is partly explained by the *different tasks* used across studies (Kıcıman et al., [2023\)](#page-8-1). Some studies strive to generate text that learns the whole causal graph (i.e., counterfactuals) while others may provide all pairs of related concepts and only expect the generator to correctly identify which concept is the antecedent and which one is the consequent. We thus emphasize the importance of being specific with respect to the causal task of interest (Section [3.1\)](#page-2-1).

Recent work has also focused on data-to-text generation under few-shot setting (J. Li et al., [2021\)](#page-8-16), zero-shot setting (Kasner and Dusek, [2022\)](#page-8-17) and ˇ any-shot setting (Xiang et al., [2022\)](#page-8-18). These different settings are also explored in the present manuscript. Among notable works, (Chen et al., [2020\)](#page-7-4) proposed a knowledge-grounded pre-training framework and evaluated it under fully-supervised, zero-shot, and few-shot settings. (Hoyle et al., [2020\)](#page-8-19) explored scaffolding objectives in PLMs (T5) and showed gains in low-resource settings.

Most of the previous methods have studied graph-to-text generation through widely-used datasets such as WebNLG (Gardent et al., [2017\)](#page-8-20), hence we include this dataset in our study to allow for comparison. Complementary to prior work, we focus on *causal datasets* which contain facts that are often not explicitly stated in knowledge graphs.

# <span id="page-2-0"></span>3. Methods

# <span id="page-2-1"></span>3.1. Problem Description

A causal graph G = (V, E) consists of a set of entities (the nodes V ) and relations (the edges E). Each entity v ∈ V has a label, which can be composed of multiple words and is usually a noun (e.g., nutrition, consumption of fruits and vegetables). Each relation is directed since it encodes causality and it can be of only two types (positive, negative). Given a causal graph G, our goal is to generate a set of sentences S = {s1, s2, . . . , sn} that describes the graph in natural language text. For example, given the graph in Figure [1,](#page-1-1) sentences could be as follows:

Increasing nutrition education improves the consumption of fruits and vegetables, which prevents obesity and provides social support to consume such foods. As individuals eat more fruits and vegetables, there is also a lesser lack of knowledge about the associated benefits. Another consequence of a rise in nutrition education is that more hours will be spent on this topic.

The simplest solution would be to turn every edge

A type −−→ B into a sentence *A increases/decreases B*, which would achieve perfect scores in all automatic metrics since the output would be grammatically correct, contain the data present in each edge, and does not create noisy data (i.e., hallucinate). However, such a template-based approach would be unpleasant for humans to read. In contrast, Generative AI solutions are expected to express causality in diverse ways (e.g., improves, lessens, augments), combine edges into single sentences when there is a shared root node, or express a sequence of edges (i.e., a path) in one sentence to form a logical thread. The downside is a potential decrease in various metrics, particularly as approximations may ignore the type of causality or some edges entirely, or hallucinate due to the reliance on deep neural networks.

### 3.2. Data Pre-Processing

Since a text description is linear (read from left-to-right) but a graph can contain *cycles*, the graph is first decomposed into a series of acyclic components. The decomposition is not a simplification, as the union of all components should be equal to the input graph. Consequently, any loss of information in the text output would be attributable to the NLG step rather than to pre-processing. To preserve information while decomposing the graph into acyclic components, it may be necessary to include some nodes or edges in multiple components. For example, consider A → B → C → A. This could be split into A → B → C and C → A, hence C appears in both components. This redundancy is adequate for NLG tasks, since sentences on a given topic could also repeat some concepts or important causal statements. In our example from section 3.1, nutrition education was present in multiple sentences. Prior research has provided algorithms to obtain such a 'linearized representation' of a graph and showed that small graph sizes (less than 10 nodes) perform best for NLG tasks (Shrestha et al., [2022\)](#page-8-3). We thus used the algorithm published in this prior work and followed their recommendation to create small components. We emphasize that the focus of our work is on generating sentences without having to specify the causality, and with lesser or no training data.

#### 3.3. Experimental Approach

While many PLMs can be used for text generation, we use four variants of OpenAI's GPT-3 models[1](#page-3-0) (Brown et al., [2020\)](#page-7-5): Davinci (175 billion parameters), Curie (6.7B), Babbage (1.3B), and Ada (350M). These models are used via a 2 × 3 experimental approach consisting of 2 versions of the input data (with/without expressed causality) and 3 learning settings (fine-tuning, few shot, zero shot), detailed below. The pseudocode for our methods is provided in the Appendix.

We considered two versions of the input. The first version is produced directly by the pre-processing step explained in section 2.2, which includes causal tags. In our modified second version, we exclude causal tags by replacing ⟨P OS⟩ and ⟨NEG⟩ with a generic causal connector. These two input versions allow us to test whether the generative AI is capable of inferring the type of causality. In each version, we added a pipe character (|) as a delimiter between each entity relation, such that the edges were clearly segmented in the input.

We also evaluated three training settings (see Figure [3\)](#page-3-1), to examine how much data was necessary for

<span id="page-3-1"></span>Figure 3: We had three training settings (fine-tuned, few shot, zero shot) and four variants of GPT-3 models.

a generative AI to infer causality. The most common setting is to create a fine-tuned model by training a PLM using a task-specific dataset, which we constructed for this experiment as detailed below. The effect of fine-tuning is that a model improves its performances by updating its weights. The OpenAI API recommends to fine-tune the models for a short amount of epochs. We observed that smaller GPT models (Ada, Babbage) had poor results for 1 or 2 epochs, hence we used 5 epochs for all models to guarantee that results reach a plateau.

The second setting reduces the training set via a few-shot approach. Instead of a large number of training samples, only k samples are chosen, where k depends on the model's context size. That is, GPT has a maximum input length limit (i.e., context length of 2048 tokens), so the set of all examples must fit within this limit; the more context is required when providing an example, the fewer examples can fit. Previous works have used very different amounts of examples depending on their length. For instance, one study used 5 examples (Agrawal et al., [2022\)](#page-7-6), another varied from 1 to 16 examples (Yang et al., [2022\)](#page-8-21), and a third tested up to 100 examples before running out of tokens (Moradi et al., [2021\)](#page-8-22). In our case, we use 3 examples randomly selected from the wider pool used in fine-tuning, hence we employ a *strict* few-shot setting.

<span id="page-3-0"></span><sup>1</sup><https://openai.com/api/>

<span id="page-4-1"></span>

| Dataset | Input                                                                                                                                                                                                                           | Text Description                                                                                                                                                                                                  |
|---------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Suicide | ⟨S⟩⟨H⟩ ACEs of parents ⟨POS⟩ ⟨T⟩ Parental<br>risk factors⟨E⟩<br>⟨S⟩⟨H⟩Peers<br>you<br>can<br>talk<br>to⟨POS⟩⟨T⟩Protective environment⟨E⟩                                                                                        | More ACEs of parents increases parental risk<br>factors.<br>Having more peers you can talk to can create<br>protective environment.                                                                               |
| Obesity | ⟨S⟩⟨H⟩<br>Obesity<br>awareness<br>programs⟨POS⟩<br>⟨T⟩nutrition<br>education⟨H⟩Obesity<br>awareness<br>programs⟨POS⟩community<br>partnerships⟨E⟩<br>⟨S⟩⟨H⟩ routine practices in hospital ⟨NEG⟩<br>⟨T⟩breastfeeding knowledge⟨E⟩ | Obesity<br>awareness<br>programs<br>can<br>develop<br>knowledge about nutrition and also community<br>partnerships.<br>Improving<br>routine<br>practices<br>in<br>hospitals<br>decreases breastfeeding knowledge. |

Table 1: Sample instances from the causal graph datasets

<span id="page-4-0"></span>

Figure 4: Example of zero-shot prompt.

The third setting is zero-shot, where the model is only given a natural description of the task along with a test query (see Figure [4\)](#page-4-0). This is the most challenging setting, as it tests whether PLMs have encoded causal relationships between entities without needing any kind of domain-specific support from the user.

GPT models have one key parameter, known as temperature. Intuitively, it controls the 'creative randomness' of the model. When temperature is low, outputs will be less varied because the model will always output the words that have the highest probability. As temperature is increased, the model can select words that have a lower probability, thus leading both to more varied outputs but also to an increased risk of being offtopic. For each of the 3 × 2 configurations and four GPT models, we performed experiments on two different temperature levels (0.6 and 0.8). As described in the next section, each experiment took place on two different causal datasets, to measure the effect of the application domain onto the results. In summary, we have a total of 2 inputs × 3 learning settings × 2 temperatures × 2 datasets, that is, 24 experiments.

#### 3.4. Datasets

We used two causal maps provided on open repositories: a map on *youth suicide* in the U.S. with 361 nodes and 946 edges (Giabbanelli et al., [2022\)](#page-8-23)

<span id="page-4-2"></span>

| Dataset | Train | Validation | Test |
|---------|-------|------------|------|
| Suicide | 328   | 83         | 177  |
| Obesity | 349   | 88         | 188  |

Table 2: Statistics of the datasets.

and a smaller map on *obesity* with 98 nodes and 177 edges (Drasic and Giabbanelli, [2015\)](#page-7-7). The maps are available at<https://osf.io/7nxp4/> and [https://osf.io/](https://osf.io/7ztwu/) [7ztwu/,](https://osf.io/7ztwu/) respectively. The youth suicide map was created by interviewing 15 experts, while the obesity map was developed by 19 experts. In both cases, experts representing a diverse array of fields were interviewed one-on-one, and their individual maps were merged to arrive at the final map. The merging process ensures that a concept appears only once in the entire map. We divided each map into small parts of 2 up to 4 nodes so that each part can be described in a sentence of tolerable length. To create a training dataset for each map, we employed a team of 8 human annotators who independently wrote descriptive sentences for each part. Sentences were then extracted and the list was reduced to promote variations in style. As a result, the generated dataset includes 588 graph-sentence pairs for the suicide map and 625 pairs for the obesity map. Table [1](#page-4-1) presents sample instances from the datasets, while the dataset splits used in our experiments are shown in Table [2.](#page-4-2)

# 3.5. Evaluation Metrics

We use several automatic metrics as well as human readers to evaluate the quality of the generated text descriptions. For the automatic evaluation, we relied on widely-used reference-based metrics where the model generated output is compared to the human-written reference text. We considered four evaluation metrics. *ROUGE-L* calculates the longest

<span id="page-5-5"></span>

| Dataset | Training | Model   | RougeL |        | METEOR |        | BERTScore |        | QuestEval |        |
|---------|----------|---------|--------|--------|--------|--------|-----------|--------|-----------|--------|
|         |          |         | Tags   | NoTags | Tags   | NoTags | Tags      | NoTags | Tags      | NoTags |
|         |          | Ada     | 0.583  | 0.577  | 0.426  | 0.413  | 0.977     | 0.976  | 0.588     | 0.561  |
|         | FT       | Babbage | 0.588  | 0.585  | 0.433  | 0.427  | 0.977     | 0.976  | 0.561     | 0.562  |
|         |          | Curie   | 0.588  | 0.580  | 0.440  | 0.423  | 0.977     | 0.976  | 0.594     | 0.574  |
|         |          | Davinci | 0.665  | 0.601  | 0.444  | 0.444  | 0.978     | 0.977  | 0.602     | 0.582  |
| Obesity |          | Ada     | 0.298  | 0.312  | 0.231  | 0.279  | 0.967     | 0.966  | 0.416     | 0.391  |
|         | Few      | Babbage | 0.339  | 0.311  | 0.306  | 0.297  | 0.967     | 0.965  | 0.367     | 0.406  |
|         |          | Curie   | 0.486  | 0.434  | 0.381  | 0.359  | 0.973     | 0.971  | 0.465     | 0.476  |
|         |          | Davinci | 0.575  | 0.541  | 0.455  | 0.432  | 0.975     | 0.974  | 0.602     | 0.582  |
|         |          | Ada     | 0.201  | 0.199  | 0.188  | 0.184  | 0.957     | 0.957  | 0.298     | 0.284  |
|         | Zero     | Babbage | 0.338  | 0.328  | 0.266  | 0.267  | 0.964     | 0.964  | 0.353     | 0.360  |
|         |          | Curie   | 0.401  | 0.390  | 0.279  | 0.278  | 0.964     | 0.963  | 0.359     | 0.349  |
|         |          | Davinci | 0.422  | 0.426  | 0.361  | 0.385  | 0.967     | 0.969  | 0.413     | 0.427  |
|         |          | Ada     | 0.520  | 0.551  | 0.241  | 0.284  | 0.959     | 0.961  | 0.637     | 0.606  |
|         | FT       | Babbage | 0.671  | 0.665  | 0.489  | 0.488  | 0.981     | 0.981  | 0.646     | 0.601  |
|         |          | Curie   | 0.665  | 0.669  | 0.483  | 0.494  | 0.981     | 0.981  | 0.647     | 0.624  |
|         |          | Davinci | 0.681  | 0.677  | 0.499  | 0.490  | 0.982     | 0.981  | 0.649     | 0.627  |
| Suicide |          | Ada     | 0.270  | 0.226  | 0.205  | 0.184  | 0.967     | 0.956  | 0.353     | 0.337  |
|         | Few      | Babbage | 0.491  | 0.464  | 0.347  | 0.348  | 0.974     | 0.974  | 0.536     | 0.417  |
|         |          | Curie   | 0.547  | 0.612  | 0.422  | 0.432  | 0.976     | 0.978  | 0.569     | 0.578  |
|         |          | Davinci | 0.617  | 0.529  | 0.473  | 0.434  | 0.977     | 0.973  | 0.649     | 0.627  |
|         |          | Ada     | 0.186  | 0.174  | 0.182  | 0.177  | 0.958     | 0.957  | 0.284     | 0.285  |
|         | Zero     | Babbage | 0.383  | 0.355  | 0.282  | 0.268  | 0.967     | 0.965  | 0.369     | 0.344  |
|         |          | Curie   | 0.463  | 0.494  | 0.330  | 0.344  | 0.966     | 0.967  | 0.359     | 0.358  |
|         |          | Davinci | 0.370  | 0.429  | 0.333  | 0.367  | 0.965     | 0.967  | 0.358     | 0.383  |

Table 3: Results for generated sentences when the input is formatted with and without tags, across different training settings (fine-tuned, few-shot, and zero-shot) for four GPT-3 models sorted from smallest (Ada, 350 million parameters) to largest (Davinci, 175 billion parameters).

common subsequence overlap between the human text and model-generated text[2](#page-5-1) . *METEOR* (Metric for Evaluation of Translation with Explicit ORdering) is also an n-gram matching metric, but it accounts for semantics[3](#page-5-2) . *BERTScore* (T. Zhang et al., [2019\)](#page-9-2) focuses on semantic similarity between the reference and candidate texts[4](#page-5-3) . Finally, *QuestEval* (Scialom et al., [2021\)](#page-8-24) focuses assessing factuality [5](#page-5-4) , which is an important property for all NLG and especially so for graph-to-text generation; it has a good correlation with human ratings (W. Li et al., [2022\)](#page-8-25). All the evaluation metrics produce scores from 0 to 1, where 1 is the best match between the generated text and the human-written reference text.

We also conduct human evaluation of the outputs to assess two dimensions of quality. First, *faithfulness* measures how much of the input subgraph is reflected in the generated sentence; this score is negatively impacted when the model hallucinates. Second, *coverage* measures how much of the input is preserved in the output; this score is lower when the model operates a simplification by ignoring parts of the input. We invited two annotators and asked them to choose the best sentence for faithfulness and coverage over 20 samples. This was repeated for the two datasets, the two harder training settings (fine-tuned, zero-shot), the two forms of input (with/without causality), and the best model (i.e., the GPT-3 model with best performance on automatic metrics). To reduce the risk that annotators may miss information when reading an input as linearized text, we also generated causal graphs for each input in the same format as Figure [1.](#page-1-1) We utilized Cohen's Kappa score to calculate the inter-annotator agreement score for faithfulness and coverage in both datasets and for each training setting.

# <span id="page-5-0"></span>4. Results

Table [3](#page-5-5) shows the main results of our experiment to assess whether formatting the input linearized representation with and without tags improves the model's generated sentences, depending on the dataset, GPT-3 model size, and automatic metric. All results are presented at a temperature setting of 0.6 due to space limitation, while noting that similar results were

<span id="page-5-1"></span><sup>2</sup>[https://github.com/google-research/google-research/tree/master/](https://github.com/google-research/google-research/tree/master/rouge) [rouge](https://github.com/google-research/google-research/tree/master/rouge)

<span id="page-5-2"></span><sup>3</sup><https://github.com/wbwseeker/meteor>

<span id="page-5-3"></span><sup>4</sup>[https://github.com/Tiiiger/bert](https://github.com/Tiiiger/bert_score) score

<span id="page-5-4"></span><sup>5</sup><https://github.com/ThomasScialom/QuestEval>

<span id="page-6-1"></span>

|                    | Faithfulness  |              | Coverage   |           |  |  |
|--------------------|---------------|--------------|------------|-----------|--|--|
|                    | FT            | ZS           | FT         | ZS        |  |  |
| Suicide<br>Obesity | -0.19<br>-0.5 | 0.33<br>0.57 | -0.19<br>0 | 1<br>0.39 |  |  |

Table 4: Inter-annotator (Cohen's Kappa) agreement score for faithfulness and coverage

<span id="page-6-2"></span>

|            |       | Faithfulness | Coverage |        |  |  |
|------------|-------|--------------|----------|--------|--|--|
|            | Tags  | NoTags       | Tags     | NoTags |  |  |
| Obesity FT | 69.23 | 30.77        | 65.38    | 34.62  |  |  |
| Obesity ZS | 69.23 | 30.77        | 46.15    | 53.85  |  |  |
| Suicide FT | 57.69 | 42.32        | 61.54    | 38.46  |  |  |
| Suicide ZS | 69.23 | 30.77        | 73.08    | 26.92  |  |  |

Table 5: Results (percentage) of human annotation of comparing Tags vs. NoTags models

obtained at a higher temperature of 0.8. Davinci is the best model in all cases. Although results show that providing tags is generally beneficial, these benefits are limited and depend on additional considerations. Tags are most beneficial in fine-tuning and few-shot settings, but not having tags is best in a zero-shot learning situation. This observation is supported across the two datasets and across metrics, at the exception of measuring fine-tuning on obesity with METEOR (performances with and without tags are tied). As expected, results deteriorate as we move from fine-tuning (best results) to few-shot and then zero-shot (worst results). Interestingly, we observe only a minor deterioration when shifting from a full-training dataset to using just three instances, and a more pronounced decline when moving to a zero-shot setting.

We complemented this automatic analysis by performing a human evaluation for the results obtained by the best model, Davinci. The inter-annotator agreement score (Table [4\)](#page-6-1) shows moderate to very strong agreement under a zero-shot setting, but poor agreement between dimensions (faithfulness and coverage) in both datasets for fine-tuning. These varying levels of agreement are routinely observed in the literature (Ethayarajh and Jurafsky, [2022\)](#page-7-8), as identifying robust mechanisms for manual evaluation remains an active area of research. Within these limitations, results (Table [5\)](#page-6-2) show that human evaluators prefer the text generated by models using tags in all but one case (zero-shot learning for obesity). This manual inspection confirms the takeaway of the automatic metrics: guiding GPT-3 with causal tags leads to higher performance in general, but not necessarily under a zero-shot setting.

To further examine these results, we compared the

performances of our best model (Davinci at temperature 0.6) in our two causal datasets of suicide and obesity against performances in the classical WeBNLG dataset for graph-to-text task, which encodes facts between entities rather than the type of causality. The results (Table [6\)](#page-7-9) indicate that causal datasets lead to better performance than WebNLG when fine-tuning or in a few-shot learning setting but, interestingly, WebNLG outperforms in a zero-shot setting. This suggests that while causal relationships may be relatively easier for models to learn with limited training data, they do not appear to be *encoded* inherently in the PLM.

# <span id="page-6-0"></span>5. Discussion and Conclusions

This paper evaluates text generation specifically for causal graph representations. Using several versions of GPT-3 models and two causal datasets (obesity and suicide), we assess the models' ability to generate natural language descriptions with and without causal tags. The generated outputs are evaluated through both automatic and manual evaluation. Our results indicate that the quality of text generated from a causal map is about the same when using a full training set compared to just three examples. This is an important finding, as creating extensive training sets is particularly labor-intensive, and users would thus be able to save significant amounts of time in exchange for a small loss in performance. Zero-shot learning is a very different setting, which shows a sharp deterioration in performance and an interesting reversal since models learned best *without* using causal tags. Comparing results between causal datasets and the WebNLG dataset suggest that the generative AI tool GPT-3 is able to satisfactorily learn causality with limited training data, but it does not inherently encode causality.

There are three main limitations to this study. First, creating a full training set for a given causal map is a labor intensive process, hence only two datasets were available for the evaluation. As other research groups gradually examine the use of LLMs for causal maps and share their datasets, additional evaluations will become possible and will contribute to assessing generalizability. Second, although our results were in agreement between the two datasets for automatic metrics, we noted one discrepancy when involving human annotators – a process that is itself subject to considerable variability. Third, our results focused on evaluating the quality of *sentences*, but reports consist of paragraphs. Extending sentence-level scores over paragraphs could be realized by using the average score of individual sentences in a paragraph, but that would not evaluate the flow. Paragraph-level metrics

<span id="page-7-9"></span>

| Training | Model   | RougeL |        | METEOR |        | BERTScore |        | QuestEval |        |
|----------|---------|--------|--------|--------|--------|-----------|--------|-----------|--------|
|          |         | Tags   | NoTags | Tags   | NoTags | Tags      | NoTags | Tags      | NoTags |
|          | WebNLG  | 0.396  | 0.316  | 0.321  | 0.278  | 0.977     | 0.980  | 0.514     | 0.573  |
| FT       | Obesity | 0.665  | 0.601  | 0.444  | 0.444  | 0.978     | 0.977  | 0.602     | 0.582  |
|          | Suicide | 0.680  | 0.676  | 0.499  | 0.490  | 0.981     | 0.981  | 0.649     | 0.627  |
|          | WebNLG  | 0.399  | 0.374  | 0.185  | 0.282  | 0.975     | 0.975  | 0.510     | 0.456  |
| FS       | Obesity | 0.575  | 0.541  | 0.455  | 0.432  | 0.975     | 0.974  | 0.602     | 0.582  |
|          | Suicide | 0.617  | 0.528  | 0.472  | 0.434  | 0.977     | 0.973  | 0.649     | 0.627  |
|          | WebNLG  | 0.455  | 0.361  | 0.316  | 0.197  | 0.980     | 0.973  | 0.573     | 0.421  |
| ZS       | Obesity | 0.422  | 0.426  | 0.361  | 0.385  | 0.967     | 0.969  | 0.413     | 0.427  |
|          | Suicide | 0.369  | 0.428  | 0.332  | 0.366  | 0.964     | 0.966  | 0.358     | 0.383  |

Table 6: Comparing WebNLG against two causal datasets (Obesity, and Suicide) formatted with/without tags, across different training settings (full-shot, few-shot, and zero-shot) for GPT-3 (Davinci, with temperature 0.6).

such as Flesch-Kincaid scores have been employed for NLG, but additional metrics are needed to capture cohesiveness and factuality at the paragraph level. There is also a need for causality-specific metrics that go beyond overlap, semantic similarity, or n-gram matching. Existing metrics can score highly for texts expressing opposing causal relationships, hence we need a more precise assessment of the causal direction, type, and relationships between entities.

Our study focused on causal reasoning for *general* facts, such as the notion that an increase in traumatic events does raise the average risk of suicidal ideation across individuals. Our study of causal reasoning could thus be extended to gain a better understanding of the specific context of a user. For instance, *emotional causality* allows to relate the feelings expressed by a user to their underlying causes, which results in a more empathetic interaction. This also involves a knowledge graph, automatic evaluations (e.g., BLEU) and manual evaluations (e.g., fluency). The main differences would be about the content of the graph and the incorporation of an addition manual evaluation on the empathy expressed in the generated content (J. Wang et al., [2021\)](#page-8-26).

Finally, we examined whether LLMs could determine the causal type of a specified relation. Mathematically, we provide the structure (including the direction of each edge) and check for the polarity of the edges' labels. The ability of a LLM to perform this task is promising to support text generation focused on intervention (e.g., does taking an aspirin increase or decrease my headache?). However, this is a simpler task than determining the *direction* of each relation (e.g., A → B vs. B → A), the *level* of causality (e.g., necessary, sufficient), or even discovering the full graph (Kıcıman et al., [2023\)](#page-8-1). Additional research on such advanced tasks is necessary to support retrospective reasoning (e.g., why is my headache gone?), which is at the forefront of debates on the capacity of generative AI (Bishop, [2021\)](#page-7-1).

# References

- <span id="page-7-6"></span>Agrawal, M., et al. (2022). Large language models are few-shot clinical information extractors. *Proc. 2022 Conf. on Empirical Methods in Natural Language Processing*, 1998–2022.
- <span id="page-7-2"></span>Atillah, I. E. (2023). Man ends his life after an ai chatbot 'encouraged' him to sacrifice himself to stop climate change. *Euronews.next*.
- <span id="page-7-0"></span>Bialkova, S. (2023). I want to talk to you: Chatbot marketing integration. In *Advances in advertising research* (pp. 23–36, Vol. 12). Springer.
- <span id="page-7-1"></span>Bishop, J. M. (2021). Artificial intelligence is stupid and causal reasoning will not fix it. *Frontiers in Psychology*, *11*, 2603.
- <span id="page-7-5"></span>Brown, T., et al. (2020). Language models are few-shot learners. *Adv. Neural Inf. Process.*, *33*, 1877–1901.
- <span id="page-7-4"></span>Chen, W., Su, Y., Yan, X., & Wang, W. Y. (2020). Kgpt: Knowledge-grounded pre-training for data-to-text generation. *arXiv preprint arXiv:2010.02307*.
- <span id="page-7-3"></span>de Pinho, H. (2017). Mapping complex systems of population health. *Systems Science and Population Health*, 61–76.
- <span id="page-7-7"></span>Drasic, L., & Giabbanelli, P. J. (2015). Exploring the interactions between physical well-being, and obesity. *Can. J. Diabetes*, *39*, S12–S13.
- <span id="page-7-8"></span>Ethayarajh, K., & Jurafsky, D. (2022). How human is human evaluation? improving the gold

- standard for nlg with utility theory. *arXiv preprint arXiv:2205.11930*.
- <span id="page-8-20"></span>Gardent, C., Shimorina, A., Narayan, S., & Perez-Beltrachini, L. (2017). The webnlg challenge: Generating text from rdf data. *Proc. 10th Int. Conf. on Natural Language Generation*, 124–133.
- <span id="page-8-23"></span>Giabbanelli, P. J., Rice, K. L., Galgoczy, M. C., et al. (2022). Pathways to suicide or collections of vicious cycles? understanding the complexity of suicide through causal mapping. *Social network analysis and mining*, *12*(1), 1–21.
- <span id="page-8-7"></span>Giabbanelli, P. J., & Vesuvala, C. X. (2023). Human factors in leveraging systems science to shape public policy for obesity: A usability study. *Information*, *14*(3), 196.
- <span id="page-8-19"></span>Hoyle, A., Marasovic, A., & Smith, N. (2020). ´ Promoting graph awareness in linearized graph-to-text generation. *arXiv preprint arXiv:2012.15793*.
- <span id="page-8-14"></span>Hu, Z., & Li, L. E. (2021). A causal lens for controllable text generation. *Adv. Neural Inf. Process.*, *34*, 24941–24955.
- <span id="page-8-17"></span>Kasner, Z., & Dusek, O. (2022). Neural pipeline ˇ for zero-shot data-to-text generation. *arXiv preprint arXiv:2203.16279*.
- <span id="page-8-1"></span>Kıcıman, E., Ness, R., Sharma, A., & Tan, C. (2023). Causal reasoning and large language models: Opening a new frontier for causality. *arXiv preprint arXiv:2305.00050*.
- <span id="page-8-16"></span>Li, J., et al. (2021). Few-shot knowledge graph-to-text generation with pretrained language models. *arXiv preprint arXiv:2106.01623*.
- <span id="page-8-25"></span>Li, W., et al. (2022). Faithfulness in natural language generation: A systematic survey of analysis, evaluation and optimization methods. *arXiv preprint arXiv:2203.05227*.
- <span id="page-8-15"></span>Li, Z., Ding, X., Liu, T., Hu, J. E., & Van Durme, B. (2021). Guided generation of cause and effect. *arXiv preprint arXiv:2107.09846*.
- <span id="page-8-0"></span>Ma, C., Wu, Z., Wang, J., et al. (2023). Impressiongpt: An iterative optimizing framework for radiology report summarization with chatgpt. *arXiv preprint arXiv:2304.08448*.
- <span id="page-8-11"></span>Mager, M., et al. (2020). Gpt-too: A language-model-first approach for amr-to-text generation. *arXiv preprint arXiv:2005.09123*.
- <span id="page-8-22"></span>Moradi, M., Blagec, K., Haberl, F., & Samwald, M. (2021). Gpt-3 models are poor few-shot learners in the biomedical domain. *arXiv preprint arXiv:2109.02555*.
- <span id="page-8-5"></span>Quimby, B., & Beresford, M. (2022). Participatory modeling: A methodology for engaging

- stakeholder knowledge and participation in social science research. *Field Methods*, 1525822X221076986.
- <span id="page-8-12"></span>Radford, A., Narasimhan, K., Salimans, T., Sutskever, I., et al. (2018). Improving language understanding by generative pre-training.
- <span id="page-8-13"></span>Ribeiro, L. F., Schmitt, M., Schutze, H., & Gurevych, ¨ I. (2020). Investigating pretrained language models for graph-to-text generation. *arXiv preprint arXiv:2007.08426*.
- <span id="page-8-24"></span>Scialom, T., et al. (2021). Questeval: Summarization asks for fact-based evaluation. *arXiv preprint arXiv:2103.12693*.
- <span id="page-8-10"></span>Shi, Y., et al. (2020). G2t: Generating fluent descriptions for knowledge graph. *Proc. 43rd Int. ACM SIGIR Conf. on Research and Development in Information Retrieval*, 1861–1864.
- <span id="page-8-3"></span>Shrestha, A., Mielke, K., Nguyen, T. A., & Giabbanelli, P. J. (2022). Automatically explaining a model: Using deep neural networks to generate text from causal maps. *2022 Winter Simulation Conf. (WSC)*, 2629–2640.
- <span id="page-8-6"></span>Voinov, A., et al. (2018). Tools and methods in participatory modeling: Selecting the right tool for the job. *Environmental Modelling & Software*, *109*, 232–255.
- <span id="page-8-4"></span>Wang, B., & Giabbanelli, P. J. (2023). Identifying informative features to evaluate student knowledge as causal maps. *Int. J. Artif. Intell. Educ.*, 1–31.
- <span id="page-8-26"></span>Wang, J., Li, W., Lin, P., & Mu, F. (2021). Empathetic response generation through graph-based multi-hop reasoning on emotional causality. *Knowledge-Based Systems*, *233*, 107547.
- <span id="page-8-2"></span>Wang, T., Shen, B., Zhang, J., & Zhong, Y. (2023). Improving plms for graph-to-text generation by relational orientation attention. *Neural Processing Letters*, 1–17.
- <span id="page-8-8"></span>Wang, T., Wan, X., & Jin, H. (2020). Amr-to-text generation with graph transformer. *Transactions of the Association for Computational Linguistics*, *8*, 19–33.
- <span id="page-8-18"></span>Xiang, J., Liu, Z., Zhou, Y., Xing, E. P., & Hu, Z. (2022). Asdot: Any-shot data-to-text generation with pretrained language models. *arXiv preprint arXiv:2210.04325*.
- <span id="page-8-21"></span>Yang, Z., et al. (2022). An empirical study of gpt-3 for few-shot knowledge-based vqa. *Proc. AAAI Conf. on Artificial Intelligence*, *36*(3), 3081–3089.
- <span id="page-8-9"></span>Yao, S., Wang, T., & Wan, X. (2020). Heterogeneous graph transformer for graph-to-sequence learning. *Proc. 58th Annual Meeting of the*

- *Association for Computational Linguistics*, 7145–7154.
- <span id="page-9-0"></span>Yu, H. Q. (2021). Dynamic causality knowledge graph generation for supporting the chatbot healthcare system. *Proc. Future Technologies Conf. (FTC) 2020, Volume 3*, 30–45.
- <span id="page-9-1"></span>Zhang, C., et al. (2023). Causality in the time of llms: Round table discussion results of clear 2023. *Proc. Machine Learning Research*, *1*, 7.
- <span id="page-9-2"></span>Zhang, T., Kishore, V., Wu, F., Weinberger, K. Q., & Artzi, Y. (2019). Bertscore: Evaluating text generation with bert. *arXiv preprint arXiv:1904.09675*.

# Appendix: Pseudocode

The process of generating n-shot prompts is described in Algorithm [1.](#page-9-3) The M akeNShotSamples function takes two arguments as inputs, namely the path to training data (trainP ath) and the number of

#### Algorithm 1: Make N-shot Samples

```
Input: trainP ath: Path to training data,
         n: Number of input instances to select from
  the dataset
  Output: prompt: Generated prompt based on n
  Variables: trainF rame: Dataframe containing
           training data, sampled data: Dataframe
           containing n randomly sampled instances
           from trainF rame
1 Function MakeNShotSamples(trainPath, n)
     /* Read dataframe from the path */
2 trainF rame ← pd.read csv(trainPath)
     /* Randomly sample n instances from the
        dataframe */
3 sampled data ← trainF rame.sample(n)
     /* OpenAI GPT3 requires initial
        statement to give some information
        about the task. */
4 statement ←
      "Complete the given prompts" + "\n\n"
     /* Initialize prompt as empty string,
        populated later */
5 prompt ← ""
     /* Initializing separator as required
        by OpenAI GPT3 */
6 separator ← "\n \n ### \n\n"
     /* Iterate over sampled dataframe and
        create the prompt. */
7 for row in sampled data.iterrows() do
8 (sentence, completion) ←
          row["prompt"], row["completion"]
         /* Replace ⟨end⟩ tokens. */
9 completion ←
          completion.replace("⟨end⟩", "") prompt
          = prompt + ( "prompt: "
10 + sentence + "\n" + "completion: "
11 + completion + separator )
12 end
```

13 return statement + prompt

### Algorithm 2: Generate response of openAI GPT3 models

```
Input: testP ath: path to testing data,
       temperature: setting used to generate the
       outputs, model: name of openAI model to
       use, maxT okens: number of new tokens to
       generate, trainP ath: path to the training
       dataset, n: number of input instances to select
       from the dataset
```

Output: results: A dictionary consisting of outputs generated by specified OpenAI GPT3 model.

```
1 Function getResponse(trainP ath, n, testP ath,
   temperature, model, maxT okens)
     /* Get few shot input prompt */
2 prompt ←
      GenerateNShotSamples(trainP ath, n)
     /* Read dataframe from the path */
3 testF rame ← pd.read csv(testP ath)
     /* Initialize empty dictionary to store
       the results. */
4 results ← ϕ
     /* Iterate over the test prompts. */
5 for testPrompt in testF rame["prompt"] do
6 inputP rompt = prompt + "prompt: "
7 + testP rompt + "\n" +"completion: "
8 + "\n \n"
        /* Generate the output using OpenAI
          API. */
9 response ←
         openai.Completion.create(model =
10 model,prompt = inputP rompt,
11 max tokens = maxT okens,
12 temperature = temperature)
13 results ← response
14 end
15 return results
```

input instances to select from the training data (n), i.e., the number of n-shot samples. The function M akeNShotSamples generates the n-shot prompt in the format required by the OpenAI API. Lines 2 and 3 show how to read the dataframe from the given path and randomly sample n instances from the dataframe. OpenAI GPT3 models require a statement that indicates what task needs to be performed and is included in line 4. Finally, lines 7-16 populate the prompt variable (line 5) by iterating over the randomly sampled n instances and concatenating them in the format required by the API.

The function getResponse (Algorithm [2\)](#page-9-4) accepts multiple parameters and queries OpenAI API to get the response for each prompt in the test set. We initialize an empty dictionary (results) which stores the outputs generated by the model. Lines 5-16 show the process of iterating over test samples and querying the OpenAI API with the required parameters. Finally, after the results are generated for all the samples in the test set, the function returns all results in a dictionary.