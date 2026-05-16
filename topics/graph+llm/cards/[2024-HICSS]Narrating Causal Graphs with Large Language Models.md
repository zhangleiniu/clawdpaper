# Narrating Causal Graphs with Large Language Models

### Quick Facts
- **Task**: Graph-to-text generation (specifically, transforming causal maps into fluent natural language descriptions)
- **Category**: Natural Language Generation (NLG), Large Language Models (LLMs), Causal Reasoning
- **Contribution Type**: Method / Analysis
- **Keywords**: Causal Map, Generative AI, GPT, Pre-Trained Large-Scale Language Model

### Research Gap
Prior research in graph-to-text generation has predominantly concentrated on factual knowledge graphs and ontologies, where edges represent semantic facts (e.g., "is a", "located in") rather than subjective, causal dependencies. While a few recent studies have successfully mapped causal graphs to text, they relied heavily on extensive supervised fine-tuning, requiring massive amounts of paired graph-sentence examples to explicitly teach the model about domain-specific causality. Consequently, there remains a critical gap in understanding whether large language models (LLMs) inherently possess the causal reasoning capabilities required to accurately articulate causal directionality and polarity (positive/negative effects) under highly constrained, data-scarce settings such as zero-shot or strict few-shot learning environments. 

### Proposed Method

**High-Level Intuition**
The fundamental conceptual approach of this paper is to leverage the vast, latent linguistic and causal knowledge already embedded within the parameter space of massive pre-trained language models to narrate causal graphs without heavy reliance on domain-specific training. Because knowledge graphs encode objective realities and causal graphs encode subjective, directional influences (e.g., $A$ increases $B$, which decreases $C$), translating the latter requires the model to correctly identify antecedents, consequents, and their interaction polarities. Rather than building a new specialized graph neural network architecture to encode these causal maps, the authors propose an empirical pipeline that linearizes the graph structure into a string of text. By systematically exposing models to these serialized inputs with and without explicit causal tags, and under varying degrees of training data availability, the approach tests the boundary between what the model must be explicitly taught (fine-tuning) and what it can intuitively deduce (zero-shot). This methodology makes sense because it directly addresses the user burden of creating massive training corpora, investigating whether prompt engineering and inherent model scale can substitute for expensive, curated fine-tuning datasets.

**Step-by-Step Pipeline**
1. **Graph Decomposition and Preprocessing**: Causal graphs are inherently complex networks that frequently contain cyclical relationships (e.g., $A \rightarrow B \rightarrow C \rightarrow A$). Because text generation is a strictly linear, autoregressive process, feeding a cyclical graph directly into an LLM can cause recursive logical loops. The proposed pipeline first algorithmically decomposes the overarching causal map into a comprehensive series of small, acyclic subgraphs comprising 2 to 4 nodes each. To preserve the holistic integrity of the data, shared nodes are allowed to exist redundantly across multiple subgraphs (e.g., splitting a cycle into $A \rightarrow B \rightarrow C$ and $C \rightarrow A$).
2. **Input Linearization and Formatting**: The extracted acyclic subgraphs are converted into one-dimensional textual strings. To evaluate the intrinsic causal inference capabilities of the models, the authors create two distinct variations of these strings:
   - *Tagged Input*: Explicit structural tags are utilized to define the causal relationship. The antecedent is marked, followed by the specific causal polarity (e.g., `<POS>` for positive/increase, `<NEG>` for negative/decrease), and then the consequent. For instance: `<S> <H> nutrition <POS> <T> consumption of fruits <E>`.
   - *Untagged Input*: The specific polarity tags (`<POS>`, `<NEG>`) are stripped away and replaced with a generic, non-directional causal connector. A pipe delimiter (`|`) is appended to segment multiple relations clearly. This forces the LLM to rely on its pre-trained semantic weights to guess the polarity between the given nodes.
3. **Prompt Construction (Any-Shot Setting)**: The linearized strings are embedded into an instruction-based prompt template.
   - *Fine-Tuning*: The model is trained on hundreds of graph-text pairs over 5 epochs to update its internal weights.
   - *Few-Shot Learning*: To accommodate the strict 2048-token context length of GPT-3, exactly $k=3$ random demonstration examples are dynamically sampled from the training corpus and prepended to the final test prompt.
   - *Zero-Shot Learning*: The model receives no examples; the prompt contains only the task instruction and the isolated linearized graph string.
4. **Autoregressive Text Generation**: The constructed prompts are passed via API to pre-trained transformer models. The generation is regulated by testing multiple thermal parameters (temperature $= 0.6$ and $0.8$) to measure the trade-off between deterministic adherence to the graph structure and lexical diversity in the output narration.

**Mathematical Foundation**
The paper formulates the problem using standard graph theory and autoregressive generation definitions, relying on OpenAI's proprietary model implementations rather than introducing novel loss functions. 
- Graph Definition: $G = (V, E)$ where $V$ are nodes (entities) and $E$ are directed, typed causal edges.
- Target Output Space: $\mathcal{S} = \{s_1, s_2, ..., s_n\}$ representing the set of natural language sentences describing $G$.
- Non-trivial model architectures or novel objective functions: N/A

### Model / Architecture
- **Model type and variant**: The study strictly utilizes four decoder-only, autoregressive transformer variants from the OpenAI GPT-3 family. These models are scaled by size: Ada (350 million parameters), Babbage (1.3 billion parameters), Curie (6.7 billion parameters), and Davinci (175 billion parameters).
- **Key components and how they interact**: The models rely on standard multi-head self-attention mechanisms to map the contextual embeddings of the linearized prompt tokens to the probability distribution of the output sequence. The input prompt provides the structural grounding, and the model's pre-trained semantic memory provides the syntactic and vocabulary framework to connect the discrete nodes into a fluent sentence.
- **Novel components**: No novel architectural modifications are introduced to the core GPT-3 transformer framework. The architectural novelty exists purely at the input formulation layer, specifically the engineering of linearized causal relationships and the systematic toggling of causal polarity tags (`<POS>`/`<NEG>`) to probe the model's un-updated latent knowledge.

### Core Innovation
The primary technical innovation of this paper is its systematic ablation of explicit causal markers (tags) during graph-to-text generation across varying data-availability conditions. Instead of treating the LLM as a passive sequence-to-sequence translator that must be heavily fine-tuned, the work probes the model as an active causal reasoning engine, demonstrating that while explicit causal tags aid fine-tuned models, they actively hinder zero-shot causal reasoning.

### Related Work Positioning
- **Preceding Papers**:
  - Ribeiro et al. (2020) - Investigating pretrained language models for graph-to-text generation (demonstrated that PLMs outperform explicit graph-encoder structures for NLG).
  - Shrestha et al. (2022) - Automatically explaining a model using deep neural networks to generate text from causal maps (proved causal maps could be converted to text but required massive fine-tuning data).
  - Mager et al. (2020) - GPT-too: A language-model-first approach for AMR-to-text generation (pioneered using decoder-only GPT-2 for graph translation).
- **Concurrent Approaches**:
  - Kıcıman et al. (2023) - Causal reasoning and large language models (exploring LLMs' capacities to discover full causal graphs).
  - Xiang et al. (2022) - Any-shot data-to-text generation with pretrained language models.
- **Differentiation**: Unlike prior graph-to-text research that focuses exclusively on factual data (WebNLG) or relies on heavily supervised, domain-specific fine-tuning, this paper explicitly isolates and evaluates the intrinsic, out-of-the-box causal reasoning capabilities of LLMs by systematically withholding explicit causal tags and training examples.

### Evaluation
- **Datasets**: 
  - *Youth Suicide Causal Map*: 361 nodes, 946 edges. Segmented into 588 graph-sentence pairs via 8 human annotators.
  - *Obesity Causal Map*: 98 nodes, 177 edges. Segmented into 625 graph-sentence pairs via human annotators.
  - *WebNLG*: Utilized as a standard factual knowledge-graph benchmark dataset for comparative performance analysis.
- **Metrics**: 
  - *ROUGE-L*: Longest common subsequence matching.
  - *METEOR*: N-gram matching accounting for semantic similarity and explicit ordering.
  - *BERTScore*: Contextual semantic similarity between generated and reference text.
  - *QuestEval*: Factuality and faithfulness assessment.
  - *Human Evaluation*: Cohen’s Kappa agreement for faithfulness (no hallucinations) and coverage (no missing information).
- **Baselines**: 
  - Standard WebNLG Text Generation Configuration (Gardent et al., 2017)
  - Fully fine-tuned template-based generation (implicit baseline)
- **Superiority Claim**: The 175B parameter Davinci model fine-tuned on explicitly tagged inputs achieves the highest absolute scores across automated metrics (e.g., ROUGE-L of 0.681). However, the paper explicitly claims that under strictly zero-shot conditions, LLMs generate more faithful and coverage-complete descriptions when they are *not* provided with explicit causal tags, indicating that rigid structural markers confuse the model's native zero-shot generalization capabilities.

### Pros & Cons
**Strengths**
- The experimental design is exceptionally rigorous, cross-evaluating combinations of model scales (Ada to Davinci), temperature settings (0.6 and 0.8), input formatting (tagged vs. untagged), and resource availability (0-shot, 3-shot, fine-tuned).
- The inclusion of QuestEval and manual human evaluations for faithfulness and coverage effectively compensates for the known weaknesses of purely lexical overlap metrics like ROUGE, which often fail to penalize subtle causal hallucinations.

**Limitations**
- The analysis relies on only two relatively specific causal datasets (obesity and youth suicide), both derived from expert participatory modeling, which drastically limits the domain generalizability of the findings to broader or more highly technical causal networks.
- The evaluation is strictly constrained to the sentence level. Generating individual sentences from 2-4 node subgraphs does not guarantee that the LLM can maintain logical cohesiveness, macro-level causal flow, or anaphora resolution when tasked with generating full, multi-paragraph reports from massive causal maps.
- There is an admitted discrepancy in inter-annotator agreement during the human evaluation phase, particularly in the fine-tuning setting, which highlights the subjective difficulty of manually evaluating generated causal texts.

### Future Directions
- **Paragraph-Level Generation and Evaluation**: Transitioning from evaluating isolated sentences to designing architectures and metrics capable of generating and scoring cohesive, multi-paragraph causal narratives, capturing narrative flow and extended logical threads.
- **Causality-Specific Automatic Metrics**: Developing entirely new automated evaluation metrics that go beyond n-gram overlap and semantic similarity to explicitly verify the mathematical polarity, causal directionality, and logical validity of the generated text against the original graph.
- **Emotional Causality and Empathy**: Integrating causal reasoning into conversational systems by mapping users' expressed emotions to underlying causal nodes, requiring models to generate responses that are both logically sound and contextually empathetic.
- **Advanced Causal Inference Tasks**: Pushing LLMs beyond basic graph narration to execute complex causal reasoning tasks, such as differentiating between necessary and sufficient causes, determining the precise direction of a relation ($A \rightarrow B$ vs $B \rightarrow A$), and engaging in retrospective counterfactual reasoning.