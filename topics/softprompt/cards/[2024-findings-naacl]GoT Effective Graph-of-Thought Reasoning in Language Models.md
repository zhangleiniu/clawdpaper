# GoT: Effective Graph-of-Thought Reasoning in Language Models

### Quick Facts
- **Task**: Complex textual and multimodal reasoning (Question Answering)
- **Category**: Large Language Model Reasoning / Prompting Strategy / Graph Neural Networks
- **Contribution Type**: Method
- **Keywords**: Graph-of-Thought, Chain-of-Thought, Multimodal Reasoning, Large Language Models, Graph Neural Networks

### Research Gap
Previous research relies heavily on Chain-of-Thought (CoT) prompting to unlock the reasoning capabilities of Large Language Models, modeling human logic strictly as sequential, linear thought chains. This approach fundamentally ignores the non-linear, leaping, and highly connected structural nature of human deductive reasoning, severely limiting the model's ability to grasp complex structural relationships and combinatorial thoughts.

### Proposed Method

**High-Level Intuition**
To overcome the limitations of strictly linear sequential prompting, this paper models the cognitive reasoning process as a continuous thought graph rather than a discrete chain. The core idea is that human thinking connects and recombines concepts in a highly non-sequential manner. By extracting thought units as nodes and their deductive relationships as edges, and subsequently encoding this topology via a Graph Attention Network, the model integrates structural and deductive context directly into the latent space. This allows the language model to synthesize visual, textual, and complex topological cues simultaneously, mimicking the sudden conceptual leaps and deductive combinations characteristic of advanced human problem-solving.

**Step-by-Step Pipeline**
The authors implement a two-stage reasoning framework comprising a "Rationale Generation" stage and an "Answer Generation" stage. Each stage executes the following detailed sequence:

1. Input Aggregation: In the first stage, the input consists of the textual question, context, choices, and (if applicable) image captions. In the second stage, the previously generated reasoning rationales are concatenated to this input string to provide deep contextual grounding.
2. Graph Construction (Extract-Cluster-Coreference): The text is processed through an Open Information Extraction (OpenIE) system to extract subject-verb-object deductive triplets. These triplets form the raw, discrete thought graph, where subjects and objects serve as nodes, and verbs dictate the relational edges. 
3. Coreference Resolution: To densify the graph and make it functionally deductive, Stanford CoreNLP identifies nodes referring to the same entity. These coreferent nodes are collapsed and replaced by the most representative mention, ensuring that distinct logical propositions are correctly linked by shared entities.
4. Independent Modality Encoding: The raw textual input is encoded using a standard Transformer encoder. Simultaneously, if the task is multimodal, raw visual features are extracted using a Vision Transformer (ViT).
5. Graph Encoding: Special separator tokens are prepended to the extracted graph nodes. The text encoder processes these to generate initial node embeddings. A multi-head Graph Attention Network (GAT) then iteratively updates these node representations by aggregating features exclusively from their topological neighbors, creating a structure-aware thought graph representation.
6. Feature Alignment and Gated Fusion: The model utilizes a single-head cross-attention mechanism to spatially align the base text representation with both the graph representation and the image representation. A learnable gated fusion network then dynamically calculates weighting parameters to merge the text, visual, and graph representations into a single unified feature matrix.
7. Decoding: The fully fused representations are passed into a Transformer decoder. In the first stage, the decoder outputs a logical rationale. In the second stage, the decoder outputs the final correct answer choice.

**Mathematical Foundation**
- Text encoding objective: $H^T = \{h_0, h_1, ..., h_l\} = \mathbf{Encoder}_{\mathsf{text}}(S)$
- Vision feature projection: $H^{I} = \mathbf{W_{I}Encoder_{vision}}(I)$
- Graph attention calculation: $\alpha_{ij} = \mathbf{Softmax}(q_{ij}) = \frac{\exp(q_{ij})}{\sum_{k \in \mathcal{K}_i} \exp(q_{ik})}$
- Graph node update rule: $h_i^{g\prime} = \mathbf{GELU}\left(\sum_{j\in\mathcal{K}_i} \alpha_{ij} \mathbf{W} h_j^s\right)$
- Cross-attention for graph alignment: $\mathbf{H}^{\mathbf{G}} = \mathbf{Softmax} \left( \frac{H^T H^{G \top}}{\sqrt{d}} \right) H^G$
- Cross-attention for image alignment: $\mathbf{H}^{\mathbf{I}} = \mathbf{Softmax} \left( \frac{H^T H^{I \top}}{\sqrt{d}} \right) H^I$
- Multimodal gated fusion weight: $\lambda = \text{Sigmoid} \left( W_T H^T + W_I \mathbf{H}^I + W_G \mathbf{H}^G \right)$
- Final fused representation state: $H = (1 - \lambda) \cdot H^T + \lambda \cdot \mathbf{H}^{\mathbf{I}} + \lambda \cdot \mathbf{H}^{\mathbf{G}}$

### Model / Architecture
The architecture is fundamentally a multimodal encoder-decoder network built upon the T5 (Text-to-Text Transfer Transformer) backbone, specifically initialized with FLAN-Alpaca weights. 
- The standard architecture is retained for the primary textual reasoning component.
- For vision, the architecture incorporates a pre-trained ViT-large (or DETR in ablation studies) patch-level feature extractor, followed by a trainable linear projection layer.
- The most critical novel addition is the Graph-of-Thought (GoT) Encoder module. This module comprises a multi-head Graph Attention Network (GAT) layered with a Feed-Forward Neural Network. It actively interacts with the T5 text encoder by relying on T5's hidden states for initial node embeddings, which the GAT then spatially updates.
- Finally, the architecture introduces a custom gated fusion mechanism right before the decoder. This layer dynamically balances the combination of standard text hidden states with the attention-aligned outputs of the vision and graph encoders, dictating how much structural versus textual information the decoder requires to generate the next token.

### Core Innovation
Unlike previous works that constrain reasoning to linear natural language sequences or explore tree-based search paths discretely, this method autonomously extracts a semantic deductive structure from raw text using OpenIE, converts it into a continuous graph representation via a GAT, and fuses this topology directly into the language model’s latent space to facilitate non-linear reasoning.

### Related Work Positioning
- This paper heavily builds upon foundational reasoning frameworks like Chain-of-Thought (Wei et al., 2022a) and Auto-CoT (Zhang et al., 2022).
- It is a direct successor to Multimodal-CoT (Zhang et al., 2023), adopting its two-stage generating paradigm and gated fusion technique but expanding the modality to include structural graphs.
- It positions itself concurrently with Tree-of-Thoughts (ToT) (Yao et al., 2023). 
- It differentiates itself from all these approaches by explicitly modeling human thought as a continuous, dense graph injected into the model's latent representation, rather than generating discrete tree-like search sequences or relying entirely on unstructured natural language generation.

### Evaluation
- **Datasets**: 
  - AQUA-RAT (text-only algebraic word problems, ~100k training samples, sourced from Ling et al., 2017).
  - ScienceQA (multimodal science questions spanning natural, social, and language sciences, ~21k samples, sourced from Lu et al., 2022).
- **Metrics**: 
  - Accuracy (%) for the final answer prediction.
  - BLEU-1, BLEU-4, and ROUGE-L for measuring the quality of the generated rationales.
  - Cosine Similarity for evaluating the semantic alignment of generated text.
- **Baselines**:
  - Zero-Shot and Zero-Shot-CoT (Kojima et al., 2022)
  - Few-Shot and Manual-CoT (Wei et al., 2022b)
  - Auto-CoT (Zhang et al., 2022)
  - UnifiedQA (Lu et al., 2022)
  - GPT-3.5 and GPT-4 CoT Prompting
  - Multimodal-CoT (Zhang et al., 2023)
- **Superiority Claim**: The proposed GoT framework consistently outperforms all text-only and multimodal baselines. Notably, under the ScienceQA multimodal setting, GoT-T5-base achieves 87.59% accuracy, completely surpassing the identically sized Multimodal-CoT by 2.40% and outperforming human baselines. The superiority is most pronounced in higher-grade questions (grades 7-12) where complex deduction is required, and on social science questions, demonstrating that graph features explicitly benefit complex logical disambiguation.

### Pros & Cons
**Strengths**
- Highly parameter-efficient: By embedding structural intelligence directly into the network via the GAT, a fine-tuned 738M parameter model (T5-large) achieves reasoning performance comparable to or exceeding massive 175B parameter zero-shot and few-shot LLMs.
- Robust to textual noise: By relying on a structural thought graph for deductive reasoning, the model demonstrates a high tolerance to erroneous intermediate rationales, assigning low attention weights to contradictory or irrelevant nodes and preserving the correct logical path.

**Limitations**
- The framework heavily relies on external, non-differentiable deterministic pipelines—namely Open Information Extraction (OpenIE) and Stanford CoreNLP—which introduces a hard dependency on potentially noisy, imperfect extraction heuristics that can misguide the language model.
- Constructing and encoding thought graphs adds significant computational overhead. Compared to the baseline Multimodal-CoT, the additional GAT processing and graph extraction algorithms result in slower overall inference times (dropping from 16.33 to 13.38 evaluation samples per second) and require more intensive training resources.
- Graph construction in the first stage relies only on the question and choices, which often yields a sparse graph with limited deductive utility, reducing the method's impact on initial rationale generation compared to the second stage of answer generation.

### Future Directions
- Developing an end-to-end differentiable graph generation module entirely native to the language model, removing the dependency on external OpenIE and coreference resolution systems.
- Optimizing the computational efficiency of the Graph Attention Network and feature fusion layers to reduce the inference latency penalty currently associated with GoT.
- Exploring methods to dynamically expand or retrieve additional external graph nodes during the initial rationale generation stage to compensate for sparse input contexts.
- Investigating the applicability of Graph-of-Thought latent reasoning in strictly generative or creative tasks beyond multiple-choice question answering.