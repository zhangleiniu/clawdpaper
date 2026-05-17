# ReaLM: Residual Quantization Bridging Knowledge Graph Embeddings and Large Language Models

### Quick Facts
- **Task**: Knowledge Graph Completion (specifically Link Prediction and Triple Classification)
- **Category**: Large Language Models, Knowledge Graphs, Representation Learning
- **Contribution Type**: Method
- **Keywords**: Knowledge Graph Completion, Large Language Models, Link Prediction, Quantitative Code, Semantic Representation

### Research Gap
Existing Large Language Model (LLM) approaches to Knowledge Graph Completion (KGC) struggle with a fundamental semantic misalignment: the continuous entity embedding spaces of traditional Knowledge Graph models are intrinsically incompatible with the discrete, text-based token spaces of LLMs. Prior attempts either unmanageably explode the LLM's vocabulary by adding tens of thousands of unique entity tokens, force the LLM to generate natural language strings that ambiguously hallucinate outside the exact graph node set, or rely on unstable, complex joint optimization algorithms that attempt to distill graph structure directly into token embeddings.

### Proposed Method

**High-Level Intuition**
To bridge the gap between continuous graph embeddings and discrete language tokens, the core idea is to represent each graph entity not as a single massive continuous vector or a raw text string, but as a compact sequence of compositional discrete codes. By applying residual vector quantization (RVQ) to pre-trained continuous Knowledge Graph embeddings, ReaLM translates high-dimensional spatial semantics into a short, manageable sequence of integer IDs. These IDs are then added as a small set of new code tokens to the LLM's vocabulary. This allows the LLM to learn a distinct, structurally accurate "symbolic language" for graph entities without causing vocabulary explosion, and guarantees that the LLM generates valid, exact entities from the original graph.

**Step-by-Step Pipeline**
1. **Knowledge Graph Semantic Extraction**: The pipeline begins by pre-training a traditional embedding model (specifically RotatE) on the target Knowledge Graph. This yields high-quality, complex-valued continuous embeddings for every head entity, tail entity, and relation. These embeddings capture both structural graph connectivity and relational constraints.
2. **Residual Vector Quantization (RVQ)**: The continuous entity embeddings are concatenated into real-valued vectors and passed through a multi-stage residual vector quantization process. Across $S$ stages (empirically set to 32), the model maintains independent codebooks. In each stage, the residual vector from the previous step is mapped to its nearest codeword in the current codebook, and the remainder (residual) is passed to the next stage. This converts a single continuous vector into a discrete sequence of $S$ token indices.
3. **LLM Tokenization and Vocabulary Extension**: The LLM's base vocabulary is extended by adding a specific number of new `[CODE]` tokens, corresponding exactly to the discrete codewords learned during the RVQ stage. To preserve the learned graph semantics, the embeddings of these newly added tokens are initialized by summing the corresponding stage-wise continuous codewords from the RVQ codebooks. 
4. **Hybrid Prompt Construction**: For training, Knowledge Graph triples are transformed into hybrid prompts that mix natural language with the new quantitative tokens. For example, a head entity is represented by its specific sequence of 32 `[CODE]` tokens. The LLM is tasked with autoregressively generating the 32 `[CODE]` sequence corresponding to the missing tail entity.
5. **Parameter-Efficient Fine-Tuning**: The LLM undergoes fine-tuning using the standard next-token prediction objective. The original natural language token embeddings are completely frozen to prevent catastrophic forgetting of pre-trained linguistic knowledge. Meanwhile, the newly added `[CODE]` token embeddings are optimized via gradient descent, and the internal attention and feed-forward networks of the LLM are fine-tuned using Low-Rank Adaptation (LoRA).
6. **Ontology-Guided Class Integration**: To enforce semantic correctness, the exact same three-step procedure (pre-training, quantization, and LLM fine-tuning) is applied to the ontology classes of the entities. During inference, the LLM predicts both the missing entity and its semantic class. If the predicted entity does not belong to the predicted class, the prediction is filtered, and an alternative top-ranked entity that satisfies the class constraint is selected.

**Mathematical Foundation**
- RotatE scoring function: $f(h,r,t) = -\|\boldsymbol{e}_h \circ \boldsymbol{e}_r - \boldsymbol{e}_t\|$
- RotatE pre-training objective: $\mathcal{L}_{\text{RotatE}} = -\sum_{(h,r,t)\in\mathcal{F}} \log \sigma(\gamma - f(h,r,t)) - \sum_{(h',r,t')\in\mathcal{F}'} \log \sigma(f(h',r,t') - \gamma)$
- RVQ codeword assignment: $i = \arg\min_{j} \|\mathbf{res}_{s-1} - \mathbf{c}_{s,j}\|, \quad \mathbf{res}_{s} = \mathbf{res}_{s-1} - \mathbf{c}_{s,i}$
- RVQ cumulative approximation: $\mathbf{e}_{q} = \sum_{s=1}^{S} \mathbf{c}_{s,i_{s}}$
- RVQ overall optimization loss: $\mathcal{L}_{RVQ} = \underbrace{\|\boldsymbol{e} - \boldsymbol{e}_{q}\|^{2}}_{\text{reconstruction loss}} + \underbrace{\sum_{s=1}^{S} \|\text{sg}[\text{res}_{s-1}] - \mathbf{c}_{s,i_{s}}\|^{2}}_{\text{codebook loss}} + \beta \underbrace{\sum_{s=1}^{S} \left\| \mathbf{res}_{s-1} - sg[\mathbf{c}_{s,i_s}] \right\|^{2}}_{\text{commitment loss}}$
- Code token embedding initialization: $E([\mathsf{CODE}_j]) = \sum_{s=1}^{S} \mathbf{c}_{s,j}$
- LoRA internal weight adaptation: $W' = W + AB^{\top}$
- LLM fine-tuning objective: $\mathcal{L}_{\text{LLM}} = -\sum_{n=1}^{N} \log p(x_n \mid x_{< n})$

### Model / Architecture
- **Model Type**: Hybrid Decoder-only Large Language Model integrated with a continuous Knowledge Graph Embedding backbone. The specific instantiation utilizes Llama-3.2 as the generative text backbone and RotatE as the structural graph embedder.
- **Key Components**: The architecture consists of a frozen RotatE embedder, a multi-stage Residual Vector Quantizer (with $S=32$ codebooks), an expanded hybrid tokenizer capable of processing standard text and discrete graph codes simultaneously, and a LoRA-adapted LLM architecture.
- **Novel Components**: The primary architectural change is the extension of the LLM's embedding layer with explicit quantitative code tokens (`[CODE]`) whose weights are uniquely initialized via cross-stage summation of RVQ codebooks. Additionally, the architecture features a parallel ontology filtering stream, where class-level predictions logically constrain the autoregressive generation of entity-level token sequences.

### Core Innovation
ReaLM fundamentally solves the vocabulary explosion and hallucination problems in LLM-based Knowledge Graph Completion by using Residual Vector Quantization to translate continuous spatial structures into a compact, compositional sequence of discrete tokens. By initializing these tokens with summed structural weights and utilizing ontology class constraints as an output filter, the system enables an LLM to "speak" the exact, discrete language of the graph without losing its native linguistic reasoning capabilities.

### Related Work Positioning
- **Preceding Work**: This paper builds directly upon traditional graph embedders like RotatE (Sun et al., 2019), parameter-efficient quantization like NodePiece (Galkin et al., 2022), and textual LLM-based graph generators like MKGL (Guo et al., 2024).
- **Concurrent/Competing Work**: SSQR (Lin et al., 2025) and KoPA (Zhang et al., 2024). 
- **Differentiation**: Unlike MKGL which forces the LLM to output ambiguous natural language strings, or SSQR which relies on an unstable joint optimization of structural reconstruction and semantic distillation, ReaLM fully decouples the pre-training from quantization and uses strict, ontology-guided class constraints to guarantee type-consistent, logically sound link predictions.

### Evaluation
- **Datasets**: 
  - FB15k-237 (14,541 entities, 237 relations)
  - WN18RR (40,943 entities, 11 relations)
  - FB15k-237O and WN18RRO (Ontology-augmented versions of the above)
  - FB15k-237N (Used for triple classification tasks)
- **Metrics**: 
  - Link Prediction: Mean Reciprocal Rank (MRR), Hits@1, Hits@3, Hits@10
  - Triple Classification: Accuracy, Precision, Recall, F1-score
- **Baselines**:
  - TransE (Bordes et al., 2013)
  - RotatE (Sun et al., 2019)
  - ConvE (Dettmers et al., 2018)
  - HittER (Chen et al., 2021)
  - KICGPT (Wei et al., 2023)
  - KG-FIT (Jiang et al., 2024)
  - MKGL (Guo et al., 2024)
  - SSQR-LLaMA2 & SSQR-LLaMA3.1 (Lin et al., 2025)
  - KoPA (Zhang et al., 2024)
- **Superiority Claim**: ReaLM demonstrates absolute state-of-the-art performance across all benchmark datasets for both link prediction and triple classification. Specifically, it heavily outperforms concurrent LLM baselines (like SSQR) in top-1 exact match conditions (Hits@1), proving that its ontology-guided class integration successfully filters out semantically plausible but type-inconsistent candidates that fool other models.

### Pros & Cons
**Strengths**
- The use of compositional residual quantization elegantly circumvents the severe vocabulary expansion bottleneck typical of LLM-based KG completion models; it requires only a few thousand codebook tokens to represent tens of thousands of unique entities, saving vast amounts of memory and preventing sparse parameter updates.
- The explicit integration of an ontology-guided class constraint provides a powerful post-generation filter that drastically reduces semantic drift, effectively curbing the LLM's tendency to hallucinate contextually reasonable but categorically incorrect entities.

**Limitations**
- The framework relies on a complex, heavily decoupled multi-stage pipeline (RotatE training $\rightarrow$ RVQ training $\rightarrow$ LLM tokenizer extension $\rightarrow$ LLM fine-tuning), which introduces significant operational overhead and prevents end-to-end joint optimization from raw graph data.
- The model exhibits high sensitivity to the hyperparameters of the Residual Vector Quantization module (specifically the codebook size $K$ and the number of stages $S$). If tuned poorly, the model suffers from severe representation bottlenecks (if $K$ is too small) or sparsity-induced performance degradation (if $K$ is too large).
- Training the model is highly computationally demanding, requiring nearly 187 hours on a dual NVIDIA H100 GPU setup just for the FB15k-237 dataset.

### Future Directions
- Streamlining the multi-stage optimization pipeline into a more unified, end-to-end training framework that can dynamically learn continuous embeddings, quantize them, and fine-tune the LLM without requiring strictly separated phases.
- Extending the residual quantization tokenization method to handle inductive or open-world Knowledge Graph Completion scenarios, where dynamically emerging unseen entities must be efficiently quantized and reasoned over in real-time.
- Expanding the ontology constraint module to model deeper, more complex logical axioms and relation composition rules, moving beyond simple entity-class matching to enable higher-order multi-hop logical reasoning inside the LLM token space.