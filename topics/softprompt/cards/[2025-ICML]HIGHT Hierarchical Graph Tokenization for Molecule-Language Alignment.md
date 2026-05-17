# Hierarchical Graph Tokenization for Molecule-Language Alignment

### Quick Facts
- **Task**: Molecule-language alignment (downstream applications include molecular property prediction, molecular description generation, and chemical reaction prediction)
- **Category**: Large Graph-Language Models (LGLMs) / Multimodal Foundation Models
- **Contribution Type**: Method / Dataset / Benchmark
- **Keywords**: Hierarchical Graph Tokenization, Molecule-Language Alignment, LLM Hallucination, Graph Neural Networks, Motif Pretraining

### Research Gap
Most existing Large Graph-Language Models (LGLMs) tokenize molecular graphs solely at the fine-grained atom (node) level, completely neglecting the essential hierarchical structures of molecules, such as high-order functional groups and motifs that dictate biochemical functionality. Because node-centric tokenization forces the LLM to implicitly infer the presence of these crucial substructures from flat sequences of atoms, it heavily burdens the LLM and results in severe feature misalignment and an increased likelihood of structural hallucination (e.g., falsely predicting the presence of functional groups).

### Proposed Method

**High-Level Intuition**
The core idea is to explicitly provide the LLM with hierarchical molecular information—incorporating atoms, motifs (functional groups), and the entire molecule—so it does not have to learn complex chemical grouping from scratch. By extracting functional groups as distinct structural tokens and explicitly augmenting the training text descriptions to mention these functional groups, the method aligns the graph modality and the language modality at the correct semantic level. This "why guess when you can explicitly represent" approach directly bridges the gap between low-level atomic graphs and high-level chemical language, mitigating hallucinations.

**Step-by-Step Pipeline**
1. **Hierarchical Graph Construction**: The input molecular graph is transformed into an augmented hierarchical graph. The system uses the Breaking of Retrosynthetically Interesting Chemical Substructures (BRICS) algorithm to detect molecular motifs. It injects a set of "supernodes" into the graph: one supernode for each detected motif, and one overall supernode for the entire molecule. New edges are created to connect individual atoms to their respective motif supernodes.
2. **Hierarchical Pretraining and Tokenization**: Separate Vector Quantized-Variational AutoEncoders (VQVAEs) are trained for the atoms and the motifs using self-supervised tasks (e.g., predicting atom types for node-level, and the number of atoms for motif-level). A 5-layer Graph Isomorphism Network (GIN) processes this augmented graph to produce atom-level, motif-level, and graph-level embeddings.
3. **Positional Encoding Injection**: To help the LLM distinguish between atoms and motifs and compensate for the loss of graph topology, Laplacian positional embeddings are computed for the supernode-augmented graph and attached to all generated graph tokens.
4. **Modality Adaptation**: Because the hierarchical tokens capture distinct semantics, separate cross-modal adapters (Multi-Layer Perceptrons) are applied to project the atom, motif, and molecule-level GNN tokens into the LLM's input embedding space.
5. **Stage 1 Instruction Tuning (Alignment)**: The LLM and GNN are frozen. Only the adapters are trained using a newly curated dataset, HiPubChem-295k. Crucially, this dataset augments standard molecule descriptions with explicit texts stating the presence (and absence) of specific functional groups to force the adapters to map motif tokens to their corresponding textual concepts.
6. **Stage 2 Instruction Tuning (Task-Specific)**: The GNN remains frozen, but the adapters and the LLM (using Low-Rank Adaptation, LoRA) are finetuned on downstream task-specific instruction datasets to yield the final capable model.

**Mathematical Foundation**
- Graph convolution update: $\boldsymbol{h}_{u}^{(l)} = \text{COM}(\boldsymbol{h}_{u}^{(l-1)}, \text{AGG}(\{(\boldsymbol{h}_{u}^{(l-1)}, \boldsymbol{h}_{v}^{(l-1)}) | v \in \mathcal{N}(u)\}))$
- VQVAE codebook reconstruction loss: $\mathcal{L}_{r} = \frac{1}{n} \sum_{i=1}^{n} (1 - \frac{\boldsymbol{v}_{i}^{T} \hat{\boldsymbol{v}}_{i}}{||\boldsymbol{v}_{i}|| \cdot ||\hat{\boldsymbol{v}}_{i}||})^{\gamma} + \frac{1}{n} \sum_{i=1}^{n} ||\operatorname{sg}[\boldsymbol{h}_{i}] - \boldsymbol{e}_{z_{i}}||_{2}^{2} + \frac{\beta}{2} \sum_{i=1}^{n} ||\operatorname{sg}[\boldsymbol{e}_{z_{i}}] - \boldsymbol{h}_{i}||_{2}^{2}$
- Augmented graph node and edge sets: $\mathcal{V}' = \mathcal{V} \cup \{v_m^{(1)}, ..., v_m^{(k+1)}\}, \ \mathcal{E}' = \mathcal{E} \cup (\cup_{i=1}^{k+1} \mathcal{E}_{ma}^{(i)})$
- Generative alignment objective: $p_{\theta}(\boldsymbol{a}|\boldsymbol{q}, \boldsymbol{h}, \boldsymbol{h}_{m}) = \prod_{i=1}^{l_{a}} p_{\theta}(\boldsymbol{a}_{i}|\boldsymbol{q}, f_{n}(\boldsymbol{h}_{1}), ..., f_{n}(\boldsymbol{h}_{n}), f_{m}(\boldsymbol{h}_{m}^{(1)}), ..., f_{g}(\boldsymbol{h}_{m}^{(k+1)}), \boldsymbol{a}_{< i})$

### Model / Architecture
The core model is a decoder-only Large Graph-Language Model (LGLM). 
The visual/graph encoder is a 5-layer Graph Isomorphism Network (GIN) integrated with VQVAE tokenizers. The language model backbone is a causal LLM, utilizing either Vicuna-v-1.3-7B or Llama-2-7B-chat.
The novel architectural changes lie in the graph-to-text bridge: instead of a single adapter processing all nodes homogeneously, the architecture explicitly injects structural supernodes into the GNN's message passing and employs three distinct mapping networks (adapters $f_n$, $f_m$, $f_g$) dedicated to translating atoms, motifs, and the whole graph, respectively, into the LLM's sequence space. This is paired with injected Laplacian positional encodings to preserve spatial topology.

### Core Innovation
The paper introduces the first comprehensive methodology to inject hierarchical graph structures into both the architectural graph tokenization *and* the multimodal textual instruction tuning data. By augmenting the text to explicitly match the augmented structural graph tokens, it successfully addresses and isolates the phenomenon of "motif hallucination" in LGLMs.

### Related Work Positioning
This paper builds upon the recent line of Large Graph-Language Models mapping molecular GNNs to LLMs.
- Preceding work: InstructMol (Cao et al., 2023), GIMLET (Zhao et al., 2023), Mole-BERT (Xia et al., 2023).
- Concurrent work: LLamo (Park et al., 2024), Hu & Li (2024).
- Differentiation: While concurrent approaches attempt to incorporate hierarchical graph information solely at the architecture level, this paper proves that proper molecule-language alignment requires matching hierarchical information in the instruction tuning data (via the novel HiPubChem dataset), and proves its efficacy by directly targeting motif hallucination.

### Evaluation
- **Datasets**: 
  - *Pretraining*: PubChem-295k, HiPubChem (295k).
  - *Property Prediction*: MoleculeNet (BACE, BBBP, HIV, SIDER, ClinTox, MUV, Tox21), QM9, CYP450.
  - *Description*: ChEBI-20 (33k pairs).
  - *Reaction*: USPTO data via Mol-Instructions (Forward, Reagent, Retrosynthesis).
  - *Hallucination*: MotifHallu (23.9k QA pairs newly generated from ChEBI-20).
- **Metrics**: Macro/Micro F1, AUROC, Accuracy (classification/hallucination); Mean Absolute Error (MAE) (regression); BLEU, ROUGE, METEOR (text generation); Levenshtein distance, Validity, RDK/MACCS/Morgan Fingerprint Similarities (chemical reaction).
- **Baselines**:
  - GIMLET (Zhao et al., 2023)
  - Galactica (Taylor et al., 2022)
  - InstructMol (Cao et al., 2023)
  - Mol-Instruction (Fang et al., 2024)
  - KV-PLM (Zeng et al., 2022)
  - MolT5 / MoMu / MolFM (Various authors, 2022-2023)
- **Superiority Claim**: HIGHT outperforms node-centric LGLM baselines significantly in structure-dependent tasks, reducing false-positive motif hallucination by up to 40% (Macro F1) on the MotifHallu benchmark, while establishing state-of-the-art or highly competitive performance across chemical reaction prediction and property regression/classification benchmarks when scaling to 7B parameter base LLMs.

### Pros & Cons
**Strengths**
- The identification, quantification, and benchmarking (MotifHallu) of "motif hallucination" exposes a genuine flaw in prior node-centric graph models that has broader implications for graph-to-text alignment.
- The dual-pronged solution of pairing architectural modifications (motif supernodes) with aligned dataset augmentation (HiPubChem functional group texts) ensures that the LLM receives robust, cross-verified multimodal supervision.

**Limitations**
- The approach has only been evaluated on 2D molecular graphs, leaving its applicability to other heavily structural graph formats (e.g., knowledge graphs, social networks) unverified.
- The tokenization strategy natively ignores 3D molecular conformations, which encode vital biochemical nuances necessary for advanced biomedical discovery (e.g., protein folding, spatial docking).
- Implementing explicit motif detection (BRICS), supernode injection, and multiple adapters introduces a moderate increase in data preprocessing complexity and tunable parameters.

### Future Directions
- Extend the hierarchical tokenization and alignment framework beyond molecules to other graph modalities, such as social networks (using cliques as boundaries) or knowledge graphs.
- Explore the use of interpretable GNNs to dynamically identify and extract task-critical subgraphs/motifs when prior algorithmic knowledge (like BRICS) is unavailable.
- Incorporate 3D geometric information into the hierarchical alignment process, designing 3D tokenizers for spatial motifs, scaling to proteins/RNA, and creating 3D descriptive captions. 
- Investigate the phenomenon of spurious correlations during graph-language alignment and develop methods to mitigate hallucinations caused by them.