# Multimodal Reasoning with Multimodal Knowledge Graph

### Quick Facts
- **Task**: Multimodal Question Answering and Multimodal Analogical Reasoning
- **Category**: Multimodal Large Language Models (LLMs) / Knowledge-Augmented LLMs 
- **Contribution Type**: Method / Dataset
- **Keywords**: Multimodal Reasoning, Multimodal Knowledge Graph (MMKG), Large Language Models, Cross-modal Alignment, Parameter-Efficient Fine-Tuning

### Research Gap
Existing large language models (LLMs) suffer from persistent hallucinations and reliance on outdated internal information when performing multimodal reasoning. While prior attempts mitigate this by injecting external data from textual knowledge graphs (KGs), this strictly unimodal knowledge base severely restricts the model's capacity for comprehensive cross-modal understanding, leaving an unaddressed gap in grounding visual-textual reasoning in structured, explicitly multimodal knowledge.

### Proposed Method

**High-Level Intuition**
To prevent large language models from hallucinating when reasoning over visual and textual inputs, the model must be anchored to a reliable, external source of truth. However, relying purely on text-based knowledge graphs fails to capture the rich visual context required for tasks involving images. The MR-MKG approach solves this by utilizing Multimodal Knowledge Graphs (MMKGs)—where entities, relationships, and attributes are inherently linked to both text and images. Instead of flattening this complex graph into noisy text sequences, the method employs a graph-aware neural network to deeply encode the structural relationships. These structured, multimodal knowledge nodes are then gracefully projected directly into the LLM’s text embedding space. By independently aligning image features, text features, and graph-structured multimodal knowledge, the LLM is provided with a holistic, noise-reduced prompt that supercharges its reasoning capabilities without requiring computationally exorbitant full-parameter retraining.

**Step-by-Step Pipeline**
The complete workflow of the MR-MKG framework operates through a highly structured, parameter-efficient sequence spanning retrieval, encoding, alignment, and auto-regressive generation:

1. **Input Processing and Initial Modality Encoding**: An input query, which consists of a text prompt (and potentially an accompanying image), is fed into the system. The text is processed by the language encoder (comprising the frozen embedding layers of the underlying LLM) to yield baseline text embeddings. Concurrently, the input image is processed through a pre-trained visual encoder (such as CLIP) to extract robust visual features.
2. **Multimodal Subgraph Retrieval**: Using the input text or image representations as a query, the system searches an external Multimodal Knowledge Graph (MMKG). It identifies the Top-N most relevant knowledge triples (consisting of entities and their relationships, natively linked to images). This operation yields a constrained, localized subgraph representing the external knowledge required to answer the specific query.
3. **Graph-Aware Knowledge Encoding**: Because injecting raw triples as text creates massive sequential noise and destroys graph topology, the retrieved subgraph is processed by a Relation Graph Attention Network (RGAT). Using CLIP-initialized embeddings for nodes and relationships, the RGAT computes structurally aware knowledge node embeddings that encapsulate complex multi-hop logic.
4. **Modality Bridging via Adapters**: The raw visual features and the RGAT-derived knowledge node embeddings exist in semantic spaces distinct from the LLM’s text tokens. Trainable linear layers (visual and knowledge adapters) combined with single-head attention mechanisms map both the visual representations and the structural graph representations directly into the LLM’s word embedding dimensionality. 
5. **Cross-Modal Alignment via Triplet Matching**: Simultaneously, an auxiliary cross-modal alignment module operates over the retrieved subgraph. By randomly sampling image entities from the subgraph, a matching task optimizes the alignment between the image representations and their textual entity counterparts. This stage forces the model to learn tight semantic bounds between modalities, greatly reducing transformation noise.
6. **Prompt Assembly**: The translated visual-language embeddings, the translated knowledge-language embeddings, and the original text embeddings are concatenated to form a single, unified prompt embedding sequence. 
7. **Auto-Regressive Generation**: The unified prompt is fed into the frozen LLM. The LLM auto-regressively predicts the subsequent tokens to generate the final reasoning answer. The overall training pipeline occurs in two stages: an initial pretraining phase on a custom visual-genome-derived MMKG dataset to build foundational graph literacy, followed by task-specific fine-tuning on downstream reasoning benchmarks.

**Mathematical Foundation**
- Visual-language transformation and attention: 
$H_I = W_I \cdot X_I + b_I$
$H_I' = \text{Softmax}(\frac{H_T H_I^{\top}}{\sqrt{d_k}}) H_I$
- Knowledge graph node encoding (via RGAT): 
$X_K = f_{RGAT}(\mathcal{G})$
- Knowledge-language transformation and attention: 
$H_K = W_K \cdot X_K + b_K$
$H_K' = \operatorname{Softmax}(\frac{Q H_K^{\top}}{\sqrt{d_k}}) H_K$
- Cross-modal alignment objective (Triplet Loss): 
$\mathcal{L}_{a} = \sum_{i=1}^{M} \max(d(x_{a}, x_{p}) - d(x_{a}, x_{n}) + \alpha, 0)$
- Auto-regressive text generation objective: 
$\mathcal{L}_g = \sum_{i=1}^{L} \log p(A_i | prompt, A_{0:i-1}; \theta_a)$
- Final end-to-end training objective: 
$\mathcal{L} = \mathcal{L}_g + \lambda \mathcal{L}_a$

### Model / Architecture
The core MR-MKG architecture operates as a modular, parameter-efficient framework built around massive pre-trained foundations. 
- **Backbone Models**: The system supports versatile frozen LLM backbones including FLAN-T5 (3B and 11B), FLAN-UL2 (19B), and LLaMA-2 (7B). The visual processing utilizes a strictly frozen ViT-L/32 CLIP model.
- **Key Interacting Components**: The architecture strictly separates the frozen feature extractors (Language and Visual Encoders) from the trainable transformation layers. The KG Encoder (RGAT) processes graph structures natively. The outputs of the visual encoder and the KG encoder converge through isolated pathways—the Visual Adapter and Knowledge Adapter, respectively. Both adapters utilize projection matrices paired with cross-attention guided by the text query to filter irrelevant information.
- **Novel Components Introduced**: The primary architectural novelty lies in the inclusion of the Relation Graph Attention Network (RGAT) functioning in tandem with the dedicated Knowledge Adapter. Standard visual instruction tuning architectures only map images to text. MR-MKG introduces a tertiary pathway for multimodal graph structures. Additionally, the standalone Cross-Modal Alignment Module is entirely novel in this context; it imposes a graph-level triplet loss during the LLM alignment phase to ensure that visually and textually paired entities within the KG share tightly clustered representations before they ever reach the LLM.

### Core Innovation
MR-MKG is the first framework to actively expand the multimodal reasoning capabilities of LLMs by retrieving and injecting explicitly graph-structured multimodal knowledge (MMKGs) rather than relying on purely textual knowledge bases or standalone image inputs. It achieves this while remaining remarkably resource-efficient, updating only 2.25% of the total model parameters by utilizing specialized graph encoders and cross-modal adapters while freezing the multi-billion parameter foundation models.

### Related Work Positioning
This paper sits at the intersection of Knowledge-Augmented LLMs and Parameter-Efficient Vision-Language Models.
- **Preceding works built upon**: It builds on text-based knowledge injection frameworks (Baek et al., 2023; Wu et al., 2023c) and foundational visual instruction tuning paradigms like LLaVA (Liu et al., 2023) and MiniGPT-4 (Zhu et al., 2023).
- **Concurrent/Competing approaches**: The framework competes directly with recent parameter-efficient multimodal mappers like LLaMA-Adapter (Zhang et al., 2024a) and LaVIN (Luo et al., 2023), as well as pipeline-based reasoning methods like Multimodal Chain-of-Thought (MM-CoT, Zhang et al., 2023c).
- **Differentiation**: While preceding multimodal LLMs map isolated raw images into text spaces, and knowledge-augmented LLMs inject flattened textual semantic graphs, MR-MKG uniquely fuses these paradigms by structurally encoding interconnected multimodal subgraphs and utilizing contrastive graph-matching to inject explicitly structured cross-modal context into the language generation pipeline.

### Evaluation
- **Datasets**: 
  - ScienceQA: Multimodal science question answering (12,726 train, 4,241 validation, 4,241 test instances).
  - MARS: Multimodal analogical reasoning over knowledge graphs (10,685 train, 1,228 validation, 1,415 test instances).
  - Pretraining dataset: A customized MMKG-grounded dataset derived from Visual Genome containing 18,448 instance mappings.
- **Metrics**: 
  - Accuracy (for ScienceQA).
  - Hits@k (Hits@1, 3, 5, 10) and Mean Reciprocal Rank (MRR) (for MARS).
- **Baselines**:
  - GPT-3.5 / GPT-4 (Liu et al., 2023)
  - UnifiedQA with MM-CoT (Zhang et al., 2023c)
  - LLaVA (Liu et al., 2023)
  - LLaMA-Adapter (Zhang et al., 2024a)
  - LaVIN (Luo et al., 2023)
  - IKRL (Xie et al., 2017)
  - MarT_MKGformer (Chen et al., 2022b)
- **Superiority Claim**: MR-MKG demonstrates definitive superiority in complex multimodal reasoning setups, outperforming the full-parameter fine-tuned UnifiedQA Large on ScienceQA by achieving a 92.78% accuracy (with a 1.95% general increase over preceding SOTA) while training only 248M parameters against massive 13B+ baselines. Furthermore, it completely dominates the MARS analogical reasoning dataset, improving the Hits@1 metric by an astonishing 10.4% over previous multimodal transformer baselines.

### Pros & Cons
**Strengths**
- **Extreme Parameter Efficiency**: The method requires training merely ~2.25% of the total network footprint, enabling state-of-the-art multimodal reasoning on academic-scale hardware by leaving the resource-intensive language and visual foundation models completely frozen.
- **Topological Preservation**: By utilizing a Relation Graph Attention Network (RGAT) to encode retrieved external knowledge, the model gracefully avoids the catastrophic context-window noise typically caused by serializing retrieved knowledge triples into raw text, thereby maintaining complex relational logic.

**Limitations**
- **Retrieval Bottleneck**: The entire generative pipeline is strictly bounded by the efficacy of the initial subgraph retrieval. If the dense retrieval fails to procure the correct external facts—or pulls highly ambiguous nodes—the injected noise directly degrades the LLM's probability of generating a factual answer.
- **Dependency on MMKG Quality**: The framework's efficacy relies entirely on the density, accuracy, and multimodal completeness of the underlying knowledge base. Missing images or misaligned entity-attribute pairings in the source MMKG directly inhibit the cross-modal alignment loss from properly clustering concepts.

### Future Directions
- **Retrieval Mechanism Optimization**: Developing more sophisticated, ambiguity-aware multimodal retrieval schemes to guarantee the procurement of precise, highly targeted knowledge subgraphs tailored explicitly to the nuances of complex visual queries.
- **Scaling Foundation Models**: Testing the methodology atop significantly larger parametric foundations (such as 70B+ parameter models) to explore how massive internal memorization interacts with explicitly injected external multimodal structures.
- **Domain Adaptation Expansion**: Evaluating the MR-MKG pipeline on a broader spectrum of downstream tasks and specialized domains (e.g., medical multimodal data or real-time navigation) to ascertain the zero-shot or few-shot transferability of the pre-trained graph adapters.