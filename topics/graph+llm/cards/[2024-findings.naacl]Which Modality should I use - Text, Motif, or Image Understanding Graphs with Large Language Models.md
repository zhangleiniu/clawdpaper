# Which Modality should I use - Text, Motif, or Image? : Understanding Graphs with Large Language Models

### Quick Facts
- **Task**: Node Classification
- **Category**: Multimodal Large Language Models (LLMs) / Graph Representation Learning
- **Contribution Type**: Method / Benchmark / Analysis
- **Keywords**: Graph Prompting, Vision-Language Models, Modality Encoding, Graph Neural Networks, Network Motifs

### Research Gap
Current approaches attempting to integrate large real-world graphs into Large Language Models (LLMs) predominantly rely on unstructured text encodings (such as edge lists or node descriptions). This text-only representation rapidly becomes excessively verbose for complex graphs, violating the rigid input context window limitations of LLMs, and fails to holistically capture both the local neighborhood dynamics and the global topological structure necessary for accurate graph reasoning. 

### Proposed Method

**High-Level Intuition**
The core idea is to bypass the token limitations and structural ambiguity of text encodings by translating graph topology into alternative, highly compressed modalities: visual images and network motifs. Since "a picture is worth a thousand words," rendering a graph as a colored image allows a Vision-Language Model (VLM) to perceive the global context of a network simultaneously using a fraction of the token context window. Conversely, encoding network motifs (like triangles and stars) acts as a structural summarization technique that captures essential local connectivity patterns, enabling the LLM to balance local neighborhood details with broader structural influences without drowning in exhaustive edge-by-edge text descriptions.

**Step-by-Step Pipeline**
1. **Graph Subsampling**: Because real-world citation networks are too massive to fit into an LLM context window entirely, the pipeline first extracts a localized subgraph around the target node (the node whose label must be predicted, marked as '?'). The system employs either Ego Graph sampling (to capture immediate, densely clustered local communities up to 3 hops) or Forest Fire sampling (to capture a sparser, broader global configuration of the network).
2. **Modality Encoding Selection**: The sampled subgraph is then translated into one of three distinct input representations:
   - *Text Encoder*: The graph is converted into text. Nodes are mapped to their respective labels using a dictionary format. The edges are represented using various formats, with the "Adjacency List" approach (mapping a node to an array of its neighbors) selected as the most token-efficient and informative representation.
   - *Motif Encoder*: The graph is structurally analyzed to detect recurring network motifs (specifically stars, triads/triangles, and cliques). The encoder constructs a prompt that explicitly maps nodes to labels and lists the exact motifs attached to the target node, injecting high-level structural intelligence directly into the text.
   - *Image Encoder*: The graph is visually rendered using GraphViz. To optimize for VLM processing, the encoder iteratively applies "human readability" modifications: it increases node sizes, ensures contrasting text colors for labels, assigns distinct colors to different node classes, and dynamically scales node sizes based on their 1-hop distance from the target node.
3. **Zero-Shot Prompting**: A prompt is constructed containing the chosen modality representation (text string, motif list, or visual image) alongside a zero-shot instruction. The model is asked to predict the label of the '?' node based on structural homophily, or to return '-1' if there is insufficient evidence to make a confident prediction.
4. **Inference and Classification**: The prompt is processed by either a standard LLM (for Text/Motif) or a VLM (for Image). The model outputs the predicted class, which is then evaluated against the ground truth.

**Mathematical Foundation**
To rigorously evaluate the trade-off between prompt informativeness and verbosity, the paper defines the following metrics:
- Accuracy Rate: $A = \frac{\text{No. of correct predictions}}{\text{Total no. of samples}}$
- Mismatch Rate: $M = \frac{\text{No. of incorrect predictions}}{\text{Total no. of samples}}$
- Denial Rate: $D = \frac{\text{No. of predictions} = -1}{\text{Total no. of samples}}$
- Metric Relationship: $1 - A = M + D$
- Token Limit Fraction: $T = \frac{\text{Number of usage tokens}}{\text{Token limit constraint for the model}}$

### Model / Architecture
The core architecture does not introduce a newly trained neural network from scratch; rather, it introduces a novel **Modality Encoder Pipeline** that acts as an intelligent frontend for frozen, state-of-the-art foundational models. 
- **Underlying Models**: The framework utilizes GPT-4 for processing the Text and Motif modalities, and GPT-4V (Vision) for processing the Image modality.
- **Key Components**: The architecture relies on the interaction between the Subgraph Sampler, the Modality Encoders (Text, Motif, Image), and the LLM/VLM. 
- **Novel Components**: The primary architectural novelty is the *Image Modality Encoder* and the *Motif Modality Encoder*. Instead of standard text serialization, the architecture introduces an image rendering engine that applies specific heuristic modifications (such as hop-distance based node sizing and contrast optimization) to force the VLM's attention mechanism to focus on the target node's local neighborhood while maintaining the global visual topology.

### Core Innovation
The paper pioneers the comparative analysis of non-textual modalities—specifically network images and structural motifs—as prompt inputs for graph reasoning in LLMs. Furthermore, it introduces GRAPHTMI, a novel benchmark that scientifically quantifies graph task difficulty for LLMs by calculating a combination of network homophily (label distinctness) and the density of structural motifs, proving that images are superior for medium-difficulty tasks while motifs excel in highly complex, heterophilous networks.

### Related Work Positioning
This work builds upon the emerging intersection of Large Language Models and graph representation learning.
- It directly builds upon preceding text-to-graph prompting frameworks such as *Talk like a graph* (Fatemi et al., 2023), *GPT4Graph* (Guo et al., 2023), and *NLGraph* (Wang et al., 2023).
- It competes against traditional Graph Neural Network (GNN) baselines like Graph Convolutional Networks (Kipf and Welling, 2016) and GraphSAGE (Hamilton et al., 2017).
- It differentiates itself from all of these by abandoning the assumption that graphs must be represented either as numerical embeddings (GNNs) or as exhaustive text sequences (prior LLM works), instead demonstrating that Vision-Language Models can natively interpret graph topology via visual rendering, offering a massive reduction in token consumption.

### Evaluation
- **Datasets**: 
  - CORA (2,708 nodes, 5,278 edges, 7 classes)
  - CITESEER (3,327 nodes, 4,552 edges, 6 classes)
  - PUBMED (19,717 nodes, 44,324 edges, 3 classes)
  - *Note*: Evaluated on 50 sampled ego graphs per dataset due to API rate limits.
- **Metrics**: Accuracy Rate ($A$), Mismatch Rate ($M$), Denial Rate ($D$), and Token Limit Fraction ($T$).
- **Baselines**: 
  - GCN (Kipf and Welling, 2016)
  - GAT (Velickovic et al., 2017)
  - GraphSAGE (Hamilton et al., 2017)
- **Superiority Claim**: The text modality achieves overall accuracy comparable to GNN baselines, but the **Image Modality** exhibits vast superiority in token efficiency (lowest Token Limit Fraction) and confidence (lowest Denial Rate). Specifically, under conditions of "medium" or "hard" graph difficulty (networks with high heterophily and dense motif counts), the Image and Motif modalities strictly outperform the Text modality by successfully providing global context that prevents the LLM from becoming confused by verbose text sequences.

### Pros & Cons
**Strengths**
- The translation of graph topology into visual images for VLM consumption is highly innovative, successfully sidestepping the severe token-limit bottlenecks that have plagued previous LLM-on-graph methodologies.
- The creation of the GRAPHTMI benchmark provides the community with a robust, mathematically grounded heuristic (combining homophily and motif counts) to evaluate exactly *why* certain graphs are harder for LLMs to classify than others.

**Limitations**
- The empirical evaluation is heavily bottlenecked by commercial API rate constraints (only 50 samples per dataset could be tested), and visual rendering does not scale infinitely; massive graphs require high-resolution imagery that exceeds current VLM resolution capabilities.
- The heuristic used to calculate graph homophily in the GRAPHTMI benchmark is overly simplistic, relying solely on the count of distinct labels in the network and ignoring crucial topological factors like hop-distance and structural equivalence.
- The pipeline inherently relies on expensive, proprietary models (GPT-4/GPT-4V), rendering it far less cost-effective for real-time deployment compared to traditional, highly optimized GNNs.

### Future Directions
- Fusing multiple modalities into a single prompt (e.g., combining the localized precision of Text/Motifs with the global context of Images) to rectify the individual failure modes of each format.
- Developing hybrid neural architectures that combine the semantic, zero-shot reasoning capabilities of LLMs with the highly efficient, structural message-passing prowess of GNNs.
- Expanding the evaluation methodology beyond simple node classification to tackle more complex, structural graph tasks such as link prediction, graph classification, and community detection.
- Investigating advanced image rendering and compression techniques to balance image resolution with token efficiency, allowing VLMs to process substantially larger and denser real-world networks.