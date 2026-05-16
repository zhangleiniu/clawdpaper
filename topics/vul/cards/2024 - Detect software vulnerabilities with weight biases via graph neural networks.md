# Detect software vulnerabilities with weight biases via graph neural networks

### Quick Facts
- **Task**: Software vulnerability detection
- **Granularity**: Function-level
- **Metrics reported**: 
  - On QEMU dataset: F1 70.6%, Accuracy 60.5%, Precision 59.2%, Recall 87.6%, MCC 19.8% (using Focal Loss)
  - On FFmpeg dataset: F1 66.8%, Accuracy 58.3%, Precision 56.7%, Recall 79.2%, MCC 13.6%
  - On Reveal dataset: F1 94.8%, Accuracy 90.3%
  - On combined FFmpeg+QEMU dataset: F1 60.7%, Accuracy 60.0%

### Data
- **Language(s) of data**: C / C++
- **Dataset(s)**: 
  - FFmpeg (9,769 total functions: 4,981 vulnerable, 4,788 non-vulnerable) 
  - QEMU (17,549 total functions: 7,479 vulnerable, 10,070 non-vulnerable)
  - Reveal dataset (used for extended baseline comparison)
  - Source: Derived from the Devign paper datasets published by Zhou et al. (2019).
- **Notes**: The authors explicitly highlight that real-world software vulnerability datasets suffer from significant class imbalance (vulnerable samples represent a very small fraction of the total code). While the FFmpeg and QEMU training sets are artificially balanced to roughly a 1:1 or 1:1.5 ratio, the natural imbalance and the existence of hard-to-learn vulnerable samples cause traditional models to overly bias toward predicting non-vulnerable classes. To mitigate this, the study extensively experiments with varying vulnerability sample proportions (down to 20%) to test model resilience.

### Graph Construction
The authors propose a novel, simplified graph construction pipeline that actively avoids the complexity of traditional compiler-based graph extraction. The step-by-step process is as follows:

1. **Tokenization and Normalization**: The raw source code of a function is parsed directly into a flat sequence of natural code tokens (words and symbols). No compiler toolkits (like Joern or Tree-sitter) are used. Each extracted token is normalized into its root form using the Porter stemming algorithm (e.g., transforming "errors" to "error" and "was" to "be").
2. **Node Definition**: Instead of mapping nodes to AST components or statements, the authors define nodes strictly as unique, de-duplicated code tokens. Every unique stemmed token in the entire function becomes exactly one discrete node in the graph vocabulary.
3. **Graph Type Selection**: The authors explicitly avoid extracting an Abstract Syntax Tree (AST), Control Flow Graph (CFG), or Program Dependence Graph (PDG)—which normally unions Control Dependence Graph (CDG) and Data Dependence Graph (DDG) edges—to form a Composite Property Graph (CPG). They argue that CPGs introduce excessive noise, massive node counts, and overly complex long-range dependencies. Instead, they extract a Natural Code Sequence (NCS) co-occurrence graph.
4. **Sliding Window Edge Generation**: To capture local structural constraints and semantics, a sliding window is passed over the sequential token stream. Through empirical testing, a sliding window size of 7 tokens was found to yield optimal performance. 
5. **Edge Weighting and Augmentation**: As the window slides across the code, any two unique token nodes that appear together within the current window are connected. The weight of the edge between these two nodes is determined by their co-occurrence frequency. Every time the two tokens appear together in a window, their edge weight is incremented by one. This yields a dense, weighted, token-level proximity graph.
6. **Scope Limiting**: The graph generation is strictly bounded at the function level. No inter-procedural call graphs or cross-file dependencies are included.

### Node Features
- **Embedding method**: Pre-trained Word2Vec methodology, specifically utilizing the GloVe dictionary (`glove.6B.300`). 
- **Input to the embedding**: The raw text of the stemmed unique code tokens extracted during the graph construction phase.
- **Dimensionality**: The base token embedding utilizes 300 dimensions. The hidden state dimension of the downstream network is set to 256. If a node's input feature dimension is smaller than the necessary state vector, it is padded with zeros; if larger, it interacts via matrix transformations.
- **Handling Out-of-Vocabulary (OOV) tokens**: Any domain-specific source code tokens that do not exist within the pre-trained GloVe dictionary are randomly initialized using a continuous uniform distribution with vectors assigned random values between -0.01 and 0.01.
- **Concatenation**: There is no concatenation of multiple feature types (such as AST types or explicit control-flow labels). The initial node state strictly comprises the padded 300-dimensional GloVe text embedding.

### Model Architecture
The GDSV (GGNN for Detecting Software Vulnerabilities) model architecture follows a structured sequence:

1. **GNN Variant**: The model employs a Gated Graph Neural Network (GGNN). Through hyperparameter tuning, the authors utilize 6 layers (time steps) to propagate information, with a hidden dimension size of 256 neurons per layer.
2. **Edge Handling and Message Passing**: The unrolled adjacency matrix passes neighborhood messages based on the sliding window co-occurrence edge weights. At each time step, nodes send and receive aggregated neighbor features through a linear transformation. 
3. **Gating Mechanism**: The GGNN utilizes a Gated Recurrent Unit (GRU) mechanism at every node. An update gate and a reset gate decide how much past information to retain and how much new neighborhood structural information to incorporate into the node's hidden state, preventing the vanishing gradient problem over the 6 time steps.
4. **Pooling and Readout Strategy**: After the final time step, the updated nodes are aggregated into a single graph-level vector ($h_G$). First, every node feature vector is passed through two separate Multilayer Perceptrons (MLPs). One MLP uses a Sigmoid activation to compute soft attention weights, while the other uses a Tanh activation for non-linear feature transformation. The element-wise (Hadamard) product of these outputs is computed. Finally, a global mean pooling over all nodes is summed with a global max pooling over all nodes. The mean pooling captures the average role of the tokens, while the max pooling highlights critical vulnerability-indicating keywords.
5. **Classifier Head and Loss Function**: The resulting graph-level representation is fed into a linear layer followed by a Softmax classifier to output the binary vulnerability prediction. Instead of standard Cross-Entropy, the model trains using the Focal Loss function. Focal Loss is uniquely tuned using a modulation coefficient ($\gamma$) to dynamically down-weight the loss contribution of the numerous easily classified non-vulnerable samples, forcing the network to update its weights primarily based on the sparse, difficult-to-learn vulnerable samples.

### Core Innovation
This paper innovates by intentionally discarding complex, compiler-heavy syntactic representations (like CPGs or PDGs) in favor of a lightweight, highly efficient sliding-window token co-occurrence graph that limits noise and artificial node bloat. Furthermore, the integration of Focal Loss directly addresses the severe class imbalance and hard-sample learning bottlenecks inherent in vulnerability datasets, allowing a simpler structural graph to outperform more complex semantic models like Devign.

### Limitations
The authors explicitly state that their analysis is strictly limited to C/C++ function bodies and ignores contextual files like header files or XML manifests, which may contain vital variable declarations and access permissions. Furthermore, by deliberately substituting compiler-based structural extraction (like data/control dependencies) with a localized sliding window, the approach inherently sacrifices the ability to directly trace explicit long-range dataflow or deep semantic dependencies that might govern more complex vulnerabilities.