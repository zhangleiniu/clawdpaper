# Static Detection of Control-Flow-Related Vulnerabilities Using Graph Embedding

### Quick Facts
- **Task**: Static software vulnerability detection (specifically targeting high-level Control-Flow-Related (CFR) vulnerabilities such as insufficient control flow management, business logic errors, and program behavioral problems).
- **Granularity**: Function-level (evaluated at the method level by extracting a single Control Flow Graph per function).
- **Metrics reported**: Accuracy (up to 92.9%), F1-measure (up to 79.2%), AUC (up to 97.7%), True Positive Rate (up to 89.9%), False Positive Rate (down to 6.6%), and False Negative Rate (down to 10.1%).

### Data
- **Language(s) of data**: C / C++ (indicated by pre-processing rules addressing macros, `extern "C"`, and compiler-specific extensions).
- **Dataset(s)**: A custom large-scale benchmark harvested from the Software Assurance Reference Dataset (SARD). The dataset includes 8,368 total programs, broken down into 58,439 methods (8,879 vulnerable methods and 49,560 correct methods) and 6,006 code gadgets.
- **Notes**: The dataset specifically isolates three high-level CFR weakness types: CWE-691 (Insufficient Control Flow Management), CWE-840 (Business Logic Errors), and CWE-438 (Behavioral Problems). The data is heavily imbalanced, containing significantly more correct methods than vulnerable ones. By operating on source code rather than intermediate representations, the approach effectively handles incomplete and uncompilable code fragments.

### Graph Construction
The graph extraction and construction pipeline follows a detailed structural transformation sequence:
1. **Pre-processing and Canonicalization**: The raw source code is ingested using Tscancode to eliminate stylistic inconsistencies. This involves lowercasing text, removing diacritics, and applying four categories of transformations: removing redundant operations (e.g., macros, redundant parentheses, `deprecated` keywords), simplifying operations (e.g., resolving case ranges or simple math calculations), replacing platform-dependent expressions (e.g., standardizing types, mapping operator tokens), and other operations (e.g., expanding `typedef` declarations).
2. **AST Parsing**: The pre-processed source code is fed into ANTLR4 (Another Tool for Language Recognition), which parses the raw text and constructs the Abstract Syntax Tree (AST).
3. **Function Identification and CFG Generation**: The system traverses the AST to identify individual function boundaries. For each discovered function, a Control Flow Graph (CFG) is uniquely generated.
4. **Node Definition**: Within the CFG, nodes are strictly defined as basic blocks (a sequential unit of straight-line statements with no branches).
5. **Edge Definition**: Edges are constructed to represent control-flow transitions and branching conditions between basic blocks, denoting the possible execution paths.
6. **Symbolic Representation Mapping**: To abstract the basic blocks for natural language processing, the CFG undergoes a symbolic mapping phase. Every user-defined variable and function is mapped one-to-one to a symbolic name (e.g., variables become "VAR1", "VAR2"; functions become "FUN1"). This isolates structural logic from arbitrary developer naming conventions.
7. **Scope Limiting**: The graph remains strictly function-level. There is no inclusion of external Data Dependence Graphs (DDG) or merging into a broader Composite Property Graph (CPG). The final structure is purely a method-level CFG.

### Node Features
Node vectors are initialized utilizing an established natural language processing technique, specifically focusing on treating code blocks as paragraphs of text:
- **Embedding Method**: Doc2Vec is employed, using the Distributed Memory version of Paragraph Vector (PV-DM) algorithm to learn continuous distributed vector representations.
- **Input to the Embedding**: The input is the sequence of normalized, symbolic tokens contained within each basic block. The basic block's statements are treated collectively as a single "document," and the token sequence acts as the textual context for the embedding model.
- **Dimensionality**: Each basic block is embedded into a fixed-length, continuous low-dimensional vector of exactly 128 dimensions.
- **Feature Concatenation**: There is no concatenation of multiple feature types (such as AST types or explicit data-flow features). The single 128-dimensional vector completely encapsulates the lexical and contextual semantics of the tokenized basic block.

### Model Architecture
The deep learning pipeline relies heavily on graph-based spatial convolutions to process the CFG:
- **GNN Variant**: The core architecture utilizes a multi-layer Graph Convolutional Network (GCN) implemented via PyTorch Geometric (GCNConv). The network specifically features 3 distinct graph convolutional layers.
- **Edge Handling**: Edges are handled homogeneously as structural adjacency matrices. The standard GCN propagation rule is used, whereby the adjacency matrix is augmented with added self-connections (identity matrix) and degree-normalized to facilitate stable message passing between adjacent basic blocks.
- **Activation and Pooling Strategy**: Following each graph convolutional layer, a Rectified Linear Unit (ReLU) activation function is applied. Immediately after the activation, a max-pooling layer is employed to aggressively reduce feature dimensions and extract the most salient control-flow characteristics across the graph.
- **Additional Modules**: After the final GCN layer and max-pooling step, the aggregated graph representations are passed into a hidden fully connected (dense) layer. This allows the network to model high-order, complex non-linear relationships between the pooled basic block features.
- **Classifier Head and Loss Function**: The fully connected layer feeds into a final Softmax classification layer, which outputs the target probabilities indicating whether the method is vulnerable or benign. The network is trained using a mini-batch stochastic gradient descent algorithm optimized by ADAM, utilizing a learning rate of 0.001, a batch size of 64, and a dropout rate of 0.5 over 10 training epochs via 10-fold cross-validation.

### Core Innovation
VGDETECTOR pioneers the shift away from low-level memory corruption analysis by explicitly targeting complex, high-level control-flow-related vulnerabilities (such as business logic errors and workflow bypasses). It innovatively maps Doc2Vec basic block embeddings into a Graph Convolutional Network via pure Control Flow Graphs, effectively learning structural anomaly patterns without requiring manually defined vulnerability rules or fully compilable environments.

### Limitations
The system exclusively captures control-flow semantics and entirely omits data-flow analysis (e.g., reaching definitions), resulting in failure to detect vulnerabilities that require tracking complex data dependencies. Furthermore, the manually curated pre-processing heuristics may be incomplete, inadvertently leaving noise in the source code representation that negatively influences the feature abstraction and embedding processes.