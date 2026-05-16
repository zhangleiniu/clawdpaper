# DSHGT : Dual-Supervisors Heterogeneous Graph Transformer—A Pioneer Study of Using Heterogeneous Graph Learning for Detecting Software Vulnerabilities

[TIEHUA ZHANG,](https://orcid.org/0000-0002-7195-4472) Tongji University, Shanghai, China [RUI XU,](https://orcid.org/0009-0007-9739-8316) Ping An Technology, Shanghai, China [JIANPING ZHANG,](https://orcid.org/0009-0009-1104-1987) Fudan University, Shanghai, China [YUZE LIU,](https://orcid.org/0009-0002-6903-0294) [XIN CHEN,](https://orcid.org/0009-0002-0860-6085) and [JUN YIN,](https://orcid.org/0009-0006-4351-0598) Ant Group, Shanghai, China [XI ZHENG,](https://orcid.org/0000-0002-2572-2355) Macquarie University, Sydney, Australia

Vulnerability detection is a critical problem in software security and attracts growing attention both from academia and industry. Traditionally, software security is safeguarded by designated rule-based detectors that heavily rely on empirical expertise, requiring tremendous effort from software experts to generate rule repositories for large code corpus. Recent advances in deep learning, especially Graph Neural Networks (GNN), have uncovered the feasibility of automatic detection of a wide range of software vulnerabilities. However, prior learning-based works only break programs down into a sequence of word tokens for extracting contextual features of codes, or apply GNN largely on homogeneous graph representation (e.g., AST) without discerning complex types of underlying program entities (e.g., methods, variables). In this work, we are one of the first to explore heterogeneous graph representation in the form of Code Property Graph and adapt a well-known heterogeneous graph network with a dual-supervisor structure for the corresponding graph learning task. Using the prototype built, we have conducted extensive experiments on both synthetic datasets and real-world projects. Compared with the state-of-the-art baselines, the results demonstrate superior performance in vulnerability detection (average F1 improvements over 10% in real-world projects) and language-agnostic transferability from C/C++ to other programming languages (average F1 improvements over 11%).

CCS Concepts: • Security and privacy → Software and application security; • Software and its engineering → Software notations and tools;

Additional Key Words and Phrases: Vulnerability detection, heterogeneous graph learning, code property graph (CPG)

#### ACM Reference format:

Tiehua Zhang, Rui Xu, Jianping Zhang, Yuze Liu, Xin Chen, Jun Yin, and Xi Zheng. 2024. DSHGT: Dual-Supervisors Heterogeneous Graph Transformer—A Pioneer Study of Using Heterogeneous Graph Learning for Detecting Software Vulnerabilities. ACM Trans. Softw. Eng. Methodol. 33, 8, Article 202 (November 2024), 31 pages.

<https://doi.org/10.1145/3674729>

Authors' Contact Information: Tiehua Zhang (corresponding author), Tongji University, Shanghai, China; e-mail: tiehuaz@tongji.edu.cn; Rui Xu, Ping An Technology, Shanghai, China; e-mail: 17212010044@fudan.edu.cn; Jianping Zhang, Fudan University, Shanghai, China; e-mail: 17210240254@fudan.edu.cn; Yuze Liu, Ant Group, Shanghai, China; e-mail: ericliu.lyz@gmail.com; Xin Chen, Ant Group, Shanghai, China; e-mail: jinming.cx@antgroup.com; Jun Yin, Ant Group, Shanghai, China; e-mail: jun.yinj@antgroup.com; Xi Zheng, Macquarie University, Sydney, Australia; e-mail: james.zheng@mq.edu.au.

Permission to make digital or hard copies of all or part of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for components of this work owned by others than the author(s) must be honored. Abstracting with credit is permitted. To copy otherwise, or republish, to post on servers or to redistribute to lists, requires prior specific permission and/or a fee. Request permissions from [permissions@acm.org.](mailto:permissions@acm.org)

© 2024 Copyright held by the owner/author(s). Publication rights licensed to ACM.

ACM 1557-7392/2024/11-ART202

<https://doi.org/10.1145/3674729>

202:2 T. Zhang et al.

#### 1 Introduction

Software vulnerabilities are considered a major threat to system robustness and operability. The number of vulnerabilities reported and registered has been increasing significantly over the last decade owing to the growth of software practitioners and complex codebases [\[28\]](#page-27-0). As a result, numerous methods and techniques have been developed to identify software vulnerabilities especially at the early stage of development.

Many vulnerability detection tools have also been developed by big tech companies such as Meta (Getafix [\[3\]](#page-26-0)), and Google (Tricorder [\[32\]](#page-27-1)). The underlying techniques can be broadly divided into two categories. Rule-based methods [\[3,](#page-26-0) [14,](#page-26-1) [21,](#page-27-2) [32,](#page-27-1) [34\]](#page-27-3) take a set of expert-written rules to capture undesired code behaviors. Learning-based methods [\[8,](#page-26-2) [9,](#page-26-3) [33\]](#page-27-4), on the other hand, intend to learn the underlying latent semantic and syntactic information and use the abnormal code corpus as the training samples. It has been shown in these studies (e.g., [\[7\]](#page-26-4), [\[29\]](#page-27-5), and [\[36\]](#page-27-6)) that the learning-based methods excel in detecting common code vulnerabilities or bugs than that of expert-crafted rules, especially with the recent advancements in deep learning techniques.

Many deep learning-based approaches model the source codes by capturing the shallow, contextual code token structures, which mainly use the recurrent neural network and its variant language models [\[16\]](#page-27-7). These models are designed to split the code base and its Abstract Syntax Tree (AST) into the sequence format, and thus ill-suited for encompassing the well-structured control dependency and data flows of programs. The use of Graph Neural Networks (GNNs) has recently emerged for solving code understanding tasks, owing to its potential to generalize both semantic and syntactic information. For instance, a Gated GNN (GGNN) is first used in [\[2\]](#page-26-5) to represent the syntactic and semantic structure of a program snippet, which tends to solve the variable misuse and renaming problems rather than detecting general code vulnerabilities. Following that, a line of research started to explore the feasibility of using GNN to detect bugs in the programs.

While it is tempting to unleash the power of GNNs to accomplish vulnerability detection tasks, encoding the code logic into a reasonable graph structure is non-trivial. Many works only expedite single relationships such as syntax hierarchy, data flow, and control dependency without concerning the heterogeneous attributes in the generated code graph, losing the generality of complex nodes and relation types in the graph [\[7,](#page-26-4) [36,](#page-27-6) [43\]](#page-28-0). The GNN models trained in this case are proven to perform undesirably in different tasks. Apart from that, another drawback of most GNN works is that the trained program model is constrained to only one type of programming language, thus failing to verify how transferable the model is in other programming languages. Also, the auxiliary information such as method-level code comments in the program often provides an extra dimension of code features which is rarely explored and could be helpful for improving the expressiveness of the model.

In this article, we conduct a pioneer study to explore whether using heterogeneous graph as the code representation and adapting a promising GNN for the representation learning can improve the performance of detecting software vulnerabilities especially across different language platforms and targeting real-world software projects. For this purpose, we implement a novel heterogeneous graph learning-based framework, namely Dual-Supervisors Heterogeneous Graph Transformer (DSHGT). DSHGT uses and adapts a Heterogeneous Graph Transformer (HGT) [\[17\]](#page-27-8), reporting a state-of-the-art performance on modeling the heterogeneous graph. DSHGT also uses Code Property Graph (CPG) to represent software programs, which was first proposed in [\[40\]](#page-28-1) as the static vulnerability detection tool. CPG merges elements of ASTs, Control Flow Graphs (CFGs), and program dependence graphs into a joint graph structure. The rich intra-program relations and logical syntactic flows in the CPG serve iteself an ideal candidate for the heterogeneous graph representation in our study. Using DSHGT for the intended heterogeneous graph learning, edge-driven weight matrices (e.g., for relationships) and node-driven attentions (e.g., for entities) derived from the initial CPG node embeddings can be parameterized specifically for the underlying heterogeneity. In such a way, nodes and edges of different types in the CPG are able to maintain their specific representation, and DSHGT is able to generate diverse embedding representations of the program suitable for the vulnerability detection task.

Additionally, we leverage the annotation information in the code to enhance the embedding capability of DSHGT. The word token in the human-written code comments often contains supplementary semantic information about the program apart from code graph representations. To incorporate such information, DSHGT introduces a multi-task learning mechanism, in which the trainable parameters in the model are updated by gradients with respect to both vulnerability detection loss and code comment generation loss, which we named dual-supervisors. In summary, the contributions of this paper are summarized as follows:

Pioneer Study: We present a pioneer study of Heterogeneous Graph Learning for vulnerability detection by proposing and implementing DSHGT, which embeds both semantic and heterogeneity properties of code representations (CPG) for improved vulnerability detection. Dual-supervisors Learning: We design a multi-task learning framework with dual supervisors to utilize annotation information of codes to enhance the encoding capability of DSHGT, which enables DSHGT to generalize well to diverse programming languages and real-world software projects.

Extensive Experiments: We conduct extensive experiments on both synthetic vulnerability datasets across different programming languages and real-world projects to verify our hypothesis that using heterogeneous graph learning, especially with dual-supervisor architecture, which can improve state-of-the-art software vulnerability detection and point out some interesting research directions for the community to follow.

Source Code Release: We have made the source code publicly available to contribute further to advancements in this field. The source code is available at [https://github.com/Leesine/](https://github.com/Leesine/code2graph) [code2graph](https://github.com/Leesine/code2graph).

The remainder of this paper is structured as follows. We first review the related work in Section [2.](#page-2-0) In Section [3,](#page-4-0) we provide prerequisite backgrounds for our proposed DSHGT. In Section [4,](#page-5-0) we introduce the detailed methodology of DSHGT. We present the empirical study results and our discussion in Section [5.](#page-10-0) Following that, we discuss the validity of our proposed method in Section [6](#page-24-0) and draw the conclusion as well as future research direction in Section [7.](#page-26-6)

# 2 Related Work

<span id="page-2-0"></span>We take an overview of related works in software vulnerabilities detection from three different categories: traditional rule-based approach, deep learning-based approach, and graph learning-based approach.

For the traditional approach, early works on vulnerability detection are heavily reliant on humancrafted rules from domain experts. The work in [\[13\]](#page-26-7) is the first of this kind to implement rules to identify software bugs and vulnerabilities automatically. Following that, many static analysis tools [\[3,](#page-26-0) [14,](#page-26-1) [21,](#page-27-2) [32,](#page-27-1) [34\]](#page-27-3) are developed to cover some well-known security issues, all of which share the same principle that if the scanned code base fails to conform to the re-defined rules, relevant vulnerabilities could occur. It is infeasible to craft rules that cover all possible code vulnerabilities, not to mention the required efforts to cope with the ever-changing code bases.

The rapid development of machine learning, especially deep learning techniques, unleashes the great potential in enabling the automated learning of implicit vulnerable programming patterns. Many early works focus on extracting the features from lines of codes to facilitate vulnerability

202:4 T. Zhang et al.

detection/prediction [\[8,](#page-26-2) [9,](#page-26-3) [33\]](#page-27-4). For instance, VulDeePecker [\[26\]](#page-27-9) is the first deep learning-based binary vulnerability detector, which slices the program into code gadgets and utilizes Bidirectional Long Short-Term Memory (BiLSTM) to capture the semantic relations in the data dependence within the code gadgets. Similarly, 𝜇 VulDeePecker [\[44\]](#page-28-2) uses both BiLSTM and code attentions to capture more "localized" information within a code statement, and control dependence among method calls. LIN et al. [\[29\]](#page-27-5) designs a framework that uses data sources of different types for learning unified high-level representations of code snippets. It also uses BiLSTM as the core component of the learning process. DeepBugs [\[31\]](#page-27-10) uses a feedforward network as the classifier for name-based bug detection, which reasons about names based on semantic representations. However, only the Natural Code Sequences (NCSs) are considered in these works, and the intra-program flow logic and dependency information are omitted.

Neural networks on graphs have drawn increasing attention in recent years, which focus on learning the model based on graph-structured input [\[20,](#page-27-11) [23,](#page-27-12) [41\]](#page-28-3). Researchers have put efforts into exploring the feasibility of using code graph representations such as ASTs, Program Dependency Graphs (PDGs), and CFG for vulnerability detection tasks. The work in [\[2\]](#page-26-5) first presents how to construct graphs from source code using AST and additional control and data flows, and then uses GGNN to detect variable misuse bugs. Afterwards, Devign [\[43\]](#page-28-0) utilizes four different code representations, including AST, CFG, Data Flow Graph (DFG), and NCS, to construct the multirelation code graph. Since Devign treats the multi-relation graph as multiple homogeneous graphs and applies GGNN to propagate and aggregate the information among nodes in the code graphs, its capacity to encode heterogeneity is compromised compared with learning the heterogeneity attributions simultaneously. Apart from that, it substitutes data-related edge types with only three other relations (LastRead, LastWrite, and ComputedFrom) in order to decrease the number of edge relations. Following the work of Devign, AMPLE [\[39\]](#page-28-4) constructs the code graph also based on AST, CFG, DFG, and NCS. It further simplifies the code graph through a set of manually defined rules, from which adjacent nodes and their edges are merged with the aim of reducing the total number of nodes and edges in the graphs. AMPLE then employs the Graph Convolutional Network (GCN) module to fuse heterogeneous information of the graph to update node embeddings. FUNDED [\[36\]](#page-27-6) integrates data and control flow into the AST as the extended-AST and starts to distinguish multiple code relationships when training the GGNN, which is achieved by representing the input program as multiple relation graphs. DeepWukong [\[7\]](#page-26-4) combines the CFG and PDG to generate a refined subgraph called Extracted Flow Graph (XFG) for the program, and adopts three different GNNs to test the performance for bug prediction. Memory-related Vulnerability Detection (MVD), on the other hand, only focuses on memory-related vulnerabilities by using a pruned code graph composed of a PDG and a Call Graph [\[5\]](#page-26-8). It utilizes Flow-Sensitive GNN to aggregate edge embeddings into the node embeddings by simply summing up the connected edges of different types, impairing MVD's capacity to encode heterogeneity. DeepVD [\[37\]](#page-27-13) leverages three types of class-separation features at different levels of the code structure, including statement types, Exception Flow Graph and Post-Dominator Tree, to which Label-GCN is applied to encode the code graph representation. However, DeepVD encompasses only the control flow edges that describe the execution order of code statements and lacks the data flow dependencies in the code graph.

Existing research mainly relies on adopting homogeneous graph learning techniques, from which types of nodes and edges are discarded, making it infeasible to represent heterogeneous structures. Moreover, it is proven in the domain of graph learning that integrating cross-relational interaction of diverse edge types simultaneously augments the capacity of models to encapsulate semantic and structural information within a heterogeneous graph [\[4\]](#page-26-9). We argue that the graph representations of codes convey rich semantic and logical information reflected in a variety of node/edge types and are intrinsic to the characteristics of heterogeneous graphs [\[38\]](#page-28-5). This inspiration has propelled

<span id="page-4-1"></span>Fig. 1. Sample code and the generated CPG.

us to embark on an innovative investigation into the domain of heterogeneous graph learning, which, as will be demonstrated in subsequent sections, yields enhancements beyond the current state-of-the-art.

#### 3 Preliminary

#### <span id="page-4-0"></span>3.1 Heterogeneous Graph

<span id="page-4-2"></span>In this section, we provide a formal definition of the heterogeneous graph [\[12\]](#page-26-10). A heterogeneous graph G = (V, E, T𝑣, T<sup>𝑒</sup> ) consists of a set of nodes V with multiple node types T<sup>𝑣</sup> and a set of edges E with multiple edge types T𝑒 . To describe the types of nodes and edges, we define two mapping functions: 𝜏 : V → T<sup>𝑣</sup> for the node types, and 𝜙 : E → T<sup>𝑒</sup> for the edge types. X ∈ R N×D represents the initial node feature matrix, where N is the number of nodes and D is the dimensionality of the feature vector. Finally, we define the Readout function 𝑓 : G → R1×<sup>𝑛</sup> , which summarizes the node and edge features and generates a low-dimensional graph-level embedding with 𝑛 dimensions.

#### 3.2 CPG

The CPG is a data structure representing source code, program structure, and execution logic in a unified graph-based representation [\[40\]](#page-28-1). It encapsulates the entire program in a single graph that consists of nodes and edges with multiple types, in which each node represents an entity, such as a function/method, a variable, or a class, and each edge represents a relationship between the entities. CPGs provide a comprehensive view of the program and enable the analysis of code properties and behaviors with the help of control flow, data flow, and intra-program dependence.

Figure [1](#page-4-1) shows a toy example of CPG and its corresponding code snippet. For simplicity, we keep primary control/data flows, program dependence and execution steps for demonstrative purposes, while the specific AST edge types are not shown. The 𝜖 in Figure [1\(](#page-4-1)b) describes the control flow without any condition predicates when executing the program. The program steps over to the condition predicate statement and jumps to different statements based on true or false conditions (line 6 and 10 in Figure [1\(](#page-4-1)a)). The blue edge represents both data and control dependence in the program. For instance, 𝐷𝑉 𝐴𝑅<sup>1</sup> shows the data dependence of variable VAR1 initially declared at line 3, and 𝐶𝑡𝑟𝑢𝑒 indicates that the variable declaration statement at line 6 is dependent on the condition predicate at line 5. The green edge is the simplified relationships in the AST, where the inner nodes represent operators (e.g., addition, assignment) and leaf nodes as operands (e.g., variable identifier, constants). The full descriptions of node types and edge types in the CPG can be found in Tables [11](#page-28-6) and [12.](#page-29-0)

202:6 T. Zhang et al.

<span id="page-5-1"></span>Fig. 2. Graph construction.

#### 3.3 HGT

To capture the complex interactions between various types of entities in heterogeneous graphs, Hu et al. proposed HGT [\[17\]](#page-27-8), which introduces the transformer into the GNN to better incorporate the heterogeneous nature of the graph structure.

In HGT, a triplet <𝜏 (𝑠), 𝜙 (𝑒), 𝜏 (𝑡)> can be used to denote the relationships among source node (𝑠), directed edge (𝑒), and target node (𝑡). The function 𝜏 (·) is node type mapping, which outputs the type of input node. Similarly, function 𝜙 (·) denotes the edge type mapping, which outputs the type of input edge. This triplet and the original node embedding for the source and target nodes are the input for HGT. The embedding of nodes is updated through multiple iterations, each of which includes three steps: (1) Attention calculation (Section [4.2.2\)](#page-7-0); (2) Message calculation (Section [4.2.3\)](#page-8-0); and (3) Aggregation of attention and message (Section [4.2.4\)](#page-9-0). We will detail our adaptation of HGT in Section [4.2.](#page-6-0)

## 4 Heterogeneous Graph Learning

<span id="page-5-0"></span>In our proposed heterogeneous graph learning procedure, we have the following two main steps. The first step is Graph Construction (shown in Figure [2\)](#page-5-1). We analyze all the source code and generate the initial CPG (Figure [2\(](#page-5-1)a) and (b)). As we focus on method-level vulnerability analysis in this pioneering study, we extract method-level CPGs from the initial CPG (Figure [2\(](#page-5-1)c)). Meanwhile, symbolization is also performed on method-level CPGs to reduce the noise introduced by personalized function/variable naming conventions (Figure [2\(](#page-5-1)d)). We then perform the embedding method for each node within the method-level CPGs for the next step (Figure [2\(](#page-5-1)e)).

The second step is our adaptation of HGT—DSHGT Learning (shown in Figure [3\)](#page-7-1). In DSHGT learning, we use initial node features as the input of HGT to learn and extract the graph-level information. HGT can effectively encode the heterogeneity of CPG, which helps improve the generalization ability of the model. We then leverage dual-supervisors learning for both vulnerability prediction and code comment generation. We introduce the code comment as the second supervisor to align the latent features learned from the HGT with the underlying semantic meaning through the back-propagation process.

#### 4.1 Graph Construction

<span id="page-5-3"></span>We first analyze all the source code files and generate the initial corresponding CPGs. In our case, all the related files (e.g., source code files and dependency library files) are within the same directory. By inputting this directory to an open source code parser Joern,[1](#page-5-2) these source code files are then iterated automatically to generate the corresponding CPG.

<span id="page-5-2"></span><sup>1</sup><https://github.com/joernio/joern>

#### Algorithm 1: Generating Method-Level CPG

```
Require: Source code root directory S, Joern parser J
Output: Method-level CPGs set M.
 1: C ← ∅
 2: for each leaf directory l ∈ dir(S) do
 3: generate CPG c through J(l), and add to set C
 4: end for
 5: M ← ∅
 6: for each c ∈ C do
 7: N ←all method type nodes within c
 8: for each n ∈ N do
 9: start at n, perform DFS forward traverse
10: start at n, perform DFS backward traverse
11: generate method-level CPG m for method n
12: add m to set M
13: end for
14: end for
```

In this article, we concentrate on method-level vulnerability analysis, and Algorithm [1](#page-6-1) demonstrates how we construct the method-level CPGs. As indicated in the pseudo-code, the generated CPG is denoted as c, which contains all relationships of source codes within one leaf directory. The set of all directory-level CPGs is denoted as C. Instead of using original CPG c that contains much redundant information in the graph, we perform forward and backward traversal to generate the method-level CPG m. Specifically, both traversals are based on Depth-First Search (DFS) for each Method node within c, and the set of all method-level CPGs is denoted as M. Taking Figure [2\(](#page-5-1)c) as an example, node 3 is a method node, from which we traverse forward through nodes 6,7,8,11,13,14,15, while traversing backward through the node 1. Thus all the nodes be traversed are 1,3,6,7,8,11,13,14,15 including itself. Thus, the corresponding method-level CPG (Method\_CPG) could be generated by slicing this traversed set out of the original CPG.

In each CPG (Figure [2\(](#page-5-1)b)), we construct the heterogeneous graph by mapping the original entities (e.g., Method name) and relationships (e.g., method call) to different types of nodes (e.g., METHOD) and edges (e.g., CALL). For a full list of nodes and edges we generated for CPG, please refer to Tables [11](#page-28-6) and [12.](#page-29-0)

Meanwhile, to alleviate the noise introduced by personalized naming conventions for functions and variables and better preserve the original code semantics [\[7\]](#page-26-4), we then perform symbolization on method-level CPGs (shown in Figure [2\(](#page-5-1)d)). Following that, different function and variable names defined by users will be unified to METHOD"N"( ) and VAR"N," where 𝑁 ∈ Z + . For example, the function names readData( ) and writeData( ) and variable names x and y will be mapped to METHOD1( ), METHOD2( ), VAR1, and VAR2, respectively. The actual numbers 𝑁 used in the symbolization may vary. As shown in Figure [2\(](#page-5-1)e), we then perform Doc2Vec embedding [\[22\]](#page-27-14) for each node within the method-level CPGs. This embedding serves as the initial node feature and will be refined during the DSHGT learning.

#### 4.2 DSHGT Learning

<span id="page-6-0"></span>The overall architecture of the DSHGT is shown in Figure [3.](#page-7-1) For each target node in a given CPG, we consider all its connected neighbors as source nodes, and for each source node/target node pair we define <𝜏 (𝑠), 𝜙 (𝑒), 𝜏 (𝑡)> triplet as the relationship of this pair (shown in Figure [3\(](#page-7-1)a)). For each

202:8 T. Zhang et al.

<span id="page-7-1"></span>Fig. 3. DSHGT learning.

triplet, we then calculate the attention score between the source node and the target node (shown in Figure [3\(](#page-7-1)b)), calculate the messaging passing score of each source node (shown in Figure [3\(](#page-7-1)c)), and aggregate the information from the above two steps and update the target node embedding (shown in Figure [3\(](#page-7-1)d)). To improve the robustness of the learned features (aggregated target node embedding), we use the existing code comment for each method as the additional supervisor in the multi-task learning (shown in Figure [3\(](#page-7-1)e)). We will walk through each step in more details below.

Note, we use 𝐻 𝛼 [𝛽] to denote node 𝛽's embedding in the 𝛼th layer, and 𝐻 𝛼−1 [𝛽] to denote node 𝛽's embedding in the (𝛼 − 1)-th layer, through the whole section.

- 4.2.1 Constructing DSHGT Input Triplet (Figure [3\(](#page-7-1)a)). For each method CPG, we iteratively walk through the CPG using the DFS algorithm and construct the triplet from the root level all the way to the leaf nodes. For instance, when we walk to the node of {11} (i.e., node 𝑡) in Figure [3\(](#page-7-1)a), we treat the node as the current target node. We found its neighbor nodes are {8}, {15}, {14}, and {13} (i.e. node 𝑠1, 𝑠2, 𝑠<sup>3</sup> and 𝑠4, respectively). Then we construct the following triplets <𝜏 (𝑠1), 𝜙 (𝑒), 𝜏 (𝑡)>, <𝜏 (𝑠2), 𝜙 (𝑒), 𝜏 (𝑡)>, <𝜏 (𝑠3), 𝜙 (𝑒), 𝜏 (𝑡)>, and <𝜏 (𝑠4), 𝜙 (𝑒), 𝜏 (𝑡)>. We then feed them all to the DSHGT. Note, to simplify the figure, we only present the embedding for node 𝑡, 𝑠<sup>1</sup> and 𝑠<sup>2</sup> in Figure [3.](#page-7-1)
- <span id="page-7-0"></span>4.2.2 Heterogeneous Attention Calculation (Figure [3\(](#page-7-1)b)). Firstly, we calculate the attention between 𝑠<sup>1</sup> and 𝑡, where 𝑠<sup>1</sup> is one of the neighbor nodes of 𝑡. The calculation involves five equations (Equations [\(1\)](#page-7-2) to [\(5\)](#page-8-1))

<span id="page-7-2"></span>
$$Q^{i}(t) = H^{(l-1)}[t] \cdot Q\text{-}Linear^{i}_{\tau(t)}, \tag{1}$$

where the dimension of 𝐻 (𝑙−1) [𝑡] (i.e., the embedding of 𝑡) is 𝑅 1×𝑑 , the dimension of 𝑄-𝐿𝑖𝑛𝑒𝑎𝑟<sup>𝑖</sup> 𝜏 (𝑡) is 𝑅 𝑑× 𝑑 <sup>ℎ</sup> , 𝑖 (𝑖 ∈ [1, ℎ]) represent the 𝑖th head of attention, and the dimension of 𝑄 𝑖 (𝑡) is 𝑅 1× 𝑑 <sup>ℎ</sup> . We project 𝐻 (𝑙−1) [𝑡] to 𝑄 𝑖 (𝑡) through 𝑄-𝐿𝑖𝑛𝑒𝑎𝑟<sup>𝑖</sup> 𝜏 (𝑡) (i.e., the query matrix), and each 𝜏 (·) has its own matrix 𝑄-𝐿𝑖𝑛𝑒𝑎𝑟<sup>𝑖</sup> 𝜏 (𝑡) on the 𝑖th head

<span id="page-7-3"></span>
$$K^{i}(s_{1}) = H^{(l-1)}[s_{1}] \cdot K\text{-}Linear_{\tau(s_{1})}^{i}.$$
 (2)

In Equation [\(2\)](#page-7-3), the dimension of 𝐻 (𝑙−1) [𝑠1] (i.e., the embedding of 𝑠1) is 𝑅 1×𝑑 , the dimension of 𝐾-𝐿𝑖𝑛𝑒𝑎𝑟<sup>𝑖</sup> 𝜏 (𝑠<sup>1</sup> ) is 𝑅 𝑑× 𝑑 <sup>ℎ</sup> , where 𝑖 (𝑖 ∈ [1, ℎ]) represent the 𝑖th head of attention, and the dimension of 𝐾 𝑖 (𝑠1) is 𝑅 1× 𝑑 <sup>ℎ</sup> . We project 𝐻 (𝑙−1) [𝑠1] to 𝐾 𝑖 (𝑡) through 𝐾-𝐿𝑖𝑛𝑒𝑎𝑟<sup>𝑖</sup> 𝜏 (𝑠<sup>1</sup> ) (i.e., the key matrix), and

each 𝜏 (·) has its own matrix 𝐾-𝐿𝑖𝑛𝑒𝑎𝑟<sup>𝑖</sup> 𝜏 (𝑠<sup>1</sup> ) on the 𝑖th head

<span id="page-8-2"></span>
$$ATT\text{-}head^{i}(s_{1}, e, t) = (K^{i}(s_{1}) \times W_{\phi(e)}^{ATT} \times Q^{i}(t)^{T}) \times \frac{\mu_{\langle \tau(s_{1}), \phi(e), \tau(t) \rangle}}{\sqrt{d}}.$$
(3)

Equation [\(3\)](#page-8-2) is for calculating the attention value of the 𝑖th head from 𝑠<sup>1</sup> to 𝑡. The 𝑊 𝐴𝑇𝑇 𝜙 (𝑒 ) ∈ 𝑅 𝑑 × 𝑑 stands for a learnable parameter matrix for edge type 𝜙 (𝑒), which represents the learnable semantic information for each edge type. The (𝐾 𝑖 (𝑠1) ×𝑊 𝐴𝑇𝑇 𝜙 (𝑒 ) ×𝑄 𝑖 (𝑡) 𝑇 ) is the original attention value of the 𝑖th head. The dimension of it is 𝑅 1×1 (i.e., 𝑅 1× 𝑑 <sup>ℎ</sup> × 𝑅 𝑑 × 𝑑 <sup>ℎ</sup> × 𝑅 𝑑 ℎ <sup>×</sup><sup>1</sup> → 𝑅 1×1 ). The 𝜇 is a matrix related with the triplet <𝜏 (𝑠1), 𝜙 (𝑒), 𝜏 (𝑡)>, which acts as a scaling factor for this triplet relationship. Its dimension is 𝑅 <sup>𝐴</sup>×𝐸×𝐴, where 𝐴 = |𝜏 (·)| and 𝐸 = |𝜙 (·)|. It is worth noting that, the magnitude of 𝐾 and 𝑄 dot product increases significantly and will lead Softmax function to small gradient values. Thus, we divide the original value by <sup>√</sup> 𝑑 to maintain the gradient values after Softmax, which could help the training

<span id="page-8-3"></span>
$$\mathbf{Attention}_{DSHGT}(s_1, e, t) = \prod_{i \in [1, h]} ATT\text{-}head^i(s_1, e, t). \tag{4}$$

Equation [\(4\)](#page-8-3) is for calculating the attention value from 𝑠<sup>1</sup> to 𝑡. The ℎ heads attention values from Equation [\(3\)](#page-8-2) will be concatenated together to a vector with 𝑅 <sup>ℎ</sup>×<sup>1</sup> dimensions. Note the attention calculation will be the same for all the triplets, <𝜏 (𝑠2), 𝜙 (𝑒), 𝜏 (𝑡)>, <𝜏 (𝑠3), 𝜙 (𝑒), 𝜏 (𝑡)>, and so forth. To yield the final attention value for each head, we gather attention matrices from all neighbors of 𝑁 (𝑡) and conduct Softmax as shown in Equation [\(5\)](#page-8-1).

$$\mathbf{Attention}_{DSHGT}(s, e, t) = \underset{\forall s \in N(t)}{Softmax} \left( \mathbf{Attention}_{DSHGT}(s, e, t) \right). \tag{5}$$

<span id="page-8-0"></span>4.2.3 Heterogeneous Message Calculation (Figure [3\(](#page-7-1)c)). Secondly, we shows how to calculate the message from 𝑠<sup>1</sup> to 𝑡, which involves three equations (Equations [\(6\)](#page-8-4) to [\(8\)](#page-8-5))

<span id="page-8-4"></span><span id="page-8-1"></span>
$$V^{i}(s_{1}) = H^{(l-1)}[s_{1}] \cdot V\text{-}Linear_{\tau(s_{1})}^{i}.$$
(6)

In Equation [\(6\)](#page-8-4), the dimension of 𝐻 (𝑙−1) [𝑠1] is 𝑅 1×𝑑 , the dimension of 𝑉 -𝐿𝑖𝑛𝑒𝑎𝑟<sup>𝑖</sup> 𝜏 (𝑠<sup>1</sup> ) is 𝑅 𝑑× 𝑑 ℎ , where 𝑖 (𝑖 ∈ [1, ℎ]) represent the 𝑖th head of message, and the dimension of 𝑉 𝑖 (𝑠1) is 𝑅 1× 𝑑 <sup>ℎ</sup> . We project 𝐻 (𝑙−1) [𝑠1] to 𝑉 𝑖 (𝑠1) through 𝑉 -𝐿𝑖𝑛𝑒𝑎𝑟<sup>𝑖</sup> 𝜏 (𝑠<sup>1</sup> ) (i.e., the value dimension), and each 𝜏 (·) has its own parameter 𝑉 -𝐿𝑖𝑛𝑒𝑎𝑟<sup>𝑖</sup> 𝜏 (𝑠<sup>1</sup> ) on the 𝑖th head

<span id="page-8-6"></span><span id="page-8-5"></span>
$$MSG-head^{i}(s_{1}, e, t) = V^{i}(s_{1}) \times W_{\phi(e)}^{MSG}.$$

$$\tag{7}$$

Equation [\(7\)](#page-8-6) calculates the message value of the 𝑖th head from 𝑠<sup>1</sup> to 𝑡. The 𝑊 𝑀𝑆𝐺 𝜙 (𝑒 ) ∈ 𝑅 𝑑 × 𝑑 <sup>ℎ</sup> stands for a learnable parameter matrix for edge type 𝜙 (𝑒), and each 𝜙 (·) has its own 𝑊 𝑀𝑆𝐺 <sup>𝜙</sup> (<sup>𝑒</sup> ) matrix. The dimension of 𝑀𝑆𝐺-ℎ𝑒𝑎𝑑<sup>𝑖</sup> (𝑠1, 𝑒, 𝑡) is 𝑅 1× 𝑑 <sup>ℎ</sup> (i.e., 𝑅 1× 𝑑 <sup>ℎ</sup> × 𝑅 𝑑 × 𝑑 <sup>ℎ</sup> → 𝑅 1× 𝑑 ℎ )

$$\mathbf{Message}_{DSHGT}(s_1, e, t) = \prod_{i \in [1, h]} MSG-head^i(s_1, e, t). \tag{8}$$

The message value from 𝑠<sup>1</sup> to 𝑡 is calculated in Equation [\(8\)](#page-8-5), in which the ℎ heads message values from Equation [\(7\)](#page-8-6) will be concatenated together to a matrix with 𝑅 ℎ× 𝑑 <sup>ℎ</sup> dimensions. Note the message calculation will be the same for all the triplets, <𝜏 (𝑠2), 𝜙 (𝑒), 𝜏 (𝑡)>, <𝜏 (𝑠3), 𝜙 (𝑒), 𝜏 (𝑡)>, and so forth.

202:10 T. Zhang et al.

<span id="page-9-0"></span>4.2.4 Heterogeneous Node Embedding Aggregation (Figure [3\(](#page-7-1)d)). Thirdly, we calculate the aggregation of attention and message from 𝑠<sup>1</sup> to 𝑡

$$\tilde{H}^{l}[t_{s_{1}}] = \mathbf{Attention}_{DSHGT}(s_{1}, e, t) \otimes \mathbf{Message}_{DSHGT}(s_{1}, e, t). \tag{9}$$

The weighted message from 𝑠<sup>1</sup> is shown in Equation [\(9\)](#page-9-1), where ⊗ is element-wise multiplication. The dimension of AttentionDSHGT (𝑠1, 𝑒, 𝑡)) is 𝑅 ℎ×1 , and the dimension of MessageDSHGT (𝑠1, 𝑒, 𝑡) is 𝑅 ℎ× 𝑑 <sup>ℎ</sup> . Note the weighted message calculation will be the same for all the triplets.

After calculating the weighted message for all neighbors of 𝑁 (𝑡), we could update the target node 𝑡 embedding based on messages from its neighbors

<span id="page-9-2"></span><span id="page-9-1"></span>
$$\tilde{H}^{l}[t] = \bigoplus_{\forall s \in N(t)} \tilde{H}^{l}[t_{s}]. \tag{10}$$

We then reshape the vector to 𝐻˜ 𝑙 [𝑡] ∈ 𝑅 1×𝑑

$$H^{l}[t] = \alpha \left( \tilde{H}^{l}[t] \cdot A\text{-}Linear_{\tau(t)} \right) + H^{l-1}[t]. \tag{11}$$

In Equation [\(11\)](#page-9-2), the 𝐻˜ 𝑙 [𝑡] stands for the node 𝑡 embedding for current layer, the 𝐻 𝑙−1 [𝑡] stands for the node 𝑡 embedding from previous layer, the 𝛼 is the activation function (i.e., Rectified Linear Unit). We project 𝐻˜ 𝑙 [𝑡] through 𝐴-𝐿𝑖𝑛𝑒𝑎𝑟<sup>𝜏</sup> (𝑡) ∈ 𝑅 𝑑×𝑑 . Note each 𝜏 (·) has its own parameter in 𝐴-𝐿𝑖𝑛𝑒𝑎𝑟<sup>𝜏</sup> (𝑡) . The projection (i.e., 𝐴-𝐿𝑖𝑛𝑒𝑎𝑟<sup>𝜏</sup> (𝑡) (𝐻˜ 𝑙 [𝑡])) will then go through the activation function before adding up the node 𝑡 embedding from the previous layer as residual, and yield the final node 𝑡 embedding for the current layer. In one iteration, we update all the nodes' embedding within the heterogeneous graph following the same procedure. We iterate this calculation for every nodes within the method-level CPG for 𝐿 layers. The 𝐿th layer output 𝐻 𝐿 [𝑡] (Figure [3\(](#page-7-1)d)) will be used for downstream tasks.

4.2.5 Dual-Supervisors Learning (Figure [3\(](#page-7-1)e)). The DSHGT node embedding procedure will go through 𝐿 times (i.e., 𝐿 layers of DSHGT), and each layer will use the previous layer's embedding as input (the initial layer's input is based on the CPG embedding, details in Section [4.1\)](#page-5-3). In our experiments, we perform empirical study and set 𝐿 = 3 (details analyzed in Section [5.4\)](#page-17-0). As the output form DSHGT (i.e., 𝐻 𝐿 [𝑡]) is node-based embedding, we construct a Readout layer for graph-level embedding output:

$$z^{\mathcal{G}} = MEAN\left(\text{MLP}\left(X \oplus H^{L}\right)\right). \tag{12}$$

Instead of directly taking out the embeddings, we concatenate them with the initial node embedding, pass through a shallow Multi-Layer Perceptron (MLP), and follow with a row-wise MEAN operation. X is defined in Section [3.1,](#page-4-2) which represents the initial node embedding.

This output then goes through a dual-supervisors structure (i.e., MLP and Decoder) for multi-task purposes (Figure [3\(](#page-7-1)e)). For detecting vulnerabilities within the source code (Figure [3\(](#page-7-1)e)(b)), we use 1 layer MLP for 0/1 classification, where 0 stands for no vulnerability while 1 means the source code segment contains vulnerabilities. We only test whether the code snippets contain vulnerabilities, and do not classify them into a specific type of CWE. On the other hand, We consider the graph-level embedding as an Encoder for the source code and design the corresponding Decoder (1-layer LSTM) to summarize the corresponding source code comments sequence-to-sequence (Figure [3\(](#page-7-1)e)(c)). Then we compare the generated code comments with comments within source code (i.e., the ground truth) and yield cross entropy loss for multi-tasks. To leverage the loss from the two supervisors, we implement the following equation for loss fusion:

<span id="page-9-3"></span>
$$loss = (1 - \lambda) \times loss_{main} + \lambda \times loss_{sup}. \tag{13}$$

In Equation [\(13\)](#page-9-3), 𝑙𝑜𝑠𝑠𝑚𝑎𝑖𝑛 is the loss of 0/1 classification and 𝑙𝑜𝑠𝑠𝑠𝑢𝑝 is the loss of code comments prediction. The 𝜆 is the parameter for adjusting the weight of 𝑙𝑜𝑠𝑠𝑠𝑢𝑝 in 𝑙𝑜𝑠𝑠.

#### 5 Experiment

<span id="page-10-0"></span>We evaluate the performance of our framework on different datasets against a number of state-ofthe-art graph-based or traditional vulnerability detection models. We aim to answer the following research questions (RQs):

- RQ1: How well our proposed framework performs compared with other baselines in public C/C++ vulnerability datasets?
  - Motivation. This RQ aims to assess the performance of our framework against existing state-ofthe-art methods (as baselines) in public C/C++ vulnerability datasets. We conduct experiments on the most representative 22 vulnerability categories for comprehensive performance comparison and analysis through widely-used evaluation metrics.
- RQ2: Can the framework achieve a consistently higher vulnerability detection capability when applied to other programming languages? Motivation. This RQ investigates the cross-language vulnerability detection capabilities of DSHGT. It aims to answer whether DSHGT can detect similar vulnerabilities in other programming languages (i.e., Personal Home Page (PHP), Java, etc.) if only trained in one programming language (C/C++), from which the transferability of the proposed framework can be well studied.
- RQ3: How to balance the contribution from the two supervisors (i.e., vulnerability and code comment oracles) to improve the performance? Motivation. We are motivated to investigate the necessity of designing multi-task learning with dual supervisors in DSHGT for dealing with the vulnerability label oracle and the code comment oracle. Additionally, we aim to study how much the code comments, as supplementary information, can contribute to the overall performance when detecting the vulnerabilities.
- RQ4: How much can the CPG input representation and HGT backbone improve the performance? Motivation. This RQ aims to evaluate the impact of different code graph representations on heterogeneous graph learning using HGT. The significance of using CPG and its heterogeneous edge types, which encompasses rich semantic and syntactic data of code snippets, is unveiled through a detailed ablation study, including the comparison with different code graph representations such as AST, PDG, AST+CFG, and AST+PDG. We then study whether learning the heterogeneity attributes in these code graph representations can help improve the performance in vulnerability detection tasks.
- RQ5: How effective is our proposed method when applied to detect vulnerabilities in real-world open source projects? Motivation. We are motivated to further validate the practicality of DSHGT in detecting

vulnerabilities in real-world projects.

The rationale for designing these RQs are: (1) To evaluate the comprehensive efficacy of our proposed framework, DSHGT, in performing vulnerability detection tasks on the extensively utilized Software Assurance Reference Dataset (SARD), and to benchmark it against four prevailing state-of-the-art baseline models (RQ1); (2) To ascertain whether DSHGT demonstrates a programming language-agnostic ability for vulnerability detection, such that training the model on one programming language allows it to retain knowledge of vulnerable code patterns, which can then be applied to identify similar vulnerabilities across different programming languages (RQ2); (3) To investigate the impact of incorporating code comments on enhancing the understanding

202:12 T. Zhang et al.

| Model Information    | HGT       | Decoder | MLP     | Total     |
|----------------------|-----------|---------|---------|-----------|
| Number of Parameters | 5,091,894 | 46,280  | 12,456  | 5,150,720 |
| Size                 | 5.09 MB   | 0.05 MB | 0.01 MB | 5.15 MB   |

<span id="page-11-0"></span>Table 1. Information of Models Parameters

<span id="page-11-1"></span>Table 2. Hyperparameter Setup

| Name                 | Setup                           |
|----------------------|---------------------------------|
| Readout func (HGT)   | 2 linear layers, 1 output layer |
| Layer depth (HGT)    | 3                               |
| Attention head (HGT) | 4                               |
| Loss function        | Cross entropy loss              |
| Optimizer            | Adam [19]                       |
| Learning rate        | 2e-3                            |
| Dropout rate         | 0.5                             |
| Batch size           | 64                              |
| Epochs               | 50                              |
| Weight initializer   | Xavier [15]                     |

of code semantics, due to the additional context they provide, and to assess the potential of bolstering vulnerability detection performance by encoding comment information authored by domain experts (RQ3); (4) To examine the significance of employing the CPG in the domain of vulnerability detection and to explore whether leveraging the heterogeneity attributes within the graph structure can amplify the performance in identifying vulnerabilities (RQ4); and (5) To probe the practical applicability of DSHGT in the context of unearthing vulnerabilities within more intricate, real-world software systems (RQ5).

#### 5.1 Experimental Setup

We describe the experimental setup in this section, including the environment, baselines, evaluation metrics, and the preparation of the dataset. The parameter statistics of models are shown in Table [1.](#page-11-0)

- 5.1.1 Environment. We implemented our heterogeneous graph-based vulnerability detection model using Python v3.7 and Pytorch v1.11.0. As mentioned in Section [4.1,](#page-5-3) we leveraged Joern to generate the initial CPG of different programming languages. We trained and tested our model on a computer with an 8-core 3.8 GHz Intel Xeon CPU and an NVIDIA 3080Ti GPU. The hyperparameter setup could be found in Table [2.](#page-11-1)
- 5.1.2 Baselines. We compared our DSHGT with the following state-of-the-art baselines and reported the comparison statistics.

LIN et al. [\[29\]](#page-27-5) designs a framework that uses data sources of different types for learning unified high-level representations of code snippets. It uses BiLSTM as the core component of the learning process.

DEVIGN [\[43\]](#page-28-0) combines AST, program control and data dependency as the joint graph to represent the composite code representation, from which a GGNN model is designed to learn the graph-level embeddings for the vulnerability detection task.

FUNDED [\[36\]](#page-27-6) integrates data and control flow into the AST as the code graph representation, which is then used as the input for the GGNN to train the vulnerability detection model. It uses Word2Vec [\[30\]](#page-27-17) to generate the initial node embedding.

DeepWukong [\[7\]](#page-26-4) is also a graph learning-based approach that encodes both textual and structured information of code into code representations. It is designed specifically to detect C/C++ vulnerabilities. It uses Doc2Vec [\[22\]](#page-27-14) to generate initial node embeddings from PDG.

Note that for all baseline models, we used the default hyperparameters as reported in the respective literature.

- 5.1.3 Evaluation Metrics. We used Accuracy, Precision, Recall, and F1 scores to evaluate the vulnerabilities detected by a model, which are widely used in the machine learning community to verify the generalization ability of a predictive model [\[28\]](#page-27-0).
- 5.1.4 Dataset Preparation. We used several vulnerability datasets to verify our model and compared the performance with baseline models.

For RQ1 to RQ4, we chose the SARD, which is a widely used vulnerability database with a large set of synthetic programs [\[7,](#page-26-4) [28,](#page-27-0) [36\]](#page-27-6). In SARD, a program is labeled as good (not vulnerable), bad (vulnerable) or mix (vulnerable with patched updates). For vulnerable programs, SARD describes the vulnerability and the vulnerability type in CWE-ID (Common W eakness Enumeration IDentifier) formats. It also contains the human-crafted annotations in the program as supplementary information of the codes. We used a total of 22 categories for C/C++, Java, and PHP, of which are the 10 most common types in 2022 CWE Top 25 Most Dangerous Software Weaknesses[2](#page-12-0) and the rest 12 are most typical of other types. Regarding the sample numbers of each type in CWE we present and explain in detail in Table [13.](#page-29-1) In each type, we selected 80% of the sample size as the training dataset and 20% as the test dataset. These categories are harvested from SARD, which is comprehensive and covers most of the vulnerability types.

For RQ5, we leveraged three real-world open source projects, FFmpeg, [3](#page-12-1) QEMU, [4](#page-12-2) and Wireshark. [5](#page-12-3) These three large open source projects are written in C, involving many contributions and code commits from software developers. The labels of FFmpeg, Wireshark, and QEMU are based on Vulnerability Fix Commits (VFCs) or non-VFCs (non-VFCs) of these projects. The VFCs are the code commits that fix a potential vulnerability of a function/method, while the non-VFCs are commits considered less relevant to fix vulnerabilities. The detailed statistics and descriptions of the datasets can be found in Table [8.](#page-23-0)

Code generation varies slightly across these real-world projects due to the distinctive presentation of code in each of them. For QEMU and FFmpeg, the code data are stored in the format of JavaScript Object Notation, where the code snippets are under the "func" key and the labels are under the "target" key (shown in Figure [4\)](#page-13-0). Based on that, we developed a Python script to extract the code snippet as well as its labels iteratively, and use Joern to convert the respective code snippet into CPG stored in the dot file. Taking Figure [4\(](#page-13-0)b) as an example, the dot file encompasses varying node and edge information, as well as its label indicating the abnormality, resulting in the heterogeneous graph that can be encoded for vulnerability detection tasks. Regarding the Wireshark project, the codes are stored in a similar way to the SARD dataset, where each code file is accompanied by a corresponding manifest.sarif file, including some artifact information such as authors, index of the file, line of vulnerability, and so forth (shown in Figure [5\(](#page-13-1)a) and (b)). The CPG of codes in Wireshark is generated in the same way as QEMU and FFmpeg using Joern.

#### 5.2 Performance Analysis on SARD (RQ1)

We first verified the effectiveness of the proposed model and other baselines on a number of CWE vulnerability types, from which the models are trained and tested on SARD synthetic code samples. Note that the training and testing data ratio is 80% and 20%, respectively. Table [3](#page-14-0) reports the overall performance of each model on different vulnerability types using Accuracy and F1 (best results

<span id="page-12-0"></span><sup>2</sup>[https://cwe.mitre.org/top25/archive/2022/2022\\_cwe\\_top25.html](https://cwe.mitre.org/top25/archive/2022/2022_cwe_top25.html)

<span id="page-12-1"></span><sup>3</sup><https://ffmpeg.org/>

<span id="page-12-2"></span><sup>4</sup><https://www.qemu.org/>

<span id="page-12-3"></span><sup>5</sup><https://samate.nist.gov/SARD/test-suites/8>

202:14 T. Zhang et al.

Fig. 4. Code sample of QEMU and FFmpeg, along with corresponding generated dot file.

Fig. 5. Code sample of Wireshark and manifest.sarif file, along with the corresponding dot file.

<span id="page-14-0"></span>

| Model<br>Metric | DEVIGN |      | LIN et al. |      | FUNDED |      |      | DeepWukong |      | DSHGT𝑛𝑜𝐴𝑛𝑛𝑜 | DSHGT |      |
|-----------------|--------|------|------------|------|--------|------|------|------------|------|-------------|-------|------|
| Dataset         | ACC    | F1   | ACC        | F1   | ACC    | F1   | ACC  | F1         | ACC  | F1          | ACC   | F1   |
| CWE-119         | 0.79   | 0.81 | 0.85       | 0.78 | 0.83   | 0.85 | 0.82 | 0.84       | 0.80 | 0.86        | 0.84  | 0.87 |
| CWE-400         | 0.84   | 0.81 | 0.79       | 0.76 | 0.84   | 0.80 | 0.84 | 0.79       | 0.82 | 0.83        | 0.83  | 0.85 |
| CWE-404         | 0.84   | 0.82 | 0.83       | 0.74 | 0.81   | 0.85 | 0.83 | 0.84       | 0.83 | 0.88        | 0.88  | 0.90 |
| CWE-369         | 0.83   | 0.78 | 0.82       | 0.80 | 0.86   | 0.84 | 0.91 | 0.87       | 0.90 | 0.91        | 0.89  | 0.88 |
| CWE-191         | 0.82   | 0.76 | 0.80       | 0.73 | 0.87   | 0.90 | 0.75 | 0.81       | 0.81 | 0.87        | 0.85  | 0.91 |
| CWE-476         | 0.91   | 0.87 | 0.89       | 0.83 | 0.83   | 0.87 | 0.90 | 0.86       | 0.85 | 0.84        | 0.86  | 0.89 |
| CWE-467         | 0.79   | 0.84 | 0.87       | 0.81 | 0.85   | 0.86 | 0.88 | 0.86       | 0.86 | 0.83        | 0.90  | 0.87 |
| CWE-78          | 0.82   | 0.84 | 0.89       | 0.79 | 0.83   | 0.86 | 0.84 | 0.83       | 0.84 | 0.86        | 0.85  | 0.84 |
| CWE-772         | 0.83   | 0.77 | 0.85       | 0.81 | 0.86   | 0.87 | 0.86 | 0.83       | 0.86 | 0.88        | 0.90  | 0.88 |
| CWE-190         | 0.86   | 0.83 | 0.83       | 0.79 | 0.86   | 0.84 | 0.87 | 0.83       | 0.85 | 0.82        | 0.92  | 0.87 |
| CWE-770         | 0.87   | 0.84 | 0.89       | 0.80 | 0.85   | 0.87 | 0.86 | 0.87       | 0.85 | 0.86        | 0.90  | 0.89 |
| CWE-666         | 0.85   | 0.84 | 0.88       | 0.86 | 0.89   | 0.90 | 0.87 | 0.92       | 0.86 | 0.91        | 0.90  | 0.93 |
| CWE-665         | 0.83   | 0.87 | 0.90       | 0.79 | 0.93   | 0.88 | 0.92 | 0.89       | 0.92 | 0.92        | 0.94  | 0.92 |
| CWE-758         | 0.84   | 0.87 | 0.86       | 0.83 | 0.84   | 0.88 | 0.87 | 0.92       | 0.85 | 0.89        | 0.91  | 0.93 |
| CWE-469         | 0.75   | 0.79 | 0.78       | 0.76 | 0.86   | 0.83 | 0.76 | 0.79       | 0.83 | 0.84        | 0.83  | 0.86 |
| CWE-676         | 0.84   | 0.80 | 0.84       | 0.75 | 0.92   | 0.91 | 0.89 | 0.83       | 0.86 | 0.89        | 0.90  | 0.91 |
| CWE-834         | 0.70   | 0.62 | 0.76       | 0.74 | 0.84   | 0.79 | 0.74 | 0.72       | 0.83 | 0.76        | 0.87  | 0.82 |
| CWE-79          | 0.82   | 0.84 | 0.84       | 0.85 | 0.85   | 0.83 | 0.86 | 0.88       | 0.86 | 0.87        | 0.88  | 0.90 |
| CWE-89          | 0.85   | 0.82 | 0.76       | 0.80 | 0.83   | 0.85 | 0.81 | 0.84       | 0.87 | 0.85        | 0.87  | 0.87 |
| CWE-416         | 0.83   | 0.85 | 0.80       | 0.81 | 0.84   | 0.87 | 0.79 | 0.84       | 0.85 | 0.88        | 0.88  | 0.90 |
| CWE-20          | 0.84   | 0.88 | 0.80       | 0.83 | 0.87   | 0.89 | 0.86 | 0.87       | 0.89 | 0.90        | 0.90  | 0.92 |
| CWE-125         | 0.81   | 0.85 | 0.78       | 0.83 | 0.82   | 0.87 | 0.84 | 0.84       | 0.85 | 0.86        | 0.86  | 0.89 |

Table 3. Results of the Comparison with Different Baselines on SARD (Accuracy and F1)

Best results are marked in bold.

are marked in bold). The other metrics on Precision and Recall can be found in Table [14](#page-30-0) in the appendix. In general, even without incorporating the semantic meaning of code comments into the model (DSHGT𝑛𝑜𝐴𝑛𝑛𝑜 ), our proposed model achieves promising results on almost all vulnerability types. DSHGT𝑛𝑜𝐴𝑛𝑛𝑜 is the variant of DSHGT only training on code representation graph using vulnerability oracle. Devign, Lin et al., DeepWukong, and DSHGT𝑛𝑜𝐴𝑛𝑛𝑜 give low F1 and accuracy score on the CWE-834 dataset, which describes an "Excessive Iteration" vulnerability that leads to the over-consumption of resources and can be adversely affected by attackers. This type of vulnerability presents no clear sign of vulnerable code patterns and is hardly identified by learning solely on code graph representations or code tokens. Note that the method in DeepWuKong of constructing XFGs is based on prior knowledge of vulnerable code locations, but this is infeasible to retrieve that in real-world scenarios. In order to facilitate comparisons on an equal footing, we created a dataset for each method individually, which could lead to slightly different results compared to those presented in the original paper of DeepWukong. DSHGT, on the other hand, also leverages the semantic code comment information of the programs to enhance the robustness of the detection ability, thus achieving much better results compared with DSHGT𝑛𝑜𝐴𝑛𝑛𝑜 and other baselines. It can also be observed that both Devign and Lin et al. perform undesirable on CWE-469, in which the vulnerability is caused by the misuse of the pointer variable, while DSHGT is the best-performing model on this dataset, indicating that the intra-program dependence in the CPG provides sufficient information when modeling the code graph in this case. FUNDED achieves marginal performance gain compared with DSHGT and DeepWukong on CWE-676. We discover that this dataset relates to "Use of Potentially Dangerous Function" vulnerability, which can be identified by models capable of encoding control flow information. Therefore, FUNDED, DeepWukong and DSHGT achieve similar

202:16 T. Zhang et al.

<span id="page-15-0"></span>

| 𝑇 -Test Data<br>Comparison |     | Mean   | Standard Deviation | 𝑇 -value | Null Hypothesis(H0) | Alternative Hypothesis(H1) |
|----------------------------|-----|--------|--------------------|----------|---------------------|----------------------------|
|                            | ACC | 0.8786 | 0.0329             | 2.0262   | %                   | !                          |
| DSHGT-DEVIGN               |     | 0.8205 | 0.0489             |          |                     |                            |
|                            | F1  | 0.8791 | 0.0333             | 2.8975   | %                   | !                          |
|                            |     | 0.7909 | 0.0385             |          |                     |                            |
|                            | ACC | 0.8795 | 0.0337             | 2.2596   | %                   | !                          |
| DSHGT-LIN et al.           |     | 0.8518 | 0.0274             |          |                     |                            |
|                            | F1  | 0.8845 | 0.0302             | 2.4167   | %                   | !                          |
|                            |     | 0.8586 | 0.0322             |          |                     |                            |
|                            | ACC | 0.8827 | 0.0361             | 2.561    | %                   | !                          |
| DSHGT-FUNDED               |     | 0.8331 | 0.0546             |          |                     |                            |
|                            | F1  | 0.8841 | 0.0367             | 1.520    | !                   | %                          |
|                            |     | 0.8573 | 0.0388             |          |                     |                            |
|                            |     | 0.8645 | 0.0184             | 2.6197   | %                   | !                          |
| DSHGT-DeepWukong           | ACC | 0.8486 | 0.0281             |          |                     |                            |
|                            | F1  | 0.8841 | 0.0367             | 1.520    | !                   | %                          |
|                            |     | 0.8361 | 0.0517             |          |                     |                            |
|                            | ACC | 0.8682 | 0.018              | 2.6006   | %                   | !                          |
|                            |     | 0.8536 | 0.0197             |          |                     |                            |
| DSHGT-DSHGTnoAnno          |     | 0.8800 | 0.012              |          | !                   | %                          |
|                            | F1  | 0.8636 | 0.0194             | 1.3149   |                     |                            |

Table 4. Results of 𝑇 -Test

results on this dataset. Lin et al. achieves the best Accuracy score on CWE-78, indicating high True Positive and Negative numbers. Yet it reports a low F1 score with poor results on Precision and Recall. Overall, DSHGT achieves the best results on most of the tested datasets, with an average 88.05% on accuracy and 88.35% on F1.

In order to more clearly and accurately demonstrate the advantages of the DSHGT, we also performed a quantitative analysis of the experiment data (Table [3\)](#page-14-0), using independent samples t-test. We tested DSHGT against DEVIGN, LIN et al., FUNDED, DeepWukong, and DSHGT𝑛𝑜𝐴𝑛𝑛𝑜 separately. In each test the comparisons were made separately for Accuracy and F1. The quantitative analysis is used to show whether DSHGT is due to the comparison schemes. We use DSHGT.𝐴𝐶𝐶 to denote a set of experiment results. Use 𝑋¯ DSHGT.𝐴𝐶𝐶 to denote the mean of DSHGT.𝐴𝐶𝐶, 𝑆DSHGT.𝐴𝐶𝐶 to denote the standard deviation, and 𝑁DSHGT.𝐴𝐶𝐶 to denote the number of samples:

$$\bar{X}_{DSHGT,ACC} = \frac{1}{N_{DSHGT,ACC}} \sum_{i=1}^{N_{DSHGT,ACC}} \bar{X}_{DSHGT,ACC}^{i}$$

$$S_{DSHGT,ACC} = \sqrt{\frac{1}{N_{DSHGT,ACC} - 1}} \sum_{i=1}^{N_{DSHGT,ACC}} (\bar{X}_{DSHGT,ACC}^{i} - \bar{X}_{DSHGT,ACC})^{2}}.$$
(14)

When we compare 𝐷𝐸𝑉𝐼𝐺𝑁 .𝐴𝐶𝐶 and DSHGT.𝐴𝐶𝐶, we can construct from the definition of the t-distribution: 𝑋¯

$$\frac{\bar{X}_{DSHGT,ACC} - \bar{X}_{DEVIGN,ACC}}{\sqrt{\frac{S_{DSHGT,ACC}^2}{N_{DSHGT,ACC}}} + \frac{S_{DEVIGN,ACC}^2}{N_{DEVIGN,ACC}}} \sim t(V), \tag{15}$$

where the degrees of freedom𝑉 of this t-distribution are related to the degrees of freedom𝑉DSHGT.𝐴𝐶𝐶 and 𝑉𝐷𝐸𝑉 𝐼𝐺𝑁 .𝐴𝐶𝐶:

$$V \approx \frac{\left(\frac{S_{DSHGT,ACC}^2}{N_{DSHGT,ACC}} + \frac{S_{DEVIGN,ACC}^2}{N_{DEVIGN,ACC}}\right)^2}{\frac{S_{DSHGT,ACC}^4}{N_{DSHGT,ACC}^2} + \frac{S_{DEVIGN,ACC}^4}{N_{DEVIGN,ACC}^2 \cdot V_{DEVIGN,ACC}}}.$$
(16)

We performed a quantitative analysis of the experimental results based on the aforementioned 𝑋¯, 𝑆, 𝑉 for the t-test, and the results are presented in Table [4.](#page-15-0) We first set a common significance level of 0.05 and degrees of freedom as 42. Then we formulated two hypotheses and set a common significance level of 0.05:

- —Null Hypothesis (H0): There is no significant difference between the means of the two samples, i.e., 𝜇1 = 𝜇2.
- —Alternative Hypothesis (H1): There is a significant difference between the means of the two samples, i.e., 𝜇1 ≠ 𝜇2.

It can be observed that we can reject the Null Hypothesis and accept the Alternative Hypothesis except for F1 in comparison to DSHGT and FUNDED, F1 in comparison to DSHGT and DeepWukong and F1 in comparison to DSHGT and DSHGTnoAnno. In all three of the above comparisons, we cannot quantitatively determine that DSHGT is better at a significance level of 0.05. Nevertheless, upon a direct and close examination of the results, it becomes evident that DSHGT outperforms the comparison programs in all three metrics.

While the enhancement of the proposed method is modest in comparison to the baselines, our primary objective is to enhance the generalizability of our detection model, as evidenced by the subsequent experiments.

#### 5.3 Transferability on Other Programming Languages (RQ2)

We experimented with the transferring capability of our proposed model against other baselines. To achieve that, we adopted the transfer learning technique by keeping the model structure and weights trained on C/C++ dataset, and fine-tuned that on other programming languages for vulnerability detection tasks. It is proven feasible in [\[36\]](#page-27-6) that the model trained in one programming language domain can preserve the knowledge of vulnerable code patterns and thus be used to detect similar vulnerabilities in other programming languages.

In this case, we first trained our model and other baselines on C/C++ datasets. To transfer the knowledge learned from C/C++, we froze the architecture of HGT in our framework and only fine-tuned the final MLP classifier (2 linear layers and 1 output layer) for 10 epochs. Note that we first transformed different programming languages into CPG in a languages-agnostic manner and then employed DSHGT on these graphs so that DSHGT can be easily employed to detect similar vulnerabilities in other programming languages. We selected three types of vulnerabilities, CWE-78, CWE-79, and CWE-89, to further verify the transferability of our approach, as these are the only vulnerability types that co-occur across the C/C++, Java, and PHP programming languages in the dataset. We considered two cases that use transfer learning, C/C++ to Java and C/C++ to PHP. Figure [7](#page-18-0) shows the result of the models' transferability on CWE-78, CWE-79, and CWE-89. It can be observed that our pre-trained model can better capture the prior vulnerable code patterns and achieve promising results when applied to other programming languages, with 84% accuracy from C to Java and 88% accuracy from C to PHP.

We further explored the rationale behind the effectiveness of using transfer learning. It can be observed from Figure [6](#page-17-1) that both C/C++ and Java code samples in CWE-78 construct an OS command (highlighted in red) using externally-influenced input from an upstream component without validating the special element that could harm the system, thus are under threat of command inject attacks. In the CPG of both code samples, a control flow edge should exist if this command variable is validated before being used by other threads, thus presenting a similar code pattern regardless of language syntax. The result verifies that our model can better capture both contextual semantics and underlying structure (syntax, control-, and data-flow) of the codes with the help of CPG and the corresponding heterogeneous graph learning, thus able to preserve the language-agnostic vulnerable code patterns.

<span id="page-17-1"></span>202:18 T. Zhang et al.

Fig. 6. Both C/C++ and Java code samples with "OS Command Injection" vulnerability on CWE-78.

#### 5.4 Impact of Dual-supervisors (RQ3)

<span id="page-17-0"></span>To answer RQ3, we studied the necessity of designing multi-task learning with dual supervisors to enhance the performance of DSHGT as well as how to balance between two supervisors responsible for dealing with the vulnerability label oracle and the code comment oracle, in which the textual code comments are used as supplementary information. Note the use of auxiliary annotations of code snippets is proven helpful for enhancing comprehension of code semantics and has already been used in tasks like code completion [\[10\]](#page-26-11), code summarization [\[27\]](#page-27-18), and code retrieval [\[35\]](#page-27-19). For example, PLBART [\[1\]](#page-26-12) demonstrates promising performance in code summarization and generation by pretraining a sequence-to-sequence network on code functions and their relevant natural language descriptions. Similarly, CodeBERT [\[42\]](#page-28-7) and GraphCodeBERT [\[11\]](#page-26-13) implement transformerbased neural architectures on corpora composed of code functions and their respective code comments, with the aim of deriving high-quality embedding representations of code. We thus hypothesize that the graph code embedding should contain rich semantic information capable of summarizing the code snippets in code comment formats. Apart from that, the sensitivity hyperparameter 𝜆 was explored in the experiment to investigate the level of impact caused by contextual code comments when training the model, in which 0 indicates only training the model based on vulnerability labels, while 1 means only optimizing the model toward generating correct code comment summaries of codes (reflected in Equation [\(13\)](#page-9-3)).

We first experimented on the HGT layer depth and compare the change of layer depth against detection performance and mode training cost. It is shown in Table [5](#page-18-1) (best results are marked in bold) that the time cost increases with the increase of HGT layer depths, and F1 reaches the highest when layer depth is 3. We thus chose 3 as the layer depth setup for HGT. We also recorded CPG build times for each CWE type to study the time consumption of graph construction (as shown in Figure [8\)](#page-19-0). It is observed clearly that the time consumption of graph construction, ranging from 7 to

<span id="page-18-0"></span>Fig. 7. Knowledge transferring capability from C/C++ to other programming languages.

<span id="page-18-1"></span>Table 5. Analysis on HGT Layer and Training Time Cost on CWE-119

| Metric               | HGT layer depths |      |       |       |       |  |
|----------------------|------------------|------|-------|-------|-------|--|
|                      | 1                | 2    | 3     | 4     | 5     |  |
| F1                   | 0.79             | 0.87 | 0.89  | 0.88  | 0.85  |  |
| Training Time Cost/h | 4.83             | 9.45 | 14.88 | 19.81 | 23.64 |  |

Best results are marked in bold.

<span id="page-19-0"></span>202:20 T. Zhang et al.

Fig. 8. CPG building time.

13 seconds depending on number of code lines and the complexity of invocation among functions, is relatively small compared to the overall training period of DSHGT (in the magnitude of hours).

Regarding the sensitivity of 𝜆, we conducted experiments on four representative vulnerability types from the top-25 reported vulnerabilities in the year of 2023,[6](#page-19-1) including CWE-119 (Improper Restriction of Operations within the Bounds of a Memory Buffer), CWE-190 (Integer Overflow or Wraparound), CWE-476 (NULL Pointer Dereference), and CWE-416 (Use After Free). Figure [9](#page-20-0) reveals the change of Accuracy and F1 scores along with 𝜆. Both scores on four datasets reach the highest when 𝜆 = 0.2 and decrease afterwards on, indicating that over-reliance on code comments aggravates the vulnerability detection ability subject to the quality and number of code comments in the programs, while using semantic information in code comments is beneficial to some extent. We provide two concrete examples to show the effectiveness of harnessing the auxiliary code comments. Figure [10\(](#page-20-1)a) demonstrates a potential buffer overflow vulnerability, where the character "A" is attempted to be written into the array buf with non-existent index 4105 (line 10 of the code). This simple code structure leads to an over-simplified code graph representation, thus is easy to be misclassified by simply using graph learning-based models. However, the code comment "Writing outside the bounds of the 'buf' array" provides specific descriptions of this vulnerability in the code snippets, the semantics of which are then comprehended into the graph-level embedding through the training process and become helpful for determining whether the method is vulnerable. Another code example Figure [10\(](#page-20-1)b) illustrates the vulnerability caused by potential variable underflow. In this code sample, the variable data is initially declared as an int64\_t on line 3. Its value is then assigned by the function CWE191\_Integer\_Underflow\_\_int64\_t\_min\_predec\_61b\_bad-Source(), decrementing the variable data without a value check can lead to a potential underflow error owing to the possibility that the value of the variable data is set to the lower bound of the type int64\_t (line 8 of the code). The generated code graph fails to capture this information because CWE191\_Integer\_Underflow\_\_int64\_t\_min\_predec\_61b\_badSource() lacks a return statement, resulting in the miss of both data and control edges in this case. In contrast, the dual-supervisor structure in DSHGT, which harnesses the code comments "Decrementing data but needs value check" in line 7, successfully comprehends natural descriptions of the functionality in this code snippet and consequently leads to correct prediction results.

<span id="page-19-1"></span><sup>6</sup>[https://cwe.mitre.org/top25/archive/2023/2023\\_top25\\_list.html](https://cwe.mitre.org/top25/archive/2023/2023_top25_list.html)

<span id="page-20-0"></span>Fig. 9. Change of Acc and F1 along with 𝜆 on CWE-119, CWE-190, CWE-476, and CWE-416.

Fig. 10. Vulnerable code samples detected by DSHGT while Vulnerable code samples detected by DSHGT while overlooked by others.

However, it is not uncommon to have a mixture of good and bad code comments in the program. Taking CWE-119 as an example, we discover that some code comments like "fixes the problem of not freeing the data in the source" have specific meanings or descriptions for the method, the semantics of which are then comprehended into the graph-level embedding through the training process and become helpful for determining whether the method is vulnerable, while there exists some code comments like "use goodsource and badsink by changing the first GLOBAL\_CONST\_TRUE to GLOBAL\_CONST\_FALSE," which are not helpful. Another example can be found in CWE-369

<span id="page-21-0"></span>202:22 T. Zhang et al.

Fig. 11. CWE-369 code sample with redundant and noisy auxiliary comments.

<span id="page-21-1"></span>Fig. 12. Results on different code graph representations.

(shown in Figure [11\)](#page-21-0), where the code samples present redundant and noisy auxiliary comments, and the DSHGTnoAnno thus performs better than DSHGT in this case (also reflected in Table [3\)](#page-14-0). Overreliance on such code comments thus (large 𝜆) deteriorates the vulnerability detection performance.

#### 5.5 Ablation Study (RQ4)

We first investigated the use of AST, PDG, AST+CFG, and AST+PDG as different code graph representations, aiming to check the effectiveness of using CPG. As shown Figure [12,](#page-21-1) the model trained by AST-based graphs generates the worst results, meaning the sole syntax information is insufficient when detecting the code's vulnerabilities. In general, using heterogeneous code graph representations such as AST+CFG and AST+PDG produces better results than using AST and PDG separately, and CPG achieves the best results among all as it combines properties of AST, CFG, and PDG.

<span id="page-22-0"></span>

| Model                    | Metric   | ACCURACY | PRECISION | RECALL | F1   |
|--------------------------|----------|----------|-----------|--------|------|
| w/o graph-based learning | BiLSTM   | 0.72     | 0.74      | 0.65   | 0.69 |
| Graph-based learning     | 𝐻𝐺𝑇ℎ𝑜𝑚𝑜  | 0.79     | 0.80      | 0.68   | 0.74 |
|                          | 𝐻𝐺𝑇ℎ𝑒𝑡𝑒𝑟 | 0.83     | 0.92      | 0.79   | 0.86 |

Table 6. Ablation Study on Graph Learning and Non-Graph Learning on CPG

Best results are marked in bold.

Additionally, we explored the importance of heterogeneous graph learning when it comes to encoding the CPG (Table [6,](#page-22-0) best results are marked in bold). As pointed out in the previous section, the core component of enabling heterogeneous graph learning is HGT, which presents good performance when incorporating the large number neighbors of different types, i.e., complex node and edge heterogeneity in the graph structure [\[17\]](#page-27-8). To answer this, we implemented HGTℎ𝑜𝑚𝑜 , which is the variant of HGT and only maintains a single set of parameters for all relations (e.g., 𝑄-𝐿𝑖𝑛𝑒𝑎𝑟, 𝐾-𝐿𝑖𝑛𝑒𝑎𝑟 and 𝑉 -𝐿𝑖𝑛𝑒𝑎𝑟 matrices share same parameters regardless of types). By doing so, HGTℎ𝑜𝑚𝑜 preserves the graph learning ability while ignoring the various node/edge types in the CPG. It can be seen clearly that HGTℎ𝑒𝑡𝑒𝑟 demonstrates a significant performance gain across all metrics, proving the great importance of encoding the structural heterogeneity of the program graphs. Specifically, HGTℎ𝑒𝑡𝑒𝑟 keeps distinct edge-based metrics 𝑊 𝐴𝑇𝑇 𝜙 (𝑒 ) and 𝑊 𝑀𝑆𝐺 𝜙 (𝑒 ) for each edge type 𝜙 (𝑒), which enables the model to distinguish the semantic differences of relations even between the same node types. Additionally, the edge-driven attention mechanism allows the target node to measure the importance of each connected source node with different edge types. For instance, in the case of buffer overflow vulnerability in CWE-119, the falsely converted unsign length variable (source node) by atoi contributes more to the memcpy method (target node) with a larger attention value over the data dependency edge type. The importance of this unsign variable's node embedding will eventually reflect in the graph-level embedding through readout operation, which then helps downstream vulnerability detection task. Apart from that, we also study the role of graph learning in the experiment. Similar to [\[25,](#page-27-20) [29\]](#page-27-5), we use BiLSTM as the alternative to encode the code snippets, which tokenizes the code representation (i.e., CPG in this case) as input while ignoring the syntax, semantics, and flow structure information in the graphs. The experimental results show that HGTℎ𝑒𝑡𝑒𝑟 outperforms BiLSTM with a greater 10% performance gain, manifesting the significance of incorporating structure information when modeling the code snippets.

To better examine the impact of each edge type of CPG on the vulnerability detection performance, we remove one edge type at a time on the open source real-world project called Wireshark. The experimental results are shown in Table [7](#page-23-1) (best results are marked in bold). From the experimental results' perspective, it is evident that removing most edge types results in a performance drop, indicating that most edges are designed to represent specific program behavior in CPG in the vulnerability detection task. Particularly, the removal of AST edges, CFG edges, and control dependent (CDG) edges leads to a significantly negative impact on the performance. As illustrated in Table [12,](#page-29-0) AST edges represent the syntax structure of a program, while CFG and CDG edges indicate logical control flow and control dependency from one node to another. Removing these edges thus disrupts the foundational structure of the CPG. However, the deletion of ALIAS\_OF, BINDS\_TO, INHERITS\_FROM, RECEIVER, PARAMETER\_LINK and TAGGED\_BY edges, on the other hand, is less detrimental to the overall performance even though these edges represent the variable/data dependency to some extent. The rationale is that the data dependency carried by these edges is remedied by edges such as CALL, CDG, and REACHING\_DEF. In the context of a CPG, RECEIVER edges pertain to situations where an object or variable obtains a return value from

<span id="page-23-1"></span>202:24 T. Zhang et al.

Table 7. The Removal of Specific Edge Type and its Impact on Performance

| Metric           | Accuracy | Precision | Recall | F1   |
|------------------|----------|-----------|--------|------|
| Edge Type        |          |           |        |      |
| w/o Edge Removal | 0.83     | 0.80      | 0.72   | 0.76 |
| SOURCE_FILE      | 0.79     | 0.76      | 0.70   | 0.73 |
| ALIAS_OF         | 0.81     | 0.78      | 0.72   | 0.75 |
| BINDS_TO         | 0.78     | 0.77      | 0.68   | 0.72 |
| INHERITS_FROM    | 0.82     | 0.77      | 0.72   | 0.74 |
| AST              | 0.56     | 0.60      | 0.36   | 0.45 |
| CONDITION        | 0.76     | 0.75      | 0.66   | 0.70 |
| ARGUMENT         | 0.76     | 0.67      | 0.78   | 0.72 |
| CALL             | 0.71     | 0.68      | 0.61   | 0.64 |
| RECEIVER         | 0.80     | 0.79      | 0.71   | 0.75 |
| CFG              | 0.64     | 0.80      | 0.43   | 0.56 |
| DOMINATE         | 0.73     | 0.74      | 0.58   | 0.65 |
| POST_DOMINATE    | 0.70     | 0.83      | 0.56   | 0.67 |
| CDG              | 0.66     | 0.68      | 0.52   | 0.59 |
| REACHING_DEF     | 0.76     | 0.72      | 0.76   | 0.74 |
| CONTAINS         | 0.75     | 0.77      | 0.64   | 0.70 |
| EVAL_TYPE        | 0.77     | 0.76      | 0.66   | 0.71 |
| PARAMETER_LINK   | 0.80     | 0.74      | 0.69   | 0.71 |
| TAGGED_BY        | 0.80     | 0.76      | 0.72   | 0.74 |
| BINDS            | 0.78     | 0.77      | 0.67   | 0.72 |
| REF              | 0.79     | 0.84      | 0.78   | 0.81 |

Best results are marked in bold.

<span id="page-23-0"></span>Table 8. Statistics about FFmpeg, QEMU, and Wireshark

| Dataset   | Code Samples       |                        | Lines of Code | Number of Nodes | Number of Edges |  |
|-----------|--------------------|------------------------|---------------|-----------------|-----------------|--|
|           | Vulnerable Samples | Non-Vulnerable Samples |               |                 |                 |  |
| FFmpeg    | 4,981              | 4,788                  | 721,446       | 7,906,245       | 48,731,964      |  |
| QEMU      | 7,479              | 10,070                 | 875,605       | 5,276,292       | 32,376,005      |  |
| Wireshark | 637                | 2,635                  | 812,315       | 2,906,822       | 22,393,416      |  |

a function or method call. However, this relationship can be effectively represented by combining REACHING\_DEF and CALL edges. Notably, the elimination of reference (REF) edges can lead to performance enhancements. This is due to the fact that REF edges redundantly establish a direct connection between the usage of a variable and its declaration or definition in the program. Such redundancy is already captured by the REACHING\_DEF edges, which comprehensively depict the flow of data encompassing both variable definition and usage.

## 5.6 Results on Real-world Open Source Projects (RQ5)

We also verified the effectiveness of our proposed framework and other baselines on real-world programs extracted from C/C++ open source projects FFmpeg, Wireshark, and QEMU. The detailed statistics of these projects are shown in Table [8.](#page-23-0)

Table [9](#page-24-1) records the experimental results of these projects (best results are marked in bold). In general, we observe a drop in performance for both our proposed framework and other baselines on real-world open source projects, as there are fewer labeled vulnerable samples in these three projects than synthetic code samples in SARD. This is attributed to the existence of vulnerability label noise in FFmpeg, QEMU and Wireshark since the function-level vulnerabilities are labeled based on determining vulnerability-fix commits or non-VFCs of these projects. Additionally, Lin et al. underperform for all metrics, especially for Recall (high volumes of false-negative predictions),

<span id="page-24-1"></span>

| Metric    | Model     |        |            |            |        |       |
|-----------|-----------|--------|------------|------------|--------|-------|
|           |           | DEVIGN | LIN et al. | DeepWukong | FUNDED | DSHGT |
| Dataset   |           |        |            |            |        |       |
|           | ACCURACY  | 0.74   | 0.64       | 0.75       | 0.75   | 0.79  |
| FFmpeg    | PRECISION | 0.81   | 0.72       | 0.79       | 0.83   | 0.86  |
|           | RECALL    | 0.68   | 0.58       | 0.71       | 0.67   | 0.73  |
|           | F1        | 0.70   | 0.66       | 0.78       | 0.79   | 0.84  |
|           | ACCURACY  | 0.73   | 0.60       | 0.72       | 0.72   | 0.78  |
| QEMU      | PRECISION | 0.78   | 0.70       | 0.80       | 0.76   | 0.84  |
|           | RECALL    | 0.69   | 0.54       | 0.69       | 0.68   | 0.73  |
|           | F1        | 0.74   | 0.64       | 0.75       | 0.73   | 0.82  |
|           | ACCURACY  | 0.77   | 0.71       | 0.75       | 0.79   | 0.83  |
| WireShark | PRECISION | 0.64   | 0.61       | 0.72       | 0.76   | 0.80  |
|           | RECALL    | 0.68   | 0.53       | 0.69       | 0.67   | 0.72  |
|           | F1        | 0.66   | 0.57       | 0.70       | 0.71   | 0.76  |

Table 9. Results of the Comparison with Different Baselines on Real-World Projects

Best results are marked in bold.

suggesting that only using code tokens in the program to train the detection model is insufficient nor applicable to real-world projects. Other baselines present results with marginal differences, while DSHGT outperforms all of them. Our investigation reveals a substantial presence of vulnerabilities, predominantly Memory Leak and Buffer Overflow, within these projects. To enhance the detection outcomes, a refined representation of the information associated with various edge types, specifically control flow and dependency information, is imperative in the graph-level embedding process. Since DSHGT learns on the CPG without losing the heterogeneity attributes, thus is more generalized even on real-world projects, especially in Wireshark. Overall, DSHGT delivers the best performance for Accuracy (7.8% improvement on average), Precision (9% improvement on average), Recall (7.6% improvement on average), and F1 (10.4% improvement on average). A promising way to improve the performance on real-world projects is to adapt state-of-the-art zero-shot or few-shot learning specifically for heterogeneous graph networks.

We also conducted the experiment to verify the performance of DSHGT in unseen vulnerabilities in real-world projects (Table [10,](#page-25-0) best results are marked in bold). Specifically, we randomly mask proportional vulnerability types (from 0% up to 50% of the total 54 uniquely different vulnerability types) in Wireshark in a non-overlapping manner to emulate the unseen vulnerability scenarios. These masked vulnerability types are then used as the test set so that the impact on performance can be observed directly. To encapsulate the findings, our analysis presents a clear inverse correlation between the extent of vulnerability type obfuscation and the vulnerability detection performance of the model. As shown in Table [10,](#page-25-0) there is a marked depreciation in all metrics, which descends from an initial accuracy of 83% (0% vulnerability masked) to a diminished value of 64% (50% vulnerability masked). Concurrently, the F1 score also experiences a similar degeneration, tapering from 76% to 54%. This finding reveals that the model exhibits certain generalization capacities, sustaining a consistent predictive performance despite deliberately masking a sheer proportion of vulnerabilities.

#### 6 Threat to Validity

<span id="page-24-0"></span>External Validity. In our experiments, we chose 4 baselines: LIN et al. [\[29\]](#page-27-5), DEVIGN [\[43\]](#page-28-0), FUNDED [\[36\]](#page-27-6), and DeepWukong [\[7\]](#page-26-4). We believe these 4 baselines could represent the state-of-the-art research outputs, including non-graph learning methods for code tokens and graph learning methods for 202:26 T. Zhang et al.

<span id="page-25-0"></span>

| Proportion of Masked | Masked Vulnerability Types                                                                                                                                                                                                                                       |          | Evaluation Metrics |        |      |
|----------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------|--------------------|--------|------|
| Vulnerability Types  |                                                                                                                                                                                                                                                                  | Accuracy | Precision          | Recall | F1   |
| 0%                   | -                                                                                                                                                                                                                                                                | 0.83     | 0.80               | 0.72   | 0.76 |
| 10%                  | CWE-416, CWE-820, CWE-414, CWE-543, CWE-195                                                                                                                                                                                                                      | 0.80     | 0.78               | 0.68   | 0.73 |
| 20%                  | CWE-805, CWE-663, CWE-843, CWE-820, CWE-590,<br>CWE-785, CWE-833, CWE-839, CWE-170, CWE-821                                                                                                                                                                      | 0.76     | 0.74               | 0.63   | 0.68 |
| 30%                  | CWE-414, CWE-190, CWE-771, CWE-828, CWE-834,<br>CWE-191, CWE-412, CWE-764, CWE-401, CWE-369,<br>CWE-416, CWE-367, CWE-129, CWE-170, CWE-789,<br>CWE-459                                                                                                          | 0.71     | 0.71               | 0.56   | 0.63 |
| 40%                  | CWE-839, CWE-120, CWE-543, CWE-775, CWE-663,<br>CWE-806, CWE-459, CWE-412, CWE-415, CWE-170,<br>CWE-400, CWE-196, CWE-674, CWE-363, CWE-773,<br>CWE-824, CWE-820, CWE-414, CWE-401, CWE-761,<br>CWE-805                                                          | 0.68     | 0.70               | 0.52   | 0.60 |
| 50%                  | CWE-543, CWE-820, CWE-843, CWE-414, CWE-415,<br>CWE-479, CWE-412, CWE-363, CWE-459, CWE-367,<br>CWE-834, CWE-126, CWE-129, CWE-663, CWE-775,<br>CWE-674, CWE-170, CWE-831, CWE-764, CWE-828,<br>CWE-821, CWE-416, CWE-127, CWE-590, CWE-401,<br>CWE-190, CWE-839 | 0.64     | 0.66               | 0.45   | 0.54 |

Table 10. Experimental Results on Unseen Vulnerability Types in Wireshark

Best results are marked in bold.

code graph representations. For the datasets used, we used 22 categories of C/C++, Java and PHP from SARD, which shall cover the most commonly seen vulnerability types. Due to the lack of labeled vulnerabilities datasets from real-world projects, we could only evaluate DSHGT on the real-world open source projects (i.e., FFmpeg, QEMU, and WireShark, some of which have also been used by [\[24\]](#page-27-21), [\[29\]](#page-27-5), and [\[43\]](#page-28-0)). As these three projects also allow code contributions, we believe they are good representations of state-of-the-art real-world projects. Even though our proposed DSHGT has shown the transferability to detect Java and PHP vulnerabilities after being trained on the C/C++ dataset, the vulnerability datasets for programming languages other than C/C++ are still limited. We will continue to work on this issue and build up related datasets for future usage in this community.

Internal Validity. The quality of code comments used for training might not align with the ground truth perfectly due to the semantic complexity of codes and human errors. As discussed in Section [5.4,](#page-17-0) the hand-written code comment highly relies on the programmers' personal habits, and different programmers could provide different code comments for the same source code segment. Thus, we assign 𝜆 to balance the contribution from the code comment supervisor, and our empirical study shows that our DSHGT reaches the highest performance when 𝜆 = 0.2. We plan to use DSHGT in the future for those real-world software projects where we have finer-granularity control of the code comment quality to remove confounding variables such as human errors or other noises.

Construct Validity. The layer depth of HGT in DSHGT is set to 3 based on the empirical study result (as shown in Section [5.4\)](#page-17-0). The target node embedding is updated through the attentive message passing from neighbor nodes. As the layer numbers increase, the HGT will eventually face the oversmoothing problem [\[6\]](#page-26-14), where distinct information conveyed by neighbors becomes hard to distinguish owing to the over-iterative message passing and leads to performance degradation. We leverage a simple 1-layer LSTM as the decoder for the code comment supervisor part, which already demonstrates promising results in the experiment. It suggests the potential of using auxiliary code comments as supplementary information to assist the vulnerability detection task. As a future task, we can leverage more calibrated semantic extraction models such as those pretrained natural language processing (NLP) models [\[18\]](#page-27-22) as the code comment decoder.

#### 7 Conclusion

<span id="page-26-6"></span>In this article, we present our pioneer study of using heterogeneous graph learning for detecting software vulnerabilities. In this work, we have chosen to use CPG as the heterogeneous graph and customized a dual-supervisor graph learning model. The extensive experiments on synthetic and real-world software projects show promising results. We are one of the first to explore the importance of conducting research in heterogeneous graph learning to detect software vulnerability for the software engineering community. Besides good results in different programming languages and real-world projects, software engineers can leverage the largely open sourced new results from graph learning and NLP communities to further enhance this line of research to have better heterogeneous graph representation other than CPG, leverage more robust learning models for latent features in the underlying heterogeneous graph, and utilize more reliable and controllable supervisors in addition to the binary vulnerability oracle. In our future research, we plan to explore the feasibility of integrating original code tokens with the code graph structure during the learning process. We believe that this integration has the potential to address these outlier scenarios and enhance the overall performance of vulnerability detection.

#### References

- <span id="page-26-12"></span>[1] Wasi Ahmad, Saikat Chakraborty, Baishakhi Ray, and Kai-Wei Chang. 2021. Unified pre-training for program understanding and generation. In Proceedings of the Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies. 2655–2668.
- <span id="page-26-5"></span>[2] Miltiadis Allamanis, Marc Brockschmidt, and Mahmoud Khademi. 2018. Learning to represent programs with graphs. In Proceedings of the International Conference on Learning Representations. 1–17.
- <span id="page-26-0"></span>[3] Johannes Bader, Andrew Scott, Michael Pradel, and Satish Chandra. 2019. Getafix: Learning to fix bugs automatically. Proceedings of the ACM on Programming Languages 3, OOPSLA (2019), 1–27.
- <span id="page-26-9"></span>[4] Rui Bing, Guan Yuan, Mu Zhu, Fanrong Meng, Huifang Ma, and Shaojie Qiao. 2023. Heterogeneous graph neural networks analysis: A survey of techniques, evaluations and applications. Artificial Intelligence Review 56, 8 (2023), 8003–8042.
- <span id="page-26-8"></span>[5] Sicong Cao, Xiaobing Sun, Lili Bo, Rongxin Wu, Bin Li, and Chuanqi Tao. 2022. MVD: Memory-related vulnerability detection based on flow-sensitive graph neural networks. In Proceedings of the International Conference on Software Engineering. 1456–1468.
- <span id="page-26-14"></span>[6] Deli Chen, Yankai Lin, Wei Li, Peng Li, Jie Zhou, and Xu Sun. 2020. Measuring and relieving the over-smoothing problem for graph neural networks from the topological view. In Proceedings of the AAAI Conference on Artificial Intelligence, Vol. 34. 3438–3445.
- <span id="page-26-4"></span>[7] Xiao Cheng, Haoyu Wang, Jiayi Hua, Guoai Xu, and Yulei Sui. 2021. Deepwukong: Statically detecting software vulnerabilities using deep graph neural network. ACM Transactions on Software Engineering and Methodology 30, 3 (2021), 1–33.
- <span id="page-26-2"></span>[8] Boris Chernis and Rakesh Verma. 2018. Machine learning methods for software vulnerability detection. Proceedings of the ACM International Workshop on Security and Privacy Analytics. 31–39.
- <span id="page-26-3"></span>[9] Istehad Chowdhury and Mohammad Zulkernine. 2011. Using complexity, coupling, and cohesion metrics as early indicators of vulnerabilities. Journal of Systems Architecture 57, 3 (2011), 294–313.
- <span id="page-26-11"></span>[10] Matteo Ciniselli, Nathan Cooper, Luca Pascarella, Antonio Mastropaolo, Emad Aghajani, Denys Poshyvanyk, Massimiliano Di Penta, and Gabriele Bavota. 2021. An empirical study on the usage of transformer models for code completion. IEEE Transactions on Software Engineering 48, 12 (2021), 4818–4837.
- <span id="page-26-13"></span>[11] Guo Daya, Ren Shuo, Lu Shuai, Feng Zhangyin, Tang Duyu, Liu Shujie, Zhou Long, Duan Nan, Svyatkovskiy Alexey, Fu Shengyu, Tufano Michele, Deng Shaokun, Clement Colin, Drain Dawn, Sundaresan Neel, Yin Jian, Jiang Daxin, and Zhou Ming. 2021. GraphCodeBert: Pre-training code representations with data flow. In Proceedings of the International Conference on Learning Representations. 1–12.
- <span id="page-26-10"></span>[12] Yuxiao Dong, Nitesh V. Chawla, and Ananthram Swami. 2017. Metapath2vec: Scalable representation learning for heterogeneous networks. In Proceedings of the ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 135–144.
- <span id="page-26-7"></span>[13] Dawson Engler, David Y. Chen, Seth Hallem, Andy Chou, and Benjamin Chelf. 2001. Bugs as deviant behavior: A general approach to inferring errors in systems code. ACM SIGOPS Operating Systems Review 35, 5 (2001), 57–72.
- <span id="page-26-1"></span>[14] Oliver Ferschke, Iryna Gurevych, and Marc Rittberger. 2012. FlawFinder: A modular system for predicting quality flaws in Wikipedia. In Proceedings of the CLEF (Online Working Notes/Labs/Workshop). 1–10.

202:28 T. Zhang et al.

<span id="page-27-16"></span>[15] Xavier Glorot and Yoshua Bengio. 2010. Understanding the difficulty of training deep feedforward neural networks. In Proceedings of the International Conference on Artificial Intelligence and Statistics. 249–256.

- <span id="page-27-7"></span>[16] Hazim Hanif, Mohd H. N. M. Nasir, Mohd F. A. Razak, Ahmad Firdaus, and Nor B. Anuar. 2021. The rise of software vulnerability: Taxonomy of software vulnerabilities detection and machine learning approaches. Journal of Network and Computer Applications 179 (2021), 103009.
- <span id="page-27-8"></span>[17] Ziniu Hu, Yuxiao Dong, Kuansan Wang, and Yizhou Sun. 2020. Heterogeneous graph transformer. In Proceedings of the Web Conference. 2704–2710.
- <span id="page-27-22"></span>[18] Katikapalli S. Kalyan, Ajit Rajasekharan, and Sivanesan Sangeetha. 2021. AMMUS: A survey of transformer-based pretrained models in natural language processing. Retrieved from [https://www.sciencedirect.com/science/article/pii/](https://www.sciencedirect.com/science/article/pii/S1532046421003117) [S1532046421003117](https://www.sciencedirect.com/science/article/pii/S1532046421003117)
- <span id="page-27-15"></span>[19] Diederik P. Kingma and Jimmy Ba. 2014. Adam: A method for stochastic optimization. arXiv:1412.6980. Retrieved from <https://arxiv.org/abs/1412.6980>
- <span id="page-27-11"></span>[20] Thomas N. Kipf and Max Welling. 2016. Semi-supervised classification with graph convolutional networks. arXiv:1609.02907. Retrieved from <https://arxiv.org/pdf/1609.02907>
- <span id="page-27-2"></span>[21] Ted Kremenek. 2008. Finding Software Bugs with the Clang Static Analyzer. Apple Inc., 2008–08. Retrieved from [https://llvm.org/devmtg/2008-08/Kremenek\\_StaticAnalyzer.pdf](https://llvm.org/devmtg/2008-08/Kremenek_StaticAnalyzer.pdf)
- <span id="page-27-14"></span>[22] Quoc Le and Tomas Mikolov. 2014. Distributed representations of sentences and documents. In Proceedings of the International Conference on Machine Learning. 1188–1196.
- <span id="page-27-12"></span>[23] Yujia Li, Daniel Tarlow, Marc Brockschmidt, and Richard Zemel. 2015. Gated graph sequence neural networks. arXiv:1511.05493. Retrieved from <https://arxiv.org/abs/1511.05493>
- <span id="page-27-21"></span>[24] Zhen Li, Deqing Zou, Shouhuai Xu, Zhaoxuan Chen, Yawei Zhu, and Hai Jin. 2021a. Vuldeelocator: A deep learningbased fine-grained vulnerability detector. IEEE Transactions on Dependable and Secure Computing 19, 4 (2021), 2821–2837.
- <span id="page-27-20"></span>[25] Zhen Li, Deqing Zou, Shouhuai Xu, Hai Jin, Yawei Zhu, and Zhaoxuan Chen. 2021b. Sysevr: A framework for using deep learning to detect software vulnerabilities. IEEE Transactions on Dependable and Secure Computing 19, 4 (2021), 2244–2258.
- <span id="page-27-9"></span>[26] Zhen Li, Deqing Zou, Shouhuai Xu, Xinyu Ou, Hai Jin, Sujuan Wang, Zhijun Deng, and Yuyi Zhong. 2018. Vuldeepecker: A deep learning-based system for vulnerability detection. arXiv:1801.01681. Retrieved from [https://arxiv.org/abs/1801.](https://arxiv.org/abs/1801.01681) [01681](https://arxiv.org/abs/1801.01681)
- <span id="page-27-18"></span>[27] Rong Liang, Tiehua Zhang, Yujie Lu, Yuze Liu, Zhen Huang, and Xin Chen. 2022. AstBERT: Enabling language model for financial code understanding with abstract syntax trees. In Proceedings of the Workshop on Financial Technology and Natural Language Processing. 10–17.
- <span id="page-27-0"></span>[28] Guanjun Lin, Sheng Wen, Qing-Long Han, Jun Zhang, and Yang Xiang. 2020. Software vulnerability detection using deep neural networks: A survey. Proceedings of the IEEE 108, 10 (2020), 1825–1848.
- <span id="page-27-5"></span>[29] Guanjun Lin, Jun Zhang, Wei Luo, Lei Pan, Olivier De Vel, Paul Montague, and Yang Xiang. 2019. Software vulnerability discovery via learning multi-domain knowledge bases. IEEE Transactions on Dependable and Secure Computing 18, 5 (2019), 2469–2485.
- <span id="page-27-17"></span>[30] Tomas Mikolov, Kai Chen, Greg Corrado, and Jeffrey Dean. 2013. Efficient estimation of word representations in vector space. arXiv:1301.3781. Retrieved from <https://arxiv.org/abs/1301.3781>
- <span id="page-27-10"></span>[31] Michael Pradel and Koushik Sen. 2018. Deepbugs: A learning approach to name-based bug detection. Proceedings of the ACM on Programming Languages 2, OOPSLA (2018), 1–25.
- <span id="page-27-1"></span>[32] Caitlin Sadowski, Jeffrey van Gogh, Ciera Jaspan, Emma Soederberg, and Collin Winter. 2015. Tricorder: Building a program analysis ecosystem. In International Conference on Software Engineering.
- <span id="page-27-4"></span>[33] Yonghee Shin, Andrew Meneely, Laurie Williams, and Jason A Osborne. 2010. Evaluating complexity, code churn, and developer activity metrics as indicators of software vulnerabilities. IEEE Transactions on Software Engineering 37, 6 (2010), 772–787.
- <span id="page-27-3"></span>[34] John Viega, J. T. Bloch, Yoshi Kohno, and Gary McGraw. 2001. A static vulnerability scanner for C and C++ code. In Proceedings of the Annual Computer Security Applications Conference. 257–269.
- <span id="page-27-19"></span>[35] Yao Wan, Jingdong Shu, Yulei Sui, Guandong Xu, Zhou Zhao, Jian Wu, and Philip Yu. 2019. Multi-modal attention network learning for semantic source code retrieval. In Proceedings of the IEEE/ACM International Conference on Automated Software Engineering. 13–25.
- <span id="page-27-6"></span>[36] Huanting Wang, Guixin Ye, Zhanyong Tang, Shin H. Tan, Songfang Huang, Dingyi Fang, Yansong Feng, Lizhong Bian, and Zheng Wang. 2020. Combining graph-based learning with automated data collection for code vulnerability detection. IEEE Transactions on Information Forensics and Security 16 (2020), 1943–1958.
- <span id="page-27-13"></span>[37] Wenbo Wang, Tien N. Nguyen, Shaohua Wang, Yi Li, Jiyuan Zhang, and Aashish Yadavally. 2023. DeepVD: Toward class-separation features for neural network vulnerability detection. In P roceedings of the International Conference on Software Engineering. 2249–2261.

- <span id="page-28-5"></span>[38] Xiao Wang, Deyu Bo, Chuan Shi, Shaohua Fan, Yanfang Ye, and S. Y. Philip. 2022. A survey on heterogeneous graph embedding: Methods, techniques, applications and sources. IEEE Transactions on Big Data 9, 2 (2022), 415–436.
- <span id="page-28-4"></span>[39] Xin-Cheng Wen, Yupan Chen, Cuiyun Gao, Hongyu Zhang, Jie M. Zhang, and Qing Liao. 2023. Vulnerability detection with graph simplification and enhanced graph representation learning. In Proceedings of the International Conference on Software Engineering. 2275–2286.
- <span id="page-28-1"></span>[40] Fabian Yamaguchi, Nico Golde, Daniel Arp, and Konrad Rieck. 2014. Modeling and discovering vulnerabilities with code property graphs. In Proceedings of the IEEE Symposium on Security and Privacy. 590–604.
- <span id="page-28-3"></span>[41] Tiehua Zhang, Yuze Liu, Xin Chen, Xiaowei Huang, Feng Zhu, and Xi Zheng. 2022. GPS: A policy-driven sampling approach for graph representation learning. In Proceedings of the ACM SIGKDD Conference on Knowledge Discovery and Data Mining Workshop on Deep Learning on Graphs. 1–7.
- <span id="page-28-7"></span>[42] Feng Zhangyin, Guo Daya, Tang Duyu, Duan Nan, Feng Xiaocheng, Gong Ming, Shou Linjun, Qin Bing, Liu Ting, Jiang Daxin, and Zhou Ming. 2020. CodeBERT: A pre-trained model for programming and natural languages. In Proceedings of the Empirical Methods in Natural Language Processing. 1536–1547.
- <span id="page-28-0"></span>[43] Yaqin Zhou, Shangqing Liu, Jingkai Siow, Xiaoning Du, and Yang Liu. 2019. Devign: Effective vulnerability identification by learning comprehensive program semantics via graph neural networks. In Proceedings of the Advances in Neural Information Processing Systems, Vol. 32. 1–11.
- <span id="page-28-2"></span>[44] Deqing Zou, Sujuan Wang, Shouhuai Xu, Zhen Li, and Hai Jin. 2019. 𝜇VulDeePecker: A deep learning-based system for multiclass vulnerability detection. IEEE Transactions on Dependable and Secure Computing 18, 5 (2019), 2224–2236.

#### Appendix

We show supplementary tables in this Appendix.

<span id="page-28-6"></span>Table 11. All Node Types in CPG

| Node_Type            | Description                                                                                                                  |
|----------------------|------------------------------------------------------------------------------------------------------------------------------|
| META_DATA            | This node contains the CPG metadata.                                                                                         |
| FILE                 | File nodes represent source files or a shared objects from which the CPG was generated.                                      |
| NAMESPACE            | This node represents a namespace.                                                                                            |
| NAMESPACE_BLOCK      | A reference to a namespace.                                                                                                  |
| METHOD               | This node represents procedures, functions, and methods.                                                                     |
| METHOD_PARAMETER_IN  | This node represents a formal input parameter.                                                                               |
| METHOD_PARAMETER_OUT | This node represents a formal output parameter.                                                                              |
| METHOD_RETURN        | This node represents an (unnamed) formal method return parameter.                                                            |
|                      | This node represents a type member of a class, struct, or union.                                                             |
| MEMBER               | This node represents a type instance, a concrete instantiation of a type declaration.                                        |
| TYPE                 | This node represents a type argument which is used to instantiate a parametrized type.                                       |
| TYPE_ARGUMENT        | This node represents a type declaration.                                                                                     |
| TYPE_DECL            | This node represents a formal type parameter, the type parameter as given in a type-parametrized method or type declaration. |
| TYPE_PARAMETER       | This is the base type for all nodes of the AST.                                                                              |
| AST_NODE             |                                                                                                                              |
| BLOCK                | This node represents a compound statement.                                                                                   |
| CALL                 | A (function/method/procedure) call.                                                                                          |
| CALL_REPR            | This is the base class of CALL.                                                                                              |
| CONTROL_STRUCTURE    | This node represents a control structure as introduced by control structure statements.                                      |
| EXPRESSION           | This node is the base class for all nodes that represent code pieces that can be evaluated.                                  |
| FIELD_IDENTIFIER     | This node represents the field accessed in a field access.                                                                   |
| IDENTIFIER           | This node represents an identifier as used when referring to a variable by name                                              |
| JUMP_LABEL           | This node specifies the label and thus the JUMP_TARGET of control structures BREAK and CONTINUE.                             |
| JUMP_TARGET          | A jump target is a location that has been specifically marked as the target of a jump.                                       |
| LITERAL              | This node represents a literal such as an integer or string constant.                                                        |
| LOCAL                | This node represents a local variable.                                                                                       |
| METHOD_REF           | This node refers to a method/function/procedure in the context of being passed as an argument during a call.                 |
| MODIFIER             | This node represents a (language-dependent) modifier such as "static," "private," or "public."                               |
| RETURN               | This node represents a return instruction.                                                                                   |
| TYPE_REF             | A reference to a type/class.                                                                                                 |
| UNKNOWN              | This node represents an AST node but there is no suitable AST node type.                                                     |
| CFG_NODE             | Base class for all control flow nodes.                                                                                       |
| COMMENT              | A source code comment node.                                                                                                  |
| FINDING              | Finding nodes are used to store analysis results in the graph.                                                               |
| KEY_VALUE_PAIR       | This node represents a key-value pair.                                                                                       |
| LOCATION             | A location node summarizes a source code location.                                                                           |
| TAG                  | This node represents a tag.                                                                                                  |
| TAG_NODE_PAIR        | This node contains an arbitrary node and an associated tag node.                                                             |
| CONFIG_FILE          | This node represent a configuration file.                                                                                    |
| BINDING              | BINDING nodes represent name-signature pairs that can be resolved at a type declaration.                                     |
| ANNOTATION           | A method annotation node.                                                                                                    |
|                      | A literal value assigned to an ANNOTATION_PARAMETER.                                                                         |
| ANNOTATION_LITERAL   | Formal annotation parameter.                                                                                                 |
| ANNOTATION_PARAMETER | ANNOTATION_PARAMETER_ASSIGN Assignment of annotation argument to annotation parameter.                                       |
|                      | Initialization construct for arrays.                                                                                         |
| ARRAY_INITIALIZER    | Base node class for all declarations.                                                                                        |
| DECLARATION          |                                                                                                                              |

202:30 T. Zhang et al.

<span id="page-29-0"></span>Table 12. All Edge Types in CPG

| Edge_Type     | Description                                                                                                                                        |  |  |  |
|---------------|----------------------------------------------------------------------------------------------------------------------------------------------------|--|--|--|
| SOURCE_FILE   | This edge connects a node to the node that represents its source file.                                                                             |  |  |  |
| ALIAS_OF      | This edge represents an alias relation between a type declaration and a type.                                                                      |  |  |  |
| BINDS_TO      | This edge connects type arguments to type parameters to indicate that the type argument is used to instantiate the type parameter.                 |  |  |  |
| INHERITS_FROM | Inheritance relation between a type declaration and a type.                                                                                        |  |  |  |
| AST           | This edge connects a parent node to its child in the AST.                                                                                          |  |  |  |
| CONDITION     | The edge connects control structure nodes to the expressions that holds their conditions.                                                          |  |  |  |
| ARGUMENT      | Argument edges connect call sites to their arguments as well as the expressions that return.                                                       |  |  |  |
| CALL          | This edge connects call sites.                                                                                                                     |  |  |  |
| RECEIVER      | RECEIVER edges connect call sites to their receiver arguments.                                                                                     |  |  |  |
| CFG           | This edge indicates control flow from the source to the destination node.                                                                          |  |  |  |
| DOMINATE      | This edge indicates that the source node immediately dominates the destination node.                                                               |  |  |  |
| POST_DOMINATE | This edge indicates that the source node immediately post dominates the destination node.                                                          |  |  |  |
| CDG           | A CDG edge expresses that the destination node is CDG on the source node.                                                                          |  |  |  |
| REACHING_DEF  | A reaching definition edge indicates that a variable produced at the source node reaches the destination node without being reassigned on the way. |  |  |  |
| CONTAINS      | This edge connects a node to the method that contains it.                                                                                          |  |  |  |
| EVAL_TYPE     | This edge connects a node to its evaluation type.                                                                                                  |  |  |  |
|               | PARAMETER_LINK This edge connects a method input parameter to the corresponding method output parameter.                                           |  |  |  |
| TAGGED_BY     | This edge connects a node to the a TAG node.                                                                                                       |  |  |  |
| BINDS         | This edge connects a type declaration (TYPE_DECL) with a binding node (BINDING).                                                                   |  |  |  |
| REF           | This edge indicates that the source node is an identifier that denotes access to the destination node.                                             |  |  |  |

<span id="page-29-1"></span>Table 13. Dataset Overview

|       | Language Vul Category | Description                                                                                   | Vulnerable Samples | Non-Vulnerable Samples |
|-------|-----------------------|-----------------------------------------------------------------------------------------------|--------------------|------------------------|
|       | CWE-119               | Improper Restriction of Operations within the Bounds of a Memory Buffer                       | 1,597              | 5,406                  |
|       | CWE-400               | Uncontrolled Resource Consumption                                                             | 2,786              | 8,563                  |
|       | CWE-404               | Improper Resource Shutdown or Release                                                         | 1,054              | 3,748                  |
|       | CWE-369               | Divide By Zero                                                                                | 2,691              | 8,266                  |
| C/C++ | CWE-125               | Out-of-bounds Read                                                                            | 1,843              | 6,310                  |
|       | CWE-416               | Use After Free                                                                                | 1,372              | 4,439                  |
|       | CWE-191               | Integer Underflow (Wrap or Wraparound)                                                        | 3,473              | 10,572                 |
|       | CWE-476               | NULL Pointer Dereference                                                                      | 1,467              | 7,336                  |
|       | CWE-20                | Improper Input Validation                                                                     | 2,617              | 5,718                  |
|       | CWE-78                | Improper Neutralization of Special Elements used in an OS Command<br>("OS Command Injection") | 10,519             | 37,854                 |
|       | CWE-79                | Improper Neutralization of Input During Web Page Generation<br>("Cross-site Scripting")       | 1,637              | 5,275                  |
|       | CWE-89                | Improper Neutralization of Special Elements used in an SQL Command<br>("SQL Injection")       | 2,164              | 5,796                  |
|       | CWE-772               | Missing Release of Resource after Effective Lifetime                                          | 4,755              | 11,847                 |
|       | CWE-467               | Use of sizeof( ) on a Pointer Type                                                            | 867                | 3,573                  |
|       | CWE-190               | Integer Overflow or Wraparound                                                                | 3,648              | 10,487                 |
|       | CWE-770               | Allocation of Resources Without Limits or Throttling                                          | 843                | 2,973                  |
|       | CWE-666               | Operation on Resource in Wrong Phase of Lifetime                                              | 1,321              | 4,589                  |
|       | CWE-665               | Improper Initialization                                                                       | 1,436              | 4,680                  |
|       | CWE-758               | Reliance on Undefined, Unspecified, or Implementation-Defined Behavior                        | 1,674              | 5,745                  |
|       | CWE-469               | Use of Pointer Subtraction to Determine Size                                                  | 667                | 2,745                  |
|       | CWE-676               | Use of Potentially Dangerous Function                                                         | 478                | 1,394                  |
|       | CWE-834               | Excessive Iteration                                                                           | 362                | 1,644                  |

Table 14. Supplementary Comparison with Different Baselines on SARD (Precision and Recall)

<span id="page-30-0"></span>

| Model<br>Metric | DEVIGN |      | LIN et al. |      | FUNDED |      | DeepWukong                                                          |      | DSHGT𝑛𝑜𝐴𝑛𝑛𝑜 |      | DSHGT                             |      |
|-----------------|--------|------|------------|------|--------|------|---------------------------------------------------------------------|------|-------------|------|-----------------------------------|------|
| DataSet         |        |      |            |      |        |      | Precision Recall Precision Recall Precision Recall Precision Recall |      |             |      | Precision Recall Precision Recall |      |
| CWE-119         | 0.85   | 0.77 | 0.75       | 0.84 | 0.82   | 0.90 | 0.88                                                                | 0.80 | 0.89        | 0.83 | 0.92                              | 0.83 |
| CWE-400         | 0.80   | 0.82 | 0.82       | 0.71 | 0.86   | 0.75 | 0.82                                                                | 0.76 | 0.84        | 0.82 | 0.87                              | 0.83 |
| CWE-404         | 0.86   | 0.78 | 0.72       | 0.76 | 0.86   | 0.84 | 0.87                                                                | 0.75 | 0.86        | 0.90 | 0.89                              | 0.91 |
| CWE-369         | 0.84   | 0.73 | 0.77       | 0.83 | 0.90   | 0.79 | 0.90                                                                | 0.84 | 0.93        | 0.89 | 0.92                              | 0.84 |
| CWE-191         | 0.83   | 0.70 | 0.77       | 0.69 | 0.93   | 0.87 | 0.88                                                                | 0.75 | 0.90        | 0.84 | 0.95                              | 0.87 |
| CWE-476         | 0.90   | 0.84 | 0.79       | 0.87 | 0.93   | 0.82 | 0.82                                                                | 0.90 | 0.86        | 0.82 | 0.92                              | 0.86 |
| CWE-467         | 0.80   | 0.88 | 0.77       | 0.85 | 0.82   | 0.91 | 0.83                                                                | 0.89 | 0.79        | 0.87 | 0.82                              | 0.93 |
| CWE-78          | 0.81   | 0.87 | 0.75       | 0.84 | 0.82   | 0.90 | 0.84                                                                | 0.82 | 0.79        | 0.94 | 0.80                              | 0.88 |
| CWE-772         | 0.83   | 0.72 | 0.84       | 0.78 | 0.91   | 0.83 | 0.88                                                                | 0.79 | 0.90        | 0.86 | 0.94                              | 0.83 |
| CWE-190         | 0.86   | 0.80 | 0.83       | 0.75 | 0.88   | 0.80 | 0.85                                                                | 0.81 | 0.84        | 0.80 | 0.90                              | 0.82 |
| CWE-770         | 0.82   | 0.86 | 0.76       | 0.84 | 0.85   | 0.89 | 0.88                                                                | 0.86 | 0.82        | 0.90 | 0.87                              | 0.91 |
| CWE-666         | 0.89   | 0.80 | 0.89       | 0.83 | 0.93   | 0.87 | 0.94                                                                | 0.90 | 0.89        | 0.93 | 0.95                              | 0.91 |
| CWE-665         | 0.84   | 0.90 | 0.75       | 0.84 | 0.84   | 0.92 | 0.86                                                                | 0.92 | 0.93        | 0.91 | 0.89                              | 0.95 |
| CWE-758         | 0.90   | 0.84 | 0.85       | 0.81 | 0.85   | 0.91 | 0.90                                                                | 0.94 | 0.87        | 0.91 | 0.91                              | 0.95 |
| CWE-469         | 0.85   | 0.74 | 0.81       | 0.72 | 0.88   | 0.79 | 0.84                                                                | 0.75 | 0.87        | 0.81 | 0.89                              | 0.83 |
| CWE-676         | 0.77   | 0.83 | 0.72       | 0.78 | 0.88   | 0.94 | 0.86                                                                | 0.80 | 0.84        | 0.95 | 0.87                              | 0.95 |
| CWE-834         | 0.68   | 0.57 | 0.70       | 0.78 | 0.83   | 0.75 | 0.80                                                                | 0.65 | 0.82        | 0.71 | 0.86                              | 0.78 |
| CWE-79          | 0.86   | 0.82 | 0.88       | 0.82 | 0.84   | 0.82 | 0.87                                                                | 0.89 | 0.90        | 0.84 | 0.92                              | 0.88 |
| CWE-89          | 0.84   | 0.80 | 0.81       | 0.79 | 0.88   | 0.82 | 0.89                                                                | 0.80 | 0.88        | 0.82 | 0.91                              | 0.83 |
| CWE-416         | 0.83   | 0.87 | 0.82       | 0.80 | 0.90   | 0.84 | 0.87                                                                | 0.81 | 0.90        | 0.86 | 0.93                              | 0.87 |
| CWE-20          | 0.91   | 0.85 | 0.87       | 0.79 | 0.92   | 0.86 | 0.91                                                                | 0.83 | 0.92        | 0.88 | 0.93                              | 0.91 |
| CWE-125         | 0.90   | 0.81 | 0.87       | 0.79 | 0.85   | 0.89 | 0.88                                                                | 0.89 | 0.88        | 0.84 | 0.92                              | 0.86 |

Received 27 July 2023; revised 4 June 2024; accepted 5 June 2024