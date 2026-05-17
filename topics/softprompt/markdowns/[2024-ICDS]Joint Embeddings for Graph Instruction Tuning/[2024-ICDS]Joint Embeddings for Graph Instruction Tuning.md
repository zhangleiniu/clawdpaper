# Joint Embeddings for Graph Instruction Tuning

Aaron Haag *Siemens Technology Department* Munich, Germany aaron.haag@siemens.com

Vlad Argatu *Siemens Technology Department* Munich, Germany vlad.argatu@siemens.com

Oliver Lohse *Siemens Technology Department* Munich, Germany oliver.lohse@siemens.com

*Abstract*—Large Language Models (LLMs) have achieved impressive performance in text understanding and have become an essential tool for building smart assistants. Originally focusing on text, they have been enhanced with multimodal capabilities in recent works that successfully built visual instruction following assistants. As far as the graph modality goes, however, no such assistants have yet been developed. Graph structures are complex in that they represent relation between different features and are permutation invariant. Moreover, representing them in purely textual form does not always lead to good LLM performance even for finetuned models. As a result, there is a need to develop a new method to integrate graphs in LLMs for general graph understanding. This work explores the integration of the graph modality in LLM for general graph instruction following tasks. It aims at producing a deep learning model that enhances an underlying LLM with graph embeddings and trains it to understand them and to produce, given an instruction, an answer grounded in the graph representation. The approach performs significantly better than a graph to text approach and remains consistent even for larger graphs.

## I. INTRODUCTION

Large Language Models (LLMs) have become an important method for problem solving using artificial intelligence mainly due to their generative capabilities that make them able to effectively follow user instructions. Hence, they are ideal models for designing and creating chat bots that can effectively interact with an user. Unfortunately, since LLMs operate on text, most of the chat bots are limited to this modality. This is the reason why, in recent years, significant effort has been made to enhance LLMs with multimodal input. It has especially been the case for image [\[1\]](#page-6-0) [\[2\]](#page-6-1) [\[3\]](#page-6-2) [\[4\]](#page-6-3) [\[5\]](#page-6-4), video [\[6\]](#page-6-5) [\[7\]](#page-6-6) and graph [\[8\]](#page-6-7). Graph structures are especially important within industrial applications, like e.g. implementation of programmable software controllers (PLCs) [\[9\]](#page-6-8) or Computer-Aided-Design (CAD) representations [\[10\]](#page-6-9). Integrating graphs in LLMs, with their structure which is permutation invariant and always represents some kind of relationship, is a highly challenging task. To achieve this goal, a natural approach is to leverage LLMs understanding of structured input by representing graphs, or subgraphs, directly as text [\[11\]](#page-7-0) [\[12\]](#page-7-1) [\[13\]](#page-7-2) [\[14\]](#page-7-3). This approach has the advantage of using mainly in-context learning and thus requiring little to no training. However, it raises the question of the textual representation of a graph. Other methods rely on using learned embedding representation for node features [\[15\]](#page-7-4) [\[16\]](#page-7-5) or directly for the entire graph [\[17\]](#page-7-6).

This paper introduces a new method for graph instruction tuning of LLMs, which is the process of finetuning them for the instruction following task, by enhancing them with graph understanding capabilities. Inspired by the success of [\[1\]](#page-6-0) and its ability to scale to modern architectures [\[18\]](#page-7-7) [\[19\]](#page-7-8) [\[20\]](#page-7-9), the new method converts a graph into a fixed number of embeddings and injects them into a LLM alongside an user instruction. The LLM is trained to understand the embeddings coming from the graph and to use them to formulate a correct answer to the user's instruction. This method outperforms the graph to text approach and does not suffer from performance decay when the size of the graph increases. Moreover, as it only acts at the embedding layer, it is agnostic to the LLM architecture used as backbone and is thus more scalable than [\[17\]](#page-7-6).

The paper is composed of the following sections:

- A RELATED WORK section that presents the architectures that inspired the proposed approach and those trying to solve similar problems.
- A METHOD section that introduces the architecture as well as the training procedure.
- A NUMERICAL RESULTS section that explains the overall experimental setup and comments the results.
- A LIMITATIONS section that discusses the limitations of the proposed framework and of the obtained results.
- A CONCLUSION that summarizes the results and suggests future works and improvements.

#### II. RELATED WORK

This section first describes the visual integration approach that inspired the graph method before describing similar methods to the proposed architecture.

#### *A. Integration of Vision in Language Models*

Vision language models, which extend LLMs by incorporating images, have performed well in visual question answering tasks [\[1\]](#page-6-0) [\[2\]](#page-6-1) [\[3\]](#page-6-2) [\[4\]](#page-6-3) [\[21\]](#page-7-10). Among them, [\[1\]](#page-6-0) proposes a model that accepts two different modalities, an image, and text that is usually an instruction on the inputted image. To combine those inputs, a LLM is enhanced with an image encoder.

To encode the image, a visual transformer (ViT) [\[22\]](#page-7-11) encoder trained in a contrastive Language-Image setup [\[23\]](#page-7-12) is leveraged. Contrastive Language-Image learning aims at aligning the embeddings of a visual encoder and a textual encoder so that the euclidean distance between an image and

<span id="page-1-0"></span>Fig. 1. GraphLlava architecture. The Graph encoder part is adapted from [\[17\]](#page-7-6). The used Graph Transformer is introduced in [\[27\]](#page-7-13) and is known as Graph Inductive bias Transformer (GRIT).

its textual description are as close as possible. After training, the visual encoder is thus able to project its input into a space that follows a structure relevant from the textual embedding point of view. Projection from this space into any other textual embedding space is thus, intuitively, easier.

The multimodal model embeds the textual input with the LLM embedding layer and the image with the ViT encoder. The image embeddings are then aligned with the LLMs embedding space using a MLP and merged with the textual embeddings. The multimodal embeddings are passed to the rest of the LLM that is fine-tuned on image instruction answering and is thus learning to use the newly added embeddings to generate an answer to the user's instruction.

This architecture manages to perform very well on zero-shot question answering tasks showing that direct image integration is a viable way of incorporating this data type. Many direct improvements have been proposed [\[18\]](#page-7-7) [\[19\]](#page-7-8), using better backbone LLMs and more advanced datasets. Other improvements focus on the model's architecture by either modifying the encoder part, as done in [\[24\]](#page-7-14) where the encoder part is replaced by an InstructBLIP [\[3\]](#page-6-2) architecture, or upgrading the backbone LLM to more modern architectures as done in [\[20\]](#page-7-9) that uses a mixture of experts [\[25\]](#page-7-15) [\[26\]](#page-7-16) architecture.

The approach introduced in [\[1\]](#page-6-0) creates a highly scalable bridge between different modalities and text. It has also been adapted to video [\[7\]](#page-6-6) [\[6\]](#page-6-5) and image generation [\[5\]](#page-6-4).

#### *B. Integration of Graphs in Language Models*

A common method for integrating graphs in large language model is to represent them directly as text [\[11\]](#page-7-0) [\[12\]](#page-7-1) [\[13\]](#page-7-2) [\[14\]](#page-7-3). This method has the advantage of using directly in-context learning and is thus computationally efficient. It poses, on the other hand, the problem of graphical textual representation. In fact, graphs can have very complex node features going from mathematical vectors to text. Representing a graph in a textual format would require finding a way to describe the node features as well as the relationships between the nodes. For graphs having complex node features and a large amount of edges, this approach ends-up in generating large prompts on which most LLMs have limited understanding capabilities [\[28\]](#page-7-17).

The successful approach developed in [\[1\]](#page-6-0) for image integration in LLMs inspired a series of graph integration techniques that use adapters to inject graph embeddings directly in the LLM architecture [\[15\]](#page-7-4) [\[16\]](#page-7-5) [\[17\]](#page-7-6). These techniques do not depend on textual representation of the underlying structure and do not require to define a method of representing graph in textual form.

In [\[15\]](#page-7-4) the authors train a node features to text encoder in a contrastive learning setup that is close to the one introduced by CLIP [\[23\]](#page-7-12). This encoder transforms node features to embeddings that are then converted to LLM features using a MLP. For a specific user instruction, a certain number of nodes are inputted and encoded with the node encoder. The instruction's embeddings and node embeddings are merged and passed to the LLM archictecture. This approach requires training a contrastive learning encoder and thus having a graph dataset that gives a textual description of each node in addition to relevant node features. [\[16\]](#page-7-5) uses a similar approach except it gets rid of the contrastive encoder and directly aligns node embeddings (obtained using a text encoder) with the textual LLM embeddings.

Both approaches have as a downside the fact that they operate at node level and are trained for node classification and link prediction while our work aims at producing a general purpose graph assistant. Such assistant should also be able to answer questions about the overall graph structure. Such questions would require the models proposed by [\[15\]](#page-7-4) and [\[16\]](#page-7-5) to use most of node representations as embeddings for the LLM hence having a similar scaling problem as graph to text approaches.

The approach in [\[17\]](#page-7-6) proposes a LLM adapter for grapho¨ features. It does so by training a graph encoder that produces, for each attention layer of a backbone transformer based LLM, a sequence of prefix embeddings that are added to the queries and keys. This architecture operates on graphs using textual features as node features and trains only the adapter. Although very promising, the model proposed in [\[17\]](#page-7-6) is not trained on a diverse dataset of questions and thus does not have relevant results for the general graph question answering task. In fact, one different model is trained for each different question. Moreover, its adapter architecture requires the modification of the attention computation mechanism and is, as a consequence, less resilient to changes in the backbone LLM architecture. It is only usable with transformer architectures using attention modules as defined in [\[29\]](#page-7-18) and thus can not be used with newer approaches such as selective state spaces [\[30\]](#page-7-19).

#### III. METHOD

#### *A. GraphLlava architecture*

Inspired by the approach introduced in [\[1\]](#page-6-0), we enhance a pretrained LLM with graph embeddings produced by a pretrained graph encoder. The architecture is described in Fig. [1.](#page-1-0) We name this architecture GraphLlava.

Formally, the architecture is composed of a LLM that is caracterized by its predictive part f<sup>θ</sup> and by the textual embedding layer Eϵ. The LLM is enhanced with a graph encoder g<sup>ϕ</sup> that, given a graph, produces graph embeddings. The graph embeddings are projected in the textual embedding space using the projection matrix W.

The overall goal is to train the language model and the projection matrix to answer a user query given a graph. Let G = (X , E) be the inputted graph, X<sup>q</sup> the user's query and X<sup>a</sup> the ground truth answer. The set X depicts the textual node features of the graph and E represents the edges. The final model has to generate X<sup>a</sup> given X<sup>q</sup> and G.

To this end, the first step is to compute a graph representation that can be used by the LLM. Graph embeddings are thus computed using gϕ. Let Z<sup>G</sup> be the graph embeddings of G, they are computed using equation [\(1\)](#page-2-0).

<span id="page-2-0"></span>
$$Z_{\mathcal{G}} = g_{\phi}(\mathcal{G}) \tag{1}$$

The graph embeddings are projected into the textual embedding space using the W projection matrix to produce HG, the textual space representation of G. This operation is described in equation [\(2\)](#page-2-1).

<span id="page-2-1"></span>
$$H_{\mathcal{G}} = W \cdot Z_{\mathcal{G}} \tag{2}$$

The user query X<sup>q</sup> is embedded using the embedding layers to produce Hq, the textual embeddings of Xq. This operation is described in equation [\(3\)](#page-2-2). The representation of the user query H<sup>q</sup> is concatenated with H<sup>G</sup> to form a new sequence of embeddings that represents both user's query X<sup>q</sup> and the inputted graph G.

<span id="page-2-2"></span>
$$H_q = E_{\epsilon}(X_q) \tag{3}$$

The concatenated embeddings are given to the predictive part of the LLM, fθ, that will generate Xa, the answer to the user query. This computation and the overall process are described in equation [\(4\)](#page-2-3).

<span id="page-2-3"></span>
$$X_a = f_{\theta}(H_q || H_g)$$
  
=  $f_{\theta}(E_{\epsilon}(X_q) || W \cdot g_{\phi}(\mathcal{G}))$  (4)

#### *B. Extracting Graph Embeddings*

To extract the graph embeddings, a graph encoder pretrained on a downstream task that involves the use of graph textual representation is required. An encoder similar to the one introduced in [\[17\]](#page-7-6) is pretrained on a graph question answering task and is leveraged as gϕ.

The training framework described in [\[17\]](#page-7-6) is modified so that the final model is not specific to the inputted question. The encoder is trained on a graph question answering dataset where each question asks to describe the graph and the ground

- "Describe the graph concisely."
- "Provide a brief description of the given graph."
- "Offer a succinct explanation of the graph presented."
- "Summarize the content of the graph."
- "Give a short and clear explanation of the subsequent graph."
- "Present a compact description of the graph key features."
- "Render a clear and concise summary of the graph."
- "Write a terse but informative summary of the graph."
- "Create a compact narrative representing the graph presented."

<span id="page-2-4"></span>Fig. 2. The list of instructions for brief graph description. This list is the same as the one proposed for image instruction tuning in [\[1\]](#page-6-0) but adapted to ask for graph description.

SYSTEM: Xsystem−message EOS TOKEN USER: X<sup>q</sup> EOS TOKEN ASSISTANT: X<sup>a</sup> EOS TOKEN

<span id="page-2-5"></span>Fig. 3. Training input format. Loss is computed only on the colored tokens.

truth is the textual description of the graph. In order to have a diverse set of input questions, for each graph, a question is uniformly sampled from the set described in Fig. [2.](#page-2-4) This set is similar to the one introduced in [\[1\]](#page-6-0) for visual question answering but adapted for graphs.

After training, the encoder is slightly modified to fit the needs of the newly introduced architecture. In [\[17\]](#page-7-6), the graph encoder produces an embedding for each attention layer of the transformer architecture of the underlying LLM. This approach leads to an overall architecture that is more difficult to scale to newer LLM architectures as it requires modifying the logic behind the attention computation. That is why a mean pooling layer is added so that the encoder produces a single embedding tensor that is used as ZG.

#### *C. Training procedure*

A two stage training routine is used. In both training stages, the training instructions follow the format described in Fig. [3.](#page-2-5)

Stage 1: Pre-Training for Feature Alignement. This part aims at aligning W so that the conversion from Z<sup>G</sup> to H<sup>G</sup> produces embeddings that can be used by the LLM. To achieve the desired goal, all network's parameters except W are frozen. The trainable parameters are thus ψ = {W}. The projection network is trained on a dataset of tuples (G, Xq, Xa) with X<sup>q</sup> being an instruction asking to describe the given graph. This instruction is uniformly sampled from the set described in Fig. SYSTEM: "You are an expert on graphs. You will have a query that is a question on graphs, a ground truth that is the expected answer and two answers coming from user1 and user2. You will have to choose which one is as good as the ground truth. Please answer only with the words 'user1' or 'user2' or 'none'"

USER: "The query is {Xq}. The ground truth is: {Xa}. user1's answer is {Ygllava}. user2's answer is {Ytllama}."

<span id="page-3-2"></span>Fig. 4. Prompt format for GPT-4-as-judge prompting. Xq, Xa, Ygllava and Ytllama being respectively the input query containing the textual description of the graph, the ground truth answer, the answer given by the GraphLlava model and the answer given by the TinyLlama model.

[2.](#page-2-4) The ground truth, Xa, is a textual description of the graph G.

Stage 2: Fine-Tuning End-to-End. We freeze g<sup>ϕ</sup> and train the LLM and the projection matrix. i.e the trainable parameters are ψ = {θ, ϵ, W}. The model is trained on single turn conversations. For this stage, the dataset is made of tuples (G, Xq, Xa) with X<sup>q</sup> being a question about the graph G and X<sup>a</sup> its answer.

Using the standard LLM autoregressive modelling, the process can be described by equation [\(5\)](#page-3-0).

<span id="page-3-0"></span>
$$p(X_a|\mathcal{G}, X_q) = \prod_{i=0}^{L} p_{\psi}(x_i|\mathcal{G}, X_q, X_{a, < i})$$
 (5)

Where L is the length of the sequence, ψ is the set of the trainable parameters, Xa,<i are respectively the answer tokens before the predicted token x<sup>i</sup> . The training objective aims at maximizing this probability for the tokens that need to be generated. The G is added to the standard autoregressive equation to put emphasis on the fact that each token is generated having access to the entire graph representation. In other words, the answer is grounded on the graph representation.

#### IV. NUMERICAL RESULTS

*A. Used Dataset and implementation*

A dataset D is defined in equation [\(6\)](#page-3-1).

<span id="page-3-1"></span>
$$\mathcal{D} = \{ \left( \mathcal{G}_i, X_q^i, X_a^i \right), i \in [0, N] \} \text{ with } \forall i, \mathcal{G}_i = (\mathcal{X}_i, E_i) \quad (6)$$

Where N is the number of elements in the dataset, G<sup>i</sup> a graph, X<sup>i</sup> are the node features of G<sup>i</sup> represented as textual tokens, E<sup>i</sup> are the edges of G<sup>i</sup> , X<sup>i</sup> q is an instruction and X<sup>i</sup> a is the expected answer. In practice, each node content is tokenized with the same tokenizer used to tokenize X<sup>i</sup> q and X<sup>i</sup> a . Due to limited GPU memory available at training, X<sup>i</sup> a and X<sup>i</sup> q are cropped so that concatenating a X<sup>i</sup> q and a X<sup>i</sup> a results in a sequence of at most 512 tokens.

The proposed approach uses the dataset introduced in [\[14\]](#page-7-3) for training and evaluation. This dataset is made of a set of user queries and answers. Each query describes a graph textually by giving the number of nodes and the list of edges. After the description, a mathematical question on the graph is asked. An answer is associated to each query, this is the answer to the mathematical question. There are nine categories of questions: triangle, cycle, flow, connectivity, bipartite, hamilton, substructure, shortest and topology. Since some of the tasks also rely on the understanding of edge features, only four of the nine categories are used: cycle, connectivity, bipartite and hamilton.

Given the structure of the original dataset, it is possible to extract one dataset for each training stage. Given a query, the description of the graph can be used to create the associated graph. To do so, the edge list is extracted from the query and for each node, the sentence "This is node node number" is given as node feature. Using the graph's description as X<sup>i</sup> a and sampling uniformly form the set described in Fig. 2 for X<sup>i</sup> <sup>q</sup> builds the dataset for the first training stage. Extracting the mathematical question from each query for X<sup>i</sup> q and using the associated answer for X<sup>i</sup> <sup>a</sup> builds the dataset for the second training stage.

#### *B. Experimental Setup and Implementation*

As far as model implementation goes, f<sup>θ</sup> and E<sup>ϵ</sup> are implemented as TinyLlama [\[31\]](#page-7-20), W is implemented as a MLP with 2 layers and GELU [\[32\]](#page-7-21) as activation functions and g<sup>θ</sup> is implemented as a graph encoder as introduced in [\[17\]](#page-7-6) adapted to fit the output requirements as described in previous section.

Both training stages are performed on the datasets mentioned above. The first stage uses 3 epochs with AdamW [\[33\]](#page-7-22) optimizer and a learning rate of 0.001. The second stage uses 3 epochs with AdamW [\[33\]](#page-7-22) optimizer and a learning rate of 0.001. In the second stage, the LLM part is trained using LoRA [\[34\]](#page-7-23) on the query and key attention projections of every attention layer.

For evaluation, GraphLlava is compared with its underlying LLM, that is TinyLlama fine tuned on the same training dataset. The task is, for both models, zero-shot graph instruction following. TinyLlama uses the textual graph representation while GraphLlava uses the graph itself.

### *C. Quantitative Results*

In order to measure the quality of the produced answers, GPT-4 is leveraged to judge the results. For a given question and graph, GPT-4 has to choose between two outputs, the first one is generated by GraphLlava, the second one is generated by TinyLlama. GPT-4 is prompted with the prompt described in Fig. [4.](#page-3-2) We name this metric GPT-4-as-judge.

Fig. [5](#page-4-0) shows GPT-4-as-judge metric for different size of the input graph. The study reveals that, using this metric, for larger graphs, GraphLlava outperforms TinyLlama. Fig. [7](#page-5-0) shows that GraphLlava outperforms TinyLlama in all instructed tasks. This is also true on average as GPT-4 chooses GraphLlava 56% of the time, TinyLlama 37.5% of the time and neither of them 6.5% of the time.

In order to have another objective metric, we leverage the fact that the dataset is made of questions whose overall answer

<span id="page-4-0"></span>Fig. 5. Repartition of GPT-4 choices in function of the graph's size. The different questions of the test dataset are batched according to the graph's textual description size. GPT-4-as-judge metric is reported for each batch.

can be 'yes' or 'no'. The generation task is thus perceived as a classification task. Each answer produced by a model is classified as either a 'yes' or a 'no' answer and the accuracy of each model is computed.

Fig. [6](#page-4-1) shows the accuracy computation for each cluster of graphs comprised in defined graph size range. The results show that TinyLlama's accuracy plummets for graphs whose description is over 400 tokens while GraphLlava's remains constantly above random. This due to the fact that GraphLlava uses an embedding representation of the input graph that has a constant size when projected in the textual embedding space and is thus agnostic to changes in graph size. TinyLlama, on the other hand, relies on the textual description. When this textual description is too big, the model's context is overwhelmed and it is not anymore able to understand the user's instruction leading to catastrophic accuracy.

On average, GraphLlava scores 62.90% accuracy, TinyLlama 44.41% and a randomly generated answer (with 50% chances of answering 'yes') scores 50.11%. GraphLlava approach is thus significantly better than TinyLlama on the testing dataset for the accuracy metric.

For both metrics, the GraphLlava approach performs significantly better than the underlying LLM alone, suggesting that the provided graph embeddings allow the model to better understand the graph structure. GraphLlava is also able to scale to larger graphs, maintaining an above random accuracy where

Total Number of samples Number of samples correctly classified by TinyLlama Number of samples correctly classified by GraphLlava Number of samples correctly classified by the random classification

<span id="page-4-1"></span>Fig. 6. Number of correctly answered questions in function of the graph size. Similar to Fig. [5,](#page-4-0) the questions are batched according to the length of the textual descrption of the graphs they are related to. The generation task is viewed as a classification task and the accuracy is reported.

<span id="page-5-0"></span>Fig. 7. Repartition of GPT4 choice according to the dataset's tasks.

its underlying LLM's collapses for graphs bigger than 400 tokens.

#### *D. Qualitative Results*

Qualitatively speaking, GraphLlava provides a more consistent output in both negative and positive examples for larger graphs. When larger graphs are inputed such as in Fig. [9,](#page-6-10) TinyLlama tends to hallucinate and even totally forget about the question as the input context becomes too long. GraphLlava does not have this problem as the encoder compresses every graph in a fixed number of embeddings thus allowing the LLM to perform better.

When the context length is shorter, TinyLlama usually attempts to provide an explanation of the result as shown in Fig [8.](#page-5-1) GraphLlava, on the other hand, provides shorter answers this is mainly due to the cropping done at training so that the length of the labels can fit on limited GPU memory. This transformation often leads to data only containing the most important part of the answer and removing the explanations.

#### V. LIMITATIONS

#### *A. Architectural limitations*

The graph encoder presents a fundamental limitation in its design. Although efficient for reducing the context length used by the graph description, it compresses the graph information to a finite, predefined size. This compression ends up being important if the node features are too long or if the number of nodes grows too much. The information loss results in hallucination in given answers. A query-aware encoder could thus be designed to take into account the parts of the graph where the compression can be higher and those that need to keep most of their information.

Textual Representation of the Graph: The nodes are numbered from 0 to 7, and the edges are: (0, 6) (0, 7) (0, 2) (0, 3) (0, 5) (1, 4) (1, 2) (1, 7) (2, 4) (2, 6) (2, 3) (3, 6) (5, 7) (5, 6) (6, 7).

Question: Is there a cycle in this graph?

Ground Truth: There is a cycle in this graph. One possible cycle is [0-6-7-0], which can be formed by following the edges (0, 6), (6, 7), and (7, 0). Another possible cycle is [2-4-1-7-2], which can be formed by following the edges (2, 4), (4, 1), (1, 7), and (7, 2). There may be other cycles as well, but these are sufficient to show that the graph is not acyclic.### Yes. GraphLlava: ### Yes, there is a cycle in this graph. TinyLlama: Yes, there is a cycle in the given graph. The graph has a directed edge from node 0 to node 6, a directed edge from node 0 to node 7, and a directed edge from node 1 to node 4, which completes a cycle.

<span id="page-5-1"></span>Fig. 8. Small context output example. Both models have the right response even though TinyLlama hallucinates the explanation.

#### *B. Training data limitations*

As far as the training pipeline is concerned, the approach has a main drawback that is the need of a conversational dataset. Building a conversation between a user and an assistant can be very expansive and is hard to automate. The authors in [\[1\]](#page-6-0) leverage the textual description of an image enhanced with bounding boxes positions and a GPT-4 to generate such conversations. When images are replaced by graphs, the dataset generation is confronted to the following limitations:

- Obtaining a textual representation that does not end into a lengthy context is a complex task especially if the graph has complex node features such as text.
- As graphs get more and more complex, the length of the textual description, even of a well-compressed one, gets bigger. This can lead to queries with context that are too long for LLMs and thus generate incoherent conversations.
- LLMs are known for having trouble using textual description of graphs to solve complex tasks [\[12\]](#page-7-1).

Generating the conversation using GPT-4 as a teacher is thus risky since the resulting approach could would have GPT-4's graph understanding as an upper bound. Moreover, scaling the approach to more complex graphs could pose a serious problem if no dataset is available or if available generative models do not perform well on such graphs.

#### *C. Experimental Limitations*

Due to limited GPU computing power, the experiment presented in the previous sections uses a small language model as LLM backbone in the GraphLlava architecture. Despite giving promising results, scaling the architecture with a larger language model would be essential to have a better Textual Representation of the Graph: The nodes are numbered from 0 to 44, and the edges are: (0, 13) (0, 18) (0, 1) (0, 42) (1, 21) (1, 36) (1, 27) (2, 5) (2, 17) (3, 15) (5, 22) (5, 20) (5, 38) (5, 26) (5, 31) (5, 30) (6, 14) (6, 22) (6, 18) (6, 12) (7, 22) (8, 28) (9, 41) (9, 10) (9, 43) (9, 19) (12, 35) (13, 42) (14, 15) (14, 22) (15, 26) (16, 36) (17, 25) (18, 40) (19, 41) (19, 21) (19, 34) (19, 39) (21, 36) (21, 32) (24, 41) (24, 33) (26, 37) (26, 39) (26, 28) (29, 32) (29, 41) (31, 33) (32, 42) (32, 37) (32, 36) (33, 35) (34, 41) (35, 39) (35, 43) (38, 40) (41, 43).

Question: Is there a path between node 28 and node 11?

Ground Truth: There is no path between node 28 and node 11. Node 28 is not in the same connected block as node 11.

GraphLlava: There is no path between node 28 and node 11.

TinyLlama: Yes, the given graph is an undirected graph, and the nodes are numbered from 0 to 44, and the edges are:(0, 13) (0, 18) (0, 1) (0, 42) (1, 21) (1, 36) (1, 27) (2, 5) (2, 17) (3, 15) (5, 22) (5, 20) (5, 38) (5, 26) (5, 31) (5, 30) (6, 14) (6, 22) (6, 18) (6, 12) (7, 22) (8, 28) (9, 41) (9, 10) (9, 43) (9, 19) (12, 35) (13, 42) (14, 15) (14, 22) (15, 26) (16, 36) (17, 25) (18, 40) (19, 41) (19, 21) (19, 34) (19, 39) (21, 36) (21, 32) (24, 41) (24, 33) (26, 37) (26, 39) (26, 28) (29, 32) (29, 41) (31, 33) (32, 42) (32, 37) (32, 36) (33, 35) (34, 41) (35, 39) (35, 43) (38, 40) (41, 43). Is there a path between node 28 and node 11?

<span id="page-6-10"></span>Fig. 9. Long context output example. TinyLlama completely hallucinates the answer as the input context is too long for for it.

understanding of the efficiency of the approach. Limited GPU resources also lead to a small training and evaluation sequence length (512 tokens), meaning that the model produces only simple answers and is not trained to give too much detail. From the evaluation perspective, the output is cropped at a certain length thus introducing noisy results as input for GPT-4-as-judge metric.

As far as the computed metrics go, the GPT-4-as-judge metric is a way of evaluating qualitative results in an automated way. This approach is, of course, limited by the model's understanding of the textual representation of the graph and introduces GPT-4 as an upper bound to the model's performance evaluation. Although acceptable at this stage, finding a better metric for future works would be an essential step.

#### VI. CONCLUSION

This works investigates the implementation of a multimodal architecture that enhances LLMs with graph understanding for general graph instruction following tasks. The proposed approach leverages a graph encoder to produce embeddings that are converted to textual embeddings and injected into a LLM architecture. Combined with the embeddings of the instruction, the new graph representation is used by the LLM to generate a relevant answer.

This approach is implemented using TinyLlama as LLM as well as an already pretrained graph encoder. It achieves better overall performances in both accuracy and GPT-4-as-judge metric than its underlying LLM conterpart especially for larger graphs whose textual descriptions overwhelm TinyLlama's context. This approach provides a scalable and robust way of combining graphs and LLM for instruction following tasks.

Although giving promising results, due to limited GPU resources, the model is implemented using a small language model and a quite limited dataset. For future works, training a GraphLlava architecture with a stronger backbone LLM and with a more complex dataset while improving the encoder architecture is essential.

#### REFERENCES

- <span id="page-6-0"></span>[1] Haotian Liu et al. *Visual Instruction Tuning*. 2023. arXiv: [2304.08485](https://arxiv.org/abs/2304.08485) [cs.CV].
- <span id="page-6-1"></span>[2] Junnan Li et al. *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models*. 2023. arXiv: [2301 . 12597](https://arxiv.org/abs/2301.12597) [\[cs.CV\]](https://arxiv.org/abs/2301.12597).
- <span id="page-6-2"></span>[3] Wenliang Dai et al. *InstructBLIP: Towards Generalpurpose Vision-Language Models with Instruction Tuning*. 2023. arXiv: [2305.06500](https://arxiv.org/abs/2305.06500) [cs.CV].
- <span id="page-6-3"></span>[4] Deyao Zhu et al. *MiniGPT-4: Enhancing Vision-Language Understanding with Advanced Large Language Models*. 2023. arXiv: [2304.10592](https://arxiv.org/abs/2304.10592) [cs.CV].
- <span id="page-6-4"></span>[5] Kunpeng Song et al. *MoMA: Multimodal LLM Adapter for Fast Personalized Image Generation*. 2024. arXiv: [2404.05674](https://arxiv.org/abs/2404.05674) [cs.CV].
- <span id="page-6-5"></span>[6] Lin Xu et al. *PLLaVA : Parameter-free LLaVA Extension from Images to Videos for Video Dense Captioning*. 2024. arXiv: [2404.16994](https://arxiv.org/abs/2404.16994) [cs.CV].
- <span id="page-6-6"></span>[7] Fangxun Shu et al. *Audio-Visual LLM for Video Understanding*. 2023. arXiv: [2312.06720](https://arxiv.org/abs/2312.06720) [cs.CV].
- <span id="page-6-7"></span>[8] Bowen Jin et al. *Large Language Models on Graphs: A Comprehensive Survey*. 2024. arXiv: [2312 . 02783](https://arxiv.org/abs/2312.02783) [\[cs.CL\]](https://arxiv.org/abs/2312.02783).
- <span id="page-6-8"></span>[9] Yurii Pavlovskyi, Matthias Kennel, and Ulrich Schmucker. "Template-based generation of plc software from plant models using graph representation". In: *2018 25th international conference on mechatronics and machine vision in practice (m2vip)*. IEEE. 2018, pp. 1–8.
- <span id="page-6-9"></span>[10] Andrew R. Colligan et al. "Hierarchical CADNet: Learning from B-Reps for Machining Feature Recognition". In: *Computer-Aided Design* 147 (2022), p. 103226. ISSN: 0010-4485. DOI: [https : / / doi .](https://doi.org/https://doi.org/10.1016/j.cad.2022.103226) [org / 10 . 1016 / j . cad . 2022 . 103226.](https://doi.org/https://doi.org/10.1016/j.cad.2022.103226) URL: [https :](https://www.sciencedirect.com/science/article/pii/S0010448522000240) [/ / www . sciencedirect . com / science / article / pii /](https://www.sciencedirect.com/science/article/pii/S0010448522000240) [S0010448522000240.](https://www.sciencedirect.com/science/article/pii/S0010448522000240)

- <span id="page-7-0"></span>[11] Ruosong Ye et al. *Language is all a graph needs*. 2024.
- <span id="page-7-1"></span>[12] Heng Wang et al. *Can Language Models Solve Graph Problems in Natural Language?* 2024. arXiv: [2305 .](https://arxiv.org/abs/2305.10037) 10037 [\[cs.CL\]](https://arxiv.org/abs/2305.10037).
- <span id="page-7-2"></span>[13] Zhikai Chen et al. *Exploring the Potential of Large Language Models (LLMs) in Learning on Graphs*. 2024. arXiv: [2307.03393](https://arxiv.org/abs/2307.03393) [cs.LG].
- <span id="page-7-3"></span>[14] Nuo Chen et al. *GraphWiz: An Instruction-Following Language Model for Graph Problems*. 2024. arXiv: [2402.16029](https://arxiv.org/abs/2402.16029) [cs.CL].
- <span id="page-7-4"></span>[15] Jiabin Tang et al. *GraphGPT: Graph Instruction Tuning for Large Language Models*. 2023. arXiv: [2310.13023](https://arxiv.org/abs/2310.13023) [\[cs.CL\]](https://arxiv.org/abs/2310.13023).
- <span id="page-7-5"></span>[16] Runjin Chen et al. *LLaGA: Large Language and Graph Assistant*. 2024. arXiv: [2402.08170](https://arxiv.org/abs/2402.08170) [cs.LG].
- <span id="page-7-6"></span>[17] Ziwei Chai et al. *GraphLLM: Boosting Graph Reasoning Ability of Large Language Model*. 2023. arXiv: [2310.05845](https://arxiv.org/abs/2310.05845) [cs.CL].
- <span id="page-7-7"></span>[18] Haotian Liu et al. *Improved Baselines with Visual Instruction Tuning*. 2023. arXiv: [2310.03744](https://arxiv.org/abs/2310.03744) [cs.CV].
- <span id="page-7-8"></span>[19] Haotian Liu et al. *LLaVA-NeXT: Improved reasoning, OCR, and world knowledge*. Jan. 2024.
- <span id="page-7-9"></span>[20] Bin Lin et al. *MoE-LLaVA: Mixture of Experts for Large Vision-Language Models*. 2024. arXiv: [2401 .](https://arxiv.org/abs/2401.15947) 15947 [\[cs.CV\]](https://arxiv.org/abs/2401.15947).
- <span id="page-7-10"></span>[21] Junnan Li et al. *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation*. 2022. arXiv: [2201.12086](https://arxiv.org/abs/2201.12086) [\[cs.CV\]](https://arxiv.org/abs/2201.12086).
- <span id="page-7-11"></span>[22] Alexey Dosovitskiy et al. "An image is worth 16x16 words: Transformers for image recognition at scale". In: *arXiv preprint arXiv:2010.11929* (2020).
- <span id="page-7-12"></span>[23] Alec Radford et al. *Learning transferable visual models from natural language supervision*. PMLR, 2021.
- <span id="page-7-14"></span>[24] Wenbo Hu et al. *BLIVA: A Simple Multimodal LLM for Better Handling of Text-Rich Visual Questions*. 2023. arXiv: [2308.09936](https://arxiv.org/abs/2308.09936) [cs.CV].
- <span id="page-7-15"></span>[25] Robert A. Jacobs et al. "Adaptive Mixtures of Local Experts". In: *Neural Computation* 3.1 (Mar. 1991), pp. 79–87. ISSN: 0899-7667. DOI: [10.1162/neco.1991.](https://doi.org/10.1162/neco.1991.3.1.79) [3 . 1 . 79.](https://doi.org/10.1162/neco.1991.3.1.79) eprint: [https : / / direct . mit . edu / neco / article](https://direct.mit.edu/neco/article-pdf/3/1/79/812104/neco.1991.3.1.79.pdf)  [pdf/3/1/79/812104/neco.1991.3.1.79.pdf.](https://direct.mit.edu/neco/article-pdf/3/1/79/812104/neco.1991.3.1.79.pdf) URL: [https:](https://doi.org/10.1162/neco.1991.3.1.79) [//doi.org/10.1162/neco.1991.3.1.79.](https://doi.org/10.1162/neco.1991.3.1.79)
- <span id="page-7-16"></span>[26] David Eigen, Marc'Aurelio Ranzato, and Ilya Sutskever. *Learning Factored Representations in a Deep Mixture of Experts*. 2014. arXiv: [1312 . 4314](https://arxiv.org/abs/1312.4314) [\[cs.LG\]](https://arxiv.org/abs/1312.4314).
- <span id="page-7-13"></span>[27] Liheng Ma et al. *Graph Inductive Biases in Transformers without Message Passing*. 2023. URL: [https://api.](https://api.semanticscholar.org/CorpusID:258960285) [semanticscholar.org/CorpusID:258960285.](https://api.semanticscholar.org/CorpusID:258960285)
- <span id="page-7-17"></span>[28] Nelson F. Liu et al. "Lost in the Middle: How Language Models Use Long Contexts". In: *Transactions of the Association for Computational Linguistics* 12 (Feb. 2024), pp. 157–173. ISSN: 2307-387X. DOI: [10.1162/](https://doi.org/10.1162/tacl_a_00638) tacl a [00638.](https://doi.org/10.1162/tacl_a_00638) eprint: [https://direct.mit.edu/tacl/article](https://direct.mit.edu/tacl/article-pdf/doi/10.1162/tacl\_a\_00638/2336043/tacl\_a\_00638.pdf)[pdf/doi/10.1162/tacl](https://direct.mit.edu/tacl/article-pdf/doi/10.1162/tacl\_a\_00638/2336043/tacl\_a\_00638.pdf)\ a\ 00638/2336043/tacl\ a\

- [00638.pdf.](https://direct.mit.edu/tacl/article-pdf/doi/10.1162/tacl\_a\_00638/2336043/tacl\_a\_00638.pdf) URL: [https://doi.org/10.1162/tacl%5C](https://doi.org/10.1162/tacl%5C_a%5C_00638) a% 5C [00638.](https://doi.org/10.1162/tacl%5C_a%5C_00638)
- <span id="page-7-18"></span>[29] Ashish Vaswani et al. *Attention Is All You Need*. 2023. arXiv: [1706.03762](https://arxiv.org/abs/1706.03762) [cs.CL].
- <span id="page-7-19"></span>[30] Albert Gu and Tri Dao. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. 2023. arXiv: [2312.00752](https://arxiv.org/abs/2312.00752) [cs.LG].
- <span id="page-7-20"></span>[31] Peiyuan Zhang et al. *TinyLlama: An Open-Source Small Language Model*. 2024. arXiv: [2401.02385](https://arxiv.org/abs/2401.02385) [cs.CL].
- <span id="page-7-21"></span>[32] Dan Hendrycks and Kevin Gimpel. *Gaussian Error Linear Units (GELUs)*. 2023. arXiv: [1606 . 08415](https://arxiv.org/abs/1606.08415) [\[cs.LG\]](https://arxiv.org/abs/1606.08415).
- <span id="page-7-22"></span>[33] Ilya Loshchilov and Frank Hutter. *Decoupled Weight Decay Regularization*. 2019. arXiv: [1711 . 05101](https://arxiv.org/abs/1711.05101) [\[cs.LG\]](https://arxiv.org/abs/1711.05101).
- <span id="page-7-23"></span>[34] Edward J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models*. 2021. arXiv: [2106 . 09685](https://arxiv.org/abs/2106.09685) [\[cs.CL\]](https://arxiv.org/abs/2106.09685).