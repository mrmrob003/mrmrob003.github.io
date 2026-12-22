---
Link: "[Vaswani et al. (2017) — Attention Is All You Need](https://arxiv.org/abs/1706.03762)"
tags:
  - transformers
  - foundation-models
  - machine-learning
publish: true
created: 2026-12-18
---
> [!note] Aside: Inductive versus Transductive Modellig
> 
> The key difference between **inductive and transductive modelling** is __how__ a model learns and how it makes predictions on new data.
> - **Inductive modelling:** Learns general patterns from training data and uses those patterns to make predictions on previously unseen data.
> - **Transductive modelling:** Uses the available data to make predictions for a specific set of unlabelled observations, without necessarily learning a general rule that applies to all future data. (e.g. language modelling, machine translation, etc.)

> [!Question] GPU Training
> How do you train a Pytorch model across multiple GPUs?

# Overview

The Transformer is a neural network architecture designed for sequence modelling, particularly machine translation.

Unlike recurrent neural networks (RNNs), Transformers do not process tokens sequentially. Instead, they use attention mechanisms to model relationships between tokens in a sequence.

The central idea is **self-attention**: each token can directly attend to every other token and determine how important each token is when constructing its representation.

The original Transformer consists of:

1. An encoder that processes the input sequence.
2. A decoder that generates the output sequence.
3. Attention mechanisms that allow tokens to exchange information.
4. Feed-forward neural networks that independently transform each token representation.

---

# Input Representation and Embeddings

Suppose we have an input sequence containing $n$ tokens:

$$
X = (x_1, x_2, \ldots, x_n)
$$

Each token is converted into a vector using an embedding matrix:

$$
E \in \mathbb{R}^{V \times d_{\text{model}}}
$$

Where:

- $V$ = vocabulary size.
- $d_{\text{model}}$ = embedding dimension.
- $n$ = sequence length.

The embedded sequence becomes:

$$
X_{\text{emb}} = (E(\text{id}_{x_1}), E(\text{id}_{x_2}), \ldots, E(\text{id}_{x_n})) \in \mathbb{R}^{n \times d_{\text{model}}}
$$
Each row represents one token.

## Positional Encoding

Self-attention does not inherently understand token order.

For example:

- "The dog chased the cat"
- "The cat chased the dog"

Contain the same tokens but have different meanings.

To introduce positional information, the original Transformer adds positional encodings to token embeddings.

$$
Z = X_{\text{emb}} + PE \in \mathbb{R}^{n \times d_{\text{model}}}
$$

The positional encoding is defined as:

$$
\begin{align}
PE(pos,2i) &=
\sin\left(
\frac{pos}{10000^{2i/d_{\text{model}}}}
\right)\\
PE(pos,2i+1) &=
\cos\left(
\frac{pos}{10000^{2i/d_{\text{model}}}}
\right)
\end{align}
$$

Where:

- $pos$ = token position $\in\{0, 1, \ldots, n-1\}$.
- $2i, 2i+1$ = embedding dimension index $\in\{0, 1, \ldots, d_{\text{model}}-1\}$.

Even dimensions use sine, and odd dimensions use cosine.

The result is that every token receives information about its position.

---

# Self-Attention

Self-attention allows each token to examine all other tokens in the same sequence and determine which tokens are relevant to its representation.

The mechanism uses three learned projections:

1. Query (Q)
2. Key (K)
3. Value (V)

## Query, Key and Value

Given an input matrix:

$$
X \in \mathbb{R}^{n \times d_{\text{model}}}
$$

We calculate:

$$
\begin{align}
Q &= XW_Q \\
K &= XW_K \\
V &= XW_V \\
\end{align}
$$

Where:

- $W_Q$ = Query projection matrix.
- $W_K$ = Key projection matrix.
- $W_V$ = Value projection matrix.

For a single attention head:

$$
\begin{align}
W_Q &\in \mathbb{R}^{d_{\text{model}} \times d_k}\\
W_K &\in \mathbb{R}^{d_{\text{model}} \times d_k}\\
W_V &\in \mathbb{R}^{d_{\text{model}} \times d_v}
\end{align}
$$

Therefore:

$$
Q,K \in \mathbb{R}^{n \times d_k}\quad\text{and}\quad
V \in \mathbb{R}^{n \times d_v}
$$

### Intuition

Think of the three projections as having different roles:

| Component | Interpretation |
|---|---|
| Query | What information am I looking for? |
| Key | What information do I contain? |
| Value | What information should I contribute? |

These are learned representations, not literal database queries or labels.

## Calculate Attention Scores

The first step is to calculate the similarity (the inner-product) between every query and every key.

$$
S = QK^T \in \mathbb{R}^{n\times n}
$$

Each element represents the compatibility between a query token and a key token:

$$
S_{ij} = q_i \cdot k_j
$$

A larger score indicates greater compatibility.

For example, a token representing "bank" might assign high attention to:

- "money"
- "deposit"
- "river"

Depending on the surrounding context.

## Scaled Dot-Product Attention

The Transformer divides the attention scores by:

$$
\sqrt{d_k}
$$

The scaled scores are:

$$
S_{\text{scaled}} =
\frac{QK^T}{\sqrt{d_k}}
$$

Why?

- As the dimensionality \(d_k\) increases, dot products tend to have larger magnitudes.
- Large values can cause the softmax function to enter regions where gradients become very small.
- Scaling helps stabilise training.

> [!note] Aside: Why Do We Scale by $\sqrt{d_k}$?
> The scaling factor is motivated by the variance of the dot product.
> 
> Assume that the components of the query and key vectors are independent standard normal random variables:
> $$
> q_i,k_j \sim \mathcal{N}(0,I_{d_k})
> $$
> The dot product is:
> $$
> S_{ij}=q_i^\top k_j
=\sum_{\ell=1}^{d_k}q_{i,\ell}k_{j,\ell}
> $$
> Since the components are independent and have zero mean:
> $$
> \mathbb{E}[S_{ij}]=0
> $$
> The variance of each product is:
> $$
> \operatorname{Var}(q_{i,\ell}k_{j,\ell})
=
\mathbb{E}[q_{i,\ell}^2]
\mathbb{E}[k_{j,\ell}^2]
=1
> $$
> Therefore, the variance of the sum is:
> $$
> \operatorname{Var}(S_{ij})
=
\sum_{\ell=1}^{d_k}1
=d_k
> $$
> Hence:
> $$
\mathbb{E}[S_{ij}]=0,\qquad
\operatorname{Var}(S_{ij})=d_k
> $$
> By the Central Limit Theorem, for sufficiently large $d_k$:
> $$
> S_{ij}\approx\mathcal{N}(0,d_k)
> $$
> Consequently, dividing by $\sqrt{d_k}$ gives:
> $$
> \frac{S_{ij}}{\sqrt{d_k}}
\approx\mathcal{N}(0,1)
> $$
> This scaling prevents the magnitude of the dot products from growing with the dimensionality of the query and key vectors.
## Softmax

We convert the scores into probabilities using softmax.

$$
A =
\operatorname{softmax}
\left(
\frac{QK^T}{\sqrt{d_k}}
\right)
$$
Softmax is applied row-wise:

$$
A_{ij} =
\frac{
\exp(S_{ij}/\sqrt{d_k})
}{
\sum_{j=1}^{n}
\exp(S_{ij}/\sqrt{d_k})
}
$$

Each row sums to 1:

$$
\sum_{j=1}^{n} A_{ij} = 1
$$

The attention matrix tells us how much each token attends to every other token.

## Weighted Sum of Values

Finally, multiply the attention weights by the value matrix:

$$
O = AV\in\mathbb{R}^{n\times d_v}
$$
Each output token is a weighted combination of all value vectors.

The complete scaled dot-product attention equation is:

$$
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
$$
## Self-Attention Diagram

```mermaid
flowchart TD
    A["Input X"] --> B["Linear Projection"]
    B --> C["Query Q"]
    B --> D["Key K"]
    B --> E["Value V"]

    C --> F["$QK^T$"]
    D --> F

    F --> G["Scale by $\sqrt{d_k}$"]
    G --> H["Softmax"]
    H --> I["Attention Weights"]
    I --> J["Multiply by V"]
    E --> J
    J --> K["Output Representation"]
```

---

# Multi-Head Attention

A single attention head learns one particular way of relating tokens to each other.

However, language contains multiple types of relationships:

- Syntactic relationships.
- Semantic relationships.
- Long-distance dependencies.
- Positional relationships.
- Subject-verb relationships.

Multi-head attention allows the model to learn several different attention patterns simultaneously.

## Multiple Attention Heads

Instead of calculating one attention function, we calculate $h$ independent attention functions.

For each head:

$$
\begin{align}
Q_i &= XW_i^Q\\
K_i &= XW_i^K\\
V_i &= XW_i^V
\end{align}
$$

Then:

$$
\text{head}_i =
\operatorname{Attention}(Q_i,K_i,V_i) \in \mathbb{R}^{n\times k_v}
$$

Each head has its own learned projection matrices.

## Concatenate the Heads

Once all attention heads have calculated their outputs, concatenate them.

$$
H =
\operatorname{Concat}
(\text{head}_1,\text{head}_2,\ldots,\text{head}_h) \in \mathbb{R}^{n\times hk_v}
$$

Then apply another learned projection:

$$
\operatorname{MultiHead}(Q,K,V)
=
\operatorname{Concat}(head_1,\ldots,head_h)W^O \in \mathbb{R}^{n\times d_{\text{model}}}
$$

Where:

$$
W^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}
$$

## Dimensions in the Original Transformer

The original Transformer uses:

- $d_{\text{model}} = 512$
- $h = 8$

Each head uses: $d_k = d_v = \frac{512}{8}=64$

Therefore, each head produces:

$$
\text{head}_i \in \mathbb{R}^{n \times 64}
$$

Concatenating all eight heads gives:

$$
H \in \mathbb{R}^{n \times 512}
$$

The output projection preserves the model dimension:

$$
O \in \mathbb{R}^{n \times 512}
$$

## Multi-Head Attention Diagram

```mermaid
flowchart TD
    A["Input X"] --> B["Linear Projections"]

    B --> C["Head 1"]
    B --> K["\ldots"]
    B --> F["Head 8"]

    C --> G["Scaled Dot-Product Attention"]
    F --> J["Scaled Dot-Product Attention"]

    G --> K["Concatenate"]
    J --> K

    K --> L["Output Projection W_O"]
    L --> M["Multi-Head Attention Output"]
```

Note: The diagram omits heads 2–7 for readability.

---

# Feed-Forward Neural Network

After attention, each token representation passes through a feed-forward neural network.

The same network is applied independently to every position.

The original Transformer uses a two-layer network:

$$
\operatorname{FFN}(x) =
\operatorname{ReLU}(xW_1+b_1)W_2+b_2
$$

Where:

$$
W_1 \in \mathbb{R}^{512 \times 2048}\quad\text{and}\quad W_2 \in \mathbb{R}^{2048 \times 512}
$$

The intermediate dimension is:

$$
d_{ff}=2048
$$

The activation function is ReLU:

$$
\operatorname{ReLU}(x)=\max(0,x)
$$

The FFN transforms each token representation independently.

Attention mixes information between tokens, while the FFN transforms the information within each token.

---

# Residual Connections and Layer Normalisation

The original Transformer uses residual connections and layer normalisation around each attention and feed-forward sublayer.

The original paper uses post-layer normalisation.

For a sublayer function $\operatorname{Sublayer}(x)$:

$$
\operatorname{LayerNorm}(x+\operatorname{Sublayer}(x))
$$

Where:

$$
\operatorname{LayerName}(x) = \gamma \odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}} + \beta
$$
and $\gamma,\beta$ are learnable parameters.

This is applied to:

1. Multi-head attention.
2. Feed-forward network.

Residual connections help preserve information and support gradient flow during training.

Layer normalisation stabilises the activations.

## Encoder Layer Diagram

```mermaid
flowchart TD
    A["Input X"] --> B["Multi-Head Self-Attention"]
    B --> C["Add Residual Connection"]
    A --> C
    C --> D["Layer Normalisation"]

    D --> E["Feed-Forward Network"]
    E --> F["Add Residual Connection"]
    D --> F
    F --> G["Layer Normalisation"]

    G --> H["Encoder Layer Output"]
```

---

# Transformer Encoder

The encoder converts an input sequence into contextual representations.

The original Transformer contains $N=6$ identical encoder layers.

Each encoder layer consists of:

1. Multi-head self-attention.
2. Residual connection and layer normalisation.
3. Feed-forward network.
4. Residual connection and layer normalisation.

## Encoder Architecture

The input tokens are embedded and positional encodings are added.

$$
X_0 = \operatorname{Embedding}(X)+PE
$$

The $i^\text{th}$ encoder layer calculates:

$$
X_{i} = \operatorname{EncoderLayer}_1(X_{i-1})
$$

This continues until:

$$
H = X_{N} = \operatorname{EncoderLayer}_N(X_{N-1}) \in \mathbb{R}^{n\times d_{\text{model}}}
$$

The final output contains contextual representations of the input sequence.

Each token representation now incorporates information from other tokens in the input sequence.

## Encoder Diagram

```mermaid
flowchart TD
    A["Input Tokens"] --> B["Token Embeddings"]
    B --> C["Add Positional Encoding"]

    C --> D["Encoder Layer 1"]
    D --> E["Encoder Layer 2"]
    E --> F["Encoder Layer 3"]
    F --> G["Encoder Layer 4"]
    G --> H["Encoder Layer 5"]
    H --> I["Encoder Layer 6"]

    I --> J["Encoder Output H"]

    subgraph Layer["Each Encoder Layer"]
        K["Multi-Head Self-Attention"]
        L["Add & LayerNorm"]
        M["Feed-Forward Network"]
        N["Add & LayerNorm"]

        K --> L --> M --> N
    end
```

---

# Transformer Decoder

The decoder generates the target sequence one token at a time during inference.

The original Transformer also uses six decoder layers.

Each decoder layer contains three sublayers:

1. Masked multi-head self-attention.
2. Encoder-decoder cross-attention.
3. Feed-forward neural network.

Each sublayer also has a residual connection and layer normalisation.

## Masked Self-Attention

Unlike the encoder, the decoder must not look at future target tokens.

For example, when generating:

"The cat sat"

At the position corresponding to "cat", the model must not see "sat".

This is achieved using a causal mask.

The attention equation becomes:

$$
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(
\frac{QK^T}{\sqrt{d_k}}+M
\right)V
$$

Where $M$ is the causal mask consisting of
$$
M_{ij} = \begin{cases}
-\infty, &i < j\\
0, &\text{otherwise}
\end{cases}
$$
Adding negative infinity means the corresponding attention probability becomes zero after softmax.

The decoder can therefore attend only to previous tokens and the current token.

## Encoder-Decoder Cross-Attention

This is an important distinction.

In decoder self-attention:

\[
Q,K,V \text{ all come from the decoder}
\]

In encoder-decoder attention:

- Queries come from the decoder.
- Keys come from the encoder.
- Values come from the encoder.

Mathematically:

$$
\begin{align}
Q &= YW_Q\\
K &= HW_K\\
V &= HW_V
\end{align}
$$

Where:

- $Y$= Decoder hidden representations.
- $H$ = Encoder output.

Cross-attention is:

$$
\operatorname{CrossAttention}(Y,H)
=
\operatorname{softmax}\left(
\frac{(YW_Q)(HW_K)^T}{\sqrt{d_k}}
\right)HW_V
$$
This allows the decoder to retrieve relevant information from the encoded input sequence.

For example:

Input:

"The cat is sleeping"

Output:

"Le chat dort"

When generating "chat", the decoder can attend to the encoder representation associated with "cat".

## Decoder Feed-Forward Network

After cross-attention, the output passes through the same type of feed-forward network used in the encoder.

$$
\operatorname{FFN}(x)=
\operatorname{ReLU}(xW_1+b_1)W_2+b_2
$$

This produces the final decoder layer representation.

---

# Complete Decoder Architecture

The decoder receives the previously generated target tokens.

The target embeddings are combined with positional encodings:

$$
Y_0 = \operatorname{Embedding}(Y)+PE
$$

Each decoder layer then performs:

### Step 1: Masked Self-Attention

$$
Z_1 = \operatorname{LayerNorm}(
Y_0 + \operatorname{MaskedAttention}(Y_0)
)
$$

### Step 2: Cross-Attention

$$
Z_2 = \operatorname{LayerNorm}(
Z_1 + \operatorname{CrossAttention}(Z_1,H)
)
$$

### Step 3: Feed-Forward Network

$$
Y_1 = \operatorname{LayerNorm}(
Z_2 + \operatorname{FFN}(Z_2)
)
$$

This process is repeated six times.

The final decoder output is projected into vocabulary logits:

$$
\text{Logits} = Y_NW_{\text{vocab}}+b_{\text{vocab}}
$$

Where:

$$
W_{vocab} \in \mathbb{R}^{d_{\text{model}} \times V}
$$

The probabilities for the next token are:

$$
P(\text{token})=\operatorname{softmax}(\text{Logits})
$$

The model then selects or samples the next token.

That token is appended to the decoder input, and generation continues.

---

# Decoder Diagram

```mermaid
flowchart TD
    A["Previous Target Tokens"] --> B["Token Embeddings"]
    B --> C["Add Positional Encoding"]

    C --> D["Masked Multi-Head Self-Attention"]
    D --> E["Add & LayerNorm"]

    E --> F["Encoder-Decoder Cross-Attention"]
    H["Encoder Output"] --> F

    F --> G["Add & LayerNorm"]

    G --> I["Feed-Forward Network"]
    I --> J["Add & LayerNorm"]

    J --> K["Decoder Output"]
    K --> L["Linear Projection"]
    L --> M["Softmax"]
    M --> N["Next Token Probability"]
```

> [!note] Aside: Why do we need the encoder? Can't we just use the decoder?
> The encoder processes the input sequence (prompt) and converts it into contextual representations. The decoder then generates the output sequence, using cross-attention to access information from the encoder.
> 
> However, not all LLMs require a separate encoder. Decoder-only architectures, such as [[Improving Language Understanding by Generative Pre-Training (2018)|GPT]], process both the input prompt and generated output using causal self-attention, eliminating the need for a separate encoder and cross-attention.

---

# Complete Transformer Architecture

The original Transformer combines the encoder and decoder into one architecture.

The encoder processes the entire source sequence.

The decoder uses:

- Previous target tokens.
- The encoder's contextual representations.

The decoder predicts the next target token.

## Complete Architecture Diagram

```mermaid
flowchart TD
    subgraph Encoder["ENCODER"]
        A["Input Tokens"] --> B["Embedding + Positional Encoding"]
        B --> C["Encoder Layer 1"]
        C --> D["Encoder Layer 2"]
        D --> E["..."]
        E --> F["Encoder Layer 6"]
        F --> G["Encoder Representations"]
    end

    subgraph Decoder["DECODER"]
        H["Previous Output Tokens"] --> I["Embedding + Positional Encoding"]
        I --> J["Decoder Layer 1"]
        J --> K["Decoder Layer 2"]
        K --> L["..."]
        L --> M["Decoder Layer 6"]
        M --> N["Linear + Softmax"]
        N --> O["Next Token"]
    end

    G -. "Encoder representations supplied to every decoder layer" .-> J
    G -. " " .-> K
    G -. " " .-> M
    O -. "Autoregressive feedback" .-> H
```

---

# Training vs Inference

An important distinction is how the decoder receives its input.

## Training

During training, the model uses teacher forcing.

The correct target sequence is shifted right by one position.

For example:

Target:

```text
<BOS> The cat sat <EOS>
```

Decoder input:

```text
<BOS> The cat sat
```

Expected predictions:

```text
The cat sat <EOS>
```

The model can calculate predictions for all positions in parallel because the causal mask prevents access to future tokens.

The training objective is typically cross-entropy loss:

$$
\mathcal{L}
=
-\sum_{t=1}^{T}
\log P(y_t\mid y_{<t},X)
$$

Where:

- $X$ = Input sequence.
- $y_t$ = Correct target token at position $t$.
- $y_{<t}$ = Previous target tokens.

## Inference

During inference, the correct target sequence is unknown.

The decoder generates one token at a time:

1. Start with the `<BOS>` token.
2. Predict the next token.
3. Append the predicted token.
4. Feed the updated sequence back into the decoder.
5. Repeat until the `<EOS>` token is generated.

Unlike training, generation is autoregressive and sequential.

---

# Summary of the Main Attention Mechanisms

| Mechanism | Query | Key | Value | Purpose |
|---|---|---|---|---|
| Encoder self-attention | Encoder | Encoder | Encoder | Understand input context |
| Decoder masked self-attention | Decoder | Decoder | Decoder | Understand previous output tokens |
| Encoder-decoder cross-attention | Decoder | Encoder | Encoder | Retrieve relevant input information |

## Key Equations

### Scaled Dot-Product Attention

$$
\boxed{
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
}
$$

### Multi-Head Attention

$$
\boxed{
\operatorname{MultiHead}(Q,K,V)=
\operatorname{Concat}(\text{head}_1,\ldots,\text{head}_h)W^O
}
$$

### Feed-Forward Network

$$
\boxed{
\operatorname{FFN}(x)=
\operatorname{ReLU}(xW_1+b_1)W_2+b_2
}
$$

### Residual Connection and Layer Normalisation

$$
\boxed{
\operatorname{LayerNorm}(x+\operatorname{Sublayer}(x))
}
$$

### Causal Masked Attention

$$
\boxed{
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(
\frac{QK^T}{\sqrt{d_k}}+M
\right)V
}
$$

### Cross-Attention

$$
\boxed{
\operatorname{CrossAttention}(Y,H)=
\operatorname{softmax}\left(
\frac{(YW_Q)(HW_K)^T}{\sqrt{d_k}}
\right)HW_V
}
$$

---

# The Most Important Conceptual Distinction

The Transformer has three fundamental information-processing mechanisms:

| Component | What it does |
|---|---|
| Self-attention | Allows tokens to exchange information with other tokens in the same sequence |
| Cross-attention | Allows decoder tokens to retrieve information from encoder representations |
| Feed-forward network | Independently transforms each token's representation |

The encoder builds contextual representations of the input.

The decoder combines information from previous output tokens with information retrieved from the encoder.

Multi-head attention allows the model to learn different relationships between tokens simultaneously.

> [!done] Summary
> The central insight of _Attention Is All You Need_ is that sequence relationships can be modelled through attention mechanisms without recurrent or convolutional sequence-processing layers.

