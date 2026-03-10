# model/transformer.py - GPT Model Implementation

## File Purpose

Implements a complete GPT-style transformer model from scratch with all components working together.

## What Does This File Do?

- **RotaryPositionalEmbedding**: Position encoding using rotation matrices
- **FeedForwardNetwork**: Non-linear transformation in each layer
- **TransformerBlock**: Single layer combining attention + FFN
- **GPTModel**: Complete model with embeddings, blocks, output head

## Why These Components?

A transformer is a sequence of operations:

1. **Embeddings**: Convert tokens to vectors
2. **Positional Encoding**: Add position information
3. **Attention Blocks**: Learn relationships between tokens
4. **Feed-Forward**: Non-linear transformation
5. **Output Head**: Convert to logits (probabilities)

## How It Works

```
Input Tokens
    ↓
Token Embeddings (vocab_size → dim)
    ↓
Position Embeddings (add position info)
    ↓
Repeat N times:
  ├─ Layer Norm
  ├─ Multi-Head Attention
  ├─ Residual Connection
  ├─ Layer Norm
  ├─ Feed-Forward Network
  └─ Residual Connection
    ↓
Final Layer Norm
    ↓
LM Head (dim → vocab_size)
    ↓
Output Logits (probabilities for each token)
```

---

## Class: `RotaryPositionalEmbedding` (nn.Module)

#### Purpose

Encodes position information using rotation matrices (RoPE).

#### What

A position encoding scheme that modifies attention scores based on token positions.

#### Why

- Transformers have no inherent notion of position
- Positional encoding tells the model "token at position 10" vs "token at position 5"
- RoPE works by rotating Q and K vectors by angle based on position

#### How

- Pre-compute rotation frequencies based on embedding dimension
- At inference time: rotate Q and K tensors by position-dependent angle
- Higher frequencies for lower dimensions, lower frequencies for higher dimensions

---

### Constructor: `__init__`

```python
def __init__(self, dim: int, max_seq_len: int = 2048)
```

#### Parameters

| Parameter     | Type  | Default  | Purpose                 | Value Range             |
| ------------- | ----- | -------- | ----------------------- | ----------------------- |
| `dim`         | `int` | Required | Embedding dimension     | > 0, typically 512-4096 |
| `max_seq_len` | `int` | 2048     | Maximum sequence length | > 0                     |

#### Instance Variables

| Variable           | Type           | Shape      | Purpose                                     |
| ------------------ | -------------- | ---------- | ------------------------------------------- |
| `self.dim`         | `int`          | scalar     | Embedding dimension                         |
| `self.max_seq_len` | `int`          | scalar     | Maximum sequence length                     |
| `self.inv_freq`    | `torch.Tensor` | `(dim/2,)` | Inverse frequencies for each dimension pair |

#### How inv_freq is Computed

```
Formula: inv_freq[i] = 1 / (10000 ^ (2i / dim))

Example with dim=8:
i=0: 1 / (10000^0) = 1
i=1: 1 / (10000^0.25) ≈ 0.316
i=2: 1 / (10000^0.5) = 0.01
i=3: 1 / (10000^0.75) ≈ 0.00316

Higher indices get smaller frequencies (smaller rotation angles)
```

**Why**: Creates a spectrum of rotation frequencies - some dimensions rotate fast, others slow.

---

### Method: `forward`

```python
def forward(self, seq_len: int, device: torch.device) -> torch.Tensor
```

#### Purpose

Generate rotation matrix for a given sequence length.

#### What

Creates position embeddings that can be applied to Q and K tensors.

#### Why

Need to generate the embeddings on the correct device (CPU/GPU) and for the correct sequence length.

#### How

1. Create position indices: [0, 1, 2, ..., seq_len-1]
2. Compute outer product with inv_freq: positions × frequencies
3. Create embedding by concatenating cos and sin components

#### Parameters

| Parameter | Type           | Purpose                                     |
| --------- | -------------- | ------------------------------------------- |
| `seq_len` | `int`          | Length of sequence to create embeddings for |
| `device`  | `torch.device` | Device (CPU/CUDA) to create tensor on       |

#### Return

| Type           | Shape            | Description                      |
| -------------- | ---------------- | -------------------------------- |
| `torch.Tensor` | `(seq_len, dim)` | Rotation embeddings for sequence |

#### Computation Details

```python
# Example with seq_len=4, dim=8
t = [0, 1, 2, 3]  # positions
inv_freq = [1.0, 0.316, 0.01, 0.00316] (dim/2 values)

# Outer product gives:
freqs = [[0,     0,     0,     0    ],
         [1.0,   0.316, 0.01,  0.00316],
         [2.0,   0.632, 0.02,  0.00632],
         [3.0,   0.949, 0.03,  0.00949]]

# Concatenate to get full dimension:
emb = [[0,     0,     0,     0,     0,     0,     0,     0    ],  # pos 0
       [1.0,   0.316, 0.01,  0.00316, 1.0, 0.316, 0.01, 0.00316],  # pos 1
       [2.0,   0.632, 0.02,  0.00632, 2.0, 0.632, 0.02, 0.00632],  # pos 2
       [3.0,   0.949, 0.03,  0.00949, 3.0, 0.949, 0.03, 0.00949]]  # pos 3
```

---

## Class: `FeedForwardNetwork` (nn.Module)

#### Purpose

Non-linear transformation layer in transformer.

#### What

A two-layer MLP with GELU activation.

#### Why

- Provides non-linearity (allows learning complex functions)
- Expands dimension then contracts (like a bottleneck)
- Better model capacity with same number of parameters

#### How

```
Input (dim) → Linear Expand (4× dim) → GELU → Dropout →
Linear Contract (dim) → Dropout → Output (dim)
```

---

### Constructor: `__init__`

```python
def __init__(self, dim: int, hidden_dim: Optional[int] = None, dropout: float = 0.0)
```

#### Parameters

| Parameter    | Type            | Default  | Purpose                                |
| ------------ | --------------- | -------- | -------------------------------------- |
| `dim`        | `int`           | Required | Input/output dimension                 |
| `hidden_dim` | `Optional[int]` | None     | Hidden layer dimension (4×dim if None) |
| `dropout`    | `float`         | 0.0      | Dropout rate                           |

#### Instance Variables

| Variable          | Type         | Shape              | Purpose                  |
| ----------------- | ------------ | ------------------ | ------------------------ |
| `self.fc1`        | `nn.Linear`  | (dim → hidden_dim) | Expansion layer          |
| `self.fc2`        | `nn.Linear`  | (hidden_dim → dim) | Contraction layer        |
| `self.dropout`    | `nn.Dropout` | scalar             | Dropout module           |
| `self.activation` | `nn.GELU`    | scalar             | GELU activation function |

---

### Method: `forward`

```python
def forward(self, x: torch.Tensor) -> torch.Tensor
```

#### Purpose

Apply FFN transformation.

#### Parameters

| Parameter | Type           | Shape        | Purpose      |
| --------- | -------------- | ------------ | ------------ |
| `x`       | `torch.Tensor` | `(..., dim)` | Input tensor |

#### Return

| Type           | Shape        | Description        |
| -------------- | ------------ | ------------------ |
| `torch.Tensor` | `(..., dim)` | Transformed tensor |

#### Forward Pass Steps

1. **fc1(x)**: `(..., dim)` → `(..., hidden_dim)` using Linear layer
2. **activation()**: Apply GELU non-linearity
3. **dropout()**: Drop some activations (during training)
4. **fc2()**: `(..., hidden_dim)` → `(..., dim)` using Linear layer
5. **dropout()**: Drop some activations (during training)

---

## Class: `TransformerBlock` (nn.Module)

#### Purpose

Single transformer layer combining attention and FFN with layer norms and residuals.

#### What

The fundamental building block of a transformer model.

#### Why

- Combines attention (learns relationships) with FFN (non-linearity)
- Layer norms stabilize training
- Residual connections allow deep networks

#### How

```
Input x
  ↓
LayerNorm
  ↓
MultiHeadAttention (or PagedAttention)
  ↓
Add Residual: output = attention_output + input
  ↓
  ↓
LayerNorm
  ↓
FeedForwardNetwork
  ↓
Add Residual: output = ffn_output + previous_output
```

---

### Constructor: `__init__`

```python
def __init__(
    self,
    dim: int,
    num_heads: int,
    ffn_hidden_dim: Optional[int] = None,
    dropout: float = 0.0,
    use_paged_attention: bool = False,
)
```

#### Parameters

| Parameter             | Type            | Default  | Purpose                                                 |
| --------------------- | --------------- | -------- | ------------------------------------------------------- |
| `dim`                 | `int`           | Required | Hidden dimension                                        |
| `num_heads`           | `int`           | Required | Number of attention heads                               |
| `ffn_hidden_dim`      | `Optional[int]` | None     | FFN hidden dimension (4×dim if None)                    |
| `dropout`             | `float`         | 0.0      | Dropout rate                                            |
| `use_paged_attention` | `bool`          | False    | Use PagedAttention (True) or MultiHeadAttention (False) |

#### Instance Variables

| Variable     | Type                                     | Purpose                        |
| ------------ | ---------------------------------------- | ------------------------------ |
| `self.norm1` | `nn.LayerNorm`                           | Normalization before attention |
| `self.attn`  | `PagedAttention` or `MultiHeadAttention` | Attention module               |
| `self.norm2` | `nn.LayerNorm`                           | Normalization before FFN       |
| `self.ffn`   | `FeedForwardNetwork`                     | Feed-forward module            |

---

### Method: `forward`

```python
def forward(
    self,
    x: torch.Tensor,
    kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    attention_mask: Optional[torch.Tensor] = None,
    use_cache: bool = False,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]
```

#### Purpose

Apply one transformer block.

#### Parameters

| Parameter        | Type                     | Default  | Purpose                               |
| ---------------- | ------------------------ | -------- | ------------------------------------- |
| `x`              | `torch.Tensor`           | Required | Input, shape: `(batch, seq_len, dim)` |
| `kv_cache`       | `Optional[Tuple]`        | None     | KV cache from previous step           |
| `attention_mask` | `Optional[torch.Tensor]` | None     | Attention mask                        |
| `use_cache`      | `bool`                   | False    | Whether to return updated cache       |

#### Return

| Type       | Shape             | Description                        |
| ---------- | ----------------- | ---------------------------------- | ------------------ |
| `output`   | `torch.Tensor`    | `(batch, seq_len, dim)`            | Transformed tensor |
| `kv_cache` | `Optional[Tuple]` | Cache if use_cache=True, else None | Updated KV cache   |

#### Forward Pass Steps

```
1. normed = LayerNorm(x)
   Shape: (batch, seq_len, dim)

2. attn_out, new_cache = Attention(normed, kv_cache, mask, use_cache)
   Shape: (batch, seq_len, dim)

3. x = x + attn_out  (residual connection)
   Shape: (batch, seq_len, dim)

4. normed = LayerNorm(x)
   Shape: (batch, seq_len, dim)

5. ffn_out = FFN(normed)
   Shape: (batch, seq_len, dim)

6. x = x + ffn_out  (residual connection)
   Shape: (batch, seq_len, dim)

7. Return (x, new_cache)
```

---

## Class: `GPTModel` (nn.Module)

#### Purpose

Complete GPT-style transformer model for text generation.

#### What

A sequence of embedding, transformer blocks, and output projection.

#### Why

End-to-end model for language modeling and text generation.

#### How

```
Token IDs
  ↓
Token Embedding
  ↓
Position Embedding
  ↓
Dropout
  ↓
Repeat num_layers times:
  └─ TransformerBlock
  ↓
LayerNorm
  ↓
LM Head (Linear to vocab_size)
  ↓
Logits
```

---

### Constructor: `__init__`

```python
def __init__(
    self,
    vocab_size: int,
    max_seq_len: int = 2048,
    dim: int = 128,
    num_heads: int = 8,
    num_layers: int = 2,
    ffn_hidden_dim: Optional[int] = None,
    dropout: float = 0.0,
    use_paged_attention: bool = False,
)
```

#### Parameters

| Parameter             | Type            | Default  | Purpose                        | Typical Values |
| --------------------- | --------------- | -------- | ------------------------------ | -------------- |
| `vocab_size`          | `int`           | Required | Vocabulary size                | 50257 (GPT-2)  |
| `max_seq_len`         | `int`           | 2048     | Maximum sequence length        | 512-4096       |
| `dim`                 | `int`           | 128      | Embedding/hidden dimension     | 512-4096       |
| `num_heads`           | `int`           | 8        | Number of attention heads      | 8-16           |
| `num_layers`          | `int`           | 2        | Number of transformer blocks   | 12-96          |
| `ffn_hidden_dim`      | `Optional[int]` | None     | FFN hidden dim (4×dim if None) | 512-16384      |
| `dropout`             | `float`         | 0.0      | Dropout rate                   | 0.0-0.1        |
| `use_paged_attention` | `bool`          | False    | Use PagedAttention             | True/False     |

#### Instance Variables

| Variable               | Type                              | Purpose                      |
| ---------------------- | --------------------------------- | ---------------------------- |
| `self.vocab_size`      | `int`                             | Vocabulary size              |
| `self.max_seq_len`     | `int`                             | Maximum sequence length      |
| `self.dim`             | `int`                             | Hidden dimension             |
| `self.num_heads`       | `int`                             | Number of attention heads    |
| `self.num_layers`      | `int`                             | Number of transformer layers |
| `self.token_embedding` | `nn.Embedding`                    | Maps token IDs to embeddings |
| `self.pos_embedding`   | `nn.Embedding`                    | Maps positions to embeddings |
| `self.blocks`          | `nn.ModuleList[TransformerBlock]` | List of transformer blocks   |
| `self.norm`            | `nn.LayerNorm`                    | Final normalization          |
| `self.lm_head`         | `nn.Linear`                       | Maps embeddings to logits    |
| `self.dropout`         | `nn.Dropout`                      | Dropout module               |

#### Parameter Count Example

```
Config: vocab=50257, dim=768, heads=12, layers=12

token_embed: 50257 × 768 = 38.6M
pos_embed: 2048 × 768 = 1.6M
attention (per layer): 3 × (768×768) + 768×768 = 2.4M
ffn (per layer): 768×3072 + 3072×768 = 4.7M
Total per layer: 2.4M + 4.7M = 7.1M
All 12 layers: 7.1M × 12 = 85.2M
Output: (tied with embed) 0
TOTAL: 38.6M + 1.6M + 85.2M = 125M parameters
```

---

### Method: `forward`

```python
def forward(
    self,
    input_ids: torch.Tensor,
    kv_caches: Optional[list] = None,
    attention_mask: Optional[torch.Tensor] = None,
    use_cache: bool = False,
) -> Tuple[torch.Tensor, Optional[list]]
```

#### Purpose

Forward pass through the entire model.

#### Parameters

| Parameter        | Type                     | Default  | Purpose                       | Shape                   |
| ---------------- | ------------------------ | -------- | ----------------------------- | ----------------------- |
| `input_ids`      | `torch.Tensor`           | Required | Token IDs                     | `(batch_size, seq_len)` |
| `kv_caches`      | `Optional[list]`         | None     | List of caches, one per layer | Length = num_layers     |
| `attention_mask` | `Optional[torch.Tensor]` | None     | Attention mask                | `(batch, seq_len)`      |
| `use_cache`      | `bool`                   | False    | Return KV caches              | Boolean                 |

#### Return

| Type        | Shape            | Description                         |
| ----------- | ---------------- | ----------------------------------- | -------------------------- |
| `logits`    | `torch.Tensor`   | `(batch_size, seq_len, vocab_size)` | Output logits              |
| `kv_caches` | `Optional[list]` | List of updated caches              | Returned if use_cache=True |

#### Forward Pass Steps

```
1. x = token_embedding(input_ids)
   (batch, seq_len, dim)

2. positions = arange(seq_len)
   (seq_len,)

3. x = x + position_embedding(positions)
   Add position information

4. x = dropout(x)
   (batch, seq_len, dim)

5. For each block in blocks:
     x, new_cache = block(x, kv_cache, attention_mask, use_cache)
     Store new_cache

6. x = layer_norm(x)
   Final normalization

7. logits = lm_head(x)
   (batch, seq_len, vocab_size)

8. Return (logits, new_kv_caches)
```

---

### Method: `generate`

```python
def generate(
    self,
    input_ids: torch.Tensor,
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
) -> torch.Tensor
```

#### Purpose

Autoregressive token generation with sampling.

#### What

Generate new tokens one at a time, building on the model's previous outputs.

#### Why

Used for inference/serving to create new text.

#### How

```
1. Forward pass on initial prompt (caches K-V)
2. Sample next token from output logits
3. Append to sequence
4. Forward pass for just new token (using KV cache)
5. Repeat until max_tokens reached
```

#### Parameters

| Parameter        | Type              | Default  | Purpose                               | Value Range                        |
| ---------------- | ----------------- | -------- | ------------------------------------- | ---------------------------------- |
| `input_ids`      | `torch.Tensor`    | Required | Prompt token IDs                      | Shape: `(batch, seq_len)`          |
| `max_new_tokens` | `int`             | 50       | Maximum tokens to generate            | 1-512 typically                    |
| `temperature`    | `float`           | 1.0      | Sampling temperature                  | 0.1-2.0 (lower=more deterministic) |
| `top_k`          | `Optional[int]`   | None     | Top-K sampling (keep top k logits)    | 1-vocab_size                       |
| `top_p`          | `Optional[float]` | None     | Top-P / nucleus sampling (cumsum > p) | 0.0-1.0                            |

#### Return

| Type           | Shape                                    | Description         |
| -------------- | ---------------------------------------- | ------------------- |
| `torch.Tensor` | `(batch_size, seq_len + max_new_tokens)` | Generated token IDs |

#### Sampling Details

**Temperature**:

- Logits / temperature before softmax
- temp=0.1: sharp (nearly deterministic)
- temp=1.0: standard softmax
- temp=2.0: smooth (more random)

**Top-K**:

- Keep only top K highest-probability tokens
- Set others to -inf
- Prevents nonsensical tokens

**Top-P**:

- Keep tokens whose cumulative probability ≤ P
- Adaptive (keeps fewer tokens if high probability ones exist)
- Better than top-K in many cases

#### Example

```python
model = GPTModel(vocab_size=50257, dim=768, num_layers=12)

prompt = torch.tensor([[1, 2, 3, 4, 5]])  # 5 tokens

# Generate 20 new tokens
output = model.generate(
    prompt,
    max_new_tokens=20,
    temperature=0.8,
    top_k=40,
    top_p=0.9
)

print(output.shape)  # (1, 25)  [5 prompt + 20 generated]
```

---

## Embedding Tying

```python
self.lm_head.weight = self.token_embedding.weight
```

**What**: The output projection uses the same weights as input embedding.

**Why**:

- Reduces parameters by ~38M in typical models
- Linguistic principle: same concepts should have similar representations
- Improves training efficiency

**How**: Share the Parameter object between embedding and output projection.

---

## Key Concepts

### 1. Residual Connections

```
output = layer(input) + input
```

- Helps gradients flow in backprop
- Allows deeper networks
- Identity function as default

### 2. Layer Normalization

- Normalizes activations to mean 0, std 1
- Applied before each sub-layer (pre-norm)
- Stabilizes training
- Formula: `(x - mean(x)) / sqrt(var(x) + eps)`

### 3. Autoregressive Generation

- Generate one token at a time
- Each output becomes next input
- Use KV-cache to avoid recomputing attention

### 4. Sampling Strategies

- **Greedy**: argmax (most likely token)
- **Random**: sample from distribution
- **Top-K**: sample from top K tokens
- **Top-P**: sample from tokens summing to probability P

---

## Memory Footprint

For GPT-2 (117M params):

- Model weights: 117M × 4 bytes = 468 MB
- Activations (forward): ~200 MB
- Gradients (backward): 468 MB
- Optimizer state (Adam): 936 MB
- **Total for training**: ~2 GB

For inference (no gradients):

- Model weights: 468 MB
- Activations + KV cache: ~300 MB with 1024-token context
- **Total for inference**: ~800 MB

---

## Inference Speed

Typical numbers for 2B model on CPU:

- Prompt processing (1000 tokens): 2-5 seconds
- Token generation: 0.1-0.2 seconds per token
- Speed improvement with KV-cache: 10-100× faster generation

With GPU (A100):

- Prompt processing: 50-100 tokens/second
- Token generation: 10-50 tokens/second
