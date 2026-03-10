# model/attention.py - Multi-Head Attention Implementation

## File Purpose

Implements attention mechanisms for the transformer model with support for KV-cache and PagedAttention.

## What Does This File Do?

- **MultiHeadAttention**: Standard transformer self-attention with optional KV-cache support
- **PagedAttention**: Attention variant compatible with block-based KV cache storage

## Why These Components?

Without attention, the model can't learn relationships between tokens. Multi-head attention splits the attention computation across multiple "heads" for better representation learning.

## How It Works

```
Input (x) → Q, K, V Projections → Reshape to Heads →
Compute Attention Scores → Apply Mask → Softmax → Apply to Values →
Reshape & Output Projection → Output
```

---

## Classes

### `MultiHeadAttention` (nn.Module)

#### Purpose

Standard multi-head self-attention mechanism used in transformers.

#### What

A neural attention layer that learns relationships between token positions.

#### Why

- Allows the model to focus on different parts of input
- "Heads" allow learning different types of relationships in parallel
- KV-cache support makes autoregressive generation efficient

#### How

1. Projects input to Query, Key, Value tensors
2. Splits into multiple heads
3. Computes similarity scores between queries and keys
4. Applies softmax to get attention weights
5. Weights the values
6. Concatenates heads and projects output

---

### Constructor: `__init__`

```python
def __init__(self, dim: int, num_heads: int, dropout: float = 0.0)
```

#### Parameters

| Parameter   | Type    | Purpose                      | Value Range                      | Default  |
| ----------- | ------- | ---------------------------- | -------------------------------- | -------- |
| `dim`       | `int`   | Total embedding dimension    | Must be divisible by `num_heads` | Required |
| `num_heads` | `int`   | Number of attention heads    | 1 to dim/64 typically            | Required |
| `dropout`   | `float` | Dropout rate after attention | 0.0 to 1.0                       | 0.0      |

#### Instance Variables Set

| Variable         | Type         | Purpose                             | Computed As           |
| ---------------- | ------------ | ----------------------------------- | --------------------- |
| `self.dim`       | `int`        | Stores embedding dimension          | parameter `dim`       |
| `self.num_heads` | `int`        | Stores number of heads              | parameter `num_heads` |
| `self.head_dim`  | `int`        | Dimension per head                  | `dim // num_heads`    |
| `self.scale`     | `float`      | Scaling factor for attention scores | `head_dim ** -0.5`    |
| `self.q_proj`    | `nn.Linear`  | Query projection layer              | Linear(dim → dim)     |
| `self.k_proj`    | `nn.Linear`  | Key projection layer                | Linear(dim → dim)     |
| `self.v_proj`    | `nn.Linear`  | Value projection layer              | Linear(dim → dim)     |
| `self.out_proj`  | `nn.Linear`  | Output projection layer             | Linear(dim → dim)     |
| `self.dropout`   | `nn.Dropout` | Dropout layer                       | Dropout(dropout)      |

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

#### What

Computes attention-based transformation of input tokens.

#### Why

Forward pass is required to compute how much each token should attend to others.

#### How

1. Project input x to Q, K, V
2. Reshape into heads: `(batch, seq, dim)` → `(batch, heads, seq, head_dim)`
3. If kv_cache provided, concatenate with cached K and V
4. Compute attention scores: `Q @ K^T / sqrt(head_dim)`
5. Apply mask (if provided)
6. Apply softmax to get attention weights
7. Apply dropout
8. Multiply weights with values: `weights @ V`
9. Reshape back to original: `(batch, heads, seq, head_dim)` → `(batch, seq, dim)`
10. Apply output projection

#### Parameters

| Parameter        | Type                              | Default  | Purpose                                    | Value Interpretation                                                                  |
| ---------------- | --------------------------------- | -------- | ------------------------------------------ | ------------------------------------------------------------------------------------- |
| `x`              | `torch.Tensor`                    | Required | Input embeddings                           | Shape: `(batch_size, seq_len, dim)`                                                   |
| `kv_cache`       | `Optional[Tuple[Tensor, Tensor]]` | None     | Cached keys and values from previous steps | Tuple of (k_cache, v_cache) shapes: `(batch, heads, cache_len, head_dim)`             |
| `attention_mask` | `Optional[torch.Tensor]`          | None     | Mask to ignore certain positions           | Shape: `(batch, seq_len)` or `(batch, seq_len, seq_len)` where 0 = ignore, 1 = attend |
| `use_cache`      | `bool`                            | False    | Whether to return updated KV cache         | If True, returns new cache for next step                                              |

#### Data Types

| Name           | Type           | Shape                                     | Description                                     |
| -------------- | -------------- | ----------------------------------------- | ----------------------------------------------- |
| `batch_size`   | `int`          | scalar                                    | Number of sequences in batch                    |
| `seq_len`      | `int`          | scalar                                    | Current sequence length                         |
| `q`            | `torch.Tensor` | `(batch, heads, seq_len, head_dim)`       | Query tensor                                    |
| `k`            | `torch.Tensor` | `(batch, heads, seq_len_total, head_dim)` | Key tensor (includes cache if provided)         |
| `v`            | `torch.Tensor` | `(batch, heads, seq_len_total, head_dim)` | Value tensor (includes cache if provided)       |
| `scores`       | `torch.Tensor` | `(batch, heads, seq_len, seq_len_total)`  | Attention scores before softmax                 |
| `attn_weights` | `torch.Tensor` | `(batch, heads, seq_len, seq_len_total)`  | Attention weights after softmax (probabilities) |
| `output`       | `torch.Tensor` | `(batch, seq_len, dim)`                   | Final attention output                          |

#### Return Value

```python
Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]
```

| Return     | Type                              | Shape                                 | Description                                          |
| ---------- | --------------------------------- | ------------------------------------- | ---------------------------------------------------- |
| `output`   | `torch.Tensor`                    | `(batch_size, seq_len, dim)`          | Attention-transformed embeddings                     |
| `kv_cache` | `Optional[Tuple[Tensor, Tensor]]` | `(batch, heads, total_len, head_dim)` | Updated K and V cache if `use_cache=True`, else None |

---

### Information Flow Diagram

```
Input x: (batch_size, seq_len, dim)
    ↓
Q = q_proj(x): (batch_size, seq_len, dim)
K = k_proj(x): (batch_size, seq_len, dim)
V = v_proj(x): (batch_size, seq_len, dim)
    ↓
Reshape to heads: (batch_size, num_heads, seq_len, head_dim)
    ↓
Concatenate with kv_cache if provided
    ↓
scores = Q @ K^T / sqrt(head_dim): (batch, heads, seq_len, total_len)
    ↓
Apply mask, then softmax → attn_weights
    ↓
output = attn_weights @ V: (batch, heads, seq_len, head_dim)
    ↓
Reshape back: (batch_size, seq_len, dim)
    ↓
output_proj(output): (batch_size, seq_len, dim) ← Final output
    ↓
Return (output, new_kv_cache if use_cache else None)
```

---

## Class: `PagedAttention` (nn.Module)

#### Purpose

Multi-head attention optimized for PagedAttention memory layout where KV cache is stored in fixed-size blocks.

#### What

A variant of attention that's compatible with block-based memory allocation.

#### Why

- Standard attention assumes contiguous KV cache
- PagedAttention works with fragmented block storage (like virtual memory)
- Allows efficient memory reuse across sequences

#### How

- Inherits logic from MultiHeadAttention
- Block table mapping handled at engine level
- Forward pass largely identical but designed for block-based storage

---

### Constructor: `__init__`

```python
def __init__(self, dim: int, num_heads: int, dropout: float = 0.0)
```

Same as MultiHeadAttention.

---

### Method: `forward_with_paged_kv`

```python
def forward_with_paged_kv(
    self,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_table: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor
```

#### Purpose

Compute attention using paged/block-based KV cache.

#### Parameters

| Parameter        | Type                     | Purpose                                                          |
| ---------------- | ------------------------ | ---------------------------------------------------------------- |
| `q`              | `torch.Tensor`           | Queries - shape `(batch, num_heads, seq_len_q, head_dim)`        |
| `k`              | `torch.Tensor`           | Keys - shape `(batch, num_heads, seq_len_k, head_dim)`           |
| `v`              | `torch.Tensor`           | Values - shape `(batch, num_heads, seq_len_v, head_dim)`         |
| `block_table`    | `Optional[torch.Tensor]` | Maps logical blocks to physical blocks (handled at engine level) |
| `attention_mask` | `Optional[torch.Tensor]` | Mask for positions to ignore                                     |

#### Return

| Type           | Shape                                     | Description      |
| -------------- | ----------------------------------------- | ---------------- |
| `torch.Tensor` | `(batch, num_heads, seq_len_q, head_dim)` | Attention output |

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

Same interface as MultiHeadAttention.forward().

---

## Design Patterns & Key Concepts

### 1. KV-Cache Support

**What**: Storing keys and values from previous tokens
**Why**: Avoid recomputing attention for past tokens during autoregressive generation
**How**:

- In prompt phase: compute full attention
- In generation phase: reuse cached K,V, only compute new token's attention

### 2. Attention Scaling

**Formula**: `scores = (Q @ K^T) / sqrt(head_dim)`
**Why**: Prevents attention softmax from collapsing to one token
**Value**: `1 / sqrt(head_dim)` ensures variance stays reasonable

### 3. Multi-Head Attention

**Why**: Better learns diverse relationships

- Head 0: might learn grammar relationships
- Head 1: might learn semantic relationships
- etc.

### 4. Causal Masking (Optional)

**What**: Preventing tokens from attending to future tokens
**When**: Used in autoregressive generation
**How**: Set future positions to `-inf` before softmax

---

## Examples

### Example 1: Prompt Processing (No Cache)

```python
model = MultiHeadAttention(dim=256, num_heads=8)

# Process initial prompt
prompt_tokens = torch.randn(2, 10, 256)  # batch=2, len=10, dim=256
output, kv_cache = model(prompt_tokens, use_cache=True)

# output shape: (2, 10, 256)
# kv_cache: (k_cache, v_cache) with shapes (2, 8, 10, 32)
```

### Example 2: Token Generation (With Cache)

```python
# Next token (reuse cache from prompt)
new_token = torch.randn(2, 1, 256)  # batch=2, len=1, dim=256
output, updated_cache = model(new_token, kv_cache=kv_cache, use_cache=True)

# output shape: (2, 1, 256) - only for new token
# updated_cache includes 11 tokens total
```

---

## Memory Considerations

### Prompt Phase

- Attention matrix: `O(seq_len²)` memory
- KV cache: `O(num_heads * seq_len * head_dim)` = O(dim \* seq_len)

### Generation Phase

- Attention matrix: `O(1)` for single token vs all cached
- KV cache: grows by head_dim per token

### Example: 2K context, dim=1024, heads=16, batch=32

- Prompt (all tokens to all): 2000 × 2000 × 32 tokens = 128M ops
- Generation (1 token to 2000): 1 × 2000 × 32 tokens = 64K ops (2000× faster)
