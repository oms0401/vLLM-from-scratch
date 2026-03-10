# model/kv_cache.py - Key-Value Cache Implementation

## File Purpose

Implements efficient KV-cache storage for reducing computation during sequence generation.

## What Does This File Do?

- **KVCache**: Simple single-sequence KV-cache
- **MultiSeqKVCache**: Multi-sequence KV-cache for batch inference

## Why KV-Cache?

In autoregressive generation, each step recomputes attention over all previous tokens. This is wasteful:

- Step 1: compute attention for 1 token
- Step 2: recompute attention for 1 token PLUS previous token
- Step 3: recompute attention for 1 token PLUS previous 2 tokens
- ...
- Step N: recompute attention for 1 token PLUS previous N-1 tokens

**Solution**: Cache the K and V matrices from previous steps. Only compute new token's attention against cached K,V.

## How It Works

```
Autoregressive Generation WITHOUT KV-Cache:
Prompt: [tok1, tok2, tok3]     → Process all, get output positions
Step 1: [tok1, tok2, tok3, gen1] → RECOMPUTE all, then get gen2
Step 2: [tok1, tok2, tok3, gen1, gen2] → RECOMPUTE all, then get gen3

Autoregressive Generation WITH KV-Cache:
Prompt: [tok1, tok2, tok3] → Process all, CACHE k,v for positions 1-3
Step 1: [gen1] + cached(1-3) → Only process gen1 against cached
Step 2: [gen2] + cached(1-4) → Only process gen2 against cached + gen1
```

---

## Class: `KVCache`

#### Purpose

Stores and manages key-value pairs for a single sequence during generation.

#### What

A container for cached attention keys and values.

#### Why

- Avoids redundant attention computation
- Speeds up generation from O(n²) to O(n)
- Essential for efficient LLM inference

#### How

- Pre-allocates tensors of max size
- Tracks current fill position
- Updates by appending new K,V pairs
- Slices to get accumulated cache

---

### Constructor: `__init__`

```python
def __init__(
    self,
    max_seq_len: int,
    num_heads: int,
    head_dim: int,
    batch_size: int = 1,
    device: torch.device = torch.device("cpu"),
)
```

#### Parameters

| Parameter     | Type           | Default  | Purpose                   | Constraints                                 |
| ------------- | -------------- | -------- | ------------------------- | ------------------------------------------- |
| `max_seq_len` | `int`          | Required | Maximum sequence length   | > 0, typically 512-4096                     |
| `num_heads`   | `int`          | Required | Number of attention heads | > 0, must match attention module            |
| `head_dim`    | `int`          | Required | Dimension per head        | > 0, typically model_dim / num_heads        |
| `batch_size`  | `int`          | 1        | Batch size                | > 0                                         |
| `device`      | `torch.device` | cpu      | Device (CPU/GPU)          | torch.device("cpu") or torch.device("cuda") |

#### Instance Variables

| Variable           | Type           | Shape                                            | Purpose                                   |
| ------------------ | -------------- | ------------------------------------------------ | ----------------------------------------- |
| `self.max_seq_len` | `int`          | scalar                                           | Maximum sequence length                   |
| `self.num_heads`   | `int`          | scalar                                           | Number of attention heads                 |
| `self.head_dim`    | `int`          | scalar                                           | Dimension per head                        |
| `self.batch_size`  | `int`          | scalar                                           | Batch size                                |
| `self.device`      | `torch.device` | scalar                                           | Device location                           |
| `self.cur_len`     | `int`          | scalar                                           | Current cache fill position (starts at 0) |
| `self.k_cache`     | `torch.Tensor` | `(batch_size, num_heads, max_seq_len, head_dim)` | Keys tensor, dtype=float32                |
| `self.v_cache`     | `torch.Tensor` | `(batch_size, num_heads, max_seq_len, head_dim)` | Values tensor, dtype=float32              |

#### Memory Allocation

```
Total Memory = 2 × (batch_size × num_heads × max_seq_len × head_dim × 4 bytes)
Example: batch=1, heads=8, max_len=1024, head_dim=64
= 2 × (1 × 8 × 1024 × 64 × 4)
= 2 × 2MB
= 4MB per sequence
```

---

### Method: `update`

```python
def update(
    self,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
) -> None
```

#### Purpose

Add new key-value pairs to the cache.

#### What

Appends new K,V vectors to the existing cache.

#### Why

After computing attention for a new token, we store its K,V for future reuse.

#### How

1. Extract sequence length from new_k tensor
2. Write to cache at position [cur_len : cur_len+seq_len]
3. Increment cur_len

#### Parameters

| Parameter | Type           | Shape                                        | Purpose           |
| --------- | -------------- | -------------------------------------------- | ----------------- |
| `new_k`   | `torch.Tensor` | `(batch_size, num_heads, seq_len, head_dim)` | New keys to add   |
| `new_v`   | `torch.Tensor` | `(batch_size, num_heads, seq_len, head_dim)` | New values to add |

#### Return

`None` (modifies cache in-place)

#### Side Effects

- Increments `self.cur_len` by seq_len
- Modifies `self.k_cache` and `self.v_cache`

#### Example

```python
cache = KVCache(max_seq_len=128, num_heads=8, head_dim=64)

# Prompt has 10 tokens
k_prompt = torch.randn(1, 8, 10, 64)
v_prompt = torch.randn(1, 8, 10, 64)
cache.update(k_prompt, v_prompt)
# cache.cur_len = 10

# Generate token 1
k_token1 = torch.randn(1, 8, 1, 64)
v_token1 = torch.randn(1, 8, 1, 64)
cache.update(k_token1, v_token1)
# cache.cur_len = 11
```

---

### Method: `get`

```python
def get(self) -> Tuple[torch.Tensor, torch.Tensor]
```

#### Purpose

Retrieve the accumulated cache up to current position.

#### What

Returns sliced K and V tensors from start to current position.

#### Why

Needed by attention layers to get the full history for computing attention scores.

#### How

Slices both caches up to `self.cur_len`:

- Returns `k_cache[:, :, :cur_len]`
- Returns `v_cache[:, :, :cur_len]`

#### Return

| Return    | Type           | Shape                                        | Description        |
| --------- | -------------- | -------------------------------------------- | ------------------ |
| `k_cache` | `torch.Tensor` | `(batch_size, num_heads, cur_len, head_dim)` | Accumulated keys   |
| `v_cache` | `torch.Tensor` | `(batch_size, num_heads, cur_len, head_dim)` | Accumulated values |

#### Example

```python
cache = KVCache(max_seq_len=128, num_heads=8, head_dim=64)

# Add 5 tokens
k = torch.randn(1, 8, 5, 64)
v = torch.randn(1, 8, 5, 64)
cache.update(k, v)

# Get cache
k_get, v_get = cache.get()
print(k_get.shape)  # (1, 8, 5, 64)
```

---

### Method: `reset`

```python
def reset(self) -> None
```

#### Purpose

Clear cache for a new sequence.

#### What

Resets fill position to 0.

#### Why

Starting a new generation sequence requires empty cache.

#### How

Sets `self.cur_len = 0`.

#### Parameters

None

#### Return

None (modifies cache in-place)

---

### Method: `get_seq_length`

```python
def get_seq_length(self) -> int
```

#### Purpose

Get current number of tokens in cache.

#### Return

| Type  | Description                                         |
| ----- | --------------------------------------------------- |
| `int` | Current position in cache (number of tokens stored) |

#### Example

```python
cache = KVCache(max_seq_len=128, num_heads=8, head_dim=64)
print(cache.get_seq_length())  # 0 (empty)

k = torch.randn(1, 8, 5, 64)
v = torch.randn(1, 8, 5, 64)
cache.update(k, v)
print(cache.get_seq_length())  # 5
```

---

## Class: `MultiSeqKVCache`

#### Purpose

Manages KV-caches for multiple sequences in a batch.

#### What

A shared KV-cache system for handling multiple sequences with different lengths.

#### Why

- Batch inference processes multiple sequences simultaneously
- Each sequence has different length and fill position
- Avoids maintaining separate cache objects for each sequence

#### How

- Single large K,V buffer shared across all sequences
- Maintains per-sequence length tracking
- Tracks which sequence occupies which batch index

---

### Constructor: `__init__`

```python
def __init__(
    self,
    max_seq_len: int,
    num_heads: int,
    head_dim: int,
    max_batch_size: int = 32,
    device: torch.device = torch.device("cpu"),
)
```

#### Parameters

| Parameter        | Type           | Default  | Purpose                   |
| ---------------- | -------------- | -------- | ------------------------- |
| `max_seq_len`    | `int`          | Required | Maximum sequence length   |
| `num_heads`      | `int`          | Required | Number of attention heads |
| `head_dim`       | `int`          | Required | Dimension per head        |
| `max_batch_size` | `int`          | 32       | Maximum batch size        |
| `device`         | `torch.device` | cpu      | CPU/GPU device            |

#### Instance Variables

| Variable              | Type             | Purpose                                                     |
| --------------------- | ---------------- | ----------------------------------------------------------- |
| `self.max_seq_len`    | `int`            | Maximum sequence length                                     |
| `self.num_heads`      | `int`            | Number of attention heads                                   |
| `self.head_dim`       | `int`            | Dimension per head                                          |
| `self.max_batch_size` | `int`            | Maximum batch size                                          |
| `self.device`         | `torch.device`   | Device location                                             |
| `self.k_cache`        | `torch.Tensor`   | Shape: `(max_batch_size, num_heads, max_seq_len, head_dim)` |
| `self.v_cache`        | `torch.Tensor`   | Shape: `(max_batch_size, num_heads, max_seq_len, head_dim)` |
| `self.seq_lengths`    | `dict[int, int]` | Maps seq_id → current length                                |

---

### Method: `allocate`

```python
def allocate(self, seq_id: int) -> None
```

#### Purpose

Allocate cache slot for a new sequence.

#### Parameters

| Parameter | Type  | Purpose                    |
| --------- | ----- | -------------------------- |
| `seq_id`  | `int` | Unique sequence identifier |

#### Return

None

#### Side Effects

- Adds entry to `seq_lengths` with value 0

---

### Method: `free`

```python
def free(self, seq_id: int) -> None
```

#### Purpose

Free cache slot for a finished sequence.

#### Parameters

| Parameter | Type  | Purpose             |
| --------- | ----- | ------------------- |
| `seq_id`  | `int` | Sequence ID to free |

#### Return

None

#### Side Effects

- Removes entry from `seq_lengths`

---

### Method: `update`

```python
def update(
    self,
    seq_id: int,
    batch_idx: int,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
) -> None
```

#### Purpose

Update cache for a specific sequence in batch.

#### Parameters

| Parameter   | Type           | Purpose                                                   |
| ----------- | -------------- | --------------------------------------------------------- |
| `seq_id`    | `int`          | Sequence ID                                               |
| `batch_idx` | `int`          | Index in batch (0 to batch_size-1)                        |
| `new_k`     | `torch.Tensor` | Keys to add, shape: `(1, num_heads, seq_len, head_dim)`   |
| `new_v`     | `torch.Tensor` | Values to add, shape: `(1, num_heads, seq_len, head_dim)` |

#### Return

None

#### Side Effects

- Updates `self.k_cache[batch_idx]` and `self.v_cache[batch_idx]`
- Updates `self.seq_lengths[seq_id]`

---

### Method: `get`

```python
def get(self, seq_id: int, batch_idx: int) -> Tuple[torch.Tensor, torch.Tensor]
```

#### Purpose

Get cache for a specific sequence.

#### Parameters

| Parameter   | Type  | Purpose        |
| ----------- | ----- | -------------- |
| `seq_id`    | `int` | Sequence ID    |
| `batch_idx` | `int` | Index in batch |

#### Return

| Type      | Shape          | Description                         |
| --------- | -------------- | ----------------------------------- | ----------------------------- |
| `k_cache` | `torch.Tensor` | `(1, num_heads, cur_len, head_dim)` | Keys up to current position   |
| `v_cache` | `torch.Tensor` | `(1, num_heads, cur_len, head_dim)` | Values up to current position |

---

### Method: `reset`

```python
def reset(self, seq_id: int) -> None
```

#### Purpose

Reset length for a sequence (clear its cache).

#### Parameters

| Parameter | Type  | Purpose              |
| --------- | ----- | -------------------- |
| `seq_id`  | `int` | Sequence ID to reset |

#### Side Effects

- Sets `seq_lengths[seq_id] = 0`

---

## Design Patterns

### 1. Pre-allocation

**What**: Allocate max-size tensors upfront
**Why**: Avoids dynamic memory allocation during generation
**Tradeoff**: Uses more memory than needed (but still smaller than recomputing)

### 2. In-place Updates

**What**: Modify cache tensor directly without creating copies
**Why**: Faster and less memory pressure
**How**: `cache[:, pos:pos+len] = new_data`

### 3. Slicing for Access

**What**: Return views of cache rather than copies
**Why**: Avoids copying data
**How**: `cache[:, :, :cur_len]` returns view

---

## Memory Analysis

### Single-Sequence Cache

For a 7B parameter model typically:

- Embedding dim: 4096
- Heads: 32
- Head dim: 128
- Max length: 2048

Memory per token: `2 × heads × head_dim × 4 bytes = 2 × 32 × 128 × 4 = 32KB`
Memory for 2048 tokens: 32KB × 2048 = 64MB

### Batch Cache (32 sequences)

- Single cache: 64MB
- Batch (shared): 64MB (same! all sequences share budget)

### Generation Speedup

```
Prompt (2048 tokens):
- Time: O(2048²) attention ops
- KV-Cache built

Generation (100 tokens):
- Per token: O(2048) attention ops (vs O(total²) without cache)
- Speedup: 20× faster than without cache
```

---

## Usage Examples

### Example 1: Simple Generation

```python
cache = KVCache(max_seq_len=1024, num_heads=8, head_dim=64, batch_size=1)

# Process prompt
prompt_k = attention_module.compute_keys(prompt_tokens)
prompt_v = attention_module.compute_values(prompt_tokens)
cache.update(prompt_k, prompt_v)

# Generate token 1
k_gen, v_gen = attention_module.forward(gen_token_1)
cache.update(k_gen, v_gen)

# Future steps only need to compute against cache
for step in range(max_steps):
    cached_k, cached_v = cache.get()
    output = attention(gen_token, cached_k, cached_v)
    cache.update(output.k, output.v)
```

### Example 2: Batched Generation

```python
batch_cache = MultiSeqKVCache(
    max_seq_len=1024,
    num_heads=8,
    head_dim=64,
    max_batch_size=4
)

# Add 3 sequences
for seq_id in range(3):
    batch_cache.allocate(seq_id)

# Process batch (different lengths)
for batch_idx, (seq_id, tokens) in enumerate(batch_data):
    k = compute_k(tokens)
    v = compute_v(tokens)
    batch_cache.update(seq_id, batch_idx, k, v)

# Generate
k, v = batch_cache.get(seq_id=0, batch_idx=0)
output = attention(new_token, k, v)
```
