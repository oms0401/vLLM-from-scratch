# engine/block_manager.py - PagedAttention Block Manager

## File Purpose

Manages KV cache memory using fixed-size blocks (inspired by OS virtual memory paging).

## What Does This File Do?

- **BlockManager**: Allocates and manages fixed-size KV blocks for multiple sequences
- **BlockTableEntry** (Dataclass): Tracks block allocation for a sequence

## Why Block Manager?

Without it, KV-cache memory fragments:

- Sequence 1 finishes but leaves gap in memory
- Sequence 2 needs 500 tokens but gap is only 400
- Memory wasted

vLLM solution: Allocate fixed-size blocks (16 tokens each) like virtual memory pages in OS.

## How It Works

```
OS Virtual Memory                PagedAttention
─────────────────────────────────────────────────
Physical Pages (4KB)        →    KV Blocks (16 tokens)
Page Table                   →    Block Table
Virtual Addresses            →    Logical Token Positions
Physical Addresses           →    Physical Block IDs

Memory Layout:
Sequence 1: tokens 0-31   → Block 0, Block 1
Sequence 2: tokens 0-47   → Block 3, Block 4, Block 5
Sequence 3: tokens 0-15   → Block 2

Free blocks: 6, 7, 8, ... 63
```

---

## Constants

### `BLOCK_SIZE`

```python
BLOCK_SIZE = 16  # Tokens per KV block
```

**What**: Number of tokens stored in each block.

**Why**:

- Small (16) avoids memory waste
- Large enough to amortize block management overhead
- Empirically good choice for GPUs

**Example**: Block with 16 tokens, 8 heads, head_dim=64

- Memory: 2 × (16 × 8 × 64 × 4 bytes) = 32 KB per block

---

## Dataclass: `BlockTableEntry`

```python
@dataclass
class BlockTableEntry:
    seq_id: int
    block_ids: List[int]
    num_filled_tokens: List[int]
```

**What**: Single entry in the block allocation table.

**Why**: Group related information about a sequence's blocks.

#### Fields

| Field               | Type        | Purpose                              | Example     |
| ------------------- | ----------- | ------------------------------------ | ----------- |
| `seq_id`            | `int`       | Sequence identifier                  | 42          |
| `block_ids`         | `List[int]` | Physical block IDs for this sequence | [0, 5, 10]  |
| `num_filled_tokens` | `List[int]` | Tokens filled in each block          | [16, 16, 8] |

#### Example

```python
entry = BlockTableEntry(
    seq_id=1,
    block_ids=[0, 3, 5],           # Use blocks 0, 3, 5
    num_filled_tokens=[16, 16, 9]  # Block 0 full, Block 1 full, Block 2 has 9
)
# Total tokens: 16 + 16 + 9 = 41
```

---

## Class: `BlockManager`

#### Purpose

Manages KV cache blocks for all sequences.

#### What

Central allocator/deallocator for KV blocks across the system.

#### Why

- Prevents fragmentation
- Tracks which sequences use which blocks
- Handles allocation/deallocation

#### How

```
Free blocks: [0, 1, 2, 3, ..., 255]   (256 free)
    ↓
Sequence 1 requests 50 tokens → needs 4 blocks
Allocate blocks [0, 1, 2, 3]
Free blocks: [4, 5, ..., 255]        (252 free)
    ↓
Sequence 2 requests 40 tokens → needs 3 blocks
Allocate blocks [4, 5, 6]
Free blocks: [7, 8, ..., 255]        (249 free)
    ↓
Sequence 1 finishes
Free blocks [0, 1, 2, 3] back to free pool
Free blocks: [0, 1, 2, 3, 7, 8, ..., 255]  (253 free)
```

---

### Constructor: `__init__`

```python
def __init__(
    self,
    num_blocks: int,
    block_size: int = BLOCK_SIZE,
    num_heads: int = 8,
    head_dim: int = 16,
    device: torch.device = torch.device("cpu"),
)
```

#### Parameters

| Parameter    | Type           | Default  | Purpose                            | Constraints              |
| ------------ | -------------- | -------- | ---------------------------------- | ------------------------ |
| `num_blocks` | `int`          | Required | Total number of blocks to allocate | > 0, typically 128-1024  |
| `block_size` | `int`          | 16       | Tokens per block                   | > 0, usually 16          |
| `num_heads`  | `int`          | 8        | Attention heads                    | Must match model         |
| `head_dim`   | `int`          | 16       | Dimension per head                 | Must match model         |
| `device`     | `torch.device` | cpu      | CPU/GPU device                     | torch.device("cpu/cuda") |

#### Instance Variables

| Variable                   | Type                   | Purpose                 | Initial Value                                        |
| -------------------------- | ---------------------- | ----------------------- | ---------------------------------------------------- |
| `self.num_blocks`          | `int`                  | Total blocks            | Copy of parameter                                    |
| `self.block_size`          | `int`                  | Tokens per block        | Copy of parameter                                    |
| `self.num_heads`           | `int`                  | Number of heads         | Copy of parameter                                    |
| `self.head_dim`            | `int`                  | Head dimension          | Copy of parameter                                    |
| `self.device`              | `torch.device`         | Device                  | Copy of parameter                                    |
| `self.free_blocks`         | `Set[int]`             | Free block IDs          | {0, 1, ..., num_blocks-1}                            |
| `self.allocated_blocks`    | `Dict[int, int]`       | block_id → seq_id       | Empty                                                |
| `self.block_table`         | `Dict[int, List[int]]` | seq_id → [block_ids]    | Empty                                                |
| `self.block_filled_tokens` | `Dict[int, int]`       | block_id → filled_count | Empty                                                |
| `self.k_cache`             | `torch.Tensor`         | Physical K storage      | Shape: (num_blocks, block_size, num_heads, head_dim) |
| `self.v_cache`             | `torch.Tensor`         | Physical V storage      | Shape: (num_blocks, block_size, num_heads, head_dim) |

#### Memory Allocation

```python
k_cache shape: (num_blocks, block_size, num_heads, head_dim)
Example: (256, 16, 8, 64)

Memory per cache: 256 × 16 × 8 × 64 × 4 bytes = 128 MB
Total (K + V): 256 MB

Can store: 256 blocks × 16 tokens = 4096 tokens maximum
```

---

### Method: `allocate_sequence`

```python
def allocate_sequence(self, seq_id: int, num_tokens: int) -> bool
```

#### Purpose

Allocate blocks for a new sequence.

#### What

Reserve blocks from the free pool for a sequence.

#### Why

Must reserve blocks before first forward pass.

#### How

1. Calculate blocks needed: `ceil(num_tokens / block_size)`
2. Check if enough free blocks exist
3. Pop blocks from free_blocks set
4. Record allocation in block_table

#### Parameters

| Parameter    | Type  | Purpose                      |
| ------------ | ----- | ---------------------------- |
| `seq_id`     | `int` | Unique sequence ID           |
| `num_tokens` | `int` | Number of tokens in sequence |

#### Return

| Type   | Description                                                |
| ------ | ---------------------------------------------------------- |
| `bool` | True if allocation succeeded, False if insufficient blocks |

#### Side Effects

On success:

- Removes blocks from `self.free_blocks`
- Adds entry to `self.allocated_blocks`
- Adds entry to `self.block_table[seq_id]`
- Initializes `self.block_filled_tokens` to 0 for each block

#### Example

```python
bm = BlockManager(num_blocks=256, block_size=16)

# Allocate 40 tokens for sequence 0
success = bm.allocate_sequence(seq_id=0, num_tokens=40)
# Needs ceil(40/16) = 3 blocks
# block_table[0] = [some_block_id_1, some_block_id_2, some_block_id_3]

print(f"Success: {success}")  # True
print(f"Remaining free blocks: {len(bm.free_blocks)}")  # 253
```

---

### Method: `extend_sequence`

```python
def extend_sequence(self, seq_id: int, num_new_tokens: int) -> bool
```

#### Purpose

Add capacity to an existing sequence.

#### What

Allocate additional blocks when sequence length grows.

#### Why

During generation, sequence grows token-by-token. May need new blocks.

#### How

1. Get current block count
2. Calculate new total capacity needed
3. Allocate additional blocks if needed

#### Parameters

| Parameter        | Type  | Purpose                          |
| ---------------- | ----- | -------------------------------- |
| `seq_id`         | `int` | Existing sequence ID             |
| `num_new_tokens` | `int` | Additional tokens to accommodate |

#### Return

| Type   | Description                                               |
| ------ | --------------------------------------------------------- |
| `bool` | True if extension succeeded, False if insufficient blocks |

---

### Method: `add_tokens_to_block`

```python
def add_tokens_to_block(
    self,
    seq_id: int,
    block_index: int,
    num_tokens: int,
) -> bool
```

#### Purpose

Record that tokens were added to a block.

#### What

Update fill count for a block.

#### Why

Track how full each block is (for debugging/stats).

#### Parameters

| Parameter     | Type  | Purpose                                            |
| ------------- | ----- | -------------------------------------------------- |
| `seq_id`      | `int` | Sequence ID                                        |
| `block_index` | `int` | Index in this sequence's block list (0, 1, 2, ...) |
| `num_tokens`  | `int` | Number of tokens added                             |

#### Return

`bool`: Success/failure

---

### Method: `free_sequence`

```python
def free_sequence(self, seq_id: int) -> bool
```

#### Purpose

Free all blocks allocated to a sequence.

#### What

Return blocks to free pool when sequence is done.

#### Why

Allow reuse for new sequences.

#### How

1. Get block_ids from block_table
2. Add each block back to free_blocks
3. Remove from allocated_blocks and block_table

#### Parameters

| Parameter | Type  | Purpose          |
| --------- | ----- | ---------------- |
| `seq_id`  | `int` | Sequence to free |

#### Return

`bool`: True if sequence existed and was freed

#### Side Effects

- Removes entry from `block_table`
- Removes entries from `allocated_blocks`
- Removes entries from `block_filled_tokens`
- Adds blocks back to `free_blocks`

#### Example

```python
# Sequence 0 finished
bm.free_sequence(seq_id=0)
# Blocks are now available for other sequences
```

---

### Method: `get_block_table`

```python
def get_block_table(self, seq_id: int) -> Optional[List[int]]
```

#### Purpose

Get block allocation for a sequence.

#### Return

| Type                  | Description                                  |
| --------------------- | -------------------------------------------- |
| `Optional[List[int]]` | Block IDs if sequence exists, None otherwise |

#### Example

```python
bm.allocate_sequence(0, 40)
blocks = bm.get_block_table(0)  # [2, 5, 7] (example)
print(f"Sequence 0 uses {len(blocks)} blocks")
```

---

### Method: `write_to_block`

```python
def write_to_block(
    self,
    seq_id: int,
    block_index: int,
    k_data: torch.Tensor,
    v_data: torch.Tensor,
    token_offset: int = 0,
) -> bool
```

#### Purpose

Write K-V data to physical cache.

#### What

Store computed K and V tensors in the block.

#### Why

Saves computed values for reuse in future steps.

#### How

1. Get physical block ID from block_table
2. Write to physical k_cache and v_cache at block_id

#### Parameters

| Parameter      | Type           | Shape                            | Purpose                            |
| -------------- | -------------- | -------------------------------- | ---------------------------------- |
| `seq_id`       | `int`          | scalar                           | Sequence ID                        |
| `block_index`  | `int`          | scalar                           | Index in block list (0, 1, 2, ...) |
| `k_data`       | `torch.Tensor` | `(num_heads, seq_len, head_dim)` | Keys to write                      |
| `v_data`       | `torch.Tensor` | `(num_heads, seq_len, head_dim)` | Values to write                    |
| `token_offset` | `int`          | scalar                           | Write offset in block (default 0)  |

#### Return

`bool`: Success/failure

---

### Method: `read_from_block`

```python
def read_from_block(
    self,
    seq_id: int,
    block_index: int,
    start_token: int = 0,
    end_token: Optional[int] = None,
) -> Optional[tuple]
```

#### Purpose

Read K-V data from physical cache.

#### Parameters

| Parameter     | Type            | Purpose                              |
| ------------- | --------------- | ------------------------------------ |
| `seq_id`      | `int`           | Sequence ID                          |
| `block_index` | `int`           | Block index in sequence              |
| `start_token` | `int`           | Start position in block              |
| `end_token`   | `Optional[int]` | End position (default: filled_count) |

#### Return

| Type              | Description                                   |
| ----------------- | --------------------------------------------- |
| `Optional[tuple]` | (k_data, v_data) tensors or None if not found |

---

### Method: `get_memory_usage`

```python
def get_memory_usage(self) -> Dict[str, int]
```

#### Purpose

Get memory statistics.

#### Return

| Key                     | Type    | Description                 |
| ----------------------- | ------- | --------------------------- |
| `total_blocks`          | `int`   | Total blocks allocated      |
| `allocated_blocks`      | `int`   | Blocks in use               |
| `free_blocks`           | `int`   | Free blocks available       |
| `total_tokens_capacity` | `int`   | Total token capacity        |
| `filled_tokens`         | `int`   | Tokens currently stored     |
| `utilization`           | `float` | filled / capacity (0.0-1.0) |

#### Example

```python
usage = bm.get_memory_usage()
print(f"Utilization: {usage['utilization']:.1%}")  # 45.2%
```

---

## Design Pattern: Block Addressing

### Logical vs Physical Addressing

```
Sequence 0:                              Physical Blocks:
Tokens:  [0...15] [16...31] [32...39]   Block 0: [  ]
Blocks:    0       1         2           Block 1: [  ]
           ↓       ↓         ↓           Block 2: [seq0: 0-15 ]
           ↓       ↓         ↓           Block 3: [  ]
Block IDs: 2       5         8           Block 5: [seq0: 16-31]
                                          Block 8: [seq0: 32-39]

Block table: seq_0 → [2, 5, 8]
```

**Logical block 0** (first 16 tokens) stored in **physical block 2**.
**Logical block 1** (second 16 tokens) stored in **physical block 5**.

---

## Memory Leakage Prevention

```python
def free_sequence(self, seq_id: int):
    # Must clean up ALL references:
    blocks = self.block_table[seq_id]
    for block_id in blocks:
        # 1. Remove from allocated_blocks
        del self.allocated_blocks[block_id]
        # 2. Remove from block_filled_tokens
        del self.block_filled_tokens[block_id]
        # 3. Add back to free pool
        self.free_blocks.add(block_id)
    # 4. Remove sequence entry
    del self.block_table[seq_id]
```

Missing any step causes memory leaks!

---

## Edge Cases

### 1. Sequence Exactly Fills Block

```
36 tokens, block_size=16
Blocks needed: ceil(36/16) = ceil(2.25) = 3
Block 0: 16 tokens
Block 1: 16 tokens
Block 2: 4 tokens
```

### 2. Running Out of Memory

```
num_blocks = 256 (4096 token capacity)
Sequence 1: 2000 tokens → 125 blocks
Sequence 2: 2000 tokens → 125 blocks
Sequence 3: 1000 tokens → needs 63 blocks
Allocate fails! (only 6 free blocks)
```

Solution: Use preemption or memory swapping.

### 3. Very Long Input

```
Prompt: 8000 tokens
num_blocks = 256
token_capacity = 256 × 16 = 4096 tokens
Cannot even fit prompt!

Solution: Increase num_blocks or reduce block_size
```

---

## Performance Considerations

### Allocation Time

```
allocate_sequence(num_tokens):
- Calculate blocks: O(1)
- Pop from free_blocks: O(blocks) = O(num_tokens / block_size)
- Overall: O(seq_len / block_size) fast!

Traditional malloc:
- O(log n) or worse (fragmentation issues)
```

### Memory Fragmentation

```
With contiguous allocation:
Free: [        gap        ] [gap] [sequence] [gap]
Wasted: significant

With blocks:
Free: [B6] [  ] [B7] [  ] [B8] [B9] [B10]
Wasted: at most BLOCK_SIZE-1 tokens per sequence
```

### Access Pattern

```
Sequential block access → cache-friendly
Layout: all blocks linearized in memory
```

---

## Example Workflow

```python
# Initialize
bm = BlockManager(
    num_blocks=256,
    block_size=16,
    num_heads=8,
    head_dim=64
)

# New sequence arrives
bm.allocate_sequence(seq_id=0, num_tokens=32)
blocks_0 = bm.get_block_table(0)  # [12, 45]

# Forward pass computes K, V
k_block_0 = compute_attention_keys(tokens_0_15)   # shape: (8, 16, 64)
v_block_0 = compute_attention_values(tokens_0_15) # shape: (8, 16, 64)
bm.write_to_block(0, 0, k_block_0, v_block_0)

k_block_1 = compute_attention_keys(tokens_16_31)
v_block_1 = compute_attention_values(tokens_16_31)
bm.write_to_block(0, 1, k_block_1, v_block_1)

# Later, need to read cached K, V
k_cached, v_cached = bm.read_from_block(seq_id=0, block_index=0)
# k_cached shape: (8, 16, 64)

# Sequence done
bm.free_sequence(seq_id=0)
# Blocks [12, 45] are now available for reuse
```
