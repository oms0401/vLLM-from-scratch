# engine/inference.py - Main Inference Engine

## File Purpose

Orchestrates all components (model, KV-cache, block manager, scheduler) into a complete inference system.

## What Does This File Do?

- **InferenceConfig**: Configuration for the engine
- **SimpleLLMEngine**: Main orchestrator combining all phases

## Why This File?

Ties together:

- Transformer model (Phase 1)
- KV-Cache (Phase 2)
- BlockManager (Phase 3)
- Continuous Scheduler (Phase 4)

## How It Works

```
Request → Scheduler → Engine.generate_step() → Model Forward →
Token Sampling → Update KV-Cache → Return to Scheduler →
Repeat until finished
```

---

## Class: `InferenceConfig`

#### Purpose

Configuration for the inference engine.

#### What

Parameters for model, memory, scheduling.

#### Why

Allows easy tuning for different hardware/use cases.

---

### Constructor: `__init__`

```python
def __init__(
    self,
    # Model config
    vocab_size: int = 50257,
    model_dim: int = 128,
    num_heads: int = 8,
    num_layers: int = 2,
    max_seq_length: int = 2048,
    # Memory config
    num_blocks: int = 256,
    # Scheduling config
    max_batch_size: int = 32,
    max_tokens_per_batch: int = 4096,
    # Generation config
    default_max_new_tokens: int = 50,
    device: str = "cpu",
)
```

#### Parameters

| Parameter                | Type  | Default | Purpose                     | Constraints            |
| ------------------------ | ----- | ------- | --------------------------- | ---------------------- |
| `vocab_size`             | `int` | 50257   | Vocabulary size             | > 0                    |
| `model_dim`              | `int` | 128     | Hidden dimension            | Divisible by num_heads |
| `num_heads`              | `int` | 8       | Attention heads             | Divides model_dim      |
| `num_layers`             | `int` | 2       | Transformer layers          | > 0                    |
| `max_seq_length`         | `int` | 2048    | Max sequence length         | > 0                    |
| `num_blocks`             | `int` | 256     | KV blocks for all sequences | > 0                    |
| `max_batch_size`         | `int` | 32      | Max batch size              | > 0                    |
| `max_tokens_per_batch`   | `int` | 4096    | Max tokens in batch         | > 0                    |
| `default_max_new_tokens` | `int` | 50      | Default generation length   | > 0                    |
| `device`                 | `str` | "cpu"   | "cpu" or "cuda"             | "cpu", "cuda"          |

#### Example: Small Model (Testing)

```python
config = InferenceConfig(
    vocab_size=50257,
    model_dim=128,        # Tiny
    num_heads=8,
    num_layers=2,         # Minimal
    num_blocks=128,       # Limited memory
    max_batch_size=4,     # Small batch
    device="cpu"
)
```

#### Example: Medium Model (GPU)

```python
config = InferenceConfig(
    vocab_size=50257,
    model_dim=768,        # Standard
    num_heads=12,
    num_layers=12,        # Standard depth
    num_blocks=1024,      # Lots of memory
    max_batch_size=32,    # Large batch
    max_tokens_per_batch=65536,
    device="cuda"
)
```

---

## Class: `SimpleLLMEngine`

#### Purpose

Main inference engine orchestrating all components.

#### What

Central coordinator that runs the inference pipeline.

#### Why

- Brings together model, cache, blocks, scheduler
- Manages generation lifecycle
- Provides high-level API

#### How

```
1. User adds request via add_request()
2. add_request() calls scheduler.add_sequence() + block_manager.allocate()
3. generate_step() schedules sequences + runs model + samples tokens
4. Repeat until all sequences finished
5. Return results via generate_all()
```

---

### Constructor: `__init__`

```python
def __init__(self, config: InferenceConfig)
```

#### Parameters

| Parameter | Type              | Purpose              |
| --------- | ----------------- | -------------------- |
| `config`  | `InferenceConfig` | Engine configuration |

#### Instance Variables

| Variable             | Type                          | Purpose                                |
| -------------------- | ----------------------------- | -------------------------------------- |
| `self.config`        | `InferenceConfig`             | Configuration                          |
| `self.device`        | `torch.device`                | CPU/GPU device                         |
| `self.model`         | `GPTModel`                    | The transformer model                  |
| `self.block_manager` | `BlockManager`                | KV block allocator                     |
| `self.scheduler`     | `ContinuousBatchingScheduler` | Request scheduler                      |
| `self.seq_kv_caches` | `Dict[int, List]`             | Per-sequence KV caches (one per layer) |

#### Initialization Steps

```python
1. Create device from config.device string
2. Create GPTModel with config parameters
3. Move model to device
4. Create BlockManager with config parameters
5. Create scheduler with SchedulerConfig
6. Initialize empty seq_kv_caches dict
```

#### Example

```python
config = InferenceConfig(device="cuda")
engine = SimpleLLMEngine(config)

print(f"Model params: {sum(p.numel() for p in engine.model.parameters()):,}")
print(f"Blocks available: {engine.block_manager.get_num_free_blocks()}")
```

---

### Method: `add_request`

```python
def add_request(
    self,
    prompt: str,
    tokenizer,
    max_new_tokens: Optional[int] = None,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
) -> int
```

#### Purpose

Add a new generation request.

#### Parameters

| Parameter        | Type              | Purpose                | Type Details                  |
| ---------------- | ----------------- | ---------------------- | ----------------------------- |
| `prompt`         | `str`             | Text prompt            | Any string                    |
| `tokenizer`      | tokenizer         | Tokenization util      | From HuggingFace transformers |
| `max_new_tokens` | `Optional[int]`   | Max tokens to generate | None (use default) or 1-512   |
| `temperature`    | `float`           | Sampling temperature   | 0.1-2.0                       |
| `top_k`          | `Optional[int]`   | Top-K sampling         | None or 1-vocab_size          |
| `top_p`          | `Optional[float]` | Top-P sampling         | None or 0.0-1.0               |

#### Return

| Type  | Description                             |
| ----- | --------------------------------------- |
| `int` | Sequence ID (unique request identifier) |

#### Side Effects

1. Tokenizes prompt using tokenizer
2. Calls scheduler.add_sequence() → gets seq_id
3. Calls block_manager.allocate_sequence()
4. Initializes KV cache for this sequence

#### Example

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
engine = SimpleLLMEngine(InferenceConfig())

seq_id = engine.add_request(
    prompt="Hello, how are you?",
    tokenizer=tokenizer,
    max_new_tokens=50,
    temperature=0.8,
    top_k=40,
    top_p=0.9
)

print(f"Request {seq_id} added to queue")
```

---

### Method: `_prepare_batch`

```python
def _prepare_batch(self, sequences: List) -> tuple
```

#### Purpose

Prepare sequences for model forward pass.

#### What

Convert Sequence objects to batched tensors.

#### Why

Model expects tensor input, not Sequence objects.

#### How

```
1. For each sequence:
   a. If first step (output_ids empty): use input_ids (prompt)
   b. If generating: use only last token from output_ids
2. Pad all to max length in batch
3. Stack into single tensor
```

#### Parameters

| Parameter   | Type             | Purpose            |
| ----------- | ---------------- | ------------------ |
| `sequences` | `List[Sequence]` | Sequences to batch |

#### Return

| Return             | Type             | Shape                   | Description               |
| ------------------ | ---------------- | ----------------------- | ------------------------- |
| `input_ids`        | `torch.Tensor`   | `(batch_size, max_len)` | Padded token IDs          |
| `batch_size`       | `int`            | scalar                  | Number of sequences       |
| `seq_to_batch_idx` | `Dict[int, int]` | dict                    | Maps seq_id → batch index |

#### Example

```python
sequences = [seq_obj_1, seq_obj_2, seq_obj_3]
input_ids, batch_size, mapping = engine._prepare_batch(sequences)

print(input_ids.shape)  # (3, max_seq_len_in_batch)
print(mapping)          # {seq_id_1: 0, seq_id_2: 1, seq_id_3: 2}
```

---

### Method: `generate_step`

```python
def generate_step(self) -> Dict[int, Any]
```

#### Purpose

Execute one generation step.

#### What

1. Schedule sequences to run
2. Forward pass through model
3. Sample next tokens
4. Update caches
5. Mark finished sequences

#### Why

Called repeatedly until all requests complete.

#### How

```
1. scheduler.schedule_step() → get next batch
2. _prepare_batch() → convert to tensors
3. model.forward() → get logits
4. Sample next tokens using temperature/top-k/top-p
5. Update KV caches
6. Mark tokens as generated
7. Return results
```

#### Return

| Type             | Description                 |
| ---------------- | --------------------------- |
| `Dict[int, Any]` | Maps seq_id → next_token_id |

#### Side Effects

1. Transitions sequences from WAITING → RUNNING → FINISHED
2. Updates KV caches
3. Appends tokens to sequences

#### Example

```python
engine.add_request("Hello", tokenizer)
engine.add_request("World", tokenizer)

for step in range(100):
    results = engine.generate_step()

    if not results:
        print("All done!")
        break

    print(f"Step {step}: generated {len(results)} tokens")
```

#### Inside generate_step():

```
1. sequences, state_changes = scheduler.schedule_step()
   → Might be empty if all finished

2. If no sequences, return {}

3. input_ids, batch_size, seq_to_batch = _prepare_batch(sequences)
   → Convert to batch tensor

4. Get KV caches for batch: kv_caches_batch
   → One cache per layer per sequence

5. logits, new_kv_caches = model(
       input_ids,
       kv_caches=kv_caches_batch[0] if batch_size==1 else None,
       use_cache=True
   )
   → logits shape: (batch, seq_len, vocab_size)

6. Update KV caches:
   self.seq_kv_caches[seq_id] = new_kv_caches

7. For each sequence in batch:
   a. next_logits = logits[batch_idx, -1, :]
      → Get logits of last (new) token

   b. Apply temperature: next_logits / temperature

   c. Apply top-k filtering

   d. Apply top-p filtering

   e. probs = softmax(next_logits)

   f. next_token = multinomial(probs)
      → Sample a token

   g. seq.output_ids.append(next_token)

   h. scheduler.mark_sequence_token_generated(seq_id)
      → Check if finished

   i. If finished:
      - scheduler.mark_sequence_finished()
      - block_manager.free_sequence()
      - delete kv_cache

8. Return results dict
```

---

### Method: `generate_all`

```python
def generate_all(self, max_steps: Optional[int] = None) -> Dict[int, List[int]]
```

#### Purpose

Run inference until all sequences finish.

#### What

Repeatedly calls generate_step() until completion.

#### Why

High-level API to run full inference.

#### How

```
For step in range(max_steps):
    generate_step()
    Return empty dict when done
```

#### Parameters

| Parameter   | Type            | Default | Purpose                     |
| ----------- | --------------- | ------- | --------------------------- |
| `max_steps` | `Optional[int]` | None    | Safety limit (1000 if None) |

#### Return

| Type                   | Description                       |
| ---------------------- | --------------------------------- |
| `Dict[int, List[int]]` | Maps seq_id → generated token IDs |

#### Example

```python
engine.add_request("Hello", tokenizer, max_new_tokens=20)
engine.add_request("World", tokenizer, max_new_tokens=15)

outputs = engine.generate_all(max_steps=100)

for seq_id, tokens in outputs.items():
    text = tokenizer.decode(tokens)
    print(f"Seq {seq_id}: {text}")
```

---

### Method: `get_status`

```python
def get_status(self, seq_id: int) -> Optional[Dict]
```

#### Purpose

Get status of a sequence at any time.

#### Parameters

| Parameter | Type  | Purpose              |
| --------- | ----- | -------------------- |
| `seq_id`  | `int` | Sequence ID to check |

#### Return

| Type             | Description                                       |
| ---------------- | ------------------------------------------------- |
| `Optional[Dict]` | Status dict (see scheduler.get_sequence_status()) |

#### Example

```python
seq_id = engine.add_request("Hello", tokenizer)

# Can check status anytime
for i in range(100):
    status = engine.get_status(seq_id)
    if status:
        print(f"Progress: {status.get('progress', 0):.1%}")
    else:
        print("Not found")
    time.sleep(0.1)
```

---

### Method: `get_stats`

```python
def get_stats(self) -> Dict
```

#### Purpose

Get engine statistics.

#### Return

| Key             | Type   | Description           |
| --------------- | ------ | --------------------- |
| `block_manager` | `Dict` | Memory usage stats    |
| `scheduler`     | `Dict` | Queue and batch stats |

#### Block Manager Stats

| Key                     | Type    | Description               |
| ----------------------- | ------- | ------------------------- |
| `total_blocks`          | `int`   | Total blocks available    |
| `allocated_blocks`      | `int`   | Blocks currently in use   |
| `free_blocks`           | `int`   | Free blocks available     |
| `total_tokens_capacity` | `int`   | Total token capacity      |
| `filled_tokens`         | `int`   | Tokens currently stored   |
| `utilization`           | `float` | filled/capacity (0.0-1.0) |

#### Scheduler Stats

| Key                         | Type  | Description          |
| --------------------------- | ----- | -------------------- |
| `waiting`                   | `int` | Requests queued      |
| `running`                   | `int` | Current batch size   |
| `finished`                  | `int` | Completed requests   |
| `total_sequences_processed` | `int` | Total ever processed |

#### Example

```python
stats = engine.get_stats()

print(f"Memory: {stats['block_manager']['utilization']:.1%}")
print(f"Queue: {stats['scheduler']['waiting']} waiting")
print(f"Batch: {stats['scheduler']['running']} running")
```

---

## Sampling Strategies

### Temperature

```python
next_logits = next_logits / temperature
probs = softmax(next_logits)
```

**Effect**:

- temperature < 1.0: More deterministic (sharper distribution)
- temperature = 1.0: Standard softmax
- temperature > 1.0: More random (smoother distribution)

**Example**: vocab_size=3, logits=[100, 100, 50]

```
temp=0.1: softmax([1000, 1000, 500]) ≈ [0.5, 0.5, 0.0]
temp=1.0: softmax([100, 100, 50]) ≈ [0.42, 0.42, 0.15]
temp=2.0: softmax([50, 50, 25]) ≈ [0.35, 0.35, 0.29]
```

### Top-K Sampling

```python
if top_k:
    top_k_vals, top_k_indices = torch.topk(logits, top_k)
    logits[~top_k_indices] = -inf
probs = softmax(logits)
```

**Effect**: Only sample from top K highest probability tokens
**Why**: Prevents sampling nonsensical low-probability tokens
**Example**: k=40, vocab=50K

- Keep top 40 candidates
- Set other 49,960 to -inf (0 probability)

### Top-P (Nucleus) Sampling

```python
sorted_logits, indices = torch.sort(logits, descending=True)
probs = softmax(sorted_logits)
cumsum = cumsum(probs)
mask = cumsum > p
logits[indices[mask]] = -inf
```

**Effect**: Keep tokens whose cumulative probability ≤ p
**Why**: Adaptive – keeps fewer when top tokens have high probability, more when they're spread out
**Example**: p=0.9

- If top 5 tokens have cumsum 0.95, keep top 5
- If top 5 tokens have cumsum 0.60, keep more tokens
- Always sums to ~0.9

---

## Error Handling

### Insufficient Blocks

```python
if not block_manager.allocate_sequence(...):
    print(f"Failed to allocate blocks!")
    # Request rejected or queued
```

### Tokenizer Not Loaded

```python
try:
    tokens = tokenizer.encode(prompt)
except Exception as e:
    print(f"Tokenization failed: {e}")
```

---

## Performance Tuning

### For Speed

```python
config = InferenceConfig(
    model_dim=512,           # Smaller model
    num_layers=4,            # Fewer layers
    max_batch_size=32,       # Large batch
    num_blocks=1024,         # Lots of cache
    device="cuda"            # GPU
)
```

### For Accuracy

```python
config = InferenceConfig(
    model_dim=2048,          # Larger model
    num_layers=24,           # More layers
    max_batch_size=8,        # Smaller batch (less approximation)
    num_blocks=4096,         # Massive cache
    device="cuda"
)
```

### For Memory

```python
config = InferenceConfig(
    model_dim=128,           # Tiny hidden dim
    num_layers=2,            # Minimal depth
    max_batch_size=2,        # Batch=1 or 2
    num_blocks=64,           # Limited blocks
    max_seq_length=512,      # Short sequences
    device="cpu"             # CPU (no GPU memory)
)
```
