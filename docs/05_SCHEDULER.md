# engine/scheduler.py - Continuous Batching Scheduler

## File Purpose

Manages request scheduling and sequence lifecycle for continuous batching.

## What Does This File Do?

- **Sequence**: Represents a single generation request
- **SequenceState**: Enum for request states
- **SchedulerConfig**: Configuration parameters
- **ContinuousBatchingScheduler**: Main scheduler orchestrating requests

## Why Continuous Batching?

### Traditional Static Batching

```
Request 1: ████████████████████ (20 steps)
Request 2: ████████ (8 steps) finished ▓▓▓▓▓▓▓▓▓▓▓▓ (waiting)
Request 3: ███████ (7 steps) finished ▓▓▓▓▓▓▓▓▓▓▓▓▓ (waiting)

Problem: GPU idle while waiting for longest request
Inefficiency: 12/20 = 60% GPU utilization
```

### Continuous Batching

```
Request 1: ████████████████████
Request 2: ████████ → freed → new Request 4: ████████
Request 3: ███████ → freed → new Request 5: ████████

All steps have batch_size=3, no idle time
Efficiency: 100% GPU utilization
```

---

## Enum: `SequenceState`

```python
class SequenceState(Enum):
    WAITING = "waiting"   # Queued, hasn't started
    RUNNING = "running"   # Currently generating
    FINISHED = "finished" # Generation complete
```

---

## Dataclass: `Sequence`

#### Purpose

Represents a single generation request.

#### What

Container for all information about one sequence.

#### Why

Encapsulates request state, parameters, timing.

#### How

```
User → Add Request → Sequence Object → Scheduler
                                           ↓
                                      Processing
                                           ↓
                                    Finished Sequence
```

---

### Constructor: `__init__`

```python
def __init__(
    self,
    seq_id: int,
    prompt: str,
    state: SequenceState = SequenceState.WAITING,
    input_ids: List[int] = field(default_factory=list),
    output_ids: List[int] = field(default_factory=list),
    max_new_tokens: int = 50,
    current_length: int = 0,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    created_time: float = field(default_factory=time.time),
    started_time: Optional[float] = None,
    finished_time: Optional[float] = None,
)
```

#### Fields

| Field            | Type              | Default     | Purpose                  | Value Range                |
| ---------------- | ----------------- | ----------- | ------------------------ | -------------------------- |
| `seq_id`         | `int`             | Required    | Unique sequence ID       | > 0                        |
| `prompt`         | `str`             | Required    | Original text prompt     | Any string                 |
| `state`          | `SequenceState`   | WAITING     | Current state            | WAITING, RUNNING, FINISHED |
| `input_ids`      | `List[int]`       | []          | Tokenized prompt         | Token IDs from tokenizer   |
| `output_ids`     | `List[int]`       | []          | Generated tokens         | Token IDs generated so far |
| `max_new_tokens` | `int`             | 50          | Max tokens to generate   | > 0                        |
| `current_length` | `int`             | 0           | Tokens generated so far  | 0 to max_new_tokens        |
| `temperature`    | `float`           | 1.0         | Sampling temperature     | 0.0-2.0                    |
| `top_k`          | `Optional[int]`   | None        | Top-K sampling           | None or 1-vocab_size       |
| `top_p`          | `Optional[float]` | None        | Top-P sampling           | None or 0.0-1.0            |
| `created_time`   | `float`           | time.time() | When request arrived     | Unix timestamp             |
| `started_time`   | `Optional[float]` | None        | When generation started  | Unix timestamp or None     |
| `finished_time`  | `Optional[float]` | None        | When generation finished | Unix timestamp or None     |

#### Example

```python
seq = Sequence(
    seq_id=0,
    prompt="Hello, world",
    state=SequenceState.WAITING,
    input_ids=[15496, 11, 995],  # tokenized
    max_new_tokens=50,
    temperature=0.8,
    top_k=40,
    top_p=0.9
)
```

---

## Class: `SchedulerConfig`

#### Purpose

Configuration for scheduler behavior.

#### What

Parameters controlling batching and memory limits.

#### Why

Allows tuning scheduler for different hardware/workloads.

---

### Constructor: `__init__`

```python
def __init__(
    self,
    max_batch_size: int = 32,
    max_seq_length: int = 2048,
    max_tokens_per_batch: int = 4096,
    use_preemption: bool = False,
)
```

#### Parameters

| Parameter              | Type   | Default | Purpose                   | Value Range        |
| ---------------------- | ------ | ------- | ------------------------- | ------------------ |
| `max_batch_size`       | `int`  | 32      | Max sequences per batch   | 1-128 typically    |
| `max_seq_length`       | `int`  | 2048    | Max sequence length       | 512-4096 typically |
| `max_tokens_per_batch` | `int`  | 4096    | Max total tokens in batch | 1024-131072        |
| `use_preemption`       | `bool` | False   | Allow pausing sequences   | True/False         |

#### Example Config: CPU Inference

```python
config = SchedulerConfig(
    max_batch_size=2,           # Small batch
    max_seq_length=512,         # Short sequences
    max_tokens_per_batch=1024,  # Memory limited
    use_preemption=False
)
```

#### Example Config: GPU Inference

```python
config = SchedulerConfig(
    max_batch_size=32,              # Large batch
    max_seq_length=2048,            # Longer sequences
    max_tokens_per_batch=65536,     # Lots of memory
    use_preemption=True             # Can pause if needed
)
```

---

## Class: `ContinuousBatchingScheduler`

#### Purpose

Schedules which sequences to run each inference step.

#### What

Manages WAITING → RUNNING → FINISHED transitions.

#### Why

- Coordinate multiple requests
- Keep GPU busy
- Manage memory

#### How

```
Waiting Queue: [req1, req2, req3, req4, req5]

Step 1: Schedule req1, req2, req3, req4 (batch_size=4)
        Waiting: [req5]
        Running: [req1, req2, req3, req4]

Step 2: req1 finishes
        Waiting: []
        Running: [req2, req3, req4, req5]

Step 3: req2 finishes
        Waiting: []
        Running: [req3, req4, req5]
```

---

### Constructor: `__init__`

```python
def __init__(self, config: SchedulerConfig)
```

#### Parameters

| Parameter | Type              | Purpose                 |
| --------- | ----------------- | ----------------------- |
| `config`  | `SchedulerConfig` | Scheduler configuration |

#### Instance Variables

| Variable                  | Type                  | Purpose                         |
| ------------------------- | --------------------- | ------------------------------- |
| `self.config`             | `SchedulerConfig`     | Configuration object            |
| `self.waiting_queue`      | `List[Sequence]`      | FIFO queue of waiting sequences |
| `self.running_sequences`  | `Dict[int, Sequence]` | seq_id → sequence               |
| `self.finished_sequences` | `Dict[int, Sequence]` | seq_id → sequence               |
| `self.next_seq_id`        | `int`                 | Counter for next ID             |

#### Example

```python
config = SchedulerConfig(max_batch_size=4)
scheduler = ContinuousBatchingScheduler(config)
```

---

### Method: `add_sequence`

```python
def add_sequence(
    self,
    prompt: str,
    input_ids: List[int],
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
) -> int
```

#### Purpose

Add a new generation request to the queue.

#### Parameters

| Parameter        | Type              | Purpose               | Shape/Type           |
| ---------------- | ----------------- | --------------------- | -------------------- |
| `prompt`         | `str`             | Text prompt           | Any string           |
| `input_ids`      | `List[int]`       | Tokenized prompt      | Token IDs            |
| `max_new_tokens` | `int`             | Max generation length | 1-512                |
| `temperature`    | `float`           | Sampling temperature  | 0.0-2.0              |
| `top_k`          | `Optional[int]`   | Top-K sampling        | None or 1-vocab_size |
| `top_p`          | `Optional[float]` | Top-P sampling        | None or 0.0-1.0      |

#### Return

| Type  | Description                     |
| ----- | ------------------------------- |
| `int` | Sequence ID (unique identifier) |

#### Side Effects

- Appends Sequence to `self.waiting_queue`
- Increments `self.next_seq_id`
- Sequence starts in WAITING state

#### Example

```python
scheduler = ContinuousBatchingScheduler(SchedulerConfig())

seq_id = scheduler.add_sequence(
    prompt="Hello",
    input_ids=[15496],
    max_new_tokens=50,
    temperature=0.8
)

print(f"Request {seq_id} queued")
```

---

### Method: `schedule_step`

```python
def schedule_step(self) -> Tuple[List[Sequence], Dict[int, SequenceState]]
```

#### Purpose

Decide which sequences to run this step.

#### What

Move sequences from WAITING → RUNNING, collect active sequences.

#### Why

Determines GPU workload for this inference step.

#### How

1. Move up to `max_batch_size` waiting sequences to running
2. Return all running sequences
3. Return state changes (for logging)

#### Return

| Return             | Type                       | Description                |
| ------------------ | -------------------------- | -------------------------- |
| `sequences_to_run` | `List[Sequence]`           | Sequences to run this step |
| `state_changes`    | `Dict[int, SequenceState]` | seq_id → new state         |

#### Example

```python
# 6 waiting requests, batch_size=4
scheduler.add_sequence(...) * 6

sequences, changes = scheduler.schedule_step()
print(len(sequences))  # 4 (max_batch_size)
print(changes)         # {0: RUNNING, 1: RUNNING, 2: RUNNING, 3: RUNNING}

# Next step
sequences, changes = scheduler.schedule_step()
print(len(sequences))  # 4 (still max)
print(changes)         # {4: RUNNING} (new one added)
```

---

### Method: `mark_sequence_finished`

```python
def mark_sequence_finished(self, seq_id: int, output_ids: List[int]) -> bool
```

#### Purpose

Mark a sequence as finished.

#### Parameters

| Parameter    | Type        | Purpose             |
| ------------ | ----------- | ------------------- |
| `seq_id`     | `int`       | Sequence ID         |
| `output_ids` | `List[int]` | Generated token IDs |

#### Return

`bool`: Success (sequence existed and was running)

#### Side Effects

- Moves sequence from running → finished
- Records output_ids
- Records finished_time
- Frees up batch slot for new sequence

#### Example

```python
scheduler.mark_sequence_finished(
    seq_id=0,
    output_ids=[1, 2, 3, 4, 5]
)
```

---

### Method: `mark_sequence_token_generated`

```python
def mark_sequence_token_generated(self, seq_id: int) -> bool
```

#### Purpose

Update sequence after one token is generated.

#### What

Increment generated token count, check if finished.

#### Why

Track progress, detect when to stop generation.

#### How

1. Increment `sequence.current_length`
2. If `current_length >= max_new_tokens`, return False
3. Else return True

#### Parameters

| Parameter | Type  | Purpose     |
| --------- | ----- | ----------- |
| `seq_id`  | `int` | Sequence ID |

#### Return

| Type   | Description                                   |
| ------ | --------------------------------------------- |
| `bool` | True if should continue, False if should stop |

#### Example

```python
for step in range(100):
    # Generate one token
    token = model.generate(...)

    # Update scheduler
    should_continue = scheduler.mark_sequence_token_generated(seq_id=0)

    if not should_continue:
        scheduler.mark_sequence_finished(seq_id=0, ...)
        break
```

---

### Method: `get_running_sequences`

```python
def get_running_sequences(self) -> List[Sequence]
```

#### Return

| Type             | Description                     |
| ---------------- | ------------------------------- |
| `List[Sequence]` | All currently running sequences |

---

### Method: `get_waiting_sequences`

```python
def get_waiting_sequences(self) -> List[Sequence]
```

#### Return

| Type             | Description                  |
| ---------------- | ---------------------------- |
| `List[Sequence]` | All waiting sequences (copy) |

---

### Method: `get_finished_sequence`

```python
def get_finished_sequence(self, seq_id: int) -> Optional[Sequence]
```

#### Purpose

Get results of a finished sequence.

#### Return

| Type                 | Description                             |
| -------------------- | --------------------------------------- |
| `Optional[Sequence]` | Sequence if finished, None if not found |

#### Example

```python
finished = scheduler.get_finished_sequence(seq_id=0)
if finished:
    print(f"Generated tokens: {finished.output_ids}")
    elapsed = finished.finished_time - finished.started_time
    print(f"Generation time: {elapsed:.2f}s")
```

---

### Method: `get_sequence_status`

```python
def get_sequence_status(self, seq_id: int) -> Optional[Dict]
```

#### Purpose

Get detailed status of a sequence.

#### Return

| Type             | Description                                  |
| ---------------- | -------------------------------------------- |
| `Optional[Dict]` | Status dict if found, None if unknown seq_id |

#### Return Dict (RUNNING)

| Key              | Type    | Description             |
| ---------------- | ------- | ----------------------- |
| `seq_id`         | `int`   | Sequence ID             |
| `state`          | `str`   | "running"               |
| `current_length` | `int`   | Tokens generated so far |
| `max_new_tokens` | `int`   | Maximum to generate     |
| `progress`       | `float` | 0.0-1.0 (current/max)   |

#### Return Dict (FINISHED)

| Key                 | Type    | Description            |
| ------------------- | ------- | ---------------------- |
| `seq_id`            | `int`   | Sequence ID            |
| `state`             | `str`   | "finished"             |
| `tokens_generated`  | `int`   | Total tokens generated |
| `max_new_tokens`    | `int`   | Maximum requested      |
| `generation_time`   | `float` | Time in seconds        |
| `tokens_per_second` | `float` | Generation speed       |

#### Return Dict (WAITING)

| Key              | Type  | Description                |
| ---------------- | ----- | -------------------------- |
| `seq_id`         | `int` | Sequence ID                |
| `state`          | `str` | "waiting"                  |
| `queue_position` | `int` | Position in queue (0=next) |

#### Example

```python
status = scheduler.get_sequence_status(seq_id=0)

if status['state'] == 'running':
    print(f"Progress: {status['progress']:.1%}")
elif status['state'] == 'finished':
    print(f"Speed: {status['tokens_per_second']:.1f} tok/s")
```

---

### Method: `clear_finished_sequences`

```python
def clear_finished_sequences(self) -> int
```

#### Purpose

Remove finished sequences from memory.

#### What

Clean up completed requests.

#### Why

Prevent memory growth from old sequences.

#### How

Clear the finished_sequences dictionary.

#### Return

| Type  | Description                 |
| ----- | --------------------------- |
| `int` | Number of sequences cleared |

#### Example

```python
cleared = scheduler.clear_finished_sequences()
print(f"Cleaned up {cleared} sequences")
```

---

### Method: `get_stats`

```python
def get_stats(self) -> Dict
```

#### Purpose

Get scheduler statistics.

#### Return

| Key                         | Type  | Description                  |
| --------------------------- | ----- | ---------------------------- |
| `waiting`                   | `int` | Sequences in queue           |
| `running`                   | `int` | Current batch size           |
| `finished`                  | `int` | Finished sequences in memory |
| `total_sequences_processed` | `int` | All sequences ever processed |

#### Example

```python
stats = scheduler.get_stats()
print(f"Queue depth: {stats['waiting']}")
print(f"Batch size: {stats['running']}")
print(f"Processed: {stats['total_sequences_processed']}")
```

---

## State Transition Diagram

```
        add_sequence()
             ↓
       ┌─────────────┐
       │   WAITING   │
       └─────────────┘
             ↓
      schedule_step()
             ↓
       ┌─────────────┐
       │   RUNNING   │ ← mark_sequence_token_generated() [repeat]
       └─────────────┘
             ↓
   mark_sequence_finished()
             ↓
       ┌─────────────┐
       │  FINISHED   │ → clear_finished_sequences() [cleanup]
       └─────────────┘
```

---

## Example: Full Workflow

```python
# Initialize
config = SchedulerConfig(max_batch_size=4)
scheduler = ContinuousBatchingScheduler(config)

# Add requests
ids = []
for i in range(6):
    seq_id = scheduler.add_sequence(
        prompt=f"Prompt {i}",
        input_ids=list(range(10)),
        max_new_tokens=20
    )
    ids.append(seq_id)

print(scheduler.get_stats())
# {'waiting': 6, 'running': 0, 'finished': 0, 'total_sequences_processed': 6}

# Step 1: Schedule
for step in range(25):
    to_run, changes = scheduler.schedule_step()
    print(f"Step {step}: running {len(to_run)}")

    # Simulate generation
    for seq in to_run:
        # Generate one token
        token = 1  # Mock
        seq.output_ids.append(token)

        # Mark token generated
        should_continue = scheduler.mark_sequence_token_generated(seq.seq_id)

        if not should_continue:
            scheduler.mark_sequence_finished(seq.seq_id, seq.output_ids)

# Results
for seq_id in ids:
    status = scheduler.get_sequence_status(seq_id)
    print(f"Seq {seq_id}: {status}")

# Cleanup
cleared = scheduler.clear_finished_sequences()
print(f"Cleared {cleared} sequences")
```

---

## Performance Considerations

### Queue Depth

```
High queue depth (many waiting requests):
- More requests can be batched
- But higher latency for first requests
- Tradeoff: throughput vs latency

Example:
max_batch_size=4, queue=[req1, req2, ..., req20]
Step 1: req1-4 start. req5-20 wait (~5-10 steps)
```

### Batch Size

```
Batch size determines GPU utilization:
- batch_size=1: 10-20% utilization
- batch_size=16: 80-90% utilization
- batch_size=32: 95%+ utilization (if memory allows)
```

### State Tracking

```
Running dict size: ≤ max_batch_size
Finished dict size: grows until clear_finished_sequences()
Total memory: O(batch_size + num_finished_uncleared)
```
