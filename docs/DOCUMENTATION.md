# vLLM: Complete Documentation

## Table of Contents

1. [Project Overview](#project-overview)
2. [Code Structure](#code-structure)
3. [Module Documentation](#module-documentation)
4. [Data Structures](#data-structures)
5. [API Reference](#api-reference)

---

## Project Overview

### What is vLLM?

vLLM is a **minimalist implementation of an efficient LLM inference system** that demonstrates:

- **Phase 1**: Building a Transformer from scratch
- **Phase 2**: Implementing KV-Cache for efficient generation
- **Phase 3**: PagedAttention (block-based memory management)
- **Phase 4**: Continuous batching scheduler
- **Phase 5**: FastAPI serving

### Why vLLM?

Traditional LLM inference is memory-inefficient because:

- Each token requires recomputing attention over past tokens
- Memory is allocated contiguously per sequence (fragmentation)
- Batching is static (requests can't join/leave mid-flight)

vLLM solves this through:

- **KV-Cache**: Store computed keys/values, reuse them
- **PagedAttention**: Fixed blocks (like OS virtual memory) eliminate fragmentation
- **Continuous Batching**: New requests join dynamically

### How vLLM Works (High Level)

```
User Request → Scheduler Queue → Model Forward → KV-Cache (with BlockManager) → Token Generation → FastAPI Response
```

---

## Code Structure

```
d:/vllm/
├── model/                          # Core transformer components
│   ├── attention.py               # Multi-head attention + PagedAttention
│   ├── kv_cache.py                # KV-cache implementations
│   ├── transformer.py             # Full GPT model
│   └── __init__.py
├── engine/                         # Inference orchestration
│   ├── block_manager.py           # PagedAttention block allocation
│   ├── scheduler.py               # Continuous batching scheduler
│   ├── inference.py               # Main inference engine
│   └── __init__.py
├── serving/                        # REST API
│   ├── api.py                     # FastAPI server
│   └── __init__.py
├── main.py                        # Test suite for all phases
└── requirements.txt               # Dependencies
```

---

## Module Documentation
