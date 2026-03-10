# serving/api.py - FastAPI Server

## File Purpose

REST API server for vLLM inference using FastAPI.

## What Does This File Do?

- **Pydantic Models**: Request/response data structures
- **FastAPI App**: REST endpoints
- **Initialization**: Engine and tokenizer setup
- **Error Handling**: Exception management

## Why FastAPI?

- Modern, fast Python web framework
- Automatic API documentation (Swagger UI at `/docs`)
- Type validation with Pydantic
- Async/await support
- Easy deployment

## How It Works

```
HTTP Request
    ↓
FastAPI Route Handler
    ↓
SimpleLLMEngine
    ↓
Inference
    ↓
HTTP Response (JSON)
```

---

## Pydantic Models

### Class: `GenerateRequest`

```python
class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: Optional[int] = 50
    temperature: float = 1.0
    top_k: Optional[int] = None
    top_p: Optional[float] = None
```

#### Purpose

Validate incoming generation requests.

#### Fields

| Field            | Type              | Default  | Purpose        | Constraints     |
| ---------------- | ----------------- | -------- | -------------- | --------------- |
| `prompt`         | `str`             | Required | Text prompt    | Non-empty       |
| `max_new_tokens` | `Optional[int]`   | 50       | Max tokens     | 1-1024          |
| `temperature`    | `float`           | 1.0      | Sampling temp  | 0.1-2.0         |
| `top_k`          | `Optional[int]`   | None     | Top-K sampling | None or 1-100K  |
| `top_p`          | `Optional[float]` | None     | Top-P sampling | None or 0.0-1.0 |

#### Example JSON Request

```json
{
  "prompt": "Hello, world",
  "max_new_tokens": 50,
  "temperature": 0.8,
  "top_k": 40,
  "top_p": 0.9
}
```

---

### Class: `GenerateResponse`

```python
class GenerateResponse(BaseModel):
    request_id: str
    status: str
    message: Optional[str] = None
```

#### Purpose

Return value from /generate endpoint.

#### Fields

| Field        | Type            | Purpose           | Values                   |
| ------------ | --------------- | ----------------- | ------------------------ |
| `request_id` | `str`           | Unique request ID | Numeric string           |
| `status`     | `str`           | Request status    | "accepted", "error"      |
| `message`    | `Optional[str]` | Status message    | e.g., "Request 0 queued" |

#### Example JSON Response

```json
{
  "request_id": "0",
  "status": "accepted",
  "message": "Request 0 queued for processing"
}
```

---

### Class: `ResultResponse`

```python
class ResultResponse(BaseModel):
    request_id: str
    prompt: str
    generated_text: str
    tokens_generated: int
    generation_time: Optional[float] = None
    tokens_per_second: Optional[float] = None
```

#### Purpose

Return complete results for finished request.

#### Fields

| Field               | Type              | Purpose                  |
| ------------------- | ----------------- | ------------------------ |
| `request_id`        | `str`             | Echoed request ID        |
| `prompt`            | `str`             | Original prompt          |
| `generated_text`    | `str`             | Generated tokens decoded |
| `tokens_generated`  | `int`             | Token count              |
| `generation_time`   | `Optional[float]` | Seconds to generate      |
| `tokens_per_second` | `Optional[float]` | Speed metric             |

#### Example JSON Response

```json
{
  "request_id": "0",
  "prompt": "Hello, world",
  "generated_text": "this is the generated output",
  "tokens_generated": 12,
  "generation_time": 2.5,
  "tokens_per_second": 4.8
}
```

---

### Class: `StatusResponse`

```python
class StatusResponse(BaseModel):
    status: str
    active_requests: int
    waiting_requests: int
    completed_requests: int
    memory_usage: Dict[str, Any]
```

#### Purpose

System status response.

#### Fields

| Field                | Type   | Purpose              |
| -------------------- | ------ | -------------------- |
| `status`             | `str`  | "running" or "error" |
| `active_requests`    | `int`  | Currently running    |
| `waiting_requests`   | `int`  | In queue             |
| `completed_requests` | `int`  | Finished             |
| `memory_usage`       | `Dict` | Block manager stats  |

---

## Global Functions

### `init_engine`

```python
def init_engine(config: Optional[InferenceConfig] = None)
```

#### Purpose

Initialize the global SimpleLLMEngine.

#### What

Create and configure the inference engine.

#### Why

Called on server startup to prepare for requests.

#### Parameters

| Parameter | Type                        | Default | Purpose                          |
| --------- | --------------------------- | ------- | -------------------------------- |
| `config`  | `Optional[InferenceConfig]` | None    | Engine config (defaults if None) |

#### Side Effects

- Sets global `_engine` variable
- Logs initialization message

#### Example

```python
config = InferenceConfig(
    model_dim=256,
    num_heads=8,
    num_layers=3,
    device="cuda"
)
init_engine(config)
```

---

### `init_tokenizer`

```python
def init_tokenizer()
```

#### Purpose

Initialize HuggingFace tokenizer.

#### What

Load GPT-2 tokenizer from HuggingFace.

#### Why

Need tokenizer to convert prompts to token IDs.

#### Side Effects

- Sets global `_tokenizer` variable
- Downloads models if not cached
- Logs setup message

---

### `get_engine`

```python
@lru_cache(maxsize=1)
def get_engine() -> SimpleLLMEngine
```

#### Purpose

Get or initialize the global engine (cached).

#### Return

| Type              | Description             |
| ----------------- | ----------------------- |
| `SimpleLLMEngine` | Global inference engine |

#### Caching

- First call: initializes engine
- Later calls: return cached instance

---

### `get_tokenizer`

```python
@lru_cache(maxsize=1)
def get_tokenizer()
```

#### Purpose

Get or initialize the global tokenizer (cached).

#### Return

HuggingFace tokenizer instance

---

## API Endpoints

### Endpoint: `POST /generate`

```python
@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest, background_tasks: BackgroundTasks)
```

#### Purpose

Submit a generation request.

#### What

Add request to queue, return immediately.

#### Why

Non-blocking: user gets request_id, checks results later.

#### Parameters

| Parameter          | Type              | Source  | Purpose                       |
| ------------------ | ----------------- | ------- | ----------------------------- |
| `request`          | `GenerateRequest` | Body    | Validated request             |
| `background_tasks` | `BackgroundTasks` | FastAPI | Task queue (unused currently) |

#### Return

| Type               | Description            |
| ------------------ | ---------------------- |
| `GenerateResponse` | Status with request_id |

#### HTTP Status

- 200: Success
- 500: Server error

#### Example Request

```bash
curl -X POST "http://localhost:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Hello",
    "max_new_tokens": 50,
    "temperature": 0.8
  }'
```

#### Example Response

```json
{
  "request_id": "0",
  "status": "accepted",
  "message": "Request 0 queued for processing"
}
```

---

### Endpoint: `GET /generate/{request_id}/status`

```python
@app.get("/generate/{request_id}/status")
async def get_status(request_id: str) -> Dict[str, Any]
```

#### Purpose

Check status of a request.

#### What

Return current progress/state.

#### Why

User needs to know estimated time, current position.

#### Parameters

| Parameter    | Type  | Source | Purpose                   |
| ------------ | ----- | ------ | ------------------------- |
| `request_id` | `str` | Path   | Request ID from /generate |

#### Return

Dict with keys:

- For RUNNING: `state`, `current_length`, `max_new_tokens`, `progress`
- For WAITING: `state`, `queue_position`
- For FINISHED: `state`, `tokens_generated`, `generation_time`, `tokens_per_second`

#### HTTP Status

- 200: Found
- 404: Not found
- 400: Invalid request_id

#### Example Request

```bash
curl "http://localhost:8000/generate/0/status"
```

#### Example Response

```json
{
  "seq_id": 0,
  "state": "running",
  "current_length": 5,
  "max_new_tokens": 50,
  "progress": 0.1
}
```

---

### Endpoint: `GET /generate/{request_id}/result`

```python
@app.get("/generate/{request_id}/result", response_model=ResultResponse)
async def get_result(request_id: str) -> ResultResponse
```

#### Purpose

Get final result of a finished request.

#### What

Return generated text and stats.

#### Why

User wants the actual output and metrics.

#### Parameters

| Parameter    | Type  | Source | Purpose                   |
| ------------ | ----- | ------ | ------------------------- |
| `request_id` | `str` | Path   | Request ID from /generate |

#### Return

| Type             | Description                   |
| ---------------- | ----------------------------- |
| `ResultResponse` | Prompt, generated text, stats |

#### HTTP Status

- 200: Success
- 202: Not yet complete
- 404: Not found
- 400: Invalid request_id

#### Example Request

```bash
curl "http://localhost:8000/generate/0/result"
```

#### Example Response

```json
{
  "request_id": "0",
  "prompt": "Hello, world",
  "generated_text": "this is generated output text",
  "tokens_generated": 10,
  "generation_time": 1.5,
  "tokens_per_second": 6.67
}
```

---

### Endpoint: `GET /status`

```python
@app.get("/status", response_model=StatusResponse)
async def system_status() -> StatusResponse
```

#### Purpose

Get overall system status.

#### What

Queue depth, batch size, memory usage.

#### Why

Monitor system health and load.

#### Parameters

None

#### Return

| Type             | Description  |
| ---------------- | ------------ |
| `StatusResponse` | System stats |

#### Example Request

```bash
curl "http://localhost:8000/status"
```

#### Example Response

```json
{
  "status": "running",
  "active_requests": 4,
  "waiting_requests": 2,
  "completed_requests": 47,
  "memory_usage": {
    "total_blocks": 256,
    "allocated_blocks": 5,
    "free_blocks": 251,
    "total_tokens_capacity": 4096,
    "filled_tokens": 84,
    "utilization": 0.0205
  }
}
```

---

### Endpoint: `POST /run_inference`

```python
@app.post("/run_inference")
async def run_inference()
```

#### Purpose

Trigger inference for all queued requests.

#### What

Run generation until completion or timeout.

#### Why

Some deployments may batch-process requests periodically.

#### Parameters

None

#### Return

```json
{
    "status": "completed",
    "results_count": 5,
    "stats": { ... }
}
```

#### Note

This is a simplified endpoint. In production, you'd likely run inference in background thread or async task.

---

### Endpoint: `GET /health`

```python
@app.get("/health")
async def health_check()
```

#### Purpose

Simple health check for load balancers.

#### Return

```json
{
  "status": "healthy"
}
```

#### HTTP Status

- 200: Server is up

---

## Event Handlers

### `@app.on_event("startup")`

```python
async def startup_event()
```

#### Purpose

Called when server starts.

#### What

Initialize engine and tokenizer.

#### Why

Ensure components are ready before first request.

---

### `@app.on_event("shutdown")`

```python
async def shutdown_event()
```

#### Purpose

Called when server shuts down.

#### What

Cleanup resources.

#### Why

Graceful shutdown.

---

## Usage Workflow

### Step 1: Submit Request

```bash
curl -X POST "http://localhost:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello", "max_new_tokens": 50}'

# Response: {"request_id": "0", "status": "accepted", ...}
```

### Step 2: Poll Status

```bash
curl "http://localhost:8000/generate/0/status"

# Response: {"state": "running", "progress": 0.5, ...}
# OR
# Response: {"state": "waiting", "queue_position": 2, ...}
# OR
# Response: {"state": "finished", ...}
```

### Step 3: Get Results

```bash
curl "http://localhost:8000/generate/0/result"

# Response: {"generated_text": "...", "tokens_generated": 12, ...}
```

### Step 4: Monitor System

```bash
curl "http://localhost:8000/status"

# Response: {"active_requests": 2, "waiting_requests": 5, ...}
```

---

## Error Handling

### Invalid Request

```
Request: POST /generate with bad JSON
Response: 422 Unprocessable Entity
Body: Validation error details
```

### Server Error

```
Request: POST /generate
Error: Engine initialization fails
Response: 500 Internal Server Error
Body: {"detail": "Error message"}
```

### Request Not Found

```
Request: GET /generate/999999/status
Response: 404 Not Found
Body: {"detail": "Request 999999 not found"}
```

---

## Configuration

### Default Config (in init_engine)

```python
config = InferenceConfig(
    vocab_size=50257,
    model_dim=128,
    num_heads=8,
    num_layers=2,
    num_blocks=256,
    device="cpu",
)
```

To change, modify init_engine() call or pass config.

---

## Deployment

### Local Development

```bash
python -m uvicorn serving.api:app --reload --host 127.0.0.1 --port 8000
```

### Production (Gunicorn + Uvicorn)

```bash
gunicorn serving.api:app \
  --workers 1 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000
```

(Note: Note: vLLM is not currently optimized for multi-worker parallel inference. Workers would share the same engine instance, so only single worker recommended.)

### Docker

```dockerfile
FROM python:3.10
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["python", "-m", "uvicorn", "serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## Performance Considerations

### Latency for First Token

```
Request received → Tokenize → Forward → Sample ≈ 0.5-2 seconds
(Processing time, not waiting in queue)
```

### Batch Processing

```
Queue depth affects latency:
- Shallow queue (1-2 requests): Low latency
- Deep queue (50+ requests): High latency (but high throughput)
```

### Memory Usage

```
Per request: ~(prompt_len + max_new_tokens) × dim × 2 bytes
Example: 100 token prompt + 50 new tokens, dim=768
≈ 150 × 768 × 2 × 4 = 900 KB (approx)
```
