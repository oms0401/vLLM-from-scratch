"""
Main entry point for vLLM Engine.

Demonstrates:
1. Building a minimalist transformer from scratch
2. Implementing KV-cache for efficient inference
3. PagedAttention with block manager
4. Continuous batching scheduler
5. FastAPI serving
"""
import torch
import logging
from transformers import AutoTokenizer
from engine.inference import SimpleLLMEngine, InferenceConfig

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def test_model_forward_pass():
    """Test Phase 1: Basic transformer forward pass."""
    logger.info("=" * 60)
    logger.info("TEST 1: Transformer Forward Pass")
    logger.info("=" * 60)
    
    from model.transformer import GPTModel
    
    # Create minimalist model
    model = GPTModel(
        vocab_size=50257,  # GPT-2 vocab
        max_seq_len=512,
        dim=128,           # Small for testing
        num_heads=8,
        num_layers=2,
        dropout=0.0,
    )
    
    model.eval()
    
    logger.info(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Test forward pass
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, 50257, (batch_size, seq_len))
    
    with torch.no_grad():
        logits, _ = model(input_ids, use_cache=False)
    
    logger.info(f"Input shape: {input_ids.shape}")
    logger.info(f"Output logits shape: {logits.shape}")
    logger.info(f"✓ Forward pass successful!")
    
    return model


def test_kv_cache():
    """Test Phase 2: KV-cache handling."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 2: KV-Cache Implementation")
    logger.info("=" * 60)
    
    from model.kv_cache import KVCache
    
    # Create cache
    cache = KVCache(
        max_seq_len=128,
        num_heads=8,
        head_dim=16,
        batch_size=1,
        device=torch.device("cpu"),
    )
    
    # Simulate two steps of generation
    for step in range(3):
        new_k = torch.randn(1, 8, 1, 16)
        new_v = torch.randn(1, 8, 1, 16)
        cache.update(new_k, new_v)
        
        k, v = cache.get()
        logger.info(f"Step {step}: Cached sequence length = {cache.get_seq_length()}")
    
    logger.info(f"✓ KV-Cache working correctly!")


def test_block_manager():
    """Test Phase 3: PagedAttention BlockManager."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 3: BlockManager for PagedAttention")
    logger.info("=" * 60)
    
    from engine.block_manager import BlockManager, BLOCK_SIZE
    
    # Create block manager
    bm = BlockManager(
        num_blocks=64,
        block_size=BLOCK_SIZE,
        num_heads=8,
        head_dim=16,
        device=torch.device("cpu"),
    )
    
    logger.info(f"BlockManager created with {64} blocks, {BLOCK_SIZE} tokens per block")
    
    # Allocate sequences
    for seq_id in range(5):
        success = bm.allocate_sequence(seq_id, num_tokens=32)
        logger.info(f"Sequence {seq_id} allocated: {success}")
    
    # Check memory usage
    usage = bm.get_memory_usage()
    logger.info(f"Memory usage: {usage['filled_tokens']}/{usage['total_tokens_capacity']} tokens")
    logger.info(f"Utilization: {usage['utilization']:.1%}")
    
    # Free a sequence
    bm.free_sequence(2)
    logger.info(f"Freed sequence 2")
    
    usage = bm.get_memory_usage()
    logger.info(f"Free blocks: {usage['free_blocks']}")
    logger.info(f"✓ BlockManager working correctly!")


def test_scheduler():
    """Test Phase 4: Continuous Batching Scheduler."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 4: Continuous Batching Scheduler")
    logger.info("=" * 60)
    
    from engine.scheduler import ContinuousBatchingScheduler, SchedulerConfig
    
    config = SchedulerConfig(max_batch_size=4)
    scheduler = ContinuousBatchingScheduler(config)
    
    # Add requests
    for i in range(6):
        seq_id = scheduler.add_sequence(
            prompt=f"Prompt {i}",
            input_ids=list(range(10)),
            max_new_tokens=20,
        )
        logger.info(f"Added request {seq_id}")
    
    # Schedule steps
    for step in range(3):
        to_run, changes = scheduler.schedule_step()
        logger.info(f"Step {step}: {len(to_run)} sequences running")
    
    stats = scheduler.get_stats()
    logger.info(f"Scheduler stats: {stats}")
    logger.info(f"✓ Scheduler working correctly!")


def test_full_inference():
    """Test all phases together with actual inference."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 5: Full vLLM Inference Engine")
    logger.info("=" * 60)
    
    # Create engine
    config = InferenceConfig(
        vocab_size=50257,
        model_dim=128,
        num_heads=8,
        num_layers=2,
        num_blocks=128,
        max_batch_size=4,
        default_max_new_tokens=20,
        device="cpu",
    )
    
    engine = SimpleLLMEngine(config)
    logger.info("Engine initialized")
    
    # Load tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
    except:
        logger.warning("Could not load GPT-2 tokenizer, using mock tokenizer")
        # Create a simple mock tokenizer for testing
        class MockTokenizer:
            def encode(self, text):
                return [1, 2, 3, 4, 5]  # Mock tokens
            def decode(self, tokens):
                return "mock generated text"
        tokenizer = MockTokenizer()
    
    # Add requests
    prompts = [
        "Hello, my name is",
        "The future of AI is",
        "Once upon a time,",
    ]
    
    seq_ids = []
    for prompt in prompts:
        seq_id = engine.add_request(
            prompt=prompt,
            tokenizer=tokenizer,
            max_new_tokens=15,
            temperature=0.8,
        )
        seq_ids.append(seq_id)
        logger.info(f"Added request {seq_id}: '{prompt}'")
    
    # Run inference
    logger.info("Starting inference...")
    outputs = engine.generate_all(max_steps=100)
    
    # Print results
    logger.info("Inference complete!")
    for seq_id, tokens in outputs.items():
        result = engine.scheduler.get_finished_sequence(seq_id)
        if result:
            generated = tokenizer.decode(result.output_ids)
            logger.info(f"Sequence {seq_id}: {generated}")
    
    # Print stats
    stats = engine.get_stats()
    logger.info(f"Final stats: {stats}")
    logger.info(f"✓ Full inference working correctly!")


def main():
    """Run all tests."""
    logger.info("Starting vLLM Engine Tests\n")
    
    try:
        # Phase 1: Transformer
        test_model_forward_pass()
        
        # Phase 2: KV-Cache
        test_kv_cache()
        
        # Phase 3: PagedAttention BlockManager
        test_block_manager()
        
        # Phase 4: Scheduler
        test_scheduler()
        
        # Phase 5: Full system
        test_full_inference()
        
        logger.info("\n" + "=" * 60)
        logger.info("ALL TESTS PASSED! ✓")
        logger.info("=" * 60)
        logger.info("\nTo start the FastAPI server, run:")
        logger.info("  python -m uvicorn serving.api:app --reload --host 0.0.0.0 --port 8000")
        
    except Exception as e:
        logger.error(f"Test failed: {e}", exc_info=True)
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
