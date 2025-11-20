"""
Performance benchmark script for the transaction categorization system.
"""
import time
import sys
sys.path.append('.')

from api.predictor import HybridPredictor
import numpy as np


def benchmark_single_prediction(predictor, n=1000):
    """Benchmark single prediction latency."""
    print(f"\n{'='*60}")
    print("Single Prediction Latency Benchmark")
    print(f"{'='*60}")
    
    test_text = "UPI-PAYTM-FOODPANDA 12-11-24 340 INR"
    latencies = []
    
    # Warmup
    for _ in range(10):
        predictor.predict(test_text)
    
    # Benchmark
    for i in range(n):
        start = time.time()
        result = predictor.predict(test_text)
        latency = (time.time() - start) * 1000  # ms
        latencies.append(latency)
        
        if (i + 1) % 100 == 0:
            print(f"  Progress: {i+1}/{n}")
    
    # Statistics
    latencies = np.array(latencies)
    print(f"\nResults ({n} predictions):")
    print(f"  Mean latency:   {np.mean(latencies):.2f}ms")
    print(f"  Median latency: {np.median(latencies):.2f}ms")
    print(f"  P95 latency:    {np.percentile(latencies, 95):.2f}ms")
    print(f"  P99 latency:    {np.percentile(latencies, 99):.2f}ms")
    print(f"  Min latency:    {np.min(latencies):.2f}ms")
    print(f"  Max latency:    {np.max(latencies):.2f}ms")


def benchmark_batch_prediction(predictor, batch_sizes=[10, 100, 1000]):
    """Benchmark batch prediction throughput."""
    print(f"\n{'='*60}")
    print("Batch Prediction Throughput Benchmark")
    print(f"{'='*60}")
    
    test_texts = [
        "UPI-PAYTM-FOODPANDA 12-11-24 340 INR",
        "AMAZON SHOPPING 15-11-2024 RS.2499",
        "UBER RIDE 18NOV24 250",
        "BIGBASKET GROCERY ORDER 20-11 1200 INR",
        "HP PETROL PUMP FUEL 22/11/24 3500"
    ]
    
    for batch_size in batch_sizes:
        print(f"\nBatch size: {batch_size}")
        
        # Create batch
        batch = (test_texts * (batch_size // len(test_texts) + 1))[:batch_size]
        
        # Warmup
        predictor.predict_batch(batch[:10])
        
        # Benchmark
        start = time.time()
        results = predictor.predict_batch(batch)
        elapsed = time.time() - start
        
        throughput = batch_size / elapsed
        latency = elapsed / batch_size * 1000
        
        print(f"  Time:       {elapsed:.2f}s")
        print(f"  Throughput: {throughput:.0f} txns/sec")
        print(f"  Latency:    {latency:.2f}ms per txn")


def benchmark_embedding_cache(predictor, n=1000):
    """Benchmark embedding cache effectiveness."""
    print(f"\n{'='*60}")
    print("Embedding Cache Benchmark")
    print(f"{'='*60}")
    
    test_text = "UPI-PAYTM-FOODPANDA 12-11-24 340 INR"
    
    # Clear cache
    predictor.embedding_cache.clear()
    
    # First call (cache miss)
    start = time.time()
    for _ in range(n):
        predictor._get_embedding(test_text)
    cache_miss_time = time.time() - start
    
    # Second call (cache hit)
    start = time.time()
    for _ in range(n):
        predictor._get_embedding(test_text)
    cache_hit_time = time.time() - start
    
    speedup = cache_miss_time / cache_hit_time
    
    print(f"\nResults ({n} calls):")
    print(f"  Cache miss time: {cache_miss_time:.3f}s")
    print(f"  Cache hit time:  {cache_hit_time:.3f}s")
    print(f"  Speedup:         {speedup:.1f}x")
    print(f"  Cache size:      {len(predictor.embedding_cache)} entries")


def benchmark_memory_usage(predictor):
    """Benchmark memory usage."""
    print(f"\n{'='*60}")
    print("Memory Usage Benchmark")
    print(f"{'='*60}")
    
    import psutil
    import os
    
    process = psutil.Process(os.getpid())
    
    # Initial memory
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    # Load training embeddings (lazy load)
    predictor._find_similar_examples(
        predictor._get_embedding("test"),
        "Food & Dining"
    )
    
    # After loading
    loaded_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    # Fill cache
    test_texts = [f"Transaction {i}" for i in range(1000)]
    for text in test_texts:
        predictor._get_embedding(text)
    
    # After cache
    cached_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    print(f"\nMemory usage:")
    print(f"  Initial:           {initial_memory:.1f} MB")
    print(f"  After model load:  {loaded_memory:.1f} MB")
    print(f"  After cache fill:  {cached_memory:.1f} MB")
    print(f"  Model overhead:    {loaded_memory - initial_memory:.1f} MB")
    print(f"  Cache overhead:    {cached_memory - loaded_memory:.1f} MB")


def main():
    """Run all benchmarks."""
    print("=" * 60)
    print("Transaction Categorization Performance Benchmark")
    print("=" * 60)
    
    # Initialize predictor
    print("\nInitializing predictor...")
    predictor = HybridPredictor()
    print("✓ Predictor loaded")
    
    # Run benchmarks
    benchmark_single_prediction(predictor, n=1000)
    benchmark_batch_prediction(predictor, batch_sizes=[10, 100, 1000])
    benchmark_embedding_cache(predictor, n=1000)
    
    try:
        benchmark_memory_usage(predictor)
    except ImportError:
        print("\n⚠ psutil not installed, skipping memory benchmark")
    
    print("\n" + "=" * 60)
    print("Benchmark complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
