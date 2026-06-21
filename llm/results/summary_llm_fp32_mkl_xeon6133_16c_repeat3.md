# CPU LLM FP32 GEMM Summary, repeat=3

| model | backend | threads | ops | gemm count | latency ms | work TFLOP | avg TFLOP/s | util % | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek-MoE-16B | mkl | 16 | 9 | 232 | 724.2241613 | 0.8424846787 | 1.163292698 | 45.44112102 | ok |
| LLaMA-7B | mkl | 16 | 6 | 71 | 1434.373365 | 1.932735283 | 1.347442256 | 52.63446313 | ok |
| Qwen2-7B | mkl | 16 | 7 | 63 | 1536.815797 | 2.149631132 | 1.39875653 | 54.63892696 | ok |
