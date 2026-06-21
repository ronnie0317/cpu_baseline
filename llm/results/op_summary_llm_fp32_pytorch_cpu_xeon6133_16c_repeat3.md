# CPU LLM FP32 GEMM Op Summary, repeat=3

| model | op | backend | threads | shape [M,K,N]xcount | count ms | TFLOP/s | util % | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek-MoE-16B | QKV | pytorch_cpu | 16 | [4096,2048,2048]x3 | 73.04267834 | 1.411218995 | 55.12574199 | ok |
| DeepSeek-MoE-16B | attn_out | pytorch_cpu | 16 | [4096,2048,2048]x1 | 24.33513167 | 1.411939694 | 55.1538943 | ok |
| DeepSeek-MoE-16B | context | pytorch_cpu | 16 | [4096,4096,128]x16 | 66.38361203 | 1.03518737 | 40.43700663 | ok |
| DeepSeek-MoE-16B | routed_ff_l1 | pytorch_cpu | 16 | [384,2048,1407]x128 | 284.2836455 | 0.996422128 | 38.92273937 | ok |
| DeepSeek-MoE-16B | routed_ff_l2 | pytorch_cpu | 16 | [384,1407,2048]x64 | 114.9008119 | 1.232656716 | 48.15065298 | ok |
| DeepSeek-MoE-16B | router | pytorch_cpu | 16 | [4096,2048,64]x1 | 1.204645882 | 0.8913339928 | 34.8177341 | ok |
| DeepSeek-MoE-16B | score | pytorch_cpu | 16 | [4096,128,4096]x16 | 48.28662177 | 1.423157683 | 55.59209698 | ok |
| DeepSeek-MoE-16B | shared_ff_l1 | pytorch_cpu | 16 | [4096,2048,2814]x2 | 65.65305591 | 1.438199187 | 56.17965575 | ok |
| DeepSeek-MoE-16B | shared_ff_l2 | pytorch_cpu | 16 | [4096,2814,2048]x1 | 33.50082164 | 1.40925158 | 55.04888984 | ok |
| LLaMA-7B | QKV | pytorch_cpu | 16 | [4096,4096,4096]x3 | 293.4543528 | 1.405045986 | 54.88460883 | ok |
| LLaMA-7B | attn_out | pytorch_cpu | 16 | [4096,4096,4096]x1 | 97.19026275 | 1.414122666 | 55.23916664 | ok |
| LLaMA-7B | context | pytorch_cpu | 16 | [4096,4096,128]x32 | 132.7416413 | 1.035386878 | 40.44479991 | ok |
| LLaMA-7B | ff_l1 | pytorch_cpu | 16 | [4096,4096,11008]x2 | 497.6023274 | 1.484587861 | 57.99171332 | ok |
| LLaMA-7B | ff_l2 | pytorch_cpu | 16 | [4096,11008,4096]x1 | 259.5982483 | 1.422841602 | 55.57975007 | ok |
| LLaMA-7B | score | pytorch_cpu | 16 | [4096,128,4096]x32 | 97.97069989 | 1.402857728 | 54.79913 | ok |
| Qwen2-7B | KV | pytorch_cpu | 16 | [4096,3584,512]x2 | 24.49216383 | 1.22752613 | 47.95023943 | ok |
| Qwen2-7B | Q | pytorch_cpu | 16 | [4096,3584,3584]x1 | 71.55381391 | 1.470595248 | 57.44512689 | ok |
| Qwen2-7B | attn_out | pytorch_cpu | 16 | [4096,3584,3584]x1 | 71.37508939 | 1.474277646 | 57.58897054 | ok |
| Qwen2-7B | context | pytorch_cpu | 16 | [4096,4096,128]x28 | 119.1827264 | 1.009031157 | 39.41527957 | ok |
| Qwen2-7B | ff_l1 | pytorch_cpu | 16 | [4096,3584,18944]x2 | 752.8426939 | 1.477594906 | 57.71855102 | ok |
| Qwen2-7B | ff_l2 | pytorch_cpu | 16 | [4096,18944,3584]x1 | 376.0498675 | 1.479054543 | 57.77556807 | ok |
| Qwen2-7B | score | pytorch_cpu | 16 | [4096,128,4096]x28 | 84.17646214 | 1.428654534 | 55.80681773 | ok |
