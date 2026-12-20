# Profile 250 on eight Arc Pro B70 cards

These are aggregate observations from the integrated worker tested on 19 December 2026. The model was DeepSeek V4.1 Flash 1214 UD-Q4_K_XL with Q8_0 DSpark, 150 fixed experts in each of layers 22–39, residual DPAS prefill and FP32 exchange. The executable used attention mask 1, verifier mask 3276 and a 0.45 draft cutoff. The local expert selection, CPU policy and warm caches affect absolute performance. The repository supplies a neutral bank and leaves CPU policy to the operator.

## Extending a 16,384-token prefix

Time to first token starts at request submission on a loaded worker. The last row measures both responses through completion. The solo baseline is the mean of two earlier controls without the shortening optimization. The mixed baseline comes from an earlier paired run. The integrated column contains single confirmations on the same inputs with matching outputs. Several changes separate the versions.

| Workload | Previous (s) | Integrated (s) |
| --- | ---: | ---: |
| Solo, 4,097 new tokens | 15.572 | 9.245 |
| Solo, 16,385 new tokens | 62.600 | 29.520 |
| 4,097 new tokens during another 4,608-token answer | 82.457 | 18.078 |
| Both responses complete | 97.389 | 55.707 |

The existing stream's p95 gap between visible frames grew from 0.190 to 0.670 s. Its largest observed gap grew from 0.200 to 1.008 s. These gaps can include multiple tokens. Applications that need uninterrupted streaming should test their workload under contention.

With three other owners each generating 1,152 tokens, the fourth owner's first token arrived in 18.110 s. Existing streams delivered 23.75–23.82 tokens/s each and matched their separate controls. In a separate cancellation test, the worker discarded the interrupted prefill, preserved the neighbouring answer and accepted a subsequent continuation.

## Capacity and reuse

Two short requests using the 512K client setting each held a 262,144-token physical lease. Each continuation reused 148 tokens. The original harness expected a queue-exit record for immediate admission and failed that assertion. Inspection of the committed requests, active leases, responses and separate controls confirmed that neither request had to wait. The queue-exit record is written only for a waiter.

| Reaching 266,241 input tokens | Reused | Added | Time to first token (s) |
| --- | ---: | ---: | ---: |
| Archived cold control | 0 | 266,241 | 250.175 |
| Growth with another owner | 262,144 | 4,097 | 33.199 |
| Direct growth | 261,888 | 4,353 | 14.159 |

Growth under contention included 12.318 s waiting and 7.210 s moving state. Direct growth started 256 rows earlier with no competing owner. Both outputs matched all 128 generated tokens of the cold control. The longest actual input in this test was 266,241 tokens. A 512K setting advertises the combined input and output budget.

## Decoder and correctness checks

Solo decode after the first token reached 95.30 tokens/s on one 4,096-token output and 106.99 tokens/s on a 1,739-token coding answer with 16K input. Acceptance depends on the task. These observations cover two inputs and give no guarantee of a particular rate.

The 32K startup comparison matched across all eight ranks. Verification compared 2,585,600 logits across four widths, plus predictions and sampler state. Output parity measures reproducibility. One separate ordered-retrieval case still returned the five checkpoints in the wrong order in both versions.

The [live guide](../../LIVE.md) covers the host tests, build, protocol and resource limits. Host tests use synthetic histories and simulated devices. Recheck parity, health, placement and latency on the target hardware.
