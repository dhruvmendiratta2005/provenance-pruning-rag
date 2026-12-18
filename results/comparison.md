| Run | Method | Qs | EM | F1 | Gold evidence in context | Citation F1 | Context tokens | LLM input tokens | Latency (s) |
|---|---|---|---|---|---|---|---|---|---|
| sprint1_full_context | full_context | 100 | 0.280 | 0.373 | 0.933 | 0.325 | 2,568 | 4,819 | 2.442 |
| sprint1_pruner_b256 | provenance_pruner | 100 | 0.250 | 0.340 | 0.768 | 0.494 | 250 | 2,348 | 1.656 |
| sprint1_pruner_b384 | provenance_pruner | 100 | 0.290 | 0.406 | 0.830 | 0.446 | 379 | 2,482 | 1.692 |
| sprint1_pruner_b512 | provenance_pruner | 100 | 0.310 | 0.422 | 0.867 | 0.470 | 507 | 2,619 | 1.778 |
| sprint1_top_k | top_k | 100 | 0.260 | 0.352 | 0.780 | 0.485 | 375 | 2,480 | 1.630 |
