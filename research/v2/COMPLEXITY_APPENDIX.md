# Technical appendix

Let B be batch size, S padded positions, H hidden width, I feed-forward width, A heads, L applied blocks, G distinct stored blocks, dₑ embedding width, V vocabulary size, P unique trainable parameters, N training reviews, E epochs, and Q deployment reviews. One MAC is a multiply–accumulate. A common FLOP convention assigns two floating-point operations to one MAC.

| Per-batch operation | Leading cost |
|---|---:|
| Embedding gather | O(BS dₑ) memory traffic |
| Optional embedding-width projection | BS dₑH MACs once |
| Q, K, V and output projections | 4BSH² MACs |
| Query–key across all heads | BA S²(H/A) = BS²H MACs |
| Attention–value | BS²H MACs |
| Two FFN matrices | 2BSHI MACs |
| Mask, softmax, normalization, activation | O(BA S² + BSH + BSI) scalar work |

Leading forward block MACs sum to B(4SH² + 2S²H + 2SHI), repeated L times. BERT and ALBERT apply 12 blocks. DistilBERT applies six. For H=768, I=3072, quadratic products are 1/49 of leading dense MACs at S=96 and 1/19 at S=256. The 256/96 full dense ratio is near 2.76. The attention-only ratio is 7.11. Kernels, measurement boundaries, memory traffic and launch overhead can change observed time ratios. At fixed I, H affects quadratic projection and bilinear feed-forward terms separately. If I scales with H, both become O(SH²). The eager kernels exercise padded shapes.

A distinct block contributes approximately 4H² + 2HI stored leading matrix weights, plus biases and normalization. Embedding storage is O(V dₑ + Sₘₐₓ dₑ), with optional type embeddings. ALBERT adds a dₑH input projection. Classification and pooler components add architecture-dependent parameters. BERT has 109,483,778 unique trainable parameters, DistilBERT 66,955,010, and ALBERT 11,685,122. In ALBERT G=1 and L=12. Reusing a weight tensor does not reuse the distinct activations from its separate applications.

Eager attention can materialize O(BA S²) score and probability elements and O(BS(H+I)) hidden/feed-forward activations per application. Inference permits workspace reuse after each layer, so live activation storage can scale with one block plus weights. Training may retain an activation history for L applications, absent checkpoint recomputation. FP32 parameters, gradients, and AdamW's two moment buffers account for approximately 16P bytes when resident, before activations, allocator overhead, temporaries and software state. RSS and the MPS driver cover overlapping parts of unified memory. Sampled maxima can miss short transients.

For a differentiable dense linear map, gradients with respect to its input and weights require two additional products of similar leading arithmetic size to the forward product. This motivates the conventional rough factor of three for such maps, with attention-specific kernels, scalar work and batching outside that approximation. E epochs consume E·ceil(N/B) batches. Total arithmetic scales approximately linearly in E and N at fixed shapes and depth. The optimizer adds O(P) per parameter update, or O(E·ceil(N/B)·P) overall. B changes step count, utilization, and activation footprints. This experiment fixes B=16. Sample-size slopes, sequence ratios and memory peaks measure a finite range and platform. They cannot establish an asymptotic class.

## Conditional uncertainty and amortization

A fresh fit is the seed replicate. Inference passes share the trained weights. The five-seed t intervals assume approximately normal paired differences and summarize sensitivity conditional on one IMDb slice and the seed-generation procedure. Exact two-sided sign flipping assumes sign symmetry and reaches a minimum p of 0.0625 with five pairs. Holm adjusts the ten original-contrast follow-up tests. Review bootstrap intervals hold fits fixed and resample the unique common test reviews within class. The resampling units represent distinct uncertainties and their intervals must not be combined as independent estimates. The seed-ratio bootstrap retains matched cost and accuracy denominators when forming derived efficiency metrics.

Energy per correct review divides phase joules by TP+TN for the same evaluation slice. A simple deployment projection uses fit J + Q × inference J per review for one fit, unchanged test batching and a comparable workload. Loading and idle electricity outside measured phases do not contribute to this expression. The GPU domain is inside the composite chip definition. An external meter and appropriate lifecycle assumptions would be needed to estimate operational electricity and environmental impacts at a broader boundary.
