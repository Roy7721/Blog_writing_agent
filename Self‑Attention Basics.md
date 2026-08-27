# Self‑Attention Basics

## What is Self‑Attention
- Inputs interact via weighted similarity scores: each token generates a query, key, and value vector; the dot product of queries with all keys yields similarity scores that quantify how related each token is to every other token in the sequence.  

- Scores determine how much each token attends to others: the raw scores are scaled and passed through a softmax, producing attention weights that sum to one and serve as coefficients for mixing the value vectors.  

- Produces context‑aware token representations: the weighted sum of values creates a new representation for each token that incorporates information from the entire input, enabling the model to capture long‑range dependencies without recurrence.

## Attention Mechanism
- **Query**: each token’s representation is multiplied by a learned weight matrix Wᴽ, producing a query vector that captures what the token is looking for in other positions.  
- **Key**: the same input is projected with a separate matrix Wᴷ, yielding a key vector that encodes the content of each token for matching against queries.  
- **Value**: a third projection Wᵛ transforms the input into a value vector, which carries the information to be aggregated when a query matches a key.  
- The attention scores are computed as the dot product of query and key vectors, scaled by 1/√dₖ (where dₖ is the key dimension) to stabilize gradients, then passed through softmax to produce weights that blend the value vectors.

> **[FIGURE NOT GENERATED]** Illustrates the attention computation pipeline.
>
> **Alt:** Flow diagram of query, key, value computation and scaled dot‑product attention
>
> **Prompt:** Clean flat vector diagram on white background: labeled boxes for Input Sequence, Linear Projection to Query, Key, Value, Matrices Q,K,V, Dot‑Product QK^T, Scaling by sqrt(d_k), Softmax, Weighted Sum with V, Output Sequence. Arrows connect each step. Max 6 short labels: Input, Q, K, V, Attention, Output. No paragraphs, no people, no logos.
>
> **Error:** all image models failed -> gemini-3.1-flash-image: 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and  | gemini-3-pro-image: 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and  | gemini-2.5-flash-image: 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and 


## Multi‑Head Design
- Each head learns a distinct sub‑space of the token relationships, allowing the model to capture different types of dependencies (e.g., syntactic vs. semantic) simultaneously.  
- All heads operate in parallel, sharing the same input embeddings but applying separate learned projection matrices, which keeps the computational cost comparable to a single large attention matrix.  
- The individual head outputs are concatenated along the feature dimension and then passed through a final linear projection, merging the diverse perspectives into a unified representation that the downstream layers can exploit.

> **[FIGURE NOT GENERATED]** Shows how multi‑head attention aggregates multiple representations.
>
> **Alt:** Architecture diagram showing multiple parallel attention heads and concatenation
>
> **Prompt:** Clean flat vector diagram on white background: Boxes for Input Embedding, split into N head projections, each head with Q, K, V, Attention, Output; arrows from each head to a Concatenate box, then to a Final Linear layer and Output. Max 6 short labels: Heads, Q, K, V, Concatenate, Output. No paragraphs, no people, no logos.
>
> **Error:** all image models failed -> gemini-3.1-flash-image: 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and  | gemini-3-pro-image: 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and  | gemini-2.5-flash-image: 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and 


## Practical Tips
- Use a causal mask to prevent attention to future tokens, ensuring autoregressive behavior in language models.  
- Prefer fused GPU kernels (e.g., FlashAttention) to reduce kernel launch overhead and achieve higher throughput for Q‑K‑V matrix multiplications.  
- Profile memory consumption when increasing the number of attention heads; use tools like `torch.cuda.memory_summary()` to spot bottlenecks and adjust head count or sequence length accordingly.  

```python
def causal_mask(seq_len):
    """Create a lower‑triangular mask for causal attention."""
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
    return mask.to(torch.float32) * -1e9  # large negative value
```
