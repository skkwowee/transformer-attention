"""
Transformer Implementation (PyTorch)

Based on "Attention Is All You Need" (Vaswani et al., 2017)
https://arxiv.org/abs/1706.03762

This file maps directly to Figure 1 in the paper. Each class is annotated
with which box in the figure it corresponds to.

FIGURE 1 OVERVIEW:
==================

    ENCODER (left)              DECODER (right)
    ─────────────────           ─────────────────

                                Output Probabilities
                                       ↑
                                   [Softmax]
                                       ↑
                                   [Linear]
                                       ↑
    ┌─────────────┐ Nx         ┌─────────────┐ Nx
    │ Add & Norm  │←──┐        │ Add & Norm  │←──┐
    │ Feed Forward│   │        │ Feed Forward│   │
    │ Add & Norm  │←┐ │        │ Add & Norm  │←┐ │
    │ Multi-Head  │ │ │        │ Multi-Head  │ │ │ ← cross-attention (K,V from encoder)
    │ Attention   │─┘ │        │ Attention   │─┘ │
    └─────────────┘───┘        │ Add & Norm  │←┐ │
           ↑                   │ Masked MHA  │ │ │ ← causal self-attention
           │                   └─────────────┘─┴─┘
    [+ Pos Encoding]                  ↑
           ↑                   [+ Pos Encoding]
    [Input Embedding]                 ↑
           ↑                   [Output Embedding]
        Inputs                        ↑
                               Outputs (shifted right)
"""

# ═══════════════════════════════════════════════════════════════════════════════
# IMPORTS
# ═══════════════════════════════════════════════════════════════════════════════

import torch                    # PyTorch - the deep learning framework
import torch.nn as nn           # nn contains building blocks (Linear, Embedding, etc.)
import torch.nn.functional as F # F contains functions (softmax, relu, etc.)
import math                     # We need sqrt and log for scaling/positional encoding


# ═══════════════════════════════════════════════════════════════════════════════
# SCALED DOT-PRODUCT ATTENTION (Figure 2 left in paper)
# ═══════════════════════════════════════════════════════════════════════════════
#
#    ┌─────────┐
#    │ Softmax │
#    └────┬────┘
#         │
#    ┌────┴────┐
#    │ Scale   │  ← divide by √d_k
#    └────┬────┘
#         │
#    ┌────┴────┐
#    │ MatMul  │  ← Q @ K^T
#    └────┬────┘
#        ╱ ╲
#       Q   K   V
#
# ═══════════════════════════════════════════════════════════════════════════════

def scaled_dot_product_attention(
    query: torch.Tensor,    # Q: "What am I looking for?" - shape (batch, heads, seq_q, d_k)
    key: torch.Tensor,      # K: "What do I have to offer?" - shape (batch, heads, seq_k, d_k)
    value: torch.Tensor,    # V: "What do I return if matched?" - shape (batch, heads, seq_k, d_v)
    mask: torch.Tensor | None = None,     # Optional mask to hide certain positions
    dropout: nn.Dropout | None = None,    # Optional dropout for regularization
) -> tuple[torch.Tensor, torch.Tensor]:   # Returns (output, attention_weights)
    """
    Attention(Q, K, V) = softmax(QK^T / √d_k) V

    This is the CORE operation of the Transformer. Think of it as:
    1. Compare each query against all keys (dot product = similarity)
    2. Turn similarities into probabilities (softmax)
    3. Use probabilities to take weighted average of values

    It's like a "soft" dictionary lookup - instead of exact match,
    we get a blend of all values weighted by how well keys match the query.
    """

    # ─────────────────────────────────────────────────────────────────────────
    # Get the dimension of keys (d_k) - we need this for scaling
    # ─────────────────────────────────────────────────────────────────────────
    d_k = query.size(-1)  # .size(-1) gets the last dimension, which is d_k
                          # Example: if query is (2, 8, 10, 64), d_k = 64

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 1: Compute raw attention scores via matrix multiplication
    # ─────────────────────────────────────────────────────────────────────────
    # query shape: (batch, heads, seq_q, d_k)
    # key shape:   (batch, heads, seq_k, d_k)
    #
    # We want to compare each query position with each key position.
    # To do this, we transpose the last two dims of key: (batch, heads, d_k, seq_k)
    # Then matmul: (batch, heads, seq_q, d_k) @ (batch, heads, d_k, seq_k)
    #            = (batch, heads, seq_q, seq_k)
    #
    # Result: scores[b, h, i, j] = how much query position i attends to key position j
    scores = torch.matmul(query, key.transpose(-2, -1))
    # .transpose(-2, -1) swaps the last two dimensions
    # Before: (batch, heads, seq_k, d_k)
    # After:  (batch, heads, d_k, seq_k)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 2: Scale by √d_k
    # ─────────────────────────────────────────────────────────────────────────
    # WHY SCALE? Dot products grow with dimension size.
    # If d_k=64, and q,k have unit variance, then q·k has variance ≈ 64.
    # Large values → softmax saturates → gradients vanish.
    # Dividing by √d_k keeps variance ≈ 1.
    #
    # math.sqrt(d_k) computes √d_k (e.g., √64 = 8)
    scores = scores / math.sqrt(d_k)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 3: Apply mask (if provided)
    # ─────────────────────────────────────────────────────────────────────────
    # Masks are used for:
    # 1. CAUSAL MASKING: Prevent decoder from seeing future tokens
    # 2. PADDING MASKING: Ignore padding tokens in variable-length batches
    #
    # mask has 1s for "allowed" positions and 0s for "forbidden" positions.
    # We set forbidden positions to -infinity, so softmax gives them 0 weight.
    if mask is not None:
        # masked_fill replaces values where condition is True
        # Where mask == 0 (forbidden), replace score with -infinity
        scores = scores.masked_fill(mask == 0, float('-inf'))
        # After softmax, e^(-inf) = 0, so these positions get zero attention

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 4: Softmax to convert scores to probabilities
    # ─────────────────────────────────────────────────────────────────────────
    # softmax(x)_i = e^(x_i) / Σ_j e^(x_j)
    #
    # dim=-1 means apply softmax across the last dimension (seq_k)
    # This ensures for each query position, weights across all keys sum to 1.
    #
    # Before: scores can be any real numbers
    # After: attention_weights are in [0,1] and sum to 1 across keys
    attention_weights = F.softmax(scores, dim=-1)
    # Shape: (batch, heads, seq_q, seq_k)
    # attention_weights[b, h, i, :] sums to 1.0

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 5: Apply dropout (if provided) - REGULARIZATION
    # ─────────────────────────────────────────────────────────────────────────
    # Dropout randomly zeros out some attention weights during training.
    # This prevents the model from relying too heavily on specific connections.
    # At test time, dropout is disabled (via model.eval()).
    if dropout is not None:
        attention_weights = dropout(attention_weights)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 6: Weighted sum of values
    # ─────────────────────────────────────────────────────────────────────────
    # attention_weights: (batch, heads, seq_q, seq_k) - how much to weight each value
    # value:             (batch, heads, seq_k, d_v)   - the values to aggregate
    #
    # Matrix multiply: (batch, heads, seq_q, seq_k) @ (batch, heads, seq_k, d_v)
    #                = (batch, heads, seq_q, d_v)
    #
    # For each query position i:
    #   output[i] = Σ_j attention_weights[i,j] * value[j]
    # This is the weighted combination of all values, where weights = attention.
    output = torch.matmul(attention_weights, value)
    # Shape: (batch, heads, seq_q, d_v)

    # Return both the output and the attention weights
    # (weights are useful for visualization/interpretability)
    return output, attention_weights


# ═══════════════════════════════════════════════════════════════════════════════
# MULTI-HEAD ATTENTION (Figure 2 right in paper)
# ═══════════════════════════════════════════════════════════════════════════════
#
#  This is the ORANGE BOX in Figure 1 ("Multi-Head Attention")
#
#           ┌──────────┐
#           │ Linear   │  ← W_o: concat heads back to d_model
#           └────┬─────┘
#                │
#           ┌────┴────┐
#           │ Concat  │   ← concatenate all heads
#           └────┬────┘
#         ╱      │      ╲
#    ┌───┴───┬───┴───┬───┴───┐
#    │ head₁ │ head₂ │ ... h │  ← parallel attention
#    └───┬───┴───┬───┴───┬───┘
#        │       │       │
#    ┌───┴───┬───┴───┬───┴───┐
#    │Linear │Linear │Linear │  ← W_q, W_k, W_v per head
#    └───┬───┴───┬───┴───┬───┘
#        V       K       Q
#
# ═══════════════════════════════════════════════════════════════════════════════

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention allows the model to attend to different aspects
    of the input simultaneously.

    WHY MULTIPLE HEADS?
    - One head might learn to attend to syntactic relationships
    - Another might attend to semantic similarity
    - Another might track coreference (pronouns → nouns)
    - etc.

    Instead of one 512-dim attention, we do 8 parallel 64-dim attentions,
    then concatenate the results. Same total compute, more expressiveness.

    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) @ W_o
    where head_i = Attention(Q @ W_q_i, K @ W_k_i, V @ W_v_i)
    """

    def __init__(
        self,
        d_model: int,           # Model dimension (e.g., 512 in the paper)
        num_heads: int,         # Number of attention heads (e.g., 8)
        dropout: float = 0.1    # Dropout probability
    ):
        # ─────────────────────────────────────────────────────────────────────
        # Call parent class (nn.Module) constructor - required for PyTorch
        # ─────────────────────────────────────────────────────────────────────
        super().__init__()

        # ─────────────────────────────────────────────────────────────────────
        # Validate that d_model is divisible by num_heads
        # ─────────────────────────────────────────────────────────────────────
        # We split d_model across heads, so 512 / 8 = 64 dims per head.
        # If not divisible, we can't split evenly!
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        # assert raises an error if the condition is False

        # ─────────────────────────────────────────────────────────────────────
        # Store hyperparameters as instance variables
        # ─────────────────────────────────────────────────────────────────────
        self.d_model = d_model          # Total model dimension (e.g., 512)
        self.num_heads = num_heads      # Number of heads (e.g., 8)
        self.d_k = d_model // num_heads # Dimension per head (e.g., 512/8 = 64)
        # // is integer division (floor division)

        # ─────────────────────────────────────────────────────────────────────
        # Create the learned projection matrices (Linear layers)
        # ─────────────────────────────────────────────────────────────────────
        # nn.Linear(in_features, out_features) creates a learnable matrix W and bias b
        # It computes: output = input @ W.T + b
        #
        # EFFICIENCY TRICK: Instead of 8 separate (512→64) projections per head,
        # we use one big (512→512) projection, then reshape to split into heads.
        # Mathematically equivalent, but faster on GPU (one big matmul vs many small).

        self.W_q = nn.Linear(d_model, d_model)  # Projects input to queries
        # Input: (batch, seq, 512) → Output: (batch, seq, 512)
        # Then we'll reshape 512 → 8 heads × 64 dims

        self.W_k = nn.Linear(d_model, d_model)  # Projects input to keys
        self.W_v = nn.Linear(d_model, d_model)  # Projects input to values
        self.W_o = nn.Linear(d_model, d_model)  # Projects concatenated heads back
        # After attention, we have 8 heads × 64 dims = 512 dims
        # W_o projects this back to d_model (512) for the next layer

        # ─────────────────────────────────────────────────────────────────────
        # Dropout layer for regularization
        # ─────────────────────────────────────────────────────────────────────
        self.dropout = nn.Dropout(dropout)
        # During training, randomly zeros elements with probability `dropout`
        # During eval (model.eval()), does nothing

    def forward(
        self,
        query: torch.Tensor,    # Shape: (batch, seq_len, d_model)
        key: torch.Tensor,      # Shape: (batch, seq_len, d_model)
        value: torch.Tensor,    # Shape: (batch, seq_len, d_model)
        mask: torch.Tensor | None = None,  # Optional attention mask
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through multi-head attention.

        SELF-ATTENTION: query = key = value = same input
            → Each position attends to all positions in the same sequence

        CROSS-ATTENTION: query from decoder, key & value from encoder
            → Decoder positions attend to encoder positions
            → This is how the decoder "reads" the encoded input
        """
        # ─────────────────────────────────────────────────────────────────────
        # Get batch size for later reshaping
        # ─────────────────────────────────────────────────────────────────────
        batch_size = query.size(0)  # .size(0) gets first dimension
        # If query is (32, 10, 512), batch_size = 32

        # ─────────────────────────────────────────────────────────────────────
        # STEP 1: Apply linear projections to get Q, K, V
        # ─────────────────────────────────────────────────────────────────────
        # Each Linear layer: (batch, seq, d_model) → (batch, seq, d_model)
        # The projection matrices are learned during training.
        Q = self.W_q(query)  # Query projection: what am I looking for?
        K = self.W_k(key)    # Key projection: what do I contain?
        V = self.W_v(value)  # Value projection: what do I return?
        # All shapes: (batch, seq, d_model), e.g., (32, 10, 512)

        # ─────────────────────────────────────────────────────────────────────
        # STEP 2: Reshape to separate heads
        # ─────────────────────────────────────────────────────────────────────
        # We need to go from (batch, seq, d_model) to (batch, heads, seq, d_k)
        # so each head can do attention independently.
        #
        # .view() reshapes the tensor (must have same total elements)
        # .transpose() swaps dimensions
        #
        # Example with batch=32, seq=10, d_model=512, heads=8, d_k=64:
        #   (32, 10, 512)
        #   → .view(32, 10, 8, 64)           # split 512 into 8 × 64
        #   → (32, 10, 8, 64)
        #   → .transpose(1, 2)               # swap seq and heads dims
        #   → (32, 8, 10, 64)

        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        # -1 means "infer this dimension" (it will be seq_len)
        # .view(batch, seq, heads, d_k) then .transpose to (batch, heads, seq, d_k)

        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        # All shapes now: (batch, heads, seq, d_k), e.g., (32, 8, 10, 64)

        # ─────────────────────────────────────────────────────────────────────
        # STEP 3: Apply scaled dot-product attention
        # ─────────────────────────────────────────────────────────────────────
        # Each head does attention independently and in parallel.
        # The "heads" dimension is treated like a batch dimension by matmul.
        attn_output, attn_weights = scaled_dot_product_attention(
            Q, K, V,            # Our reshaped Q, K, V
            mask=mask,          # Pass through the mask
            dropout=self.dropout # Pass through dropout
        )
        # attn_output shape: (batch, heads, seq, d_k), e.g., (32, 8, 10, 64)
        # attn_weights shape: (batch, heads, seq_q, seq_k), e.g., (32, 8, 10, 10)

        # ─────────────────────────────────────────────────────────────────────
        # STEP 4: Concatenate heads back together
        # ─────────────────────────────────────────────────────────────────────
        # We need to go from (batch, heads, seq, d_k) back to (batch, seq, d_model)
        #
        # .transpose(1, 2): swap heads and seq → (batch, seq, heads, d_k)
        # .contiguous(): ensure memory is laid out contiguously (required for .view)
        # .view(): flatten last two dims → (batch, seq, heads * d_k) = (batch, seq, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )
        # Example: (32, 8, 10, 64) → (32, 10, 8, 64) → (32, 10, 512)

        # WHY .contiguous()?
        # After transpose, the tensor's memory layout may not be contiguous.
        # .view() requires contiguous memory, so we call .contiguous() first.

        # ─────────────────────────────────────────────────────────────────────
        # STEP 5: Final output projection
        # ─────────────────────────────────────────────────────────────────────
        # W_o mixes information across heads.
        # This allows the model to combine what different heads learned.
        output = self.W_o(attn_output)
        # Shape: (batch, seq, d_model), e.g., (32, 10, 512)

        return output, attn_weights


# ═══════════════════════════════════════════════════════════════════════════════
# POSITION-WISE FEED-FORWARD NETWORK (Section 3.3 in paper)
# ═══════════════════════════════════════════════════════════════════════════════
#
#  This is the BLUE BOX in Figure 1 ("Feed Forward")
#
#    FFN(x) = max(0, xW₁ + b₁)W₂ + b₂
#           = ReLU(x @ W1 + b1) @ W2 + b2
#
#           ┌──────────┐
#    out ←  │ Linear₂  │  (d_ff → d_model)     e.g., 2048 → 512
#           └────┬─────┘
#                │
#           ┌────┴────┐
#           │  ReLU   │   max(0, x) - introduces non-linearity
#           └────┬────┘
#                │
#           ┌────┴────┐
#    in  →  │ Linear₁ │  (d_model → d_ff)      e.g., 512 → 2048
#           └─────────┘
#
#  Applied to each position separately and identically (same weights).
#  d_ff is typically 4 * d_model (2048 for d_model=512)
#
# ═══════════════════════════════════════════════════════════════════════════════

class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.

    WHY IS THIS NEEDED?
    - Attention only does weighted averaging - it's a LINEAR operation on values
    - FFN adds NON-LINEARITY (via ReLU), allowing the model to learn complex functions
    - Think: Attention = "gather information", FFN = "process information"

    "Position-wise" means the same FFN is applied to each position independently.
    Position 0 goes through FFN, position 1 goes through the SAME FFN, etc.
    It's like applying a shared MLP to each token separately.
    """

    def __init__(
        self,
        d_model: int,           # Input/output dimension (e.g., 512)
        d_ff: int,              # Hidden dimension (e.g., 2048 = 4 × 512)
        dropout: float = 0.1    # Dropout probability
    ):
        super().__init__()  # Initialize parent nn.Module

        # ─────────────────────────────────────────────────────────────────────
        # Create the two linear layers
        # ─────────────────────────────────────────────────────────────────────
        self.linear1 = nn.Linear(d_model, d_ff)   # Expand: 512 → 2048
        self.linear2 = nn.Linear(d_ff, d_model)   # Contract: 2048 → 512
        # Why expand then contract?
        # The larger hidden layer (d_ff) gives the network more capacity
        # to learn complex transformations before projecting back down.

        self.dropout = nn.Dropout(dropout)  # Regularization

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: x → Linear1 → ReLU → Dropout → Linear2 → output

        x shape: (batch, seq, d_model)
        """
        # ─────────────────────────────────────────────────────────────────────
        # Apply FFN: expand → activate → dropout → contract
        # ─────────────────────────────────────────────────────────────────────
        # self.linear1(x): (batch, seq, 512) → (batch, seq, 2048)
        # F.relu(...): applies ReLU element-wise: max(0, x)
        # self.dropout(...): randomly zeros elements during training
        # self.linear2(...): (batch, seq, 2048) → (batch, seq, 512)
        return self.linear2(self.dropout(F.relu(self.linear1(x))))

        # Equivalent step-by-step:
        # x = self.linear1(x)       # (batch, seq, d_model) → (batch, seq, d_ff)
        # x = F.relu(x)             # Non-linearity: negative values become 0
        # x = self.dropout(x)       # Regularization
        # x = self.linear2(x)       # (batch, seq, d_ff) → (batch, seq, d_model)
        # return x


# ═══════════════════════════════════════════════════════════════════════════════
# POSITIONAL ENCODING (Section 3.5 in paper)
# ═══════════════════════════════════════════════════════════════════════════════
#
#  This is the SINE WAVE SYMBOL (⌇) in Figure 1 ("Positional Encoding")
#
#  PROBLEM: Attention treats input as a SET, not a SEQUENCE.
#           "The cat sat" and "sat cat The" would look identical!
#
#  SOLUTION: Add position information to the embeddings.
#
#  We use sinusoidal functions at different frequencies:
#    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))   ← even indices
#    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))   ← odd indices
#
#  WHY SINUSOIDS?
#  1. For any fixed offset k, PE(pos+k) is a linear function of PE(pos)
#     → The model can learn to attend to relative positions
#  2. Works for any sequence length (no learned params to limit length)
#  3. Unique encoding for each position
#
# ═══════════════════════════════════════════════════════════════════════════════

class PositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding.

    Adds position information to token embeddings.
    After this, the embedding for "cat" at position 0 is DIFFERENT
    from the embedding for "cat" at position 5.
    """

    def __init__(
        self,
        d_model: int,           # Embedding dimension (e.g., 512)
        max_len: int = 5000,    # Maximum sequence length we'll support
        dropout: float = 0.1    # Dropout probability
    ):
        super().__init__()  # Initialize parent

        self.dropout = nn.Dropout(dropout)

        # ─────────────────────────────────────────────────────────────────────
        # Precompute the positional encoding matrix
        # ─────────────────────────────────────────────────────────────────────
        # We'll compute PE for all positions 0 to max_len-1 upfront.
        # This matrix is fixed (not learned), so we store it as a "buffer".

        # Create empty matrix: (max_len, d_model), e.g., (5000, 512)
        pe = torch.zeros(max_len, d_model)

        # Create position indices: [0, 1, 2, ..., max_len-1]
        # Shape: (max_len, 1) for broadcasting
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # torch.arange(0, 5000) → tensor([0., 1., 2., ..., 4999.])
        # .unsqueeze(1) adds a dimension: (5000,) → (5000, 1)

        # ─────────────────────────────────────────────────────────────────────
        # Compute the "div_term": 10000^(2i/d_model) = e^(2i * -ln(10000)/d_model)
        # ─────────────────────────────────────────────────────────────────────
        # For numerical stability, we compute in log space:
        # 10000^(2i/d_model) = exp(2i * log(10000) / d_model)
        # And we want the reciprocal (for division), so we negate:
        # 1 / 10000^(2i/d_model) = exp(-2i * log(10000) / d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()  # [0, 2, 4, ..., d_model-2]
            * (-math.log(10000.0) / d_model)     # multiply by -ln(10000)/d_model
        )
        # Shape: (d_model // 2,), e.g., (256,) for d_model=512
        # div_term[i] = 1 / 10000^(2i/d_model)

        # torch.arange(0, d_model, 2) creates [0, 2, 4, 6, ..., 510] for d_model=512
        # These are the indices for even dimensions

        # ─────────────────────────────────────────────────────────────────────
        # Fill in the positional encoding matrix
        # ─────────────────────────────────────────────────────────────────────
        # pe[:, 0::2] selects all rows, columns 0, 2, 4, ... (even indices)
        # pe[:, 1::2] selects all rows, columns 1, 3, 5, ... (odd indices)

        # position * div_term broadcasts:
        # (5000, 1) * (256,) → (5000, 256)
        # This gives us pos / 10000^(2i/d_model) for each position and dimension

        pe[:, 0::2] = torch.sin(position * div_term)  # sin for even indices
        pe[:, 1::2] = torch.cos(position * div_term)  # cos for odd indices
        # pe shape: (5000, 512)

        # ─────────────────────────────────────────────────────────────────────
        # Add batch dimension and register as buffer
        # ─────────────────────────────────────────────────────────────────────
        pe = pe.unsqueeze(0)  # (max_len, d_model) → (1, max_len, d_model)
        # The 1 is a batch dimension that will broadcast to any batch size

        # register_buffer:
        # - Saves the tensor with the model (in state_dict)
        # - NOT a learnable parameter (no gradient)
        # - Moves to GPU/CPU with the model
        self.register_buffer('pe', pe)
        # Now we can access it as self.pe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input embeddings.

        x: (batch, seq_len, d_model) - token embeddings
        returns: x + positional_encoding
        """
        # ─────────────────────────────────────────────────────────────────────
        # Add positional encoding to input
        # ─────────────────────────────────────────────────────────────────────
        # self.pe: (1, max_len, d_model)
        # self.pe[:, :x.size(1)]: slice to match input sequence length
        #   - x.size(1) is the sequence length of the input
        #   - This selects positions 0 to seq_len-1
        #
        # Broadcasting: (batch, seq, d_model) + (1, seq, d_model) → (batch, seq, d_model)
        x = x + self.pe[:, :x.size(1)]
        # The 1 in the batch dim broadcasts to match any batch size

        # Apply dropout (regularization on the sum of embedding + position)
        return self.dropout(x)


# ═══════════════════════════════════════════════════════════════════════════════
# ENCODER LAYER (One "Nx" block on the left side of Figure 1)
# ═══════════════════════════════════════════════════════════════════════════════
#
#           ┌─────────────┐
#    out ←  │ Add & Norm  │←─────────────┐
#           └──────┬──────┘              │ residual connection
#                  │                     │
#           ┌──────┴──────┐              │
#           │ Feed Forward│              │
#           └──────┬──────┘              │
#                  │                     │
#           ┌──────┴──────┐              │
#           │ Add & Norm  │←────────┐    │
#           └──────┬──────┘         │    │
#                  │                │ residual connection
#           ┌──────┴──────┐         │    │
#           │ Multi-Head  │         │    │
#           │ Attention   │         │    │
#           └──────┬──────┘         │    │
#                  │                │    │
#    in  → ────────┴────────────────┴────┘
#
#  This is SELF-ATTENTION: Q = K = V = input
#  Each position can attend to ALL positions (no masking).
#
# ═══════════════════════════════════════════════════════════════════════════════

class EncoderLayer(nn.Module):
    """
    One encoder layer = Self-Attention + Feed-Forward.

    The encoder stack has N of these layers stacked (N=6 in the paper).
    Each layer refines the representations from the previous layer.

    KEY FEATURES:
    1. Self-attention: each position attends to all positions
    2. Residual connections: input is added to sublayer output
    3. Layer normalization: normalizes across the d_model dimension
    """

    def __init__(
        self,
        d_model: int,           # Model dimension (e.g., 512)
        num_heads: int,         # Number of attention heads (e.g., 8)
        d_ff: int,              # FFN hidden dimension (e.g., 2048)
        dropout: float = 0.1    # Dropout probability
    ):
        super().__init__()

        # ─────────────────────────────────────────────────────────────────────
        # Sub-layer 1: Multi-head self-attention
        # ─────────────────────────────────────────────────────────────────────
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)  # Layer normalization
        # LayerNorm normalizes across the d_model dimension:
        # For each position, subtract mean and divide by std across the 512 dims

        # ─────────────────────────────────────────────────────────────────────
        # Sub-layer 2: Position-wise feed-forward network
        # ─────────────────────────────────────────────────────────────────────
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,                    # Input: (batch, seq, d_model)
        mask: torch.Tensor | None = None    # Optional padding mask
    ) -> torch.Tensor:
        """
        Forward pass through one encoder layer.

        Each sublayer has the pattern:
            output = LayerNorm(x + Dropout(Sublayer(x)))
        This is "Post-LN" (normalize after residual add).
        """
        # ─────────────────────────────────────────────────────────────────────
        # SUB-LAYER 1: Self-Attention with residual & norm
        # ─────────────────────────────────────────────────────────────────────
        # Self-attention: Q, K, V are all the same input x
        attn_output, _ = self.self_attention(x, x, x, mask)
        # attn_output shape: (batch, seq, d_model)
        # _ is attention weights (we don't need them here)

        # Residual connection: add input to output
        # Then layer norm: normalize across d_model dimension
        x = self.norm1(x + self.dropout(attn_output))
        # Residual connections help with:
        # 1. Gradient flow (gradients can flow directly through the + )
        # 2. Allow the layer to learn "identity + small changes"

        # ─────────────────────────────────────────────────────────────────────
        # SUB-LAYER 2: Feed-Forward with residual & norm
        # ─────────────────────────────────────────────────────────────────────
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))

        return x  # Shape: (batch, seq, d_model)


# ═══════════════════════════════════════════════════════════════════════════════
# DECODER LAYER (One "Nx" block on the right side of Figure 1)
# ═══════════════════════════════════════════════════════════════════════════════
#
#           ┌─────────────┐
#    out ←  │ Add & Norm  │←─────────────────────┐
#           └──────┬──────┘                      │
#                  │                             │ residual
#           ┌──────┴──────┐                      │
#           │ Feed Forward│                      │
#           └──────┬──────┘                      │
#                  │                             │
#           ┌──────┴──────┐                      │
#           │ Add & Norm  │←────────────────┐    │
#           └──────┬──────┘                 │    │
#                  │                        │ residual
#           ┌──────┴──────┐                 │    │
#           │ Multi-Head  │  ← CROSS-ATTENTION   │
#           │ Attention   │    (Q: decoder,      │
#           └──────┬──────┘     K,V: encoder)    │
#                  │                        │    │
#           ┌──────┴──────┐                 │    │
#           │ Add & Norm  │←───────────┐    │    │
#           └──────┬──────┘            │    │    │
#                  │                   │ residual│
#           ┌──────┴──────┐            │    │    │
#           │Masked Multi-│  ← CAUSAL SELF-ATTENTION
#           │Head Attention│   (can only see past)  │
#           └──────┬──────┘            │    │    │
#                  │                   │    │    │
#    in  → ────────┴───────────────────┴────┴────┘
#
# ═══════════════════════════════════════════════════════════════════════════════

class DecoderLayer(nn.Module):
    """
    One decoder layer = Masked Self-Attention + Cross-Attention + Feed-Forward.

    The decoder stack has N of these layers (N=6 in the paper).

    KEY DIFFERENCES FROM ENCODER:
    1. MASKED self-attention: position i can only see positions 0..i (causal)
    2. CROSS-attention: attends to encoder output (this is how decoder "reads" the input)
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1
    ):
        super().__init__()

        # ─────────────────────────────────────────────────────────────────────
        # Sub-layer 1: Masked multi-head self-attention (CAUSAL)
        # ─────────────────────────────────────────────────────────────────────
        # "Masked" = we apply a causal mask so position i can't see positions > i
        # This prevents the decoder from "cheating" by looking at future tokens
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # ─────────────────────────────────────────────────────────────────────
        # Sub-layer 2: Multi-head cross-attention (attends to encoder output)
        # ─────────────────────────────────────────────────────────────────────
        # Cross-attention: Q comes from decoder, K and V come from encoder
        # This is how the decoder "looks at" the source sequence
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # ─────────────────────────────────────────────────────────────────────
        # Sub-layer 3: Position-wise feed-forward network
        # ─────────────────────────────────────────────────────────────────────
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm3 = nn.LayerNorm(d_model)  # Note: 3 norms for 3 sublayers

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,                        # Decoder input: (batch, tgt_seq, d_model)
        encoder_output: torch.Tensor,           # From encoder: (batch, src_seq, d_model)
        src_mask: torch.Tensor | None = None,   # Mask for encoder output (padding)
        tgt_mask: torch.Tensor | None = None,   # Causal mask for decoder
    ) -> torch.Tensor:
        """
        Forward pass through one decoder layer.
        """
        # ─────────────────────────────────────────────────────────────────────
        # SUB-LAYER 1: Masked self-attention (CAUSAL)
        # ─────────────────────────────────────────────────────────────────────
        # Q = K = V = x (decoder input)
        # tgt_mask is the causal mask preventing attention to future positions
        attn_output, _ = self.self_attention(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))

        # After this, each decoder position has gathered info from past positions

        # ─────────────────────────────────────────────────────────────────────
        # SUB-LAYER 2: Cross-attention (attends to encoder)
        # ─────────────────────────────────────────────────────────────────────
        # Q = x (from decoder)
        # K = V = encoder_output (from encoder)
        # This is how the decoder "reads" the source sequence!
        attn_output, _ = self.cross_attention(
            x,                  # Query: what the decoder is looking for
            encoder_output,     # Key: what the encoder has to offer
            encoder_output,     # Value: what to retrieve from encoder
            src_mask            # Mask for padding in source
        )
        x = self.norm2(x + self.dropout(attn_output))

        # After this, each decoder position has info from:
        # 1. Past decoder positions (from self-attention)
        # 2. All encoder positions (from cross-attention)

        # ─────────────────────────────────────────────────────────────────────
        # SUB-LAYER 3: Feed-forward
        # ─────────────────────────────────────────────────────────────────────
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))

        return x  # Shape: (batch, tgt_seq, d_model)


# ═══════════════════════════════════════════════════════════════════════════════
# FULL TRANSFORMER (Complete Figure 1)
# ═══════════════════════════════════════════════════════════════════════════════

class Transformer(nn.Module):
    """
    The complete Transformer model from Figure 1.

    Encoder-Decoder architecture for sequence-to-sequence tasks:
    - Machine Translation: English → French
    - Summarization: Long document → Short summary
    - Question Answering: Context + Question → Answer

    FLOW:
    1. Source tokens → Embedding → + Positional Encoding → Encoder stack
    2. Target tokens → Embedding → + Positional Encoding → Decoder stack
    3. Decoder output → Linear → Softmax → Predicted token probabilities
    """

    def __init__(
        self,
        src_vocab_size: int,        # Size of source vocabulary (e.g., 30000)
        tgt_vocab_size: int,        # Size of target vocabulary (e.g., 30000)
        d_model: int = 512,         # Model dimension
        num_heads: int = 8,         # Number of attention heads
        num_encoder_layers: int = 6,# Number of encoder layers (Nx in figure)
        num_decoder_layers: int = 6,# Number of decoder layers (Nx in figure)
        d_ff: int = 2048,           # FFN hidden dimension
        max_len: int = 5000,        # Maximum sequence length
        dropout: float = 0.1,       # Dropout probability
    ):
        super().__init__()

        # ─────────────────────────────────────────────────────────────────────
        # Embeddings (pink boxes at bottom of Figure 1)
        # ─────────────────────────────────────────────────────────────────────
        # nn.Embedding: lookup table mapping token IDs to vectors
        # Each token ID (0 to vocab_size-1) maps to a d_model-dimensional vector
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        # src_embedding.weight is a (vocab_size, d_model) matrix
        # src_embedding(tensor([5, 10, 3])) looks up rows 5, 10, 3

        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        # Separate embedding for target tokens (could be different vocabulary)

        # ─────────────────────────────────────────────────────────────────────
        # Positional Encoding (sine waves in Figure 1)
        # ─────────────────────────────────────────────────────────────────────
        # Shared between encoder and decoder (same position encoding scheme)
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)

        # ─────────────────────────────────────────────────────────────────────
        # Encoder stack (left side of Figure 1)
        # ─────────────────────────────────────────────────────────────────────
        # nn.ModuleList: like a Python list but registers modules properly
        # This creates N identical encoder layers (they share no weights though!)
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_encoder_layers)  # Create num_encoder_layers instances
        ])
        # Each layer is independent - they don't share weights
        # Data flows: layer0 → layer1 → layer2 → ... → layer(N-1)

        # ─────────────────────────────────────────────────────────────────────
        # Decoder stack (right side of Figure 1)
        # ─────────────────────────────────────────────────────────────────────
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_decoder_layers)
        ])

        # ─────────────────────────────────────────────────────────────────────
        # Output projection (Linear at top of Figure 1)
        # ─────────────────────────────────────────────────────────────────────
        # Projects from d_model to vocabulary size
        # Softmax is applied separately (usually in loss function)
        self.output_linear = nn.Linear(d_model, tgt_vocab_size)
        # Input: (batch, seq, 512) → Output: (batch, seq, vocab_size)
        # Each position gets a probability distribution over all target tokens

        # ─────────────────────────────────────────────────────────────────────
        # Store d_model for embedding scaling
        # ─────────────────────────────────────────────────────────────────────
        self.d_model = d_model

    def encode(
        self,
        src: torch.Tensor,                      # Source tokens: (batch, src_seq)
        src_mask: torch.Tensor | None = None    # Optional padding mask
    ) -> torch.Tensor:
        """
        Encode the source sequence.

        src: (batch, src_seq_len) - token indices (integers)
        Returns: (batch, src_seq_len, d_model) - contextualized representations
        """
        # ─────────────────────────────────────────────────────────────────────
        # STEP 1: Embed tokens and add positional encoding
        # ─────────────────────────────────────────────────────────────────────
        # Look up embeddings for each token ID
        x = self.src_embedding(src)
        # src: (batch, seq) of integers → x: (batch, seq, d_model) of floats

        # Scale embeddings by sqrt(d_model)
        # This matches the scale of positional encodings (which have ~unit variance)
        x = x * math.sqrt(self.d_model)
        # Without scaling, embeddings would be much smaller than positional encodings

        # Add positional information
        x = self.positional_encoding(x)
        # Now x contains both token identity AND position information

        # ─────────────────────────────────────────────────────────────────────
        # STEP 2: Pass through encoder layers
        # ─────────────────────────────────────────────────────────────────────
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        # Each layer refines the representations
        # After N layers, each position has "seen" the whole input

        return x  # (batch, src_seq, d_model)

    def decode(
        self,
        tgt: torch.Tensor,                      # Target tokens: (batch, tgt_seq)
        encoder_output: torch.Tensor,           # From encode(): (batch, src_seq, d_model)
        src_mask: torch.Tensor | None = None,   # Padding mask for source
        tgt_mask: torch.Tensor | None = None,   # Causal mask for target
    ) -> torch.Tensor:
        """
        Decode the target sequence given encoder output.

        tgt: (batch, tgt_seq_len) - target token indices
        encoder_output: (batch, src_seq_len, d_model) - from encode()
        Returns: (batch, tgt_seq_len, d_model) - decoder representations
        """
        # ─────────────────────────────────────────────────────────────────────
        # STEP 1: Embed target tokens and add positional encoding
        # ─────────────────────────────────────────────────────────────────────
        x = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        x = self.positional_encoding(x)

        # ─────────────────────────────────────────────────────────────────────
        # STEP 2: Pass through decoder layers
        # ─────────────────────────────────────────────────────────────────────
        for layer in self.decoder_layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        # Each layer:
        # 1. Self-attention with causal mask (see past only)
        # 2. Cross-attention to encoder (read the source)
        # 3. Feed-forward (process combined info)

        return x  # (batch, tgt_seq, d_model)

    def forward(
        self,
        src: torch.Tensor,                      # Source tokens: (batch, src_seq)
        tgt: torch.Tensor,                      # Target tokens: (batch, tgt_seq)
        src_mask: torch.Tensor | None = None,   # Source padding mask
        tgt_mask: torch.Tensor | None = None,   # Target causal mask
    ) -> torch.Tensor:
        """
        Full forward pass through the Transformer.

        src: (batch, src_seq_len) - source token indices
        tgt: (batch, tgt_seq_len) - target token indices
        Returns: (batch, tgt_seq_len, tgt_vocab_size) - logits over vocabulary
        """
        # ─────────────────────────────────────────────────────────────────────
        # STEP 1: Encode the source sequence
        # ─────────────────────────────────────────────────────────────────────
        encoder_output = self.encode(src, src_mask)
        # encoder_output: (batch, src_seq, d_model)
        # Contains contextualized representations of each source token

        # ─────────────────────────────────────────────────────────────────────
        # STEP 2: Decode given encoder output
        # ─────────────────────────────────────────────────────────────────────
        decoder_output = self.decode(tgt, encoder_output, src_mask, tgt_mask)
        # decoder_output: (batch, tgt_seq, d_model)
        # Each position has seen past targets + full source

        # ─────────────────────────────────────────────────────────────────────
        # STEP 3: Project to vocabulary (Linear layer at top of Figure 1)
        # ─────────────────────────────────────────────────────────────────────
        logits = self.output_linear(decoder_output)
        # logits: (batch, tgt_seq, vocab_size)
        # These are raw scores (not probabilities yet)

        # NOTE: We don't apply softmax here!
        # PyTorch's CrossEntropyLoss expects raw logits
        # (it applies softmax internally for numerical stability)

        return logits


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER: CAUSAL MASK GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

def causal_mask(seq_len: int, device: torch.device = None) -> torch.Tensor:
    """
    Create a causal (autoregressive) mask for the decoder.

    This prevents position i from attending to positions j > i.
    Essential for training - decoder can't "cheat" by seeing future tokens.

    VISUALIZATION for seq_len=4:

         Keys →
         0   1   2   3
       ┌───┬───┬───┬───┐
     0 │ 1 │ 0 │ 0 │ 0 │  ← Query 0: can only see key 0
    Q  ├───┼───┼───┼───┤
    u  1 │ 1 │ 1 │ 0 │ 0 │  ← Query 1: can see keys 0, 1
    e  ├───┼───┼───┼───┤
    r  2 │ 1 │ 1 │ 1 │ 0 │  ← Query 2: can see keys 0, 1, 2
    i  ├───┼───┼───┼───┤
    e  3 │ 1 │ 1 │ 1 │ 1 │  ← Query 3: can see all keys
    s  └───┴───┴───┴───┘
    ↓

    1 = allowed (attention weight computed normally)
    0 = forbidden (attention weight set to 0 via -inf before softmax)

    Returns: (1, 1, seq_len, seq_len) - lower triangular matrix
             The two 1s are for batch and head dimensions (for broadcasting)
    """
    # ─────────────────────────────────────────────────────────────────────────
    # Create lower triangular matrix
    # ─────────────────────────────────────────────────────────────────────────
    # torch.ones: creates a matrix of all 1s
    # torch.tril: keeps only the lower triangular part (sets upper to 0)
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    # For seq_len=4:
    # [[1, 0, 0, 0],
    #  [1, 1, 0, 0],
    #  [1, 1, 1, 0],
    #  [1, 1, 1, 1]]

    # ─────────────────────────────────────────────────────────────────────────
    # Add batch and head dimensions for broadcasting
    # ─────────────────────────────────────────────────────────────────────────
    # .unsqueeze(0): add dimension at position 0 → (1, seq, seq)
    # .unsqueeze(0) again: → (1, 1, seq, seq)
    return mask.unsqueeze(0).unsqueeze(0)
    # This broadcasts to (batch, heads, seq, seq) when used in attention


# ═══════════════════════════════════════════════════════════════════════════════
# DEMO: Trace data flow through the Transformer
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # ─────────────────────────────────────────────────────────────────────────
    # This block runs only when you execute the file directly:
    #   python attention.py
    # It doesn't run when you import from this file.
    # ─────────────────────────────────────────────────────────────────────────

    print("=" * 70)
    print("TRANSFORMER DATA FLOW DEMO")
    print("Tracing through Figure 1 step by step")
    print("=" * 70)

    # ─────────────────────────────────────────────────────────────────────────
    # Hyperparameters (smaller than paper for demo)
    # ─────────────────────────────────────────────────────────────────────────
    batch_size = 2          # Number of sequences processed in parallel
    src_seq_len = 10        # Length of source sequences
    tgt_seq_len = 8         # Length of target sequences
    src_vocab_size = 1000   # Number of unique source tokens
    tgt_vocab_size = 1000   # Number of unique target tokens
    d_model = 64            # Paper uses 512, we use 64 for demo
    num_heads = 4           # Paper uses 8
    num_layers = 2          # Paper uses 6
    d_ff = 256              # Paper uses 2048

    # ─────────────────────────────────────────────────────────────────────────
    # Create the Transformer model
    # ─────────────────────────────────────────────────────────────────────────
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_encoder_layers=num_layers,
        num_decoder_layers=num_layers,
        d_ff=d_ff,
    )
    model.eval()  # Set to evaluation mode (disables dropout)

    # ─────────────────────────────────────────────────────────────────────────
    # Create dummy input data
    # ─────────────────────────────────────────────────────────────────────────
    # torch.randint: generates random integers in [0, vocab_size)
    src = torch.randint(0, src_vocab_size, (batch_size, src_seq_len))
    tgt = torch.randint(0, tgt_vocab_size, (batch_size, tgt_seq_len))
    # src shape: (2, 10) - 2 sequences of 10 tokens each
    # tgt shape: (2, 8)  - 2 sequences of 8 tokens each

    # Create causal mask for decoder
    tgt_mask = causal_mask(tgt_seq_len)

    # ─────────────────────────────────────────────────────────────────────────
    # Trace the data flow
    # ─────────────────────────────────────────────────────────────────────────
    print(f"\n{'─' * 70}")
    print("INPUT (bottom of Figure 1)")
    print(f"{'─' * 70}")
    print(f"  Source tokens:      {src.shape}  (batch, src_seq_len)")
    print(f"  Target tokens:      {tgt.shape}  (batch, tgt_seq_len)")

    # Step through encoding
    print(f"\n{'─' * 70}")
    print("ENCODER (left side of Figure 1)")
    print(f"{'─' * 70}")

    # Embedding + Positional Encoding
    x = model.src_embedding(src) * math.sqrt(d_model)
    print(f"  After embedding:    {x.shape}  (batch, src_seq_len, d_model)")
    x = model.positional_encoding(x)
    print(f"  + Pos encoding:     {x.shape}  (adds position info)")

    # Encoder layers
    for i, layer in enumerate(model.encoder_layers):
        x = layer(x)
        print(f"  Encoder layer {i+1}:    {x.shape}  (self-attn → FFN)")

    encoder_output = x

    # Step through decoding
    print(f"\n{'─' * 70}")
    print("DECODER (right side of Figure 1)")
    print(f"{'─' * 70}")

    # Embedding + Positional Encoding
    x = model.tgt_embedding(tgt) * math.sqrt(d_model)
    print(f"  After embedding:    {x.shape}  (batch, tgt_seq_len, d_model)")
    x = model.positional_encoding(x)
    print(f"  + Pos encoding:     {x.shape}  (adds position info)")

    # Decoder layers
    for i, layer in enumerate(model.decoder_layers):
        x = layer(x, encoder_output, tgt_mask=tgt_mask)
        print(f"  Decoder layer {i+1}:    {x.shape}  (masked self-attn → cross-attn → FFN)")

    # Output projection
    print(f"\n{'─' * 70}")
    print("OUTPUT (top of Figure 1)")
    print(f"{'─' * 70}")
    logits = model.output_linear(x)
    print(f"  After Linear:       {logits.shape}  (batch, tgt_seq_len, vocab_size)")
    probs = F.softmax(logits, dim=-1)
    print(f"  After Softmax:      {probs.shape}  (probability distribution)")

    # Full forward pass
    print(f"\n{'─' * 70}")
    print("FULL FORWARD PASS")
    print(f"{'─' * 70}")
    output = model(src, tgt, tgt_mask=tgt_mask)
    print(f"  Input:  src={src.shape}, tgt={tgt.shape}")
    print(f"  Output: {output.shape}")
    print(f"\n  Each output position is a distribution over {tgt_vocab_size} tokens")

    # Show causal mask
    print(f"\n{'─' * 70}")
    print("CAUSAL MASK (for decoder self-attention)")
    print(f"{'─' * 70}")
    mask = causal_mask(5)
    print("  Position i can only attend to positions ≤ i:")
    print(mask[0, 0])
