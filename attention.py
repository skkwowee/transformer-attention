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

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# =============================================================================
# SCALED DOT-PRODUCT ATTENTION (Figure 2 left in paper)
# =============================================================================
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
# =============================================================================

def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Dropout] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Attention(Q, K, V) = softmax(QK^T / √d_k) V

    The scaling factor √d_k prevents dot products from getting too large,
    which would push softmax into regions with vanishing gradients.

    Args:
        query:  (batch, heads, seq_len, d_k) - what we're looking for
        key:    (batch, heads, seq_len, d_k) - what we match against
        value:  (batch, heads, seq_len, d_v) - what we retrieve
        mask:   optional mask (0 = masked position)

    Returns:
        output: weighted sum of values
        attention_weights: the attention distribution (useful for visualization)
    """
    d_k = query.size(-1)

    # Step 1: Compute attention scores
    # QK^T gives us (batch, heads, seq_q, seq_k) - how much each query attends to each key
    scores = torch.matmul(query, key.transpose(-2, -1))

    # Step 2: Scale by √d_k
    # Without scaling, large d_k means large dot products → softmax saturates
    scores = scores / math.sqrt(d_k)

    # Step 3: Apply mask (for causal attention or padding)
    # Masked positions get -inf so softmax gives them 0 weight
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # Step 4: Softmax to get attention weights (they sum to 1)
    attention_weights = F.softmax(scores, dim=-1)

    # Step 5: Optional dropout on attention weights (regularization)
    if dropout is not None:
        attention_weights = dropout(attention_weights)

    # Step 6: Weighted sum of values
    output = torch.matmul(attention_weights, value)

    return output, attention_weights


# =============================================================================
# MULTI-HEAD ATTENTION (Figure 2 right in paper)
# =============================================================================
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
# =============================================================================

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention allows the model to jointly attend to information
    from different representation subspaces at different positions.

    Instead of one attention function with d_model dimensions, we project
    Q, K, V h times with different learned projections, perform attention
    in parallel, then concatenate and project again.

    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
    where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # dimension per head

        # Learned projection matrices
        # In practice, we use single large matrices and reshape, not h separate small ones
        self.W_q = nn.Linear(d_model, d_model)  # projects queries
        self.W_k = nn.Linear(d_model, d_model)  # projects keys
        self.W_v = nn.Linear(d_model, d_model)  # projects values
        self.W_o = nn.Linear(d_model, d_model)  # output projection

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: (batch, seq_len, d_model) - in self-attention, this is the input
            key:   (batch, seq_len, d_model) - same as query for self-attention
            value: (batch, seq_len, d_model) - same as query for self-attention
            mask:  optional attention mask

        For SELF-ATTENTION: query = key = value = same input
        For CROSS-ATTENTION: query is from decoder, key & value from encoder
        """
        batch_size = query.size(0)

        # Step 1: Linear projections
        # (batch, seq, d_model) → (batch, seq, d_model)
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # Step 2: Reshape to (batch, heads, seq, d_k)
        # This splits d_model into num_heads separate d_k-dimensional spaces
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # Step 3: Apply attention in parallel across all heads
        attn_output, attn_weights = scaled_dot_product_attention(
            Q, K, V, mask=mask, dropout=self.dropout
        )

        # Step 4: Concatenate heads
        # (batch, heads, seq, d_k) → (batch, seq, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )

        # Step 5: Final linear projection
        output = self.W_o(attn_output)

        return output, attn_weights


# =============================================================================
# POSITION-WISE FEED-FORWARD NETWORK (Section 3.3 in paper)
# =============================================================================
#
#  This is the BLUE BOX in Figure 1 ("Feed Forward")
#
#    FFN(x) = max(0, xW₁ + b₁)W₂ + b₂
#
#           ┌──────────┐
#    out ←  │ Linear₂  │  (d_ff → d_model)
#           └────┬─────┘
#                │
#           ┌────┴────┐
#           │  ReLU   │
#           └────┬────┘
#                │
#           ┌────┴────┐
#    in  →  │ Linear₁  │  (d_model → d_ff)
#           └─────────┘
#
#  Applied to each position separately and identically.
#  d_ff is typically 4 * d_model (e.g., 2048 for d_model=512)
#
# =============================================================================

class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.

    Two linear transformations with a ReLU in between.
    Applied independently to each position (same params across positions).
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, seq, d_model) → (batch, seq, d_ff) → (batch, seq, d_model)
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# =============================================================================
# POSITIONAL ENCODING (Section 3.5 in paper)
# =============================================================================
#
#  This is the SINE WAVE SYMBOL (⌇) in Figure 1 ("Positional Encoding")
#
#  Since attention has no notion of position (it's permutation equivariant),
#  we add positional information via sinusoidal functions:
#
#    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
#    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
#
#  Why sinusoids?
#  - For any fixed offset k, PE(pos+k) can be expressed as a linear function of PE(pos)
#  - This allows the model to learn to attend to relative positions
#  - No learned parameters needed, works for any sequence length
#
# =============================================================================

class PositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding.

    Adds position information to token embeddings so the model knows
    where each token is in the sequence.
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # Compute the divisor term: 10000^(2i/d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        # Apply sin to even indices, cos to odd indices
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Add batch dimension and register as buffer (not a parameter)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model) - token embeddings
        Returns:
            x + positional encoding
        """
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# =============================================================================
# ENCODER LAYER (One "Nx" block on the left side of Figure 1)
# =============================================================================
#
#           ┌─────────────┐
#    out ←  │ Add & Norm  │←─────────────┐
#           └──────┬──────┘              │ residual
#                  │                     │
#           ┌──────┴──────┐              │
#           │ Feed Forward│              │
#           └──────┬──────┘              │
#                  │                     │
#           ┌──────┴──────┐              │
#           │ Add & Norm  │←────────┐    │
#           └──────┬──────┘         │    │
#                  │                │ residual
#           ┌──────┴──────┐         │    │
#           │ Multi-Head  │         │    │
#           │ Attention   │         │    │
#           └──────┬──────┘         │    │
#                  │                │    │
#    in  → ────────┴────────────────┴────┘
#                       (self-attention: Q=K=V=input)
#
# =============================================================================

class EncoderLayer(nn.Module):
    """
    One encoder layer = Self-Attention + Feed-Forward, each with residual & norm.

    The encoder stack has N of these layers (N=6 in the paper).
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()

        # Sub-layer 1: Multi-head self-attention
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # Sub-layer 2: Feed-forward network
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Self-attention with residual connection and layer norm
        # "Add & Norm" in figure = x + Sublayer(x), then LayerNorm
        attn_output, _ = self.self_attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))

        # Feed-forward with residual connection and layer norm
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))

        return x


# =============================================================================
# DECODER LAYER (One "Nx" block on the right side of Figure 1)
# =============================================================================
#
#           ┌─────────────┐
#    out ←  │ Add & Norm  │←─────────────────────┐
#           └──────┬──────┘                      │
#                  │                             │
#           ┌──────┴──────┐                      │
#           │ Feed Forward│                      │
#           └──────┬──────┘                      │
#                  │                             │
#           ┌──────┴──────┐                      │
#           │ Add & Norm  │←────────────────┐    │
#           └──────┬──────┘                 │    │
#                  │                        │    │
#           ┌──────┴──────┐                 │    │
#           │ Multi-Head  │  ← CROSS-ATTENTION   │
#           │ Attention   │    K,V from encoder  │
#           └──────┬──────┘                 │    │
#                  │                        │    │
#           ┌──────┴──────┐                 │    │
#           │ Add & Norm  │←───────────┐    │    │
#           └──────┬──────┘            │    │    │
#                  │                   │    │    │
#           ┌──────┴──────┐            │    │    │
#           │Masked Multi-│  ← CAUSAL SELF-ATTENTION
#           │Head Attention│   (can't see future)  │
#           └──────┬──────┘            │    │    │
#                  │                   │    │    │
#    in  → ────────┴───────────────────┴────┴────┘
#
# =============================================================================

class DecoderLayer(nn.Module):
    """
    One decoder layer = Masked Self-Attention + Cross-Attention + Feed-Forward.

    The decoder stack has N of these layers (N=6 in the paper).
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()

        # Sub-layer 1: Masked multi-head self-attention (causal)
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # Sub-layer 2: Multi-head cross-attention (attends to encoder output)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # Sub-layer 3: Feed-forward network
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Masked self-attention (causal - can't look at future tokens)
        attn_output, _ = self.self_attention(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))

        # Cross-attention: Q from decoder, K and V from encoder
        # This is how the decoder "looks at" the input sequence
        attn_output, _ = self.cross_attention(x, encoder_output, encoder_output, src_mask)
        x = self.norm2(x + self.dropout(attn_output))

        # Feed-forward
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))

        return x


# =============================================================================
# FULL TRANSFORMER (Complete Figure 1)
# =============================================================================

class Transformer(nn.Module):
    """
    The complete Transformer model from Figure 1.

    Encoder-Decoder architecture for sequence-to-sequence tasks.
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        d_ff: int = 2048,
        max_len: int = 5000,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Input/Output Embeddings (pink boxes at bottom of Figure 1)
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)

        # Positional Encoding (sine waves in Figure 1)
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)

        # Encoder stack (left side of Figure 1) - Nx
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_encoder_layers)
        ])

        # Decoder stack (right side of Figure 1) - Nx
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_decoder_layers)
        ])

        # Final linear + softmax (top of Figure 1)
        self.output_linear = nn.Linear(d_model, tgt_vocab_size)

        # Scale embeddings as in the paper
        self.d_model = d_model

    def encode(
        self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode the source sequence.

        src: (batch, src_seq_len) - token indices
        Returns: (batch, src_seq_len, d_model) - encoder output
        """
        # Embed and add positional encoding
        x = self.src_embedding(src) * math.sqrt(self.d_model)
        x = self.positional_encoding(x)

        # Pass through encoder layers
        for layer in self.encoder_layers:
            x = layer(x, src_mask)

        return x

    def decode(
        self,
        tgt: torch.Tensor,
        encoder_output: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Decode the target sequence given encoder output.

        tgt: (batch, tgt_seq_len) - token indices
        encoder_output: (batch, src_seq_len, d_model) - from encode()
        Returns: (batch, tgt_seq_len, d_model) - decoder output
        """
        # Embed and add positional encoding
        x = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        x = self.positional_encoding(x)

        # Pass through decoder layers
        for layer in self.decoder_layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)

        return x

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Full forward pass through the Transformer.

        src: (batch, src_seq_len) - source token indices
        tgt: (batch, tgt_seq_len) - target token indices
        Returns: (batch, tgt_seq_len, tgt_vocab_size) - output logits
        """
        # Encode source
        encoder_output = self.encode(src, src_mask)

        # Decode target
        decoder_output = self.decode(tgt, encoder_output, src_mask, tgt_mask)

        # Project to vocabulary (Linear layer at top of Figure 1)
        # Note: Softmax is typically applied in the loss function (CrossEntropyLoss)
        logits = self.output_linear(decoder_output)

        return logits


# =============================================================================
# HELPER: MASK GENERATION
# =============================================================================

def causal_mask(seq_len: int, device: torch.device = None) -> torch.Tensor:
    """
    Create a causal (autoregressive) mask for the decoder.

    Prevents position i from attending to positions j > i.
    This ensures the decoder can only see past tokens when predicting.

         0   1   2   3
       ┌───┬───┬───┬───┐
     0 │ 1 │ 0 │ 0 │ 0 │  ← position 0 can only see itself
       ├───┼───┼───┼───┤
     1 │ 1 │ 1 │ 0 │ 0 │  ← position 1 can see 0 and 1
       ├───┼───┼───┼───┤
     2 │ 1 │ 1 │ 1 │ 0 │  ← position 2 can see 0, 1, and 2
       ├───┼───┼───┼───┤
     3 │ 1 │ 1 │ 1 │ 1 │  ← position 3 can see all
       └───┴───┴───┴───┘

    Returns: (1, 1, seq_len, seq_len) - lower triangular matrix
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask.unsqueeze(0).unsqueeze(0)


# =============================================================================
# DEMO: Trace data flow through the Transformer
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("TRANSFORMER DATA FLOW DEMO")
    print("Tracing through Figure 1 step by step")
    print("=" * 70)

    # Hyperparameters (smaller than paper for demo)
    batch_size = 2
    src_seq_len = 10
    tgt_seq_len = 8
    src_vocab_size = 1000
    tgt_vocab_size = 1000
    d_model = 64       # Paper uses 512
    num_heads = 4      # Paper uses 8
    num_layers = 2     # Paper uses 6
    d_ff = 256         # Paper uses 2048

    # Create model
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_encoder_layers=num_layers,
        num_decoder_layers=num_layers,
        d_ff=d_ff,
    )
    model.eval()

    # Create dummy input
    src = torch.randint(0, src_vocab_size, (batch_size, src_seq_len))
    tgt = torch.randint(0, tgt_vocab_size, (batch_size, tgt_seq_len))
    tgt_mask = causal_mask(tgt_seq_len)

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
