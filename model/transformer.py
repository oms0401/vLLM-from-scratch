"""
Minimalist GPT-style Transformer model.
"""
import torch
import torch.nn as nn
import math
from typing import Optional, Tuple, Dict, Any
from model.attention import MultiHeadAttention, PagedAttention
from model.kv_cache import KVCache, MultiSeqKVCache


class RotaryPositionalEmbedding(nn.Module):
    """Rotary position embeddings (RoPE)."""
    
    def __init__(self, dim: int, max_seq_len: int = 2048):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        
        # Pre-compute rotation matrices
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
    
    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Args:
            seq_len: Sequence length
            device: Device
            
        Returns:
            Rotation matrix for position embeddings
        """
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)  # (seq_len, dim)
        return emb


class FeedForwardNetwork(nn.Module):
    """Simple feed-forward network."""
    
    def __init__(self, dim: int, hidden_dim: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = 4 * dim
        
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """Single transformer block with attention, FFN, and layer norms."""
    
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        use_paged_attention: bool = False,
    ):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(dim)
        self.attn = (
            PagedAttention(dim, num_heads, dropout)
            if use_paged_attention
            else MultiHeadAttention(dim, num_heads, dropout)
        )
        
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForwardNetwork(dim, ffn_hidden_dim, dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Args:
            x: (batch_size, seq_len, dim)
            kv_cache: Optional KV cache from previous steps
            attention_mask: Optional attention mask
            use_cache: Whether to return KV cache
            
        Returns:
            output: (batch_size, seq_len, dim)
            new_kv_cache: Updated KV cache if use_cache=True
        """
        # Self-attention with residual
        normed = self.norm1(x)
        attn_out, new_kv_cache = self.attn(
            normed,
            kv_cache=kv_cache,
            attention_mask=attention_mask,
            use_cache=use_cache,
        )
        x = x + attn_out
        
        # Feed-forward with residual
        normed = self.norm2(x)
        ffn_out = self.ffn(normed)
        x = x + ffn_out
        
        return x, new_kv_cache


class GPTModel(nn.Module):
    """Minimal GPT-style transformer model."""
    
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int = 2048,
        dim: int = 128,
        num_heads: int = 8,
        num_layers: int = 2,
        ffn_hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        use_paged_attention: bool = False,
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.dim = dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        
        # Token and position embeddings
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.pos_embedding = nn.Embedding(max_seq_len, dim)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=dim,
                num_heads=num_heads,
                ffn_hidden_dim=ffn_hidden_dim,
                dropout=dropout,
                use_paged_attention=use_paged_attention,
            )
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        
        # Tie embeddings
        self.lm_head.weight = self.token_embedding.weight
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        kv_caches: Optional[list] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[list]]:
        """
        Args:
            input_ids: (batch_size, seq_len)
            kv_caches: Optional list of KV caches for each layer
            attention_mask: (batch_size, seq_len)
            use_cache: Whether to return KV caches
            
        Returns:
            logits: (batch_size, seq_len, vocab_size)
            new_kv_caches: Updated KV caches if use_cache=True
        """
        batch_size, seq_len = input_ids.shape
        
        # Token embeddings
        x = self.token_embedding(input_ids)
        
        # Position embeddings
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = x + self.pos_embedding(positions)
        x = self.dropout(x)
        
        # Pass through transformer blocks
        new_kv_caches = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            kv_cache = kv_caches[i] if kv_caches is not None else None
            x, new_kv_cache = block(
                x,
                kv_cache=kv_cache,
                attention_mask=attention_mask,
                use_cache=use_cache,
            )
            if use_cache:
                new_kv_caches.append(new_kv_cache)
        
        # Final layer norm and language model head
        x = self.norm(x)
        logits = self.lm_head(x)  # (batch_size, seq_len, vocab_size)
        
        return logits, new_kv_caches if use_cache else None
    
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Autoregressive generation with KV-cache.
        
        Args:
            input_ids: (batch_size, seq_len)
            max_new_tokens: Maximum number of new tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Top-p (nucleus) sampling parameter
            
        Returns:
            Generated tokens: (batch_size, seq_len + max_new_tokens)
        """
        batch_size = input_ids.shape[0]
        device = input_ids.device
        
        # Initialize KV caches
        kv_caches = [None] * self.num_layers
        
        # Forward pass on initial input
        with torch.no_grad():
            logits, kv_caches = self.forward(
                input_ids,
                kv_caches=kv_caches,
                use_cache=True,
            )
        
        # Generate tokens one at a time
        generated = input_ids.clone()
        
        for _ in range(max_new_tokens):
            # Get logits of last token
            next_logits = logits[:, -1, :]  # (batch_size, vocab_size)
            
            # Apply temperature
            next_logits = next_logits / temperature
            
            # Top-k filtering
            if top_k is not None and top_k > 0:
                indices_to_remove = next_logits < torch.topk(next_logits, top_k)[0][..., -1, None]
                next_logits[indices_to_remove] = float('-inf')
            
            # Top-p filtering
            if top_p is not None and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                cumsum = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumsum > top_p
                sorted_indices_to_remove[..., 0] = False
                indices_to_remove = sorted_indices[sorted_indices_to_remove]
                next_logits[:, indices_to_remove] = float('-inf')
            
            # Sample
            probs = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (batch_size, 1)
            
            # Append to generated
            generated = torch.cat([generated, next_token], dim=1)
            
            # Forward pass with only new token (using KV cache)
            with torch.no_grad():
                logits, kv_caches = self.forward(
                    next_token,
                    kv_caches=kv_caches,
                    use_cache=True,
                )
        
        return generated
