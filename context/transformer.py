import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Optimized parameters prioritizing accuracy over pure efficiency
vocab_size = 5000
plan_vocab_size = 100
d_model = 512              # ↑ Increased from 256 for better representation capacity
num_encoder_layers = 4     # ↑ Increased from 2 for better understanding
num_decoder_layers = 4     # ↑ Increased from 2 for better generation
nhead = 8                  # ↑ Increased from 4 for richer attention patterns
dim_feedforward = 2048     # ↑ Increased from 256 for better feature learning
max_seq_len = 512
dropout = 0.1

class OptimizedTokenPosEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, max_len, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        
        # Pre-compute positional encodings
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)

    def forward(self, x):
        seq_len = x.size(1)
        x = self.token_emb(x) * math.sqrt(self.d_model)
        x = x + self.pe[:seq_len, :].transpose(0, 1)
        return self.dropout(x)

class OptimizedPlanGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = OptimizedTokenPosEmbedding(vocab_size, d_model, max_seq_len, dropout)
        
        # Use PyTorch's highly optimized attention with more capacity
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation='gelu'  # ← Better activation for accuracy
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation='gelu'  # ← Better activation for accuracy
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        
        # Add projection layer for better final representation
        self.pre_output = nn.Linear(d_model, d_model)
        self.output = nn.Linear(d_model, plan_vocab_size)
        self.layer_norm = nn.LayerNorm(d_model)
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
    
    def forward(self, src_ids, tgt_ids, src_padding_mask=None, tgt_padding_mask=None):
        src_emb = self.embedding(src_ids)
        memory = self.encoder(src_emb, src_key_padding_mask=src_padding_mask)
        
        tgt_emb = self.embedding(tgt_ids)
        tgt_len = tgt_ids.size(1)
        
        tgt_mask = self._generate_causal_mask(tgt_len, src_ids.device)
        
        decoder_out = self.decoder(
            tgt_emb, 
            memory, 
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask
        )
        
        # Enhanced output processing for better accuracy
        decoder_out = self.layer_norm(decoder_out)
        decoder_out = F.gelu(self.pre_output(decoder_out))  # Additional processing
        logits = self.output(decoder_out)
        
        return logits, memory
    
    @staticmethod
    def _generate_causal_mask(seq_len, device):
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
        return mask.float().masked_fill(mask, float('-inf'))

# Keep utility functions (unchanged)
def create_padding_mask(ids, pad_token_id=0):
    return (ids == pad_token_id)

def chunk_long_sequences(text_ids, max_chunk_size=400, overlap=50):
    if len(text_ids) <= max_chunk_size:
        return [text_ids]
    
    chunks = []
    for i in range(0, len(text_ids), max_chunk_size - overlap):
        chunk = text_ids[i:i + max_chunk_size]
        if len(chunk) > overlap:
            chunks.append(chunk)
    
    return chunks

def process_large_text(model, src_ids, tgt_ids, max_chunk_size=400):
    if src_ids.size(1) <= max_chunk_size:
        return model(src_ids, tgt_ids)
    
    src_chunks = chunk_long_sequences(src_ids.squeeze(0).tolist(), max_chunk_size)
    
    all_logits = []
    all_memory = []
    
    for chunk in src_chunks:
        chunk_tensor = torch.tensor([chunk], device=src_ids.device)
        tgt_chunk = tgt_ids[:, :min(tgt_ids.size(1), len(chunk))]
        
        logits, memory = model(chunk_tensor, tgt_chunk)
        all_logits.append(logits)
        all_memory.append(memory)
    
    combined_logits = torch.cat(all_logits, dim=1)
    combined_memory = torch.cat(all_memory, dim=1)
    
    return combined_logits, combined_memory

# Factory function to create model
def create_optimized_model():
    """Create the optimized plan generator model"""
    return OptimizedPlanGenerator()


