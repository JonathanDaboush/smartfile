import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Dynamic parameters - will be updated based on actual vocabulary
default_vocab_size = 5000  # default size, can be overridden
plan_vocab_size = 100      # size of output plan vocabulary
d_model = 512              # dimension size of model each piece of info.
num_encoder_layers = 4     # of encoder layers
num_decoder_layers = 4     # of decoder layers
nhead = 8                  # of attention heads
dim_feedforward = 2048     # hidden dimension of feedforward networks
max_seq_len = 512          # maximum sequence length of input tokenized data
dropout = 0.1              # to prevent overfitting

class OptimizedTokenPosEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, max_len, dropout=0.1):
        super().__init__()
        # model ,token embedding and drop out.
        self.d_model = d_model
        # No fixed padding_idx since tokenizer uses dynamic vocabulary
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.dropout = nn.Dropout(dropout)
        #store positional encodings in buffer
        pe = torch.zeros(max_len, d_model)
        # creates column vector of position indices
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        #sets up the list indicies and multiplies em by oscillating to be readt for sin/cos
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        # applies sin to even indices in the array; 2i
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)

    def forward(self, x):
        # makes x size of seq len and then adds positional encoding to token embeddings
        seq_len = x.size(1)
        x = self.token_emb(x) * math.sqrt(self.d_model)
        x = x + self.pe[:seq_len, :].transpose(0, 1)
        # returns dropout applied to x
        return self.dropout(x)

class OptimizedPlanGenerator(nn.Module):
    def __init__(self, vocab_size=None):
        super().__init__()
        # Use provided vocab_size or default
        if vocab_size is None:
            vocab_size = default_vocab_size
        
        # Store vocab_size for later use
        self.vocab_size = vocab_size
        
        # the appropriate layers encoder,decoder with n layers.
        self.embedding = OptimizedTokenPosEmbedding(vocab_size, d_model, max_seq_len, dropout)
        #note layers are saved as self.module
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation='gelu'
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        # all the linear layers and layer norm after vocab size is set.
        self.pre_output = nn.Linear(d_model, d_model)
        self.output = nn.Linear(d_model, plan_vocab_size)
        self.layer_norm = nn.LayerNorm(d_model)
        
        self._init_weights()
    
    def _init_weights(self):
        # loops through every layer in model to initialize weights properly
        for module in self.modules():
            # check if current module is a linear layer (like pre_output, output layers)
            if isinstance(module, nn.Linear):
                # use xavier initialization for stable gradients in linear layers
                nn.init.xavier_uniform_(module.weight)
                # set bias terms to zero if they exist (standard practice)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            # check if current module is an embedding layer (like token_emb)
            elif isinstance(module, nn.Embedding):
                # use normal distribution with small std=0.02 for embedding weights
                nn.init.normal_(module.weight, std=0.02)
    
    def forward(self, src_ids, tgt_ids, src_padding_mask=None, tgt_padding_mask=None):
        # convert source token ids to embeddings with positional encoding
        src_emb = self.embedding(src_ids)
        # encoder processes source embeddings and creates memory for decoder
        memory = self.encoder(src_emb, src_key_padding_mask=src_padding_mask)
        
        # convert target token ids to embeddings with positional encoding
        tgt_emb = self.embedding(tgt_ids)
        # get target sequence length for causal mask creation
        tgt_len = tgt_ids.size(1)
        
        # create causal mask so decoder cant see future tokens during training
        tgt_mask = self._generate_causal_mask(tgt_len, src_ids.device)
        
        # decoder takes target embeddings and encoder memory to generate output
        decoder_out = self.decoder(
            tgt_emb, 
            memory, 
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask
        )
        
        # normalize decoder output for stability before final processing
        decoder_out = self.layer_norm(decoder_out)
        # apply additional linear layer with gelu activation for better features
        decoder_out = F.gelu(self.pre_output(decoder_out))
        # final linear layer maps 512 dims to 100 plan vocabulary for predictions
        logits = self.output(decoder_out)
        
        return logits, memory
    
    @staticmethod
    def _generate_causal_mask(seq_len, device):
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
        return mask.float().masked_fill(mask, float('-inf'))
def pad_sequences(vectors_list, max_length=max_seq_len, pad_value=0):
    """Pad sequences to consistent length for transformer"""
    padded_sequences = []
    for vectors in vectors_list:
        if len(vectors) > max_length:
            # Truncate if too long
            padded = vectors[:max_length]
        else:
            # Pad if too short
            padded = vectors + [pad_value] * (max_length - len(vectors))
        padded_sequences.append(padded)
    return padded_sequences

def prepare_tokenizer_output_for_transformer(vectors, vocab, max_length=max_seq_len):
    """Convert tokenizer output to transformer-ready tensors"""
    # Pad the vectors to consistent length
    padded_vectors = pad_sequences([vectors], max_length)[0]
    
    # Convert to tensor with batch dimension
    tensor = torch.tensor(padded_vectors, dtype=torch.long).unsqueeze(0)
    
    return tensor, len(vocab)

# check all ids to check which is padding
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

def create_optimized_model(vocab_size=None):
    """Create model with dynamic vocabulary size"""
    return OptimizedPlanGenerator(vocab_size)

def create_model_from_tokenizer_vocab(vocab):
    """Create model sized for specific tokenizer vocabulary"""
    vocab_size = len(vocab)
    return OptimizedPlanGenerator(vocab_size)



