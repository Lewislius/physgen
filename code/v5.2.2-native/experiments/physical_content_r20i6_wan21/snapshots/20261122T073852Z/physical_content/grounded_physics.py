"""IT3-derived block difference with source reads and local FFN execution.

No direct condition addition to visual V. Local evidence affects the query
before selection and the conditional FFN before execution. The matching
objective uses the normalized generation read through Q/K/V/O, without an
auxiliary classifier or a raw-logit score disconnected from actual reading.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F


def native_block_with_semantic_state(block, state, modulation, lengths, grid, freqs, context):
    shift, scale, gate, fs, fc, fg = (block.modulation+modulation.float()).chunk(6, dim=1)
    update = block.self_attn(block.norm1(state).float()*(1+scale)+shift, lengths, grid, freqs)
    state = state.float()+update.float()*gate
    state = state+block.cross_attn(block.norm3(state), context, None)
    semantic = state
    state = state+block.ffn(block.norm2(state).float()*(1+fc)+fs).float()*fg
    return state, semantic


class LocalContext(nn.Module):
    def __init__(self, width, spatial_dilation=2):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.conv = nn.Conv3d(width, width, 3, padding=(1, spatial_dilation, spatial_dilation),
                              dilation=(1, spatial_dilation, spatial_dilation), padding_mode='replicate',
                              groups=width, bias=False)

    def forward(self, state, grid):
        if state.shape[0] != 1 or grid.shape != (1, 3):
            raise ValueError('One full unpadded video per microbatch')
        t, h, w = map(int, grid[0])
        if state.shape[1] != t*h*w:
            raise ValueError('Local context must preserve actual video token geometry')
        volume = self.norm(state).transpose(1, 2).reshape(1, state.shape[-1], t, h, w)
        return self.conv(volume).flatten(2).transpose(1, 2)


class PhysicalReader(nn.Module):
    def __init__(self, block, max_match_queries=192):
        super().__init__()
        attention = block.cross_attn
        self.heads = attention.num_heads
        self.query_norm = copy.deepcopy(block.norm3).float()
        self.q = copy.deepcopy(attention.q).float()
        self.k = copy.deepcopy(attention.k).float()
        self.v = copy.deepcopy(attention.v).float()
        self.o = copy.deepcopy(attention.o).float()
        self.norm_q = copy.deepcopy(attention.norm_q).float()
        self.norm_k = copy.deepcopy(attention.norm_k).float()
        self.local_query = nn.Linear(block.dim, block.dim, bias=False)
        nn.init.zeros_(self.local_query.weight)
        self.read_norm = nn.LayerNorm(block.dim, bias=False)
        self.max_match_queries = max_match_queries

    def split(self, value):
        return value.unflatten(-1, (self.heads, value.shape[-1]//self.heads)).transpose(1, 2)

    def keys(self, memory):
        return self.split(self.norm_k(self.k(memory)))

    def execute_read(self, query, key, value):
        selected = F.scaled_dot_product_attention(query, key, value)
        return self.read_norm(self.o(selected.transpose(1, 2).flatten(2)))

    @staticmethod
    def compatibility(read, requirement):
        # Same normalized vector as consumed by physical Q/K/FFN. Adding a
        # constant to attention logits cannot improve this objective.
        return F.cosine_similarity(read.float(), requirement.float(), dim=-1).mean(-1)

    def forward(self, semantic, local, memory, negative_memory=None):
        query = self.split(self.norm_q(self.q(
            self.query_norm(semantic)+self.local_query(local))))
        key, value = self.keys(memory), self.split(self.v(memory))
        read = self.execute_read(query, key, value)
        matching = read.new_zeros(())
        if negative_memory is not None:
            # Fixed current visual/semantic requirement. No separate learned
            # scoring head, and no gradient moving the target to fit the score.
            n = semantic.shape[1]
            indices = torch.linspace(0, n-1, min(n, self.max_match_queries),
                                     device=semantic.device).long()
            selected_query = query.index_select(-2, indices)
            requirement = F.layer_norm(semantic.detach().float(), (semantic.shape[-1],))
            requirement = requirement.index_select(1, indices)
            donor = negative_memory.detach()
            wrong_read = self.execute_read(selected_query, self.keys(donor), self.split(self.v(donor)))
            own_score = self.compatibility(read.index_select(1, indices), requirement)
            wrong_score = self.compatibility(wrong_read, requirement)
            matching = F.softplus((wrong_score-own_score)/.2).mean()
        return read, matching


class GroundedPhysicalBlock(nn.Module):
    def __init__(self, native_block, write_gain_init=1.5, spatial_dilation=2):
        super().__init__()
        self.native = copy.deepcopy(native_block).float().requires_grad_(True)
        self.native.ffn[2].bias.requires_grad_(False)
        d = native_block.dim
        self.local = LocalContext(d, spatial_dilation)
        self.reader = PhysicalReader(native_block).requires_grad_(True)
        self.query_update = nn.Linear(d, d, bias=False)
        self.key_update = nn.Linear(d, d, bias=False)
        self.condition = nn.Linear(d, d, bias=False)
        self.visual = nn.Linear(2*d, d, bias=False)
        self.ffn_update = nn.Linear(d, d, bias=False)
        for layer in (self.query_update, self.key_update, self.ffn_update):
            nn.init.zeros_(layer.weight)
        self.output = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.output.weight)
        self.write_gain = nn.Parameter(torch.tensor(float(write_gain_init)))

    def _execute(self, state, mod, lengths, grid, freqs, context, read=None, local=None,
                 execute_ffn=True):
        from wan.modules.model import flash_attention, rope_apply
        block = self.native
        shift, scale, gate, fs, fc, fg = (block.modulation+mod.float()).chunk(6, dim=1)
        normalized = block.norm1(state).float()*(1+scale)+shift
        attention = block.self_attn
        query, key = attention.q(normalized), attention.k(normalized)
        if read is not None:
            query = query+self.query_update(read)
            key = key+self.key_update(read)
        b, n, _ = state.shape
        shape = (b, n, attention.num_heads, attention.head_dim)
        query = attention.norm_q(query).reshape(shape)
        key = attention.norm_k(key).reshape(shape)
        value = attention.v(normalized).reshape(shape)
        attended = flash_attention(q=rope_apply(query, grid, freqs),
            k=rope_apply(key, grid, freqs), v=value, k_lens=lengths,
            window_size=attention.window_size)
        state = state.float()+attention.o(attended.flatten(2)).float()*gate
        state = state+block.cross_attn(block.norm3(state), context, None)
        features = block.norm2(state).float()*(1+fc)+fs
        if read is not None and execute_ffn:
            # C selects the operation; actual visual and local features shape it.
            # All projections retain D; no per-token fixed RMS or raw V write.
            execution = F.silu(self.condition(read))*self.visual(torch.cat((features, local), -1))
            features = features+self.ffn_update(execution)
        return state+block.ffn(features).float()*fg

    def forward(self, state, semantic, mod, lengths, grid, freqs, context,
                memory, *, source_present=True, negative_memory=None, mode='normal'):
        if mode not in ('normal', 'off', 'local_off', 'ffn_condition_off'):
            raise ValueError(mode)
        if not source_present or mode == 'off':
            return torch.zeros_like(state), state.new_zeros(())
        local = self.local(semantic, grid)
        if mode == 'local_off':
            local = local*0
        read, matching = self.reader(semantic, local, memory, negative_memory)
        reference = self._execute(state, mod, lengths, grid, freqs, context)
        conditioned = self._execute(state, mod, lengths, grid, freqs, context, read, local,
                                    execute_ffn=mode != 'ffn_condition_off')
        return self.write_gain*self.output(conditioned-reference), matching
