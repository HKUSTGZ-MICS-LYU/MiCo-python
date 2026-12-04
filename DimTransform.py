class DimTransform:
    def __init__(self, dim: int):
        self.out_dim = dim
        self.in_dim = dim
        return

    def __call__(self, scheme: list) -> list:
        return scheme

class WxA8Transform(DimTransform):
    def __init__(self, dim: int):
        super().__init__(dim)
        assert dim % 2 == 0
        self.in_dim = dim // 2

    def __call__(self, scheme: list) -> list:
        assert len(scheme) == self.in_dim
        wq_scheme = scheme
        aq_scheme = [8] * self.in_dim
        out_scheme = wq_scheme + aq_scheme
        assert len(out_scheme) == self.out_dim
        return out_scheme

class SameWQAQTransform(DimTransform):
    def __init__(self, dim: int):
        super().__init__(dim)
        self.in_dim = dim // 2

    def __call__(self, scheme: list) -> list:
        assert len(scheme) == self.in_dim
        out_scheme = scheme * 2
        assert len(out_scheme) == self.out_dim
        return out_scheme
    

'''
Transform for LLaMa models to apply quantization scheme per Transformer block + Output Layer.
'''
class LLaMaBlockWiseTransform(DimTransform):
    def __init__(self, dim, llama_layers: int = 7):
        super().__init__(dim)
        assert (dim - 2) % llama_layers == 0
        self.in_dim = (dim - 2) // llama_layers + 2
        self.llama_layers = llama_layers
        assert self.in_dim % 2 == 0

    def __call__(self, scheme: list) -> list:
        assert len(scheme) == self.in_dim
        in_wq = scheme[:self.in_dim // 2]
        in_aq = scheme[self.in_dim // 2:]
        wq_scheme = []
        aq_scheme = []
        for i in range(self.in_dim // 2 - 1):
            wq_scheme += [in_wq[i]] * self.llama_layers
            aq_scheme += [in_aq[i]] * self.llama_layers
        wq_scheme += [in_wq[-1]]
        aq_scheme += [in_aq[-1]]
        out_scheme = wq_scheme + aq_scheme
        assert len(out_scheme) == self.out_dim, f"{len(out_scheme)} != {self.out_dim}"
        return out_scheme

'''
Transform for Needle 3 (Laddered Simple Attention Network) models.

A Cactus-Quants model has a fixed int8 activation side, so the search dimension
covers *weight* bits only: one knob per transformer block, plus one each for the
engram projections, the mHC lane maps, the embedding and the probe head.  The
transform expands that coarse policy onto the model's full quantisable-layer
vector and appends the constant activation bits.

The mapping from a quantisable layer to its coarse knob is supplied by the
caller (see ``examples/needle_search.py``, which derives it from
``model.get_qlayers()``) rather than hardcoded here, because the layer order is
a property of the model and would otherwise silently drift.
'''
class NeedleInBlockTransformer(DimTransform):
    def __init__(self, coarse_of, n_qlayers: int, act_bits: int = 8):
        """
        coarse_of: sequence of length ``n_qlayers``; ``coarse_of[i]`` is the
                   index of the coarse knob that controls quantisable layer ``i``.
        n_qlayers: number of quantisable layers (``len(model.get_qlayers())``).
        """
        assert len(coarse_of) == n_qlayers, f"{len(coarse_of)} != {n_qlayers}"
        assert n_qlayers > 0
        self.coarse_of = list(coarse_of)
        self.n_qlayers = n_qlayers
        self.act_bits = act_bits
        # super().__init__ sets both out_dim and in_dim, so in_dim must be
        # overridden afterwards.
        super().__init__(2 * n_qlayers)
        self.in_dim = max(self.coarse_of) + 1

    def __call__(self, scheme: list) -> list:
        assert len(scheme) == self.in_dim, f"{len(scheme)} != {self.in_dim}"
        wq_scheme = [scheme[c] for c in self.coarse_of]
        aq_scheme = [self.act_bits] * self.n_qlayers
        out_scheme = wq_scheme + aq_scheme
        assert len(out_scheme) == self.out_dim, f"{len(out_scheme)} != {self.out_dim}"
        return out_scheme

    def coarse_names_hint(self) -> str:
        """A one-line summary of how many quantisable layers each knob drives."""
        counts = {}
        for c in self.coarse_of:
            counts[c] = counts.get(c, 0) + 1
        return ", ".join(f"knob{c}:{n}" for c, n in sorted(counts.items()))


'''
Transform for LLaMa models to apply quantization scheme inside a Transformer block + Output Layer.
Basically: WQ, WK, WV, WO + FF1, FF2, FF3 + Output (8 parts)
'''
class LLaMaInBlockTransformer(DimTransform):
    def __init__(self, dim, llama_layers: int = 7):
        super().__init__(dim)
        assert (dim - 2) % llama_layers == 0
        self.in_dim = (llama_layers + 1) * 2
        self.llama_layers = llama_layers
        self.num_blocks = (self.out_dim // 2 - 1) // llama_layers
        assert self.in_dim % 2 == 0

    def __call__(self, scheme: list) -> list:
        assert len(scheme) == self.in_dim
        wq_scheme = []
        aq_scheme = []
        in_wq = scheme[:self.in_dim // 2]
        in_aq = scheme[self.in_dim // 2:]
        wq_scheme += in_wq[:-1] * self.num_blocks
        aq_scheme += in_aq[:-1] * self.num_blocks
        wq_scheme += [in_wq[-1]]
        aq_scheme += [in_aq[-1]]
        out_scheme = wq_scheme + aq_scheme
        assert len(out_scheme) == self.out_dim, f"{len(out_scheme)} != {self.out_dim}"
        return out_scheme