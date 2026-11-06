"""A count-based n-gram language model (interpolated absolute discounting) built by counting a token stream.

Everything here is integer counting, sorting and binary search, which suits a CPU. Contexts of up to four tokens
are packed exactly into integers (12 bits per token), so there are no hash collisions.
"""
import torch

BITS = 12
MAX_ORDER = 5


def max_orders(tokens, positions, order, eot):
    """The highest order usable at each target position: a context stays inside the target's story, whose leading
    end-of-text token may start it."""
    best = torch.full_like(positions, order)
    for k in range(order - 1, 0, -1):
        before = positions - k
        hit = (before < 0) | (tokens[before.clamp(min=0)] == eot)
        best = torch.where(hit, k + 1, best)
    return best


def pack(tokens, positions, length):
    """The `length` tokens before each position packed into one integer, the nearest token in the lowest bits."""
    packed = torch.zeros_like(positions)
    for k in range(1, length + 1):
        packed |= tokens[(positions - k).clamp(min=0)] << (BITS * (k - 1))
    return packed


def lookup(keys, values, query):
    """values at the entries of the sorted `keys` equal to `query`, and 0 where `query` is absent."""
    if len(keys) == 0:
        return torch.zeros_like(query)
    index = torch.searchsorted(keys, query).clamp(max=len(keys) - 1)
    return torch.where(keys[index] == query, values[index].long(), 0)


def merge(parts):
    """Sum several (sorted distinct keys, counts) pairs into one."""
    keys = torch.cat([keys for keys, _ in parts])
    counts = torch.cat([counts for _, counts in parts])
    distinct, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    return distinct, torch.zeros(len(distinct), dtype=torch.long).index_add_(0, inverse, counts)


class NGram:
    def __init__(self, order, vocab, eot):
        if not 1 <= order <= MAX_ORDER or vocab > 1 << BITS:
            raise ValueError("unsupported order or vocabulary size")
        self.order, self.vocab, self.eot = order, vocab, eot

    @torch.no_grad()
    def build(self, read, end, chunk=1 << 23):
        """Count the targets at positions [1, end) of a token stream that starts with an end-of-text token.
        read(a, b) returns the tokens at positions a..b-1. Each order is counted in its own pass over the stream,
        so only one order's partial counts are in memory at a time."""
        self.unigram = torch.zeros(self.vocab, dtype=torch.long)
        self.total = end - 1
        self.keys, self.counts, self.discount = {}, {}, {}
        self.contexts, self.context_totals, self.context_types = {}, {}, {}
        for n in range(1, self.order + 1):
            part = []
            for start in range(1, end, chunk):
                stop = min(end, start + chunk)
                back = min(start, self.order - 1)
                tokens = read(start - back, stop).long()
                positions = torch.arange(back, back + stop - start)
                targets = tokens[positions]
                if n == 1:
                    self.unigram += torch.bincount(targets, minlength=self.vocab)
                    continue
                use = max_orders(tokens, positions, self.order, self.eot) >= n
                keys = (pack(tokens, positions[use], n - 1) << BITS) | targets[use]
                part.append(torch.unique(keys, sorted=True, return_counts=True))
                if len(part) >= 4:
                    part[:] = [merge(part)]
            if n == 1:
                continue
            keys, counts = merge(part) if len(part) > 1 else part[0]
            del part
            contexts, inverse, types = torch.unique_consecutive(keys >> BITS, return_inverse=True, return_counts=True)
            totals = torch.zeros(len(contexts), dtype=torch.long).index_add_(0, inverse, counts)
            ones, twos = (counts == 1).sum().item(), (counts == 2).sum().item()
            self.discount[n] = ones / (ones + 2 * twos) if ones else 0.5
            self.keys[n], self.counts[n] = keys, counts.int()
            self.contexts[n], self.context_totals[n], self.context_types[n] = contexts, totals.int(), types.int()

    def sizes(self):
        """Distinct (context, next token) pairs and distinct contexts per order."""
        return {n: (len(self.keys[n]), len(self.contexts[n])) for n in self.keys}

    @torch.no_grad()
    def query(self, tokens, positions, leave_one_out):
        """log p(tokens[i] | the tokens before it) for each position i, and features of each context.

        leave_one_out marks positions that build() counted: their own occurrence is taken out of the counts, so a
        training position is scored as if it had not been seen."""
        tokens, positions = tokens.long(), positions.long()
        targets = tokens[positions]
        out = leave_one_out.long()
        p = (self.unigram[targets] - out + 1).double() / (self.total - out + self.vocab)
        top = max_orders(tokens, positions, self.order, self.eot)
        features = []
        for n in range(2, self.order + 1):
            use = top >= n
            context = pack(tokens, positions, n - 1)
            pair = lookup(self.keys[n], self.counts[n], (context << BITS) | targets)
            total = lookup(self.contexts[n], self.context_totals[n], context)
            types = lookup(self.contexts[n], self.context_types[n], context)
            taken = out * use
            types = (types - taken * (pair == 1)).double()
            pair, total = (pair - taken).double(), (total - taken).double()
            known = use & (total > 0)
            d = self.discount[n]
            mixed = ((pair - d).clamp(min=0) + d * types * p) / total.clamp(min=1)
            p = torch.where(known, mixed, p)
            features += [torch.log1p(total * known), torch.log1p(types * known)]
        stacked = torch.stack(features, 1) if features else torch.zeros(len(positions), 0, dtype=torch.double)
        return p.log().float(), (0.1 * stacked).float()
