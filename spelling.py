"""What a model can know of its tokens' spellings before it learns: which tokens are spelled alike, the byte
trigrams of each token's spelling, and where its head places each token. All are cpu-language-model-autoresearch's
findings (55715f6, 93f2b44 and d97bc55), made here from the tokenizer that the model reads (tokenizer.py), not from
autoresearch's."""
import hashlib
import re
import unicodedata


def vocabulary(tokenizer):
    """Each token's exact bytes, and the special tokens' ids."""
    encoding = tokenizer.encoding
    pieces = [encoding.decode_single_token_bytes(token) for token in range(tokenizer.vocab)]
    return pieces, {encoding.encode_single_token(name) for name in encoding.special_tokens_set}


def spelling_key(piece):
    """What tokens spelled alike share: the text without case, accents, a compatibility form's differences, or the
    spaces around it (one space stays one space); bytes that are not whole UTF-8 characters keep their own key."""
    try:
        text = piece.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return "bytes", piece
    normalized = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", text))
    normalized = "".join(c for c in normalized if unicodedata.category(c) != "Mn").lower()
    normalized = re.sub(r"[ \t\r\n]+", " ", normalized)
    if normalized != " ":
        normalized = normalized.strip()
    return "text", normalized or text


def spelling_groups(pieces, special=()):
    """For each token, the lowest id of the tokens spelled alike (spelling_key); each special token is its own."""
    first, groups = {}, []
    for token, piece in enumerate(pieces):
        key = ("special", token) if token in special else spelling_key(piece)
        groups.append(first.setdefault(key, token))
    return groups


def spelling_bags(pieces, special=(), buckets=4096):
    """Each token's spelling as a bag of byte trigrams, the start and the end of the token counting as symbols, each
    hashed to one of `buckets` rows: (the rows of all tokens' trigrams one after another, where each token's start
    in them, with their end last), as torch.nn.EmbeddingBag takes them. A special token has none."""
    rows, offsets = [], [0]
    for token, piece in enumerate(pieces):
        if token not in special and piece:
            symbols = (256, *piece, 257)
            for start in range(len(piece)):
                gram = b"".join(symbol.to_bytes(2, "little") for symbol in symbols[start:start + 3])
                digest = hashlib.blake2b(gram, digest_size=8, person=b"cpu-spelling").digest()
                rows.append(int.from_bytes(digest, "little") % buckets)
        offsets.append(len(rows))
    return rows, offsets


def output_places(pieces, special=()):
    """For each token, its place in a head of groups (gpt.HierarchicalHead) when the tokens that are not special stand
    in the order of their bytes, so that each group holds tokens that begin alike; the special tokens keep theirs."""
    slots = [token for token in range(len(pieces)) if token not in special]
    places = list(range(len(pieces)))
    for slot, token in zip(slots, sorted(slots, key=lambda token: (pieces[token], token))):
        places[token] = slot
    return places
