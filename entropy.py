import heapq
import struct
from collections import Counter
import numpy as np

# Forhåndsberegnede oppslagstabeller for vektorisert RDO bit-estimering
_DC_COST_LUT = np.zeros(32769, dtype=np.float64)
_AC_COST_LUT = np.zeros(32769, dtype=np.float64)
_DC_COST_LUT[0] = 4.6  # 2.6 (DC) + 2.0 (EOB)
for _v in range(1, 32769):
    _bl = _v.bit_length()
    _DC_COST_LUT[_v] = 4.6 + _bl
    _AC_COST_LUT[_v] = 2.05 + 1.65 * _bl  # (2.5 - 0.45) + 1.65*cat

_POS_WEIGHTS = {
    L: np.arange(1, L, dtype=np.float64) * 0.45 for L in (16, 64, 256, 1024)
}


def estimate_block_bits_batch(q_zz_all: np.ndarray) -> np.ndarray:
    """
    Vektorisert bit-estimator for (K, L) kvantiserte zigzag-blokker.
    Utnytter den eksakte run-length-identiteten: sum(runs) = last_nz + 1 - nnz.
    """
    L = q_zz_all.shape[1]
    pos_w = _POS_WEIGHTS[L]
    abs_q = np.abs(q_zz_all)
    ac = abs_q[:, 1:]
    return (
        _DC_COST_LUT[abs_q[:, 0]]
        + _AC_COST_LUT[ac].sum(axis=1)
        + np.where(ac, pos_w, 0.0).max(axis=1)
    )


class BitWriter:
    """Pakker vilkårlige bitsekvenser til bytes."""

    def __init__(self):
        self._buf = bytearray()
        self._acc = 0
        self._nbits = 0

    def write_bits(self, value: int, length: int) -> None:
        if length == 0:
            return
        self._acc = (self._acc << length) | (value & ((1 << length) - 1))
        self._nbits += length
        while self._nbits >= 8:
            self._nbits -= 8
            self._buf.append((self._acc >> self._nbits) & 0xFF)
            self._acc &= (1 << self._nbits) - 1

    def get_bytes(self) -> bytes:
        if self._nbits > 0:
            self._buf.append((self._acc << (8 - self._nbits)) & 0xFF)
            self._nbits = 0
            self._acc = 0
        return bytes(self._buf)


class BitReader:
    """Leser enkeltbiter og heltall fra en bytestrøm."""

    def __init__(self, data: bytes, offset: int = 0):
        self._data = data
        self._pos = offset
        self._acc = 0
        self._nbits = 0

    def read_bit(self) -> int:
        if self._nbits == 0:
            self._acc = self._data[self._pos]
            self._pos += 1
            self._nbits = 8
        self._nbits -= 1
        return (self._acc >> self._nbits) & 1

    def read_bits(self, length: int) -> int:
        if length == 0:
            return 0
        while self._nbits < length:
            self._acc = (self._acc << 8) | self._data[self._pos]
            self._pos += 1
            self._nbits += 8
        self._nbits -= length
        val = (self._acc >> self._nbits) & ((1 << length) - 1)
        self._acc &= (1 << self._nbits) - 1
        return val


def build_canonical_huffman(freqs: Counter) -> dict[int, tuple[int, int]]:
    """Bygg kanonisk Huffman-kodebok: symbol -> (kode, bitlengde)."""
    if not freqs:
        return {}
    if len(freqs) == 1:
        sym = next(iter(freqs))
        return {sym: (0, 1)}

    heap = []
    uid = 0
    for sym, freq in freqs.items():
        heapq.heappush(heap, (freq, uid, sym))
        uid += 1

    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)
        f2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (f1 + f2, uid, (n1, n2)))
        uid += 1

    lengths: dict[int, int] = {}

    def _walk(node, depth: int):
        if isinstance(node, int):
            lengths[node] = depth
        else:
            _walk(node[0], depth + 1)
            _walk(node[1], depth + 1)

    _walk(heap[0][2], 0)

    sorted_syms = sorted(lengths.items(), key=lambda x: (x[1], x[0]))
    codebook: dict[int, tuple[int, int]] = {}
    code = 0
    prev_len = 0
    for sym, length in sorted_syms:
        code <<= (length - prev_len)
        codebook[sym] = (code, length)
        code += 1
        prev_len = length
    return codebook


def _build_decode_tables(codebook: dict[int, tuple[int, int]]) -> tuple[list, dict]:
    """Bygger 8-bits hurtigoppslagstabell (kode <= 8 bit) + tre-fallback for lengre koder."""
    lut = [None] * 256
    root: dict = {}
    for sym, (code, length) in codebook.items():
        if length <= 8:
            pad = 8 - length
            base = code << pad
            entry = (sym, length)
            for suffix in range(1 << pad):
                lut[base | suffix] = entry
        node = root
        for shift in range(length - 1, -1, -1):
            bit = (code >> shift) & 1
            if shift == 0:
                node[bit] = sym
            else:
                node = node.setdefault(bit, {})
    return lut, root


def _serialize_codebook(codebook: dict[int, tuple[int, int]]) -> bytes:
    """Lagre kanonisk kodebok kompakt (symbol, bitlengde)."""
    out = bytearray(struct.pack("<H", len(codebook)))
    for sym, (_, length) in codebook.items():
        out.extend(struct.pack("<BB", sym, length))
    return bytes(out)


def _deserialize_codebook(data: bytes, offset: int) -> tuple[list, dict, int]:
    (count,) = struct.unpack_from("<H", data, offset)
    offset += 2
    entries = []
    for _ in range(count):
        sym, length = struct.unpack_from("<BB", data, offset)
        offset += 2
        entries.append((sym, length))

    entries.sort(key=lambda x: (x[1], x[0]))
    codebook: dict[int, tuple[int, int]] = {}
    code = 0
    prev_len = 0
    for sym, length in entries:
        code <<= (length - prev_len)
        codebook[sym] = (code, length)
        code += 1
        prev_len = length
    lut, tree = _build_decode_tables(codebook)
    return lut, tree, offset


def encode_channel_blocks(zigzag_blocks: np.ndarray, use_dc_dpcm: bool = True) -> bytes:
    """
    Rask koding av (N, L) kvantiserte zigzag-blokker til komplett bytestrøm
    med kanonisk Huffman (DC + AC), ZRL (0xF0) og EOB (0x00).
    """
    n_blocks = len(zigzag_blocks)
    if n_blocks == 0:
        return b""
    block_len = int(zigzag_blocks.shape[1])
    last_ac_idx = block_len - 2

    # Konverter én gang til Python-lister for minimal per-element-kostnad
    rows = zigzag_blocks.tolist()
    dc_tokens: list[tuple[int, int]] = []
    ac_tokens: list[tuple[int, int, int]] = []
    dc_freqs = Counter()
    ac_freqs = Counter()

    prev_dc = 0
    dc_append = dc_tokens.append
    ac_append = ac_tokens.append

    for row in rows:
        raw_dc = row[0]
        if use_dc_dpcm:
            dc_val = raw_dc - prev_dc
            if dc_val > 32767:
                dc_val = 32767
            elif dc_val < -32767:
                dc_val = -32767
            prev_dc += dc_val
        else:
            dc_val = raw_dc
            if dc_val > 32767:
                dc_val = 32767
            elif dc_val < -32767:
                dc_val = -32767

        if dc_val == 0:
            cat, extra = 0, 0
        else:
            cat = (dc_val if dc_val > 0 else -dc_val).bit_length()
            extra = dc_val if dc_val > 0 else dc_val + (1 << cat) - 1
        dc_append((cat, extra))
        dc_freqs[cat] += 1

        run = 0
        last_nz = -1
        for p in range(1, block_len):
            val = row[p]
            if val == 0:
                run += 1
                continue
            if val > 16383:
                val = 16383
            elif val < -16383:
                val = -16383
            while run >= 16:
                ac_append((0xF0, 0, 0))
                ac_freqs[0xF0] += 1
                run -= 16
            c_ac = (val if val > 0 else -val).bit_length()
            e_ac = val if val > 0 else val + (1 << c_ac) - 1
            sym = (run << 4) | c_ac
            ac_append((sym, c_ac, e_ac))
            ac_freqs[sym] += 1
            run = 0
            last_nz = p - 1

        if last_nz < last_ac_idx:
            ac_append((0x00, 0, 0))
            ac_freqs[0x00] += 1

    dc_book = build_canonical_huffman(dc_freqs)
    ac_book = build_canonical_huffman(ac_freqs)

    # Inline bit-pakking uten metodekall per symbol
    buf = bytearray()
    buf_append = buf.append
    acc = 0
    nbits = 0
    ac_idx = 0

    for b in range(n_blocks):
        dc_cat, dc_extra = dc_tokens[b]
        code, clen = dc_book[dc_cat]
        acc = (acc << clen) | code
        nbits += clen
        if dc_cat:
            acc = (acc << dc_cat) | dc_extra
            nbits += dc_cat
        while nbits >= 8:
            nbits -= 8
            buf_append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1

        coeff_pos = 1
        while coeff_pos < block_len:
            sym, c_ac, e_ac = ac_tokens[ac_idx]
            ac_idx += 1
            code, clen = ac_book[sym]
            acc = (acc << clen) | code
            nbits += clen
            if sym == 0x00:
                while nbits >= 8:
                    nbits -= 8
                    buf_append((acc >> nbits) & 0xFF)
                    acc &= (1 << nbits) - 1
                break
            if sym == 0xF0:
                coeff_pos += 16
            else:
                acc = (acc << c_ac) | e_ac
                nbits += c_ac
                coeff_pos += (sym >> 4) + 1
            while nbits >= 8:
                nbits -= 8
                buf_append((acc >> nbits) & 0xFF)
                acc &= (1 << nbits) - 1

    if nbits > 0:
        buf_append((acc << (8 - nbits)) & 0xFF)

    header = _serialize_codebook(dc_book) + _serialize_codebook(ac_book)
    return header + bytes(buf)


def decode_channel_blocks(
    data: bytes,
    num_blocks: int,
    block_len: int = 64,
    use_dc_dpcm: bool = True,
) -> np.ndarray:
    """Rask 8-bits LUT-dekoding av bytestrømmen tilbake til eksakte (N, L) zigzag-blokker."""
    if num_blocks == 0:
        return np.zeros((0, block_len), dtype=np.int32)

    dc_lut, dc_tree, offset = _deserialize_codebook(data, 0)
    ac_lut, ac_tree, offset = _deserialize_codebook(data, offset)

    data_len = len(data)
    pos_byte = offset
    acc = 0
    nbits = 0

    blocks = np.zeros((num_blocks, block_len), dtype=np.int32)
    prev_dc = 0

    for b in range(num_blocks):
        # Les DC-kategori via 8-bits LUT
        while nbits < 8 and pos_byte < data_len:
            acc = (acc << 8) | data[pos_byte]
            pos_byte += 1
            nbits += 8
        peek = (acc >> (nbits - 8)) & 0xFF if nbits >= 8 else (acc << (8 - nbits)) & 0xFF
        hit = dc_lut[peek]
        if hit is not None:
            dc_cat, clen = hit
            nbits -= clen
            acc &= (1 << nbits) - 1
        else:
            node = dc_tree
            while isinstance(node, dict):
                if nbits == 0:
                    acc = data[pos_byte]
                    pos_byte += 1
                    nbits = 8
                nbits -= 1
                node = node[(acc >> nbits) & 1]
                acc &= (1 << nbits) - 1
            dc_cat = node

        if dc_cat:
            while nbits < dc_cat:
                acc = (acc << 8) | data[pos_byte]
                pos_byte += 1
                nbits += 8
            nbits -= dc_cat
            bits = (acc >> nbits) & ((1 << dc_cat) - 1)
            acc &= (1 << nbits) - 1
            dc_val = bits if bits >= (1 << (dc_cat - 1)) else bits - ((1 << dc_cat) - 1)
        else:
            dc_val = 0

        if use_dc_dpcm:
            prev_dc += dc_val
            blocks[b, 0] = prev_dc
        else:
            blocks[b, 0] = dc_val

        # Les AC-koeffisienter
        pos = 1
        row = blocks[b]
        while pos < block_len:
            while nbits < 8 and pos_byte < data_len:
                acc = (acc << 8) | data[pos_byte]
                pos_byte += 1
                nbits += 8
            peek = (acc >> (nbits - 8)) & 0xFF if nbits >= 8 else (acc << (8 - nbits)) & 0xFF
            hit = ac_lut[peek]
            if hit is not None:
                sym, clen = hit
                nbits -= clen
                acc &= (1 << nbits) - 1
            else:
                node = ac_tree
                while isinstance(node, dict):
                    if nbits == 0:
                        acc = data[pos_byte]
                        pos_byte += 1
                        nbits = 8
                    nbits -= 1
                    node = node[(acc >> nbits) & 1]
                    acc &= (1 << nbits) - 1
                sym = node

            if sym == 0x00:
                break
            if sym == 0xF0:
                pos += 16
                continue
            run = sym >> 4
            cat = sym & 0x0F
            while nbits < cat:
                acc = (acc << 8) | data[pos_byte]
                pos_byte += 1
                nbits += 8
            nbits -= cat
            bits = (acc >> nbits) & ((1 << cat) - 1)
            acc &= (1 << nbits) - 1
            pos += run
            row[pos] = bits if bits >= (1 << (cat - 1)) else bits - ((1 << cat) - 1)
            pos += 1

    return blocks


def encode_split_flags(flags: list[int]) -> bytes:
    """Pakker kvadtre-splittflagg (0=behold blokk, 1=splitt i 4) kompakt som 1 bit per node."""
    if not flags:
        return b""
    buf = bytearray()
    buf_append = buf.append
    acc = 0
    nbits = 0
    for f in flags:
        acc = (acc << 1) | (1 if f else 0)
        nbits += 1
        if nbits == 8:
            buf_append(acc)
            acc = 0
            nbits = 0
    if nbits > 0:
        buf_append((acc << (8 - nbits)) & 0xFF)
    return bytes(buf)


def encode_symbol_list(symbols: list[int]) -> bytes:
    """Kanonisk Huffman-koding av MPM-modussymboler (0..7) for alle løvblokker i kvadtreet."""
    if not symbols:
        return b""
    freqs = Counter(symbols)
    book = build_canonical_huffman(freqs)
    buf = bytearray()
    buf_append = buf.append
    acc = 0
    nbits = 0
    for s in symbols:
        code, clen = book[s]
        acc = (acc << clen) | code
        nbits += clen
        while nbits >= 8:
            nbits -= 8
            buf_append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1
    if nbits > 0:
        buf_append((acc << (8 - nbits)) & 0xFF)
    return _serialize_codebook(book) + bytes(buf)


def decode_symbol_list(data: bytes, count: int) -> list[int]:
    """Rask 8-bits LUT-dekoding av Huffman-kodede MPM-modussymboler."""
    if count == 0 or not data:
        return []
    lut, tree, offset = _deserialize_codebook(data, 0)
    data_len = len(data)
    pos_byte = offset
    acc = 0
    nbits = 0
    out = [0] * count

    for i in range(count):
        while nbits < 8 and pos_byte < data_len:
            acc = (acc << 8) | data[pos_byte]
            pos_byte += 1
            nbits += 8
        peek = (acc >> (nbits - 8)) & 0xFF if nbits >= 8 else (acc << (8 - nbits)) & 0xFF
        hit = lut[peek]
        if hit is not None:
            sym, clen = hit
            nbits -= clen
            acc &= (1 << nbits) - 1
            out[i] = sym
        else:
            node = tree
            while isinstance(node, dict):
                if nbits == 0:
                    acc = data[pos_byte]
                    pos_byte += 1
                    nbits = 8
                nbits -= 1
                node = node[(acc >> nbits) & 1]
                acc &= (1 << nbits) - 1
            out[i] = node
    return out
