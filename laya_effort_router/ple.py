"""Read-only mmap extractor for Qwen3.8-Flash-Next PLE n-gram embeddings (IQ4_NL GGUF).

Extracts 2-gram and 3-gram per-layer token embeddings pre-prefill (~4.3 ms/prompt on CPU)
without modifying or interrupting a running inference server.
"""
from pathlib import Path
import mmap
import struct
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np
from tokenizers import ByteLevelBPETokenizer


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return "" if content is None else str(content)


def prepare_prompt_text(
    prompt_or_messages: Union[str, Sequence[Dict[str, Any]]],
    head_chars: int = 2048,
    tail_chars: int = 6144,
) -> str:
    """Normalize a raw prompt or OpenAI `messages` list to O(1)-bounded text before tokenization.

    - For OpenAI `messages`: selects the latest user turn (plus up to 512 trailing chars of the
      preceding assistant turn if the user message is a short follow-up < 120 chars), so 256K
      chat histories route in O(1) time on the active turn.
    - For any text exceeding `head_chars + tail_chars`: keeps head + tail characters before
      tokenization so even a 1 MB (256K-token) single prompt preserves both framing and the
      actual question at the end without tokenizing the entire 1 MB string.
    """
    if prompt_or_messages is None:
        text = ""
    elif isinstance(prompt_or_messages, str):
        text = prompt_or_messages
    else:
        if isinstance(prompt_or_messages, dict):
            msgs = [prompt_or_messages]
        elif isinstance(prompt_or_messages, (list, tuple)):
            msgs = list(prompt_or_messages)
        else:
            msgs = []
            text = str(prompt_or_messages)
        if msgs or isinstance(prompt_or_messages, (list, tuple, dict)):
            last_user_idx = -1
            for i in range(len(msgs) - 1, -1, -1):
                if isinstance(msgs[i], dict) and msgs[i].get("role") == "user":
                    last_user_idx = i
                    break
            if last_user_idx >= 0:
                user_text = _extract_message_text(msgs[last_user_idx].get("content"))
                if len(user_text.strip()) < 120 and last_user_idx > 0:
                    prev = msgs[last_user_idx - 1]
                    if isinstance(prev, dict) and prev.get("role") == "assistant":
                        prev_text = _extract_message_text(prev.get("content"))
                        if prev_text:
                            user_text = prev_text[-512:] + "\n\n" + user_text
                text = user_text
            elif msgs:
                last = msgs[-1]
                text = _extract_message_text(last.get("content") if isinstance(last, dict) else last)
            else:
                text = ""

    limit = head_chars + tail_chars
    if len(text) <= limit:
        return text
    return text[:head_chars] + "\n...\n" + text[-tail_chars:]

# Exact Qwen3.8-Flash-Next PLE n-gram hash parameters (8 x 2-gram + 8 x 3-gram heads, 160-D each = 2560-D).
PLE_EOS = 248044
MASK64 = (1 << 64) - 1
MULT = (1315423911, 2654435761, 2246822519)
VOCAB = (
    20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
    20000087, 20000093, 20000117, 20000129, 20000131, 20000159, 20000171, 20000177,
)
OFFSET = tuple(int(sum(VOCAB[:i])) for i in range(16))

# GGML IQ4_NL lookup table (16 non-linear 4-bit quantization levels).
IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

# GGUF scalar metadata type byte sizes (gguf v3).
_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _skip_gguf_val(f, vtype: int) -> None:
    if vtype == 8:  # string
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vtype == 9:  # array
        et, n = struct.unpack("<IQ", f.read(12))
        if et in _SCALAR_SIZES:
            f.seek(_SCALAR_SIZES[et] * n, 1)
        else:
            for _ in range(n):
                _skip_gguf_val(f, et)
    else:
        f.seek(_SCALAR_SIZES[vtype], 1)


def find_ple_tensor_offset(gguf_path: Path) -> int:
    """Locate the byte offset of `per_layer_token_embd.weight` inside a GGUF v3 file."""
    with Path(gguf_path).open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {gguf_path}")
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        alignment = 32
        for _ in range(n_kv):
            klen = struct.unpack("<Q", f.read(8))[0]
            key = f.read(klen).decode("utf-8", errors="replace")
            vtype = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vtype == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                _skip_gguf_val(f, vtype)

        tensors = {}
        for _ in range(n_tensors):
            nlen = struct.unpack("<Q", f.read(8))[0]
            name = f.read(nlen).decode("utf-8", errors="replace")
            ndims = struct.unpack("<I", f.read(4))[0]
            _dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
            _ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors[name] = offset

        pos = f.tell()
        data_start = (pos + alignment - 1) // alignment * alignment
        for name, offset in tensors.items():
            if "per_layer_token_embd" in name or "ngram" in name:
                return int(data_start + offset)
        raise KeyError(f"PLE n-gram tensor not found in {gguf_path}")


def ngram_rows_for_seq(token_ids: List[int]) -> np.ndarray:
    """Compute the 16 PLE table row indices (8 x 2-gram, 8 x 3-gram) per token."""
    n = len(token_ids)
    rows = np.empty((n, 16), dtype=np.uint32)
    for i in range(n):
        c0 = int(token_ids[i])
        t1 = int(token_ids[i - 1]) if i >= 1 else -1
        t2 = int(token_ids[i - 2]) if i >= 2 else -1
        cut1 = (t1 < 0) or (t1 == PLE_EOS)
        c1 = PLE_EOS if cut1 else t1
        cut2 = cut1 or (t2 < 0) or (t2 == PLE_EOS)
        c2 = PLE_EOS if cut2 else t2

        m2 = ((c0 * MULT[0]) & MASK64) ^ ((c1 * MULT[1]) & MASK64)
        m3 = m2 ^ ((c2 * MULT[2]) & MASK64)
        for g in range(8):
            rows[i, g] = (m2 % VOCAB[g]) + OFFSET[g]
            rows[i, 8 + g] = (m3 % VOCAB[8 + g]) + OFFSET[8 + g]
    return rows


def dequant_iq4nl_rows(mm: mmap.mmap, base_offset: int, row_indices: np.ndarray) -> np.ndarray:
    """Dequantize IQ4_NL rows of shape (T, 16) -> float32 (T, 2560)."""
    flat = row_indices.reshape(-1)
    n_rows = len(flat)
    raw = np.empty((n_rows, 90), dtype=np.uint8)
    for k, ridx in enumerate(flat):
        off = base_offset + int(ridx) * 90
        raw[k] = np.frombuffer(mm[off : off + 90], dtype=np.uint8)
    blks = raw.reshape(n_rows, 5, 18)
    d = blks[:, :, :2].copy().view(np.float16).astype(np.float32)
    qs = blks[:, :, 2:]
    lo = IQ4NL[qs & 0x0F]
    hi = IQ4NL[qs >> 4]
    vals = np.concatenate([lo, hi], axis=-1) * d
    return vals.reshape(row_indices.shape[0], 16 * 160)


class PLEExtractor:
    """Read-only mmap extractor for Qwen3.8 PLE n-gram sequences and multi-scale summary vectors."""

    RICH_DIM = 5169  # 2560 mean + 2560 std + 49 norm/quantile/head stats
    SEQ_DIM = 2560

    def __init__(self, gguf_path: Path, tokenizer_dir: Path, max_len: int = 256):
        self.gguf_path = Path(gguf_path)
        self.tokenizer_dir = Path(tokenizer_dir)
        self.max_len = int(max_len)
        if self.max_len < 1:
            raise ValueError(f"max_len must be >= 1, got {max_len}")
        self.base_offset = find_ple_tensor_offset(self.gguf_path)
        self.tok = ByteLevelBPETokenizer.from_file(
            str(self.tokenizer_dir / "vocab.json"),
            str(self.tokenizer_dir / "merges.txt"),
        )
        self._file = self.gguf_path.open("rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "PLEExtractor":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def extract_one(self, prompt: Union[str, Sequence[Dict[str, Any]]]) -> Tuple[np.ndarray, np.ndarray]:
        """Return (rich_vec[5169], token_seq[T, 2560]) for a single prompt or OpenAI messages list."""
        if self._mm is None:
            raise RuntimeError("PLEExtractor is closed")
        text = prepare_prompt_text(prompt)
        ids = self.tok.encode(text).ids
        if len(ids) > self.max_len:
            head_n = self.max_len // 4
            tail_n = self.max_len - head_n
            ids = (ids[:head_n] if head_n > 0 else []) + (ids[-tail_n:] if tail_n > 0 else [])
        if not ids:
            ids = [0]
        ridx = ngram_rows_for_seq(ids)
        vecs = dequant_iq4nl_rows(self._mm, self.base_offset, ridx).astype(np.float32)
        v_mean = vecs.mean(axis=0)
        v_std = vecs.std(axis=0)
        n2 = np.linalg.norm(vecs[:, :1280], axis=1)
        n3 = np.linalg.norm(vecs[:, 1280:], axis=1)
        nt = np.linalg.norm(vecs, axis=1)
        ratio = n3 / (n2 + 1e-6)
        q_nt = np.quantile(nt, [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
        q_r = np.quantile(ratio, [0.1, 0.5, 0.9])
        h_norms = np.linalg.norm(vecs.reshape(len(ids), 16, 160), axis=2)
        stats = np.concatenate([
            [nt.mean(), nt.std(), n2.mean(), n3.mean(), ratio.mean(), ratio.std(), float(len(ids)) / 256.0],
            q_nt, q_r, h_norms.mean(axis=0), h_norms.std(axis=0),
        ]).astype(np.float32)
        rich = np.concatenate([v_mean, v_std, stats])
        return rich, vecs

    def extract_batch(self, prompts: Sequence[Union[str, Sequence[Dict[str, Any]]]]) -> Tuple[np.ndarray, List[np.ndarray]]:
        if not prompts:
            return np.zeros((0, self.RICH_DIM), dtype=np.float32), []
        rich_list, seqs = [], []
        for p in prompts:
            r, s = self.extract_one(p)
            rich_list.append(r)
            seqs.append(s)
        return np.stack(rich_list), seqs
