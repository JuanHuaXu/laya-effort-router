"""Standalone H13d Pre-Prefill Effort Router (Qwen3.8 PLE N-grams + Optional Frozen Laya mmBERT).

Supports two operating modes:
- mode="blend" (H13d, default): 50/50 ensemble of H13a (MultiPool PLE MLP) + H13c (AttnPool PLE + Laya 768-D).
  Matches always_medium downstream accuracy (~84.2% vs 84.4%) with ~59% token savings and 0/2,717 Laya retention loss.
- mode="ple_only" (H13a): MultiPool PLE MLP alone (~4.3 ms/prompt, zero Laya forward pass, ~76% token savings).
"""
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ple import PLEExtractor, prepare_prompt_text

PromptInput = Union[str, Sequence[Dict[str, Any]]]

EFFORT_QUESTION = {
    "t": "choice",
    "ins": "Decide the minimum thinking effort the downstream assistant needs to answer accurately.",
    "crit": {
        "off": "Answer directly without extended chain-of-thought reasoning.",
        "medium": "Use deliberate multi-step reasoning before giving the final answer.",
    },
}


@dataclass
class EffortPrediction:
    level: str
    prob_medium: float
    threshold: float
    latency_ms: float


class RichPLEMLP(nn.Module):
    def __init__(self, in_dim: int = PLEExtractor.RICH_DIM, hidden: int = 128, dropout: float = 0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiHeadAttnPoolNet(nn.Module):
    """4-head attention pooler over token-level (T, 2560) PLE sequences + frozen Laya 768-D."""

    def __init__(self, ple_dim: int = 2560, proj_dim: int = 128, n_heads: int = 4, laya_dim: int = 768, dropout: float = 0.4):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(ple_dim), nn.Linear(ple_dim, proj_dim), nn.GELU(), nn.Dropout(dropout))
        self.queries = nn.Parameter(torch.randn(n_heads, proj_dim) * 0.02)
        self.laya_dim = laya_dim
        if laya_dim > 0:
            self.laya_proj = nn.Sequential(nn.LayerNorm(laya_dim), nn.Linear(laya_dim, 64), nn.GELU(), nn.Dropout(dropout))
            in_cls = proj_dim * n_heads + proj_dim + 64
        else:
            in_cls = proj_dim * n_heads + proj_dim
        self.head = nn.Sequential(nn.LayerNorm(in_cls), nn.Dropout(dropout), nn.Linear(in_cls, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, seq_padded: torch.Tensor, mask: torch.Tensor, laya_vec: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.proj(seq_padded)
        scores = torch.einsum("btd,hd->bht", h, self.queries) / (h.shape[-1] ** 0.5)
        scores = scores.masked_fill(~mask[:, None, :], -1e9)
        attn = torch.softmax(scores, dim=-1)
        pooled_heads = torch.einsum("bht,btd->bhd", attn, h).reshape(h.shape[0], -1)
        m = mask.float().unsqueeze(-1)
        mean_h = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        parts = [pooled_heads, mean_h, self.laya_proj(laya_vec)] if (self.laya_dim > 0 and laya_vec is not None) else [pooled_heads, mean_h]
        return self.head(torch.cat(parts, dim=-1))


def _pad_seqs(seqs: Sequence[np.ndarray]) -> Tuple[torch.Tensor, torch.Tensor]:
    tmax = max(s.shape[0] for s in seqs)
    out = torch.zeros(len(seqs), tmax, seqs[0].shape[1], dtype=torch.float32)
    mask = torch.zeros(len(seqs), tmax, dtype=torch.bool)
    for i, s in enumerate(seqs):
        t = s.shape[0]
        out[i, :t] = torch.from_numpy(s)
        mask[i, :t] = True
    return out, mask


def _best_bal_thresh(probs: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    best_t, best_b = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        pred = (probs >= t).astype(int)
        b = 0.5 * (float((pred[y == 0] == 0).mean()) + float((pred[y == 1] == 1).mean()))
        if b > best_b:
            best_b, best_t = b, float(t)
    return best_t, best_b


def extract_laya_pooled(agent, prompts: Sequence[PromptInput], batch_size: int = 32) -> np.ndarray:
    """Extract frozen 768-D masked mean-pooled mmBERT states from a Laya Agent."""
    from laya.common import build_sequence
    from laya.train import collate_items

    max_len = int(agent.cfg.get("max_len", 512)) if hasattr(agent, "cfg") else 512
    head_max_len = int(agent.cfg.get("head_max_len", 192)) if hasattr(agent, "cfg") else 192
    items = []
    for p in prompts:
        text = prepare_prompt_text(p)
        ids, markers = build_sequence(
            agent.tok, text, EFFORT_QUESTION, max_len, head_max_len, truncate_left=True,
        )
        items.append({"ids": ids, "markers": markers, "qtype": 0})
    feats = np.zeros((len(prompts), 768), dtype=np.float32)
    agent.model.eval()
    enc_device = next(agent.model.encoder.parameters()).device
    for off in range(0, len(prompts), batch_size):
        chunk = items[off : off + batch_size]
        batch = collate_items([chunk], agent.tok.pad_token_id)
        with torch.inference_mode():
            h = agent.model.encoder(
                input_ids=batch["input_ids"].to(enc_device),
                attention_mask=batch["attention_mask"].to(enc_device),
            ).last_hidden_state
            m = batch["attention_mask"].to(enc_device).float().unsqueeze(-1)
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        feats[off : off + len(chunk)] = pooled.cpu().numpy()
    return feats


def _fit_mlp(X: np.ndarray, y: np.ndarray, seed: int, steps: int = 150, wd: float = 0.2) -> Tuple[RichPLEMLP, np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    mu = X.mean(axis=0, keepdims=True).astype(np.float32)
    sd = (X.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
    xtr = torch.from_numpy((X - mu) / sd)
    ytr = torch.tensor(y, dtype=torch.long)
    w_cls = torch.tensor([1.0 / (y == 0).sum(), 1.0 / (y == 1).sum()], dtype=torch.float32)
    w_cls = w_cls / w_cls.mean()
    net = RichPLEMLP(in_dim=X.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    for _ in range(steps):
        net.train()
        opt.zero_grad()
        F.cross_entropy(net(xtr), ytr, weight=w_cls).backward()
        opt.step()
    net.eval()
    return net, mu, sd


def _fit_attn(seqs: Sequence[np.ndarray], y: np.ndarray, laya_vecs: Optional[np.ndarray], seed: int, steps: int = 100, batch_size: int = 32) -> MultiHeadAttnPoolNet:
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    laya_dim = laya_vecs.shape[1] if laya_vecs is not None else 0
    net = MultiHeadAttnPoolNet(ple_dim=2560, proj_dim=128, n_heads=4, laya_dim=laya_dim, dropout=0.4)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.1)
    idx0, idx1 = np.where(y == 0)[0], np.where(y == 1)[0]
    for _ in range(steps):
        net.train()
        pick = np.concatenate([rng.choice(idx0, batch_size // 2), rng.choice(idx1, batch_size // 2)])
        x, m = _pad_seqs([seqs[i] for i in pick])
        lv = torch.from_numpy(laya_vecs[pick]) if laya_vecs is not None else None
        yt = torch.tensor(y[pick], dtype=torch.long)
        opt.zero_grad()
        loss = F.cross_entropy(net(x, m, lv), yt, label_smoothing=0.05)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    net.eval()
    return net


class EffortRouter:
    """Pre-prefill thinking-level router (`off` vs `medium`) backed by Qwen3.8 PLE n-grams + optional frozen Laya."""

    def __init__(
        self,
        mode: str,
        threshold: float,
        ple_extractor: PLEExtractor,
        mlp_models: List[RichPLEMLP],
        mlp_mu: np.ndarray,
        mlp_sd: np.ndarray,
        attn_models: Optional[List[MultiHeadAttnPoolNet]] = None,
        laya_agent=None,
        laya_dim: int = 768,
        oof_bal: Optional[float] = None,
    ):
        self.mode = mode
        self.threshold = float(threshold)
        self.ple = ple_extractor
        self.mlp_models = mlp_models
        self.mlp_mu = mlp_mu.astype(np.float32)
        self.mlp_sd = mlp_sd.astype(np.float32)
        self.attn_models = attn_models or []
        self.laya_agent = laya_agent
        self.laya_dim = int(laya_dim)
        self.oof_bal = oof_bal

    @classmethod
    def fit(
        cls,
        prompts: Sequence[str],
        labels: Sequence[str],
        ple_extractor: PLEExtractor,
        laya_agent=None,
        mode: str = "blend",
        seeds: Tuple[int, ...] = (17, 29, 43),
    ) -> "EffortRouter":
        if mode not in ("blend", "ple_only"):
            raise ValueError(f"mode must be 'blend' or 'ple_only', got {mode!r}")
        if mode == "blend" and laya_agent is None:
            raise ValueError("laya_agent is required when mode='blend'")
        if len(prompts) != len(labels):
            raise ValueError(f"prompts ({len(prompts)}) and labels ({len(labels)}) length mismatch")
        bad = set(labels) - {"off", "medium"}
        if bad:
            raise ValueError(f"labels must be 'off' or 'medium', got unknown: {sorted(bad)}")

        y = np.array([1 if lbl == "medium" else 0 for lbl in labels], dtype=np.int64)
        idx0, idx1 = np.where(y == 0)[0], np.where(y == 1)[0]
        n_folds = min(5, len(idx0), len(idx1))
        if n_folds < 2:
            raise ValueError(f"need at least 2 examples of each class to fit, got off={len(idx0)}, medium={len(idx1)}")
        rich, seqs = ple_extractor.extract_batch(list(prompts))
        laya_vecs = extract_laya_pooled(laya_agent, prompts) if mode == "blend" else None

        # Stratified k-fold OOF strictly on train to calibrate threshold
        rng = np.random.RandomState(17)
        rng.shuffle(idx0); rng.shuffle(idx1)
        folds = [[] for _ in range(n_folds)]
        for i, idx in enumerate(idx0): folds[i % n_folds].append(idx)
        for i, idx in enumerate(idx1): folds[i % n_folds].append(idx)

        oof_mlp = np.zeros(len(y), dtype=np.float32)
        oof_attn = np.zeros(len(y), dtype=np.float32)
        for k in range(n_folds):
            va = np.array(folds[k])
            tr = np.array([x for j in range(n_folds) if j != k for x in folds[j]])
            net_m, mu, sd = _fit_mlp(rich[tr], y[tr], seed=17 + k)
            with torch.inference_mode():
                oof_mlp[va] = torch.softmax(net_m(torch.from_numpy((rich[va] - mu) / sd)), dim=-1)[:, 1].numpy()
            if mode == "blend":
                net_a = _fit_attn([seqs[i] for i in tr], y[tr], laya_vecs[tr], seed=17 + k)
                x, m = _pad_seqs([seqs[i] for i in va])
                with torch.inference_mode():
                    oof_attn[va] = torch.softmax(net_a(x, m, torch.from_numpy(laya_vecs[va])), dim=-1)[:, 1].numpy()

        oof = 0.5 * (oof_mlp + oof_attn) if mode == "blend" else oof_mlp
        thresh, oof_bal = _best_bal_thresh(oof, y)

        mlp_models = []
        mu_ref, sd_ref = None, None
        for s in seeds:
            net_m, mu, sd = _fit_mlp(rich, y, seed=s)
            mlp_models.append(net_m)
            mu_ref, sd_ref = mu, sd

        attn_models = [_fit_attn(seqs, y, laya_vecs, seed=s) for s in seeds] if mode == "blend" else []
        return cls(
            mode=mode, threshold=thresh, ple_extractor=ple_extractor,
            mlp_models=mlp_models, mlp_mu=mu_ref, mlp_sd=sd_ref,
            attn_models=attn_models, laya_agent=laya_agent,
            laya_dim=(laya_vecs.shape[1] if laya_vecs is not None else 0),
            oof_bal=round(oof_bal, 4),
        )

    def predict_probs(self, prompts: Sequence[PromptInput]) -> np.ndarray:
        if not prompts:
            return np.zeros((0,), dtype=np.float32)
        rich, seqs = self.ple.extract_batch(prompts)
        x_mlp = torch.from_numpy((rich - self.mlp_mu) / self.mlp_sd)
        with torch.inference_mode():
            p_mlp = np.mean([torch.softmax(m(x_mlp), dim=-1)[:, 1].numpy() for m in self.mlp_models], axis=0)
        if self.mode == "ple_only":
            return p_mlp

        laya_vecs = extract_laya_pooled(self.laya_agent, prompts)
        p_attn_seeds = []
        for net in self.attn_models:
            chunks = []
            for off in range(0, len(seqs), 32):
                x, m = _pad_seqs(seqs[off : off + 32])
                lv = torch.from_numpy(laya_vecs[off : off + 32])
                with torch.inference_mode():
                    chunks.append(torch.softmax(net(x, m, lv), dim=-1)[:, 1].numpy())
            p_attn_seeds.append(np.concatenate(chunks))
        p_attn = np.mean(p_attn_seeds, axis=0)
        return 0.5 * (p_mlp + p_attn)

    def predict(self, prompt: PromptInput) -> EffortPrediction:
        t0 = time.perf_counter()
        prob = float(self.predict_probs([prompt])[0])
        ms = (time.perf_counter() - t0) * 1000.0
        return EffortPrediction(
            level="medium" if prob >= self.threshold else "off",
            prob_medium=round(prob, 4),
            threshold=round(self.threshold, 4),
            latency_ms=round(ms, 2),
        )

    def save(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta: Dict = dict(
            version=1,
            mode=self.mode,
            threshold=self.threshold,
            oof_bal=self.oof_bal,
            n_mlp=len(self.mlp_models),
            n_attn=len(self.attn_models),
            rich_dim=int(self.mlp_mu.shape[1]),
            laya_dim=self.laya_dim,
        )
        (out_dir / "config.json").write_text(json.dumps(meta, indent=2))
        np.savez(out_dir / "mlp_norm.npz", mu=self.mlp_mu, sd=self.mlp_sd)
        payload = {
            "mlp": [m.state_dict() for m in self.mlp_models],
            "attn": [m.state_dict() for m in self.attn_models],
        }
        torch.save(payload, out_dir / "weights.pt")

    @classmethod
    def load(cls, model_dir: Path, ple_extractor: PLEExtractor, laya_agent=None) -> "EffortRouter":
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "config.json").read_text())
        if meta["mode"] == "blend" and laya_agent is None:
            raise ValueError("laya_agent is required to load a mode='blend' EffortRouter")
        with np.load(model_dir / "mlp_norm.npz") as norm:
            mu, sd = norm["mu"].copy(), norm["sd"].copy()
        weights = torch.load(model_dir / "weights.pt", map_location="cpu", weights_only=True)
        mlp_models = []
        for sd_w in weights["mlp"]:
            m = RichPLEMLP(in_dim=meta["rich_dim"])
            m.load_state_dict(sd_w)
            m.eval()
            mlp_models.append(m)
        attn_models = []
        for sd_w in weights["attn"]:
            m = MultiHeadAttnPoolNet(ple_dim=2560, proj_dim=128, n_heads=4, laya_dim=meta["laya_dim"])
            m.load_state_dict(sd_w)
            m.eval()
            attn_models.append(m)
        return cls(
            mode=meta["mode"], threshold=meta["threshold"], ple_extractor=ple_extractor,
            mlp_models=mlp_models, mlp_mu=mu, mlp_sd=sd,
            attn_models=attn_models, laya_agent=laya_agent,
            laya_dim=meta["laya_dim"], oof_bal=meta.get("oof_bal"),
        )
