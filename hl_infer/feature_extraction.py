"""Frozen pretrained embeddings (copied from hl/features.py; math unchanged).

These two backbones are PRETRAINED by third parties and used frozen (not fine-tuned by us):
  video: MCG-NJU/videomae-base-finetuned-kinetics  (VideoMAE-B, Kinetics-400)
         16 frames -> tubelet 2 -> 8 temporal steps; spatial mean -> [T=8, 768]
  audio: MIT/ast-finetuned-audioset-10-10-0.4593    (Audio Spectrogram Transformer, AudioSet)
         log-mel patches 16x16; mean over frequency; valid time patches split into 8 bins -> [T=8, 768]
They are downloaded from the Hugging Face Hub on first use (~1.3 GB together) unless they are
already in the HF cache (see README: pre-download them in the Docker image and set HF_HUB_OFFLINE=1).

Only change vs. the original: the device is chosen by the caller (default CPU) instead of
auto-selecting Apple MPS. On CPU the backbones run in float32 (same rule as the original code:
fp32 on CPU, fp16 on GPU).
"""
import numpy as np
import torch

from .preprocessing import SR, T

VIDEO_MODEL = "MCG-NJU/videomae-base-finetuned-kinetics"
AUDIO_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"


def resolve_device(device="cpu"):
    """'cpu' (default), 'cuda', 'mps' or 'auto'. Falls back to CPU if the accelerator is missing."""
    device = (device or "cpu").lower()
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    if device == "mps" and not torch.backends.mps.is_available():
        return torch.device("cpu")
    return torch.device(device)


class Extractor:
    def __init__(self, device="cpu"):
        from transformers import VideoMAEModel, ASTModel, ASTFeatureExtractor
        self.dev = resolve_device(device)
        # fp16 on GPU (MPS/CUDA); fp32 on CPU, where fp16 is slow or unsupported
        self.dtype = torch.float32 if self.dev.type == "cpu" else torch.float16
        self.vm = VideoMAEModel.from_pretrained(VIDEO_MODEL).to(self.dev, self.dtype).eval()
        self.am = ASTModel.from_pretrained(AUDIO_MODEL).to(self.dev, self.dtype).eval()
        self.afe = ASTFeatureExtractor.from_pretrained(AUDIO_MODEL)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 1, 3, 1, 1)

    @torch.inference_mode()
    def video(self, frames):  # list of [16,224,224,3] uint8
        x = torch.from_numpy(np.stack(frames)).to(self.dev).permute(0, 1, 4, 2, 3).float() / 255.0
        x = ((x - self.mean) / self.std).to(self.dtype)
        h = self.vm(pixel_values=x).last_hidden_state  # [B, 8*14*14, 768]
        h = h.view(h.shape[0], T, 14 * 14, -1).mean(2)
        return h.float().cpu().numpy().astype(np.float16)

    @torch.inference_mode()
    def audio(self, waves):  # list of float32 mono 16 kHz arrays
        feats = self.afe(waves, sampling_rate=SR, return_tensors="pt").input_values  # [B,1024,128]
        h = self.am(input_values=feats.to(self.dev, self.dtype)).last_hidden_state[:, 2:]  # drop CLS/dist tokens
        fdim, tdim = 12, 101
        h = h.view(h.shape[0], fdim, tdim, -1).mean(1)  # [B,101,768]
        out = []
        for i, w in enumerate(waves):
            valid = max(T, min(tdim, int(round(len(w) / SR * 100 / 10))))  # valid patches (hop 10 ms, stride 10)
            bins = torch.tensor_split(h[i, :valid], T, dim=0)
            out.append(torch.stack([b.mean(0) for b in bins]))
        return torch.stack(out).float().cpu().numpy().astype(np.float16)
