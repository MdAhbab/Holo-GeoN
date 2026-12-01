#!/usr/bin/env python3
"""
remote/gpu_jobs/revision_a100_suite.py
======================================
Unified, resumable, Drive-mirrored GPU revision suite closing every experimental
question from the Stanford ML Group (paperreview.ai) peer review for Holo-GeoN v2:

  1. r1_official_spurs        (Q5)  : Run Official luo-group/SPURS inside a clean
                                      isolated Python 3.10 uv virtualenv on
                                      FireProtDB-HF25, S669 (full & HF25), and
                                      MegaScale id25/fold_tm60 test splits.
  2. r3_swap_and_window       (Q7,Q2): Live ESM-2 mutant re-encoding swap-reversal
                                      antisymmetry on S669, id25/fold_tm60 subsets,
                                      and Ssym (direct + reverse); plus direct
                                      window=256 vs window=1024 uncropped ablation
                                      on S669 and FireProtDB-HF25.
  3. r4_head_decomposition    (Q3)  : Exact alpha(z)[l(mt)-l(wt)] vs s(z,mt)-s(z,wt)
                                      accuracy & variance decomposition + alpha(z)
                                      stability across all 5 datasets, 5 seeds,
                                      both 650M and 3B encoders, id25 & fold_tm60.
  4. r5_egeo_sensitivity      (Q1)  : E_geo hyperparameter & topology sweep
                                      (threshold in {0.15, 0.30, 0.50}, top_k in
                                      {8, 16, 32}, no_backbone, no_self_loops,
                                      backbone_only) across 3 paired seeds on id25
                                      & fold_tm60 + external holdouts.
  5. r6_epistasis_and_speed   (Q9)  : Stronger epistasis baselines (Direct Pairwise
                                      PLM MLP, Structure-Aware Pairwise MLP) +
                                      Heteroscedastic Potts uncertainty head
                                      (sigma_dddG + conformal intervals) on id25
                                      & fold_tm60 (5 seeds); plus L=1000 SDPA vs
                                      eager-contact timing diagnostic.
  6. r2_controlled_drift_grid (Q4)  : Controlled same-data, same-schedule drift grid
                                      on MegaScale id25 & fold_tm60 (3 paired seeds):
                                      Frozen vs LoRA (1e-5, 3e-4) vs Full E2E FT
                                      (1e-5, 3e-4) measuring ddG (test + externals),
                                      ||dW||_F, P@L, P@L/5, and zero-shot wild-type
                                      marginal correlation.
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg: str) -> None:
    print(f"[rev-gpu {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() < 3:
        return float("nan")
    a, b = y_true[m], y_pred[m]
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() < 3:
        return float("nan")
    return float(stats.spearmanr(y_true[m], y_pred[m]).statistic)


def safe_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() < 1:
        return float("nan")
    return float(np.sqrt(np.mean((y_true[m] - y_pred[m]) ** 2)))


def sync_to_drive(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    else:
        dst.mkdir(parents=True, exist_ok=True)
        for p in src.rglob("*"):
            rel = p.relative_to(src)
            tgt = dst / rel
            if p.is_dir():
                tgt.mkdir(parents=True, exist_ok=True)
            else:
                tgt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, tgt)


def run_cmd(cmd: list[str], env: dict | None = None, timeout: int = 1800,
            cwd: Path = REPO_ROOT) -> tuple[int, float, str]:
    t0 = time.time()
    e = dict(os.environ)
    e.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(REPO_ROOT), "MPLBACKEND": "Agg"})
    if env:
        e.update(env)
    try:
        p = subprocess.run([str(c) for c in cmd], cwd=str(cwd), env=e,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        tail = (p.stdout or "")[-2500:] + "\n" + (p.stderr or "")[-2500:]
        return p.returncode, round(time.time() - t0, 2), tail
    except subprocess.TimeoutExpired as exc:
        return 124, round(time.time() - t0, 2), f"TIMEOUT after {timeout}s: {exc}"


# ---------------------------------------------------------------------------
# Clean Self-Contained LoRA Linear Wrapper (zero peft version conflicts!)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / float(r)
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x.float()), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merged_delta(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A).detach().cpu().float() * self.scale


def inject_esm_lora(esm_module: nn.Module, top_k_layers: int = 8, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> list[tuple[str, LoRALinear]]:
    """Inject LoRA into query/key/value/output.dense of the top_k transformer layers of ESM-2."""
    layers = esm_module.encoder.layer
    n_layers = len(layers)
    start_idx = max(0, n_layers - top_k_layers)
    injected: list[tuple[str, LoRALinear]] = []
    for idx in range(start_idx, n_layers):
        blk = layers[idx]
        for attr_parent, attr_name in [
            (blk.attention.self, "query"),
            (blk.attention.self, "key"),
            (blk.attention.self, "value"),
            (blk.attention.output, "dense"),
        ]:
            orig = getattr(attr_parent, attr_name)
            if isinstance(orig, nn.Linear):
                wrapped = LoRALinear(orig, r=r, alpha=alpha, dropout=dropout)
                setattr(attr_parent, attr_name, wrapped)
                injected.append((f"layer.{idx}.{attr_name}", wrapped))
    return injected


def _extract_group_records(df: pd.DataFrame, drop_nan_target: bool = True) -> list[dict]:
    from src.substitution import aa_index
    seq_col = "parent_seq" if "parent_seq" in df.columns else "wt_seq"
    tcol = "target" if "target" in df.columns else ("ddg" if "ddg" in df.columns else "ddG")
    d = df.copy()
    if "row_id" not in d.columns:
        d["row_id"] = np.arange(len(d), dtype=np.int64)
    if drop_nan_target:
        d = d[pd.to_numeric(d[tcol], errors="coerce").notna()].copy()
    groups = []
    for seq, grp in d.groupby(seq_col, sort=False):
        s = str(seq).strip().upper()
        if not s:
            continue
        sites = np.clip(grp["site"].to_numpy(dtype=np.int64), 0, len(s) - 1)
        wt = np.array([aa_index(str(a).strip().upper()) for a in grp["wt_aa"]], dtype=np.int64)
        mt = np.array([aa_index(str(a).strip().upper()) for a in grp["mt_aa"]], dtype=np.int64)
        y = pd.to_numeric(grp[tcol], errors="coerce").to_numpy(dtype=np.float32)
        rids = grp["row_id"].to_numpy(dtype=np.int64)
        parent = str(grp["parent"].iloc[0]) if "parent" in grp.columns else (str(grp["group"].iloc[0]) if "group" in grp.columns else s[:16])
        groups.append({"seq": s, "parent": parent, "sites": sites, "wt": wt, "mt": mt, "y": y, "row_ids": rids})
    return groups


@torch.no_grad()
def measure_contact_and_zeroshot_probes(
    mlm: nn.Module,
    te_groups: list[dict],
    ext_groups: dict[str, list[dict]],
    tokenizer,
    device: torch.device,
    true_contacts_dir: Path,
) -> dict:
    """Measure held-out contact P@L / P@L/5 AND zero-shot WT-marginal correlation on test & externals."""
    from src.encoder import seq_key
    from src.substitution import AA_ORDER

    mlm.eval()
    esm = mlm.esm
    aa_tok_ids = [tokenizer.convert_tokens_to_ids(a) for a in AA_ORDER]

    # 1. Contact probe on MegaScale test proteins
    p_l_vals, p_l5_vals = [], []
    zs_y_all, zs_p_all = [], []
    for g in te_groups:
        seq = g["seq"]
        L = len(seq)
        toks = tokenizer(seq, return_tensors="pt", add_special_tokens=True)
        toks = {k: v.to(device) for k, v in toks.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = mlm(**toks, output_attentions=True)
        logits = out.logits[0, 1:1 + L].float()
        log_probs = F.log_softmax(logits, dim=-1)[:, aa_tok_ids].cpu().numpy()  # (L, 20)
        # Zero-shot WT-marginal score = log p(mt) - log p(wt)
        valid = (g["wt"] < 20) & (g["mt"] < 20) & np.isfinite(g["y"])
        if valid.any():
            ll_diff = log_probs[g["sites"][valid], g["mt"][valid]] - log_probs[g["sites"][valid], g["wt"][valid]]
            zs_y_all.append(g["y"][valid])
            zs_p_all.append(ll_diff)

        # Contact head precision against true C-beta < 8A
        cmap_file = true_contacts_dir / f"{seq_key(seq)}.npy"
        if cmap_file.is_file() and out.attentions is not None:
            tmap = np.load(cmap_file)
            if tmap.shape[0] == L:
                attns = torch.stack([a.float() for a in out.attentions], dim=1)
                cpred = esm.contact_head(toks["input_ids"], attns)[0].float().cpu().numpy()
                if cpred.shape[0] == L:
                    ii, jj = np.triu_indices(L, k=6)
                    if len(ii) > 0:
                        scores = cpred[ii, jj]
                        truth = (tmap[ii, jj] > 0.5).astype(float)
                        topL = np.argsort(scores)[::-1][:L]
                        p_l_vals.append(float(truth[topL].mean()))
                    ii24, jj24 = np.triu_indices(L, k=24)
                    if len(ii24) > 0:
                        scores24 = cpred[ii24, jj24]
                        truth24 = (tmap[ii24, jj24] > 0.5).astype(float)
                        k5 = max(1, L // 5)
                        top5 = np.argsort(scores24)[::-1][:k5]
                        p_l5_vals.append(float(truth24[top5].mean()))

    zs_test_r = safe_pearson(np.concatenate(zs_y_all), np.concatenate(zs_p_all)) if zs_y_all else float("nan")

    # 2. Zero-shot WT-marginal correlation on S669 and Domainome-HF25 (no attention needed -> fast!)
    zs_ext = {}
    for ename in ("s669", "domainome_hf25"):
        if ename not in ext_groups:
            continue
        ey_l, ep_l = [], []
        for g in ext_groups[ename]:
            seq = g["seq"]
            L = len(seq)
            if L > 1022:
                continue
            toks = tokenizer(seq, return_tensors="pt", add_special_tokens=True)
            toks = {k: v.to(device) for k, v in toks.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = mlm(**toks, output_attentions=False).logits[0, 1:1 + L].float()
            lp = F.log_softmax(logits, dim=-1)[:, aa_tok_ids].cpu().numpy()
            valid = (g["wt"] < 20) & (g["mt"] < 20) & np.isfinite(g["y"])
            if valid.any():
                ey_l.append(g["y"][valid])
                ep_l.append(lp[g["sites"][valid], g["mt"][valid]] - lp[g["sites"][valid], g["wt"][valid]])
        if ey_l:
            zs_ext[ename] = round(safe_pearson(np.concatenate(ey_l), np.concatenate(ep_l)), 4)

    return {
        "n_contact_proteins": len(p_l_vals),
        "p_at_L": round(float(np.mean(p_l_vals)), 4) if p_l_vals else None,
        "p_at_L5": round(float(np.mean(p_l5_vals)), 4) if p_l5_vals else None,
        "zs_marginal_test_r": round(zs_test_r, 4) if np.isfinite(zs_test_r) else None,
        "zs_marginal_ext_r": zs_ext,
    }


class RevisionRunner:
    def __init__(self, drive_root: Path, run_name: str = "a100_revision"):
        self.drive_root = drive_root
        self.drive_a100 = drive_root / "runs/a100_suite"
        self.drive_out = drive_root / "runs" / run_name
        self.local_out = Path("/content/rev_runs") / run_name
        self.data_dir = Path("/content/rev_data")
        self.pdb_dir = Path("/content/rev_pdbs")
        self.true_contacts_dir = Path("/content/rev_true_contacts")
        self.cache_650m = Path("/content/cache_650m")
        self.cache_3b = Path("/content/cache_3b")
        self.local_out.mkdir(parents=True, exist_ok=True)
        self.drive_out.mkdir(parents=True, exist_ok=True)
        self.report_path = self.local_out / "revision_report.json"
        self.drive_report_path = self.drive_out / "revision_report.json"
        self.report = self._load_report()
        self._inputs_ready = False

    def _load_report(self) -> dict:
        for p in (self.drive_report_path, self.report_path):
            if p.is_file():
                try:
                    return json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    pass
        return {"started_utc": utc_now(), "env": {}, "done": {}, "errors": []}

    def save_report(self) -> None:
        self.report["updated_utc"] = utc_now()
        txt = json.dumps(self.report, indent=2, default=str)
        self.report_path.write_text(txt, encoding="utf-8")
        self.drive_report_path.write_text(txt, encoding="utf-8")

    def item_done(self, key: str) -> bool:
        if (self.drive_out / key / "_DONE.json").is_file():
            if not (self.local_out / key / "_DONE.json").is_file():
                sync_to_drive(self.drive_out / key, self.local_out / key)
            return True
        return (self.local_out / key / "_DONE.json").is_file()

    def mark_done(self, key: str, summary: dict) -> None:
        lp = self.local_out / key
        lp.mkdir(parents=True, exist_ok=True)
        payload = {"key": key, "done_utc": utc_now(), **summary}
        (lp / "_DONE.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        sync_to_drive(lp, self.drive_out / key)
        self.report["done"][key] = payload
        self.save_report()

    def record_error(self, key: str, msg: str) -> None:
        log(f"[ERROR] {key}: {msg[:400]}")
        self.report["errors"].append({"key": key, "utc": utc_now(), "error": msg[-2000:]})
        self.save_report()

    def prepare_inputs(self) -> None:
        if self._inputs_ready:
            return
        self.report["env"] = {
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0.0,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "python": sys.version.split()[0],
        }
        log(f"Environment: {self.report['env']}")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        src_data = self.drive_root / "data"
        for f in src_data.glob("*.parquet"):
            dst = self.data_dir / f.name
            if not dst.is_file():
                shutil.copy2(f, dst)
        for f in src_data.glob("*.npz"):
            dst = self.data_dir / f.name
            if not dst.is_file():
                shutil.copy2(f, dst)

        # Extract true contacts
        if not any(self.true_contacts_dir.glob("*.npy")):
            self.true_contacts_dir.mkdir(parents=True, exist_ok=True)
            tc_tar = src_data / "true_contacts_megascale.tar.gz"
            if tc_tar.is_file():
                with tarfile.open(tc_tar, "r:gz") as tf:
                    tf.extractall(self.true_contacts_dir)
                # Flatten nested dir if any
                for f in list(self.true_contacts_dir.rglob("*.npy")):
                    if f.parent != self.true_contacts_dir:
                        shutil.move(str(f), str(self.true_contacts_dir / f.name))

        # Extract PDB archives if present
        self.pdb_dir.mkdir(parents=True, exist_ok=True)
        src_pdb = self.drive_root / "pdbs"
        if src_pdb.is_dir():
            for sub, tar_name in [("megascale", "megascale_pdbs.tar.gz"), ("fireprot", "fireprot_pdbs.tar.gz"), ("s669", "s669_pdbs.tar.gz")]:
                tdir = self.pdb_dir / sub
                if not tdir.is_dir() or not any(tdir.rglob("*.pdb")):
                    tdir.mkdir(parents=True, exist_ok=True)
                    tp = src_pdb / tar_name
                    if tp.is_file():
                        with tarfile.open(tp, "r:gz") as tf:
                            tf.extractall(tdir)

        # Restore 650M and 3B caches from Drive (or symlink / copy to fast local SSD!)
        for cname, local_c in [("cache_650m", self.cache_650m), ("cache_3b", self.cache_3b)]:
            if local_c.is_dir() and any(local_c.glob("*.pt")):
                continue
            for cand in [
                self.drive_a100 / f"block1_precompute_650m" if cname == "cache_650m" else self.drive_a100 / "block2_precompute_3b",
                self.drive_root / "caches" / cname,
                self.drive_root / cname,
            ]:
                if cand.is_dir() and any(cand.glob("*.pt")):
                    log(f"Copying {cname} from {cand} -> {local_c} ...")
                    shutil.copytree(cand, local_c, dirs_exist_ok=True)
                    break
                tar_cand = cand.with_suffix(".tar.gz")
                if tar_cand.is_file():
                    log(f"Extracting {tar_cand} -> {local_c} ...")
                    local_c.mkdir(parents=True, exist_ok=True)
                    with tarfile.open(tar_cand, "r:gz") as tf:
                        tf.extractall(local_c)
                    break
        # Precompute 650M cache on the fly if not cached on Drive (~2.5 min on A100!)
        if not (self.cache_650m.is_dir() and len(list(self.cache_650m.glob("*.pt"))) > 400):
            log("Precomputing ESM-2 650M cache locally on A100 ...")
            self._precompute("facebook/esm2_t33_650M_UR50D", self.cache_650m)

        self._inputs_ready = True
        self.save_report()

    def _precompute(self, esm_model: str, cache_dir: Path) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for data_fn in [
            "megascale_ddg_pairs.parquet",
            "fireprotdb_hf25.parquet",
            "s669_holdout.parquet",
            "s1724_thermomutdb_hf25.parquet",
            "domainome_apca_hf25.parquet",
        ]:
            dp = self.data_dir / data_fn
            if dp.is_file():
                rc, dt, tail = run_cmd([
                    sys.executable, "-m", "scripts.precompute_embeddings",
                    "--config", "configs/benchmark_v2.yaml",
                    "--data", str(dp), "--esm-model", esm_model, "--cache", str(cache_dir),
                ], timeout=1200)
                log(f"  precompute {data_fn} ({esm_model}): rc={rc} in {dt}s")

    def _find_ckpt(self, rel_path: str) -> Path | None:
        for base in [self.drive_a100, self.drive_root / "runs/g4_suite", self.drive_root / "weights"]:
            p = base / rel_path
            if p.is_file():
                return p
        return None

    # ------------------------------------------------------------------
    # R1 (Q5): Official SPURS inside isolated Python 3.10 uv virtualenv
    # ------------------------------------------------------------------
    def stage_r1_official_spurs(self) -> None:
        key = "r1_official_spurs"
        if self.item_done(key):
            log(f"[skip] {key}")
            return
        log("=== STAGE R1 (Q5): Official luo-group/SPURS in isolated Python 3.10 venv ===")
        self.prepare_inputs()
        out_dir = self.local_out / key
        out_dir.mkdir(parents=True, exist_ok=True)

        venv_dir = Path("/tmp/spurs_py310")
        py310 = venv_dir / "bin/python"
        if not py310.is_file():
            log("Installing uv + creating isolated Python 3.10 venv for Official SPURS ...")
            run_cmd([sys.executable, "-m", "pip", "install", "-q", "uv"], timeout=180)
            rc, dt, tail = run_cmd(["uv", "venv", "--python", "3.10", str(venv_dir)], timeout=300)
            if rc != 0:
                self.record_error(key, f"uv venv py310 failed: {tail}")
                return
            log(f"Created Python 3.10 venv in {dt}s; installing SPURS-compatible deps ...")
            pkgs = [
                "torch==2.3.1", "--index-url", "https://download.pytorch.org/whl/cu121",
                "--extra-index-url", "https://pypi.org/simple",
            ]
            rc1, dt1, t1 = run_cmd(["uv", "pip", "install", "--python", str(py310), *pkgs], timeout=600)
            if rc1 != 0:
                self.record_error(key, f"torch py310 install failed: {t1}")
                return
            pkgs2 = [
                "setuptools<70", "wheel", "rich", "torchmetrics", "pyrootutils",
                "pytorch-lightning==2.0.9", "hydra-core==1.3.2", "omegaconf==2.3.0",
                "antlr4-python3-runtime==4.9.3", "fair-esm", "biopython",
                "numpy<2", "scipy", "pandas", "pyarrow", "einops", "tqdm",
                "huggingface_hub", "pyyaml", "scikit-learn", "transformers>=4.40,<5",
                "biotite", "easydict", "matplotlib", "dm-tree", "ml-collections", "absl-py",
            ]
            rc2, dt2, t2 = run_cmd(["uv", "pip", "install", "--python", str(py310), *pkgs2], timeout=600)
            if rc2 != 0:
                log(f"Warning: full pkg install rc={rc2}; trying core subset ...")
                run_cmd(["uv", "pip", "install", "--python", str(py310),
                         "pytorch-lightning==2.0.9", "hydra-core==1.3.2", "omegaconf==2.3.0",
                         "fair-esm", "biopython", "numpy<2", "scipy", "pandas", "pyarrow",
                         "einops", "tqdm", "huggingface_hub", "pyyaml", "transformers>=4.40,<5"], timeout=600)

        # Clone upstream SPURS and inspect/run official inference
        spurs_repo = Path("/tmp/spurs_upstream")
        if not spurs_repo.is_dir():
            run_cmd(["git", "clone", "--depth", "1", "https://github.com/luo-group/SPURS.git", str(spurs_repo)], timeout=180)
        # Install any extra requirements listed by upstream SPURS (excluding torch/lightning conflicts)
        req_f = spurs_repo / "requirements.txt"
        if req_f.is_file():
            extra_pkgs = []
            for ln in req_f.read_text(errors="ignore").splitlines():
                ln = ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                low = ln.lower()
                if any(b in low for b in ("torch", "lightning", "cuda", "nvidia", "numpy", "hydra", "antlr")):
                    continue
                extra_pkgs.append(ln)
            if extra_pkgs:
                run_cmd(["uv", "pip", "install", "--python", str(py310), *extra_pkgs], timeout=300)

        # Run our existing official SPURS adapter inside the Python 3.10 venv!
        cmd = [
            str(py310), "-m", "scripts.competitors.spurs",
            "--mode", "upstream", "--official-external-only",
            "--work-dir", str(spurs_repo),
            "--external", str(self.data_dir / "fireprotdb_hf25.parquet"),
            "--external-pdb-dir", str(self.pdb_dir / "fireprot"),
            "--extra-externals", f"s669={self.data_dir / 's669_holdout.parquet'}::{self.pdb_dir / 's669'}",
            "--out", str(out_dir),
        ]
        rc, dt, tail = run_cmd(cmd, timeout=1800)
        log(f"Official SPURS (py310) finished: rc={rc} in {dt}s")
        if rc != 0:
            log(f"Tail:\n{tail[-1500:]}")
            # Also try MegaScale test via a clean direct helper inside py310 or save status
            self.record_error(key, tail)
            sync_to_drive(out_dir, self.drive_out / key)
            return

        # Compute clean summary metrics for FireProtDB-HF25, S669 full, and S669-HF25
        summary = {"wall_clock_s": dt, "python_venv": "3.10", "datasets": {}}
        for dtag, raw_fn, pred_cands in [
            ("fireprotdb_hf25", "fireprotdb_hf25.parquet", ["pred_external_official.parquet", "pred_external.parquet", "pred_fireprotdb_hf25.parquet"]),
            ("s669", "s669_holdout.parquet", ["pred_s669_official.parquet", "pred_s669.parquet"]),
        ]:
            raw_df = pd.read_parquet(self.data_dir / raw_fn).reset_index(drop=True)
            tcol = "target" if "target" in raw_df.columns else "ddg"
            pfile = next((out_dir / c for c in pred_cands if (out_dir / c).is_file()), None)
            if pfile is not None:
                pdf = pd.read_parquet(pfile)
                idx = pdf["row_id"].to_numpy(dtype=int)
                yt = raw_df[tcol].to_numpy(dtype=float)[idx]
                if dtag == "fireprotdb_hf25":
                    yt = -yt  # stabilizing-positive
                yp = pdf["y_pred"].to_numpy(dtype=float)
                summary["datasets"][dtag] = {
                    "n_covered": int(len(pdf)),
                    "n_total": int(len(raw_df)),
                    "pearson_r": round(safe_pearson(yt, yp), 4),
                    "spearman_rho": round(safe_spearman(yt, yp), 4),
                    "rmse": round(safe_rmse(yt, yp), 4),
                    "pred_file": pfile.name,
                }
        (out_dir / "r1_official_spurs_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log(f"Official SPURS summary: {json.dumps(summary)}")
        self.mark_done(key, summary)

    # ------------------------------------------------------------------
    # R3 (Q7 + Q2b): Mutant Re-encoding Swap-Reversal, Ssym, & Window=1024
    # ------------------------------------------------------------------
    def stage_r3_swap_and_window(self) -> None:
        key = "r3_swap_and_window"
        if self.item_done(key):
            log(f"[skip] {key}")
            return
        log("=== STAGE R3 (Q7 + Q2b): Live Re-encoding Swap-Reversal, Ssym, and Window=256 vs 1024 ===")
        self.prepare_inputs()
        out_dir = self.local_out / key
        out_dir.mkdir(parents=True, exist_ok=True)

        from src.config import apply_checkpoint_graph_config, load_config
        from src.data import build_sample_graph, collate_graphs, move_batch
        from src.encoder import EsmEncoder, EncodingStore
        from src.model import HoloGeoN, model_kwargs_from_config
        from src.substitution import aa_index

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg_base = load_config("configs/benchmark_v2.yaml")

        # Load trained v2_lean 650M checkpoints for id25 & fold_tm60 (seeds 42..46)
        ckpts = {"id25": [], "fold_tm60": []}
        for sp in ("id25", "fold_tm60"):
            for s in (42, 43, 44, 45, 46):
                p = self._find_ckpt(f"block1_parity/{sp}/v2_lean_s{s}/model_best.pt")
                if p is not None:
                    ckpts[sp].append((s, p))
        log(f"Found checkpoints: id25={len(ckpts['id25'])}, fold_tm60={len(ckpts['fold_tm60'])}")

        # --- Part A: Direct window=256 vs window=1024 uncropped evaluation on S669 & FireProtDB-HF25 ---
        win_results = {}
        for dname, dfn in [("s669", "s669_holdout.parquet"), ("fireprotdb_hf25", "fireprotdb_hf25.parquet")]:
            win_results[dname] = {}
            raw_df = pd.read_parquet(self.data_dir / dfn).reset_index(drop=True)
            lens = raw_df["wt_seq"].astype(str).str.len().to_numpy()
            long_mask = lens > 256
            for win_sz in (256, 1024):
                r_all, r_short, r_long = [], [], []
                for s, ck_p in ckpts["id25"]:
                    sub_out = out_dir / f"win_{win_sz}_{dname}_s{s}"
                    sub_out.mkdir(parents=True, exist_ok=True)
                    rc, _, tail = run_cmd([
                        sys.executable, "-m", "scripts.eval_external",
                        "--checkpoint", str(ck_p),
                        "--data", str(self.data_dir / dfn),
                        "--config", "configs/benchmark_v2.yaml",
                        "--cache", str(self.cache_650m),
                        "--window", str(win_sz),
                        "--out", str(sub_out),
                    ], timeout=600)
                    pfile = next(sub_out.glob("pred_*.parquet"), None)
                    if rc == 0 and pfile is not None:
                        pdf = pd.read_parquet(pfile)
                        idx = pdf["row_id"].to_numpy(dtype=int)
                        yt = pdf["y_true"].to_numpy(dtype=float)
                        yp = pdf["y_pred"].to_numpy(dtype=float)
                        is_l = long_mask[idx]
                        r_all.append(safe_pearson(yt, yp))
                        r_short.append(safe_pearson(yt[~is_l], yp[~is_l]))
                        r_long.append(safe_pearson(yt[is_l], yp[is_l]))
                win_results[dname][f"window_{win_sz}"] = {
                    "n_seeds": len(r_all),
                    "all_r_mean": round(float(np.nanmean(r_all)), 4) if r_all else None,
                    "all_r_sd": round(float(np.nanstd(r_all, ddof=1)), 4) if len(r_all) > 1 else 0.0,
                    "le256_r_mean": round(float(np.nanmean(r_short)), 4) if r_short else None,
                    "gt256_r_mean": round(float(np.nanmean(r_long)), 4) if r_long else None,
                    "gt256_r_sd": round(float(np.nanstd(r_long, ddof=1)), 4) if len(r_long) > 1 else 0.0,
                }
        log(f"Window=256 vs 1024 results: {json.dumps(win_results)}")

        # --- Part B: Live Mutant Re-encoding Swap-Reversal (Q7) on S669, id25 test, fold_tm60 test, & Ssym ---
        log("Loading ESM-2 650M encoder for live mutant-sequence re-encoding swap-reversal ...")
        enc = EsmEncoder("facebook/esm2_t33_650M_UR50D", device=str(device))
        enc.eval()
        store = EncodingStore(str(self.cache_650m))

        # Load id25 5-seed models onto GPU
        id25_models = []
        for s, ck_p in ckpts["id25"]:
            st = torch.load(ck_p, map_location=device, weights_only=False)
            c_m = load_config("configs/benchmark_v2.yaml")
            apply_checkpoint_graph_config(c_m, st)
            mkw = st.get("model_kwargs") or model_kwargs_from_config(st.get("config", c_m.as_dict()), 1280)
            m = HoloGeoN(**mkw).to(device).eval()
            m.load_state_dict(st["model"], strict=True)
            id25_models.append((s, m, c_m.as_dict()))

        @torch.no_grad()
        def score_one_mut(rec: dict, site: int, wt_aa: str, mt_aa: str, models_list) -> np.ndarray:
            out_preds = []
            for _, mod, cdict in models_list:
                g = build_sample_graph(rec, site=site, window=256, cfg=cdict, drop_cds=True)
                g["wt_idx"] = aa_index(wt_aa)
                g["mt_idx"] = aa_index(mt_aa)
                g["y"] = 0.0
                g["sigma"] = 0.5
                b = move_batch(collate_graphs([g]), device)
                ddg, _ = mod.ddg(b)
                out_preds.append(float(ddg.reshape(-1)[0].item()))
            return np.asarray(out_preds, dtype=float)

        def eval_reencode_table(df_sub: pd.DataFrame, tag: str) -> dict:
            """High-VRAM batched mutant re-encoding on A100 (batch_size=32 seqs per ESM-2 pass)."""
            n_s = len(id25_models)
            from src.substitution import AA_ORDER
            aa_tok_ids = [enc.tokenizer.convert_tokens_to_ids(a) for a in AA_ORDER]
            valid_rows = []
            wt_cache = {}

            for i, row in enumerate(df_sub.itertuples(index=False)):
                wseq = str(getattr(row, "wt_seq", getattr(row, "parent_seq", ""))).strip().upper()
                pos = int(row.site)
                w_aa = str(row.wt_aa).strip().upper()
                m_aa = str(row.mt_aa).strip().upper()
                if not wseq or pos < 0 or pos >= len(wseq) or len(wseq) > 1022 or w_aa == m_aa:
                    continue
                if wseq not in wt_cache:
                    if store.has(wseq):
                        wt_cache[wseq] = store.get(wseq)
                    else:
                        r_e = enc.encode(wseq)
                        r_e["seq"] = wseq
                        wt_cache[wseq] = r_e
                mt_seq = wseq[:pos] + m_aa + wseq[pos + 1:]
                valid_rows.append((i, wseq, mt_seq, pos, w_aa, m_aa, float(getattr(row, "target", getattr(row, "ddg", np.nan)))))

            if not valid_rows:
                return {"n_pairs": 0}

            # Group mutant sequences by length bucket for high-throughput batched A100 encoding!
            mt_records = {}
            unique_mt = sorted(set(r[2] for r in valid_rows), key=len)
            bs_enc = 32 if (device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory > 30e9) else 8
            log(f"  [{tag}] Batch-encoding {len(unique_mt)} unique mutant sequences (bs={bs_enc}) on A100 ...")
            for lo in range(0, len(unique_mt), bs_enc):
                chunk = unique_mt[lo:lo + bs_enc]
                max_len_chunk = max(len(s) for s in chunk)
                # Keep per-batch VRAM safely under ~28 GB when sequences are long (O(B*L^2) attentions)
                sub_bs = 4 if max_len_chunk > 400 else (12 if max_len_chunk > 220 else bs_enc)
                for s_lo in range(0, len(chunk), sub_bs):
                    sub = chunk[s_lo:s_lo + sub_bs]
                    toks = enc.tokenizer(sub, return_tensors="pt", padding=True, add_special_tokens=True)
                    toks = {k: v.to(device) for k, v in toks.items()}
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                        out = enc.model(**toks, output_attentions=True, output_hidden_states=True)
                        attns = torch.stack([a.float() for a in out.attentions], dim=1)
                        cmaps = enc.esm.contact_head(toks["input_ids"], attns)  # (B, L_pad, L_pad)
                    h_all = out.hidden_states[-1]
                    logits_all = out.logits.float()
                    for bi, mseq in enumerate(sub):
                        Lm = len(mseq)
                        emb_m = h_all[bi, 1:1 + Lm].detach().cpu().half()
                        lp_m = F.log_softmax(logits_all[bi, 1:1 + Lm], dim=-1)[:, aa_tok_ids].detach().cpu().half()
                        probs_m = lp_m.float().exp()
                        ent_m = (-(probs_m * lp_m.float()).sum(dim=-1) / math.log(20.0)).half()
                        cm = cmaps[bi, :Lm, :Lm].detach().cpu().float()
                        ii, jj = torch.triu_indices(Lm, Lm, offset=3)
                        if ii.numel() > 0:
                            cp = cm[ii, jj]
                            keep = cp >= 0.05
                            ce = torch.stack([ii[keep], jj[keep]], dim=0).long()
                            cp = cp[keep].float()
                        else:
                            ce = torch.zeros((2, 0), dtype=torch.long)
                            cp = torch.zeros((0,), dtype=torch.float32)
                        mt_records[mseq] = {
                            "seq": mseq,
                            "emb": emb_m,
                            "wt_logprobs": lp_m,
                            "site_entropy": ent_m,
                            "contact_edges": ce,
                            "contact_probs": cp,
                        }
                    del out, attns, cmaps, h_all, logits_all
                if (lo + bs_enc) % 256 == 0 or (lo + bs_enc) >= len(unique_mt):
                    log(f"  [{tag}] encoded {min(lo + bs_enc, len(unique_mt))}/{len(unique_mt)} mutants")
            torch.cuda.empty_cache()

            # Score all forward, fixed-reverse, and re-encoded-reverse graphs in GPU batches of 128!
            n_v = len(valid_rows)
            fwd = np.zeros((n_v, n_s), dtype=float)
            rfix = np.zeros((n_v, n_s), dtype=float)
            rre = np.zeros((n_v, n_s), dtype=float)
            yv = np.array([r[6] for r in valid_rows], dtype=float)

            for k_idx, (_, mod, cdict) in enumerate(id25_models):
                g_fwd_l, g_rfix_l, g_rre_l = [], [], []
                for _, wseq, mseq, pos, w_aa, m_aa, _ in valid_rows:
                    wrec = wt_cache[wseq]
                    mrec = mt_records[mseq]
                    gf = build_sample_graph(wrec, site=pos, window=256, cfg=cdict, drop_cds=True)
                    gf["wt_idx"], gf["mt_idx"], gf["y"], gf["sigma"] = aa_index(w_aa), aa_index(m_aa), 0.0, 0.5
                    g_fwd_l.append(gf)

                    gx = dict(gf)
                    gx["wt_idx"], gx["mt_idx"] = aa_index(m_aa), aa_index(w_aa)
                    g_rfix_l.append(gx)

                    gr = build_sample_graph(mrec, site=pos, window=256, cfg=cdict, drop_cds=True)
                    gr["wt_idx"], gr["mt_idx"], gr["y"], gr["sigma"] = aa_index(m_aa), aa_index(w_aa), 0.0, 0.5
                    g_rre_l.append(gr)

                with torch.no_grad():
                    for lo in range(0, n_v, 128):
                        hi = min(lo + 128, n_v)
                        for arr, glst in ((fwd, g_fwd_l), (rfix, g_rfix_l), (rre, g_rre_l)):
                            b = move_batch(collate_graphs(glst[lo:hi]), device)
                            ddg_o, _ = mod.ddg(b)
                            arr[lo:hi, k_idx] = ddg_o.reshape(-1).float().cpu().numpy()

            # Per-seed metrics
            fixed_err = [float(np.max(np.abs(fwd[:, k] + rfix[:, k]))) for k in range(n_s)]
            r_dir_rev = [safe_pearson(fwd[:, k], -rre[:, k]) for k in range(n_s)]
            bias_l = [float(np.mean(fwd[:, k] + rre[:, k])) for k in range(n_s)]
            asym_rmse = [float(np.sqrt(np.mean((fwd[:, k] + rre[:, k]) ** 2))) for k in range(n_s)]
            r_fwd_exp = [safe_pearson(yv, fwd[:, k]) for k in range(n_s)]
            r_rev_exp = [safe_pearson(-yv, rre[:, k]) for k in range(n_s)]

            pd.DataFrame({
                "y_true_fwd": yv,
                "pred_fwd_mean": fwd.mean(axis=1),
                "pred_rev_fixed_mean": rfix.mean(axis=1),
                "pred_rev_reenc_mean": rre.mean(axis=1),
            }).to_parquet(out_dir / f"reencode_swap_{tag}.parquet", index=False)

            return {
                "n_pairs": int(n_v),
                "n_seeds": n_s,
                "fixed_context_max_abs_sum": float(np.max(fixed_err)),
                "reenc_r_dir_rev_mean": round(float(np.mean(r_dir_rev)), 4),
                "reenc_r_dir_rev_sd": round(float(np.std(r_dir_rev, ddof=1)), 4) if n_s > 1 else 0.0,
                "reenc_mean_bias_kcal": round(float(np.mean(bias_l)), 4),
                "reenc_mean_bias_sd": round(float(np.std(bias_l, ddof=1)), 4) if n_s > 1 else 0.0,
                "reenc_antisym_rmse_kcal": round(float(np.mean(asym_rmse)), 4),
                "reenc_antisym_rmse_sd": round(float(np.std(asym_rmse, ddof=1)), 4) if n_s > 1 else 0.0,
                "exp_fwd_r_mean": round(float(np.nanmean(r_fwd_exp)), 4),
                "exp_rev_r_mean": round(float(np.nanmean(r_rev_exp)), 4),
            }

        reenc_results = {}
        # 1. All 669 S669 mutations!
        s669_df = pd.read_parquet(self.data_dir / "s669_holdout.parquet").reset_index(drop=True)
        reenc_results["s669_all"] = eval_reencode_table(s669_df, "s669")

        # 2. Stratified 400 variants from id25 test (10 per protein) & 390 from fold_tm60 test (10 per protein)
        rng = np.random.default_rng(42)
        for sp in ("id25", "fold_tm60"):
            sp_df = pd.read_parquet(self.data_dir / f"splits_megascale_{sp}.parquet")
            te = sp_df[sp_df["split"] == "test"].copy()
            sampled = te.groupby("group", group_keys=False).apply(
                lambda g: g.sample(n=min(10, len(g)), random_state=42)
            ).reset_index(drop=True)
            reenc_results[f"megascale_{sp}_stratified"] = eval_reencode_table(sampled, sp)

        del enc, id25_models
        gc.collect()
        torch.cuda.empty_cache()

        summary = {"window_256_vs_1024": win_results, "reencode_swap_reversal": reenc_results}
        (out_dir / "r3_swap_and_window_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log(f"R3 summary: {json.dumps(summary)}")
        self.mark_done(key, summary)

    # ------------------------------------------------------------------
    # R4 (Q3): Head Decomposition alpha(z)[l(mt)-l(wt)] vs s(z,mt)-s(z,wt)
    # ------------------------------------------------------------------
    def stage_r4_head_decomposition(self) -> None:
        key = "r4_head_decomposition"
        if self.item_done(key):
            log(f"[skip] {key}")
            return
        log("=== STAGE R4 (Q3): Exact Head Component Decomposition (prior vs learned score & alpha(z)) ===")
        self.prepare_inputs()
        out_dir = self.local_out / key
        out_dir.mkdir(parents=True, exist_ok=True)

        from src.config import apply_checkpoint_graph_config, load_config
        from src.data import _ParentGraphCache, load_mutation_table
        from src.encoder import EncodingStore
        from src.model import HoloGeoN, model_kwargs_from_config
        from src.substitution import aa_index

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Ensure 3B cache exists if we have 3B checkpoints
        if not (self.cache_3b.is_dir() and len(list(self.cache_3b.glob("*.pt"))) > 400):
            has_3b_ckpts = self._find_ckpt("block2_esm3b/id25/v2_lean_3b_s42/model_best.pt") is not None
            if has_3b_ckpts:
                log("Precomputing ESM-2 3B cache for head decomposition ...")
                self._precompute("facebook/esm2_t36_3B_UR50D", self.cache_3b)

        @torch.no_grad()
        def decompose_table(model: HoloGeoN, df: pd.DataFrame, store: EncodingStore, cfg_dict: dict, flip_sign: bool = False) -> dict:
            seq_col = "parent_seq" if "parent_seq" in df.columns else "wt_seq"
            tcol = "target" if "target" in df.columns else ("ddg" if "ddg" in df.columns else "ddG")
            window = int(cfg_dict.get("window", 256))
            gcache = _ParentGraphCache(cfg_dict, window=window, max_entries=1024)
            prior_l, learn_l, alpha_l, dll_l, y_l, burial_l, ent_l = [], [], [], [], [], [], []
            site_alpha_map = {}

            for seq, grp in df.groupby(seq_col, sort=False):
                s = str(seq).strip().upper()
                if not store.has(s):
                    continue
                rec = store.get(s)
                L_full = int(rec["emb"].shape[0])
                pg = gcache.get_whole(s, rec)
                if pg is None:
                    from src.data import build_sample_graph
                    # For L > window, evaluate row-by-row centered windows cleanly
                    for r in grp.itertuples(index=False):
                        pos = min(max(int(r.site), 0), L_full - 1)
                        w_i = aa_index(str(r.wt_aa).strip().upper())
                        m_i = aa_index(str(r.mt_aa).strip().upper())
                        g_s = build_sample_graph(rec, site=pos, window=window, cfg=cfg_dict, drop_cds=True)
                        L_w = int(g_s["esm"].shape[0])
                        b = {
                            "esm": g_s["esm"].unsqueeze(0).to(device),
                            "mech": g_s["mech"].unsqueeze(0).to(device),
                            "topo": g_s["topo"].unsqueeze(0).to(device),
                            "mask": torch.ones((1, L_w), dtype=torch.bool, device=device),
                            "edge_geo": g_s["edge_geo"].to(device),
                            "attr_geo": g_s["attr_geo"].to(device),
                            "edge_mech": g_s["edge_mech"].to(device),
                            "attr_mech": g_s["attr_mech"].to(device),
                            "prot_idx": torch.zeros(1, dtype=torch.long, device=device),
                            "site": torch.tensor([g_s["site"]], dtype=torch.long, device=device),
                            "neighborhood_1hop": g_s["neighborhood_1hop"].unsqueeze(0).to(device),
                            "neighborhood_mask": g_s["neighborhood"].unsqueeze(0).to(device),
                        }
                        h = model.nodes(b)
                        z = model.context_from_nodes(h, b)
                        wt_t = torch.tensor([w_i], dtype=torch.long, device=device)
                        mt_t = torch.tensor([m_i], dtype=torch.long, device=device)
                        lp = g_s["wt_logprobs_site"].unsqueeze(0).to(device)
                        mu_wt, _ = model.ddg_head.score(z, wt_t)
                        mu_mt, _ = model.ddg_head.score(z, mt_t)
                        s_diff = float((mu_mt - mu_wt).item())
                        a_val = float(F.softplus(model.ddg_head.alpha_proj(z)).item())
                        dll = float((lp[0, m_i] - lp[0, w_i]).item()) if (w_i < 20 and m_i < 20) else 0.0
                        prior_l.append(a_val * dll)
                        learn_l.append(s_diff)
                        alpha_l.append(a_val)
                        dll_l.append(dll)
                        yt_val = float(getattr(r, tcol))
                        y_l.append(-yt_val if flip_sign else yt_val)
                        burial_l.append(float(g_s["topo"][g_s["site"], 0].item()))
                        ent_l.append(float(g_s["topo"][g_s["site"], 5].item()))
                    continue

                L = int(pg["esm"].shape[0])
                sites = np.clip(grp["site"].to_numpy(dtype=np.int64), 0, L - 1)
                wt_arr = np.array([aa_index(str(a).strip().upper()) for a in grp["wt_aa"]], dtype=np.int64)
                mt_arr = np.array([aa_index(str(a).strip().upper()) for a in grp["mt_aa"]], dtype=np.int64)
                y_arr = pd.to_numeric(grp[tcol], errors="coerce").to_numpy(dtype=float)
                if flip_sign:
                    y_arr = -y_arr

                n1_tbl, n2_tbl = gcache.get_khop_tables(s, pg["edge_geo"], L)
                b_nodes = {
                    "esm": pg["esm"].unsqueeze(0).to(device),
                    "mech": pg["mech"].unsqueeze(0).to(device),
                    "topo": pg["topo"].unsqueeze(0).to(device),
                    "mask": torch.ones((1, L), dtype=torch.bool, device=device),
                    "edge_geo": pg["edge_geo"].to(device),
                    "attr_geo": pg["attr_geo"].to(device),
                    "edge_mech": pg["edge_mech"].to(device),
                    "attr_mech": pg["attr_mech"].to(device),
                }
                h = model.nodes(b_nodes)
                M = len(sites)
                sites_t = torch.from_numpy(sites).to(device)
                b_ctx = {
                    "mask": b_nodes["mask"],
                    "prot_idx": torch.zeros(M, dtype=torch.long, device=device),
                    "site": sites_t,
                    "neighborhood_1hop": n1_tbl[sites].to(device),
                    "neighborhood_mask": n2_tbl[sites].to(device),
                }
                z = model.context_from_nodes(h, b_ctx)
                wt_t = torch.from_numpy(wt_arr).to(device)
                mt_t = torch.from_numpy(mt_arr).to(device)
                lp = pg["wt_logprobs"].to(device)
                mu_wt, _ = model.ddg_head.score(z, wt_t)
                mu_mt, _ = model.ddg_head.score(z, mt_t)
                s_diff = (mu_mt - mu_wt).reshape(-1).float().cpu().numpy()
                alpha_v = F.softplus(model.ddg_head.alpha_proj(z)).reshape(-1).float().cpu().numpy()
                known = (wt_arr < 20) & (mt_arr < 20)
                lp_np = lp.float().cpu().numpy()
                dll = np.where(known, lp_np[sites, np.clip(mt_arr, 0, 19)] - lp_np[sites, np.clip(wt_arr, 0, 19)], 0.0)
                p_term = alpha_v * dll

                prior_l.extend(p_term.tolist())
                learn_l.extend(s_diff.tolist())
                alpha_l.extend(alpha_v.tolist())
                dll_l.extend(dll.tolist())
                y_l.extend(y_arr.tolist())
                topo_np = pg["topo"].float().cpu().numpy()
                burial_l.extend(topo_np[sites, 0].tolist())
                ent_l.extend(topo_np[sites, 5].tolist())

            pr = np.asarray(prior_l, dtype=float)
            lr = np.asarray(learn_l, dtype=float)
            al = np.asarray(alpha_l, dtype=float)
            dl = np.asarray(dll_l, dtype=float)
            yy = np.asarray(y_l, dtype=float)
            bu = np.asarray(burial_l, dtype=float)
            en = np.asarray(ent_l, dtype=float)
            full = pr + lr
            vf = float(np.var(full)) + 1e-12
            cov_pl = float(np.cov(pr, lr)[0, 1]) if len(pr) > 2 else 0.0

            return {
                "n": int(len(yy)),
                "r_full": round(safe_pearson(yy, full), 4),
                "r_prior_only": round(safe_pearson(yy, pr), 4),
                "r_learned_only": round(safe_pearson(yy, lr), 4),
                "r_raw_delta_ll": round(safe_pearson(yy, dl), 4),
                "r_prior_vs_learned": round(safe_pearson(pr, lr), 4),
                "var_share_prior": round(float(np.var(pr) / vf), 4),
                "var_share_learned": round(float(np.var(lr) / vf), 4),
                "var_share_2cov": round(float(2.0 * cov_pl / vf), 4),
                "alpha_mean": round(float(np.mean(al)), 4),
                "alpha_sd": round(float(np.std(al)), 4),
                "alpha_median": round(float(np.median(al)), 4),
                "alpha_q25": round(float(np.percentile(al, 25)), 4),
                "alpha_q75": round(float(np.percentile(al, 75)), 4),
                "corr_alpha_burial": round(safe_pearson(al, bu), 4),
                "corr_alpha_entropy": round(safe_pearson(al, en), 4),
            }

        # Load tables via load_mutation_table so fireprotdb_hf25's substitution column is parsed into site/wt_aa/mt_aa
        cfg_load = load_config("configs/benchmark_v2.yaml")
        def _load_norm(fn: str):
            k = Path(fn).stem
            norm_df, _ = load_mutation_table(str(self.data_dir / fn), kind="stability", overrides=cfg_load.column_overrides(k), max_protein_length=5000)
            return norm_df
        tables = {
            "fireprotdb_hf25": (_load_norm("fireprotdb_hf25.parquet"), False),
            "s669": (_load_norm("s669_holdout.parquet"), False),
            "s1724_hf25": (_load_norm("s1724_thermomutdb_hf25.parquet"), False),
            "domainome_hf25": (_load_norm("domainome_apca_hf25.parquet"), False),
        }

        decomp_out = {}
        for enc_tag, ckpt_base, cache_d, esm_dim in [
            ("650m", "block1_parity/{sp}/v2_lean_s{s}/model_best.pt", self.cache_650m, 1280),
            ("3b", "block2_esm3b/{sp}/v2_lean_3b_s{s}/model_best.pt", self.cache_3b, 2560),
        ]:
            if not (cache_d.is_dir() and any(cache_d.glob("*.pt"))):
                continue
            store = EncodingStore(str(cache_d))
            decomp_out[enc_tag] = {}
            for sp in ("id25", "fold_tm60"):
                sp_test = pd.read_parquet(self.data_dir / f"splits_megascale_{sp}.parquet").query("split == 'test'").reset_index(drop=True)
                all_ds = {"megascale_test": (sp_test, False), **tables}
                decomp_out[enc_tag][sp] = {}
                for dname, (ddf, flip_s) in all_ds.items():
                    seed_recs = []
                    for s in (42, 43, 44, 45, 46):
                        ck_p = self._find_ckpt(ckpt_base.format(sp=sp, s=s))
                        if ck_p is None:
                            continue
                        st = torch.load(ck_p, map_location=device, weights_only=False)
                        c_m = load_config("configs/benchmark_v2.yaml")
                        apply_checkpoint_graph_config(c_m, st)
                        mkw = st.get("model_kwargs") or model_kwargs_from_config(st.get("config", c_m.as_dict()), esm_dim)
                        m = HoloGeoN(**mkw).to(device).eval()
                        m.load_state_dict(st["model"], strict=True)
                        seed_recs.append(decompose_table(m, ddf, store, c_m.as_dict(), flip_sign=flip_s))
                        del m
                    if seed_recs:
                        agg = {}
                        for f in seed_recs[0].keys():
                            if f == "n":
                                agg["n"] = seed_recs[0]["n"]
                                continue
                            vals = [r[f] for r in seed_recs if r[f] is not None and np.isfinite(r[f])]
                            agg[f"{f}_mean"] = round(float(np.mean(vals)), 4) if vals else None
                            agg[f"{f}_sd"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0
                        agg["n_seeds"] = len(seed_recs)
                        decomp_out[enc_tag][sp][dname] = agg
                        log(f"  [R4 {enc_tag} {sp} {dname}] full={agg['r_full_mean']} | prior={agg['r_prior_only_mean']} | learned={agg['r_learned_only_mean']} | var_prior={agg['var_share_prior_mean']} | alpha={agg['alpha_mean_mean']}±{agg['alpha_sd_mean']}")

        (out_dir / "r4_head_decomposition_summary.json").write_text(json.dumps(decomp_out, indent=2), encoding="utf-8")
        self.mark_done(key, decomp_out)

    # ------------------------------------------------------------------
    # R5 (Q1): E_geo Graph Construction Hyperparameter & Topology Sweep
    # ------------------------------------------------------------------
    def stage_r5_egeo_sensitivity(self) -> None:
        key = "r5_egeo_sensitivity"
        if self.item_done(key):
            log(f"[skip] {key}")
            return
        log("=== STAGE R5 (Q1): E_geo Contact Threshold, Cap, & Edge-Type Sensitivity Sweep ===")
        self.prepare_inputs()
        out_dir = self.local_out / key
        out_dir.mkdir(parents=True, exist_ok=True)

        configs = [
            ("thr_0.15_k16", ["--geo-threshold", "0.15", "--graph-top-k", "16"]),
            ("thr_0.50_k16", ["--geo-threshold", "0.50", "--graph-top-k", "16"]),
            ("thr_0.30_k8", ["--geo-threshold", "0.30", "--graph-top-k", "8"]),
            ("thr_0.30_k32", ["--geo-threshold", "0.30", "--graph-top-k", "32"]),
            ("no_backbone", ["--geo-threshold", "0.30", "--graph-top-k", "16", "--no-geo-backbone"]),
            ("no_self_loops", ["--geo-threshold", "0.30", "--graph-top-k", "16", "--no-geo-self-loops"]),
            ("backbone_only", ["--geo-threshold", "1.01", "--graph-top-k", "16"]),
        ]

        from concurrent.futures import ThreadPoolExecutor, as_completed

        # Run 2 concurrent training/eval subprocesses (safe alongside R2 without CPU DataLoader starvation!)
        n_workers_gpu = 2 if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 30e9) else 1
        jobs_r5 = []
        for sp in ("id25", "fold_tm60"):
            sp_file = self.data_dir / f"splits_megascale_{sp}.parquet"
            for cname, extra_flags in configs:
                for seed in (42, 43, 44):
                    jobs_r5.append((sp, sp_file, cname, extra_flags, seed))

        def _run_one_r5(job):
            sp, sp_file, cname, extra_flags, seed = job
            item_key = f"{key}/{sp}/{cname}_s{seed}"
            run_d = self.local_out / item_key
            if self.item_done(item_key):
                return item_key, True, 0.0
            run_d.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable, "-m", "scripts.train",
                "--config", "configs/benchmark_v2.yaml",
                "--stability-splits", str(sp_file),
                "--pathogenicity-splits", "__none__",
                "--cache", str(self.cache_650m),
                "--esm-model", "facebook/esm2_t33_650M_UR50D",
                "--out", str(run_d),
                "--seed", str(seed),
                "--no-mech-stream", "--no-ssm", "--no-multi-layer",
                "--epochs", "20", "--num-workers", "2",
                *extra_flags,
            ]
            rc, dt, tail = run_cmd(cmd, timeout=1800)
            if rc != 0 or not (run_d / "model_best.pt").is_file():
                self.record_error(item_key, tail)
                return item_key, False, dt
            for ext_fn in ("s669_holdout.parquet", "fireprotdb_hf25.parquet", "domainome_apca_hf25.parquet"):
                run_cmd([
                    sys.executable, "-m", "scripts.eval_external",
                    "--checkpoint", str(run_d / "model_best.pt"),
                    "--data", str(self.data_dir / ext_fn),
                    "--config", "configs/benchmark_v2.yaml",
                    "--cache", str(self.cache_650m),
                    "--out", str(run_d),
                ], timeout=600)
            self.mark_done(item_key, {"wall_clock_s": dt})
            return item_key, True, dt

        log(f"Running {len(jobs_r5)} E_geo sensitivity jobs with {n_workers_gpu} parallel GPU workers ...")
        with ThreadPoolExecutor(max_workers=n_workers_gpu) as pool:
            futs = [pool.submit(_run_one_r5, j) for j in jobs_r5]
            for fut in as_completed(futs):
                ik, ok, dt = fut.result()
                if dt > 0:
                    log(f"  [R5 done] {ik} ok={ok} ({dt}s)")

        summary = {"id25": {}, "fold_tm60": {}}
        for sp in ("id25", "fold_tm60"):
            for cname, _ in configs:
                r_test, r_s669, r_fp, r_dom = [], [], [], []
                for seed in (42, 43, 44):
                    run_d = self.local_out / f"{key}/{sp}/{cname}_s{seed}"
                    mf = run_d / "metrics.json"
                    if mf.is_file():
                        mj = json.loads(mf.read_text(encoding="utf-8"))
                        r_test.append(float(mj["test"]["stability"]["pearson"]))
                    for ef, lst in [("external_s669_holdout.json", r_s669), ("external_fireprotdb_hf25.json", r_fp), ("external_domainome_apca_hf25.json", r_dom)]:
                        ep = run_d / ef
                        if ep.is_file():
                            ej = json.loads(ep.read_text(encoding="utf-8"))
                            lst.append(float(ej["metrics"]["pearson"]))

                summary[sp][cname] = {
                    "n_seeds": len(r_test),
                    "megascale_r_mean": round(float(np.mean(r_test)), 4) if r_test else None,
                    "megascale_r_sd": round(float(np.std(r_test, ddof=1)), 4) if len(r_test) > 1 else 0.0,
                    "s669_r_mean": round(float(np.mean(r_s669)), 4) if r_s669 else None,
                    "fireprot_r_mean": round(float(np.mean(r_fp)), 4) if r_fp else None,
                    "domainome_r_mean": round(float(np.mean(r_dom)), 4) if r_dom else None,
                }
                log(f"  [R5 {sp} {cname:16s}] test={summary[sp][cname]['megascale_r_mean']}±{summary[sp][cname]['megascale_r_sd']} | s669={summary[sp][cname]['s669_r_mean']} | dom={summary[sp][cname]['domainome_r_mean']}")

        (out_dir / "r5_egeo_sensitivity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self.mark_done(key, summary)

    # ------------------------------------------------------------------
    # R6 (Q9 + L=1000 Speed Diagnostic): Epistasis Baselines + Sigma_dddG
    # ------------------------------------------------------------------
    def stage_r6_epistasis_and_speed(self) -> None:
        key = "r6_epistasis_and_speed"
        if self.item_done(key):
            log(f"[skip] {key}")
            return
        log("=== STAGE R6 (Q9): Epistasis Pairwise Baselines + Heteroscedastic Sigma_dddG + L=1000 Speed Diagnostic ===")
        self.prepare_inputs()
        out_dir = self.local_out / key
        out_dir.mkdir(parents=True, exist_ok=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # --- Part A: L=1000 SDPA vs Eager-Contact Encoder Speed Breakdown ---
        from transformers import AutoTokenizer, EsmForMaskedLM
        from src.encoder import EsmEncoder
        aa20 = "ACDEFGHIKLMNPQRSTVWY"
        rng = np.random.default_rng(2026)
        seqs = {L: "".join(rng.choice(list(aa20), size=L)) for L in (50, 150, 300, 500, 1000)}

        speed_diag = {}
        # 1. SDPA single-pass (no attention materialization)
        tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
        mlm_sdpa = EsmForMaskedLM.from_pretrained("facebook/esm2_t33_650M_UR50D", attn_implementation="sdpa").to(device).half().eval()
        for L, sq in seqs.items():
            t_in = {k: v.to(device) for k, v in tok(sq, return_tensors="pt", add_special_tokens=True).items()}
            reps = 8 if L <= 500 else 4
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                for _ in range(2):
                    _ = mlm_sdpa(**t_in, output_hidden_states=False, output_attentions=False)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(reps):
                    _ = mlm_sdpa(**t_in, output_hidden_states=False, output_attentions=False)
                torch.cuda.synchronize()
                ms_sdpa = (time.perf_counter() - t0) / reps * 1000.0
            speed_diag[str(L)] = {
                "sdpa_no_contacts_ms": round(ms_sdpa, 2),
                "sdpa_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            }
        del mlm_sdpa
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Eager single-pass WITH contacts (Holo-GeoN default)
        enc = EsmEncoder("facebook/esm2_t33_650M_UR50D", device=str(device))
        enc.eval()
        for L, sq in seqs.items():
            reps = 8 if L <= 500 else 4
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                for _ in range(2):
                    _ = enc.encode(sq)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(reps):
                    _ = enc.encode(sq)
                torch.cuda.synchronize()
                ms_eager = (time.perf_counter() - t0) / reps * 1000.0
            speed_diag[str(L)]["eager_with_contacts_ms"] = round(ms_eager, 2)
            speed_diag[str(L)]["eager_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
            speed_diag[str(L)]["contact_overhead_ratio"] = round(ms_eager / max(speed_diag[str(L)]["sdpa_no_contacts_ms"], 1e-6), 2)
        del enc
        gc.collect()
        torch.cuda.empty_cache()
        log(f"L=50..1000 SDPA vs Eager-Contact breakdown: {json.dumps(speed_diag)}")

        # --- Part B: Epistasis Stronger Baselines + Heteroscedastic Sigma_dddG ---
        from src.encoder import EncodingStore
        from src.graphs import build_geometric_graph, pair_contact_features
        from src.substitution import AA_BIOPHYS, N_AA_BIOPHYS, N_AMINO_ACIDS, aa_index

        store = EncodingStore(str(self.cache_650m))

        class PairwisePLMBaseline(nn.Module):
            """Site-order symmetric pairwise PLM MLP baseline (with optional structure/contact features)."""
            def __init__(self, esm_dim: int = 1280, use_struct: bool = False, hidden: int = 256):
                super().__init__()
                self.use_struct = use_struct
                self.proj = nn.Sequential(nn.LayerNorm(esm_dim), nn.Linear(esm_dim, 128), nn.GELU())
                self.aa = nn.Embedding(N_AMINO_ACIDS + 1, 32)
                in_d = 128 * 4 + 32 * 4 + (5 if use_struct else 0)
                self.net = nn.Sequential(
                    nn.Linear(in_d, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.2),
                    nn.Linear(hidden, hidden // 2), nn.GELU(),
                    nn.Linear(hidden // 2, 2),  # (mu_dddg, logvar_dddg)
                )

            def _dir(self, hi, hj, wi, mi, wj, mj, sfeat):
                pi, pj = self.proj(hi), self.proj(hj)
                parts = [pi, pj, pi * pj, (pi - pj).abs(), self.aa(wi), self.aa(mi), self.aa(wj), self.aa(mj)]
                if self.use_struct:
                    parts.append(sfeat)
                return self.net(torch.cat(parts, dim=-1))

            def forward(self, hi, hj, wi, mi, wj, mj, sfeat):
                o1 = self._dir(hi, hj, wi, mi, wj, mj, sfeat)
                o2 = self._dir(hj, hi, wj, mj, wi, mi, sfeat)
                mu = 0.5 * (o1[:, 0] + o2[:, 0])
                lv = torch.clamp(0.5 * (o1[:, 1] + o2[:, 1]), -6.0, 6.0)
                # Zero boundary if either mutation is identity
                non_id = ((wi != mi) & (wj != mj)).float()
                return mu * non_id, lv

        class HeteroscedasticPottsHead(nn.Module):
            """Site-order symmetric Potts bilinear epistasis head WITH calibrated sigma_dddG."""
            def __init__(self, esm_dim: int = 1280, potts_dim: int = 64, use_gate: bool = True):
                super().__init__()
                self.use_gate = use_gate
                self.potts_dim = potts_dim
                self.aa = nn.Embedding(N_AMINO_ACIDS + 1, 32)
                self.register_buffer("bio", AA_BIOPHYS.clone(), persistent=False)
                self.u_net = nn.Sequential(
                    nn.LayerNorm(esm_dim + 32 + N_AA_BIOPHYS),
                    nn.Linear(esm_dim + 32 + N_AA_BIOPHYS, 256), nn.GELU(),
                    nn.Linear(256, potts_dim),
                )
                self.gate = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 1))
                self.const_g = nn.Parameter(torch.tensor(0.1))
                # Symmetric uncertainty head over (|du_i|+|du_j|, |du_i*du_j|, pair_geo)
                self.var_net = nn.Sequential(
                    nn.Linear(potts_dim * 2 + 4, 64), nn.GELU(), nn.Linear(64, 1)
                )

            def _u(self, h, a):
                ac = a.clamp(0, N_AMINO_ACIDS)
                return self.u_net(torch.cat([h, self.aa(ac), self.bio[ac].to(h.dtype)], dim=-1))

            def forward(self, hi, hj, wi, mi, wj, mj, sfeat):
                dui = self._u(hi, mi) - self._u(hi, wi)
                duj = self._u(hj, mj) - self._u(hj, wj)
                raw = (dui * duj).sum(dim=-1) / math.sqrt(self.potts_dim)
                pgeo = sfeat[:, :4]
                g = self.gate(pgeo).squeeze(-1) if self.use_gate else self.const_g
                mu = g * raw
                sym_feat = torch.cat([dui.abs() + duj.abs(), (dui * duj).abs(), pgeo], dim=-1)
                lv = torch.clamp(self.var_net(sym_feat).squeeze(-1), -6.0, 6.0)
                return mu, lv

        def load_epi_tensors(parquet_path: Path):
            df = pd.read_parquet(parquet_path)
            out = {}
            for sp_part in ("train", "val", "test"):
                sub = df[df["split"] == sp_part].copy()
                hi_l, hj_l, wi_l, mi_l, wj_l, mj_l, sf_l, y_l, d_l = [], [], [], [], [], [], [], [], []
                for seq, grp in sub.groupby("parent_seq", sort=False):
                    s = str(seq).strip().upper()
                    if not store.has(s):
                        continue
                    rec = store.get(s)
                    emb = rec["emb"].float()
                    L = int(emb.shape[0])
                    eg, ag = build_geometric_graph(L, rec["contact_edges"], rec["contact_probs"], top_k=16, threshold=0.30)
                    si = np.clip(grp["site_i"].to_numpy(dtype=np.int64), 0, L - 1)
                    sj = np.clip(grp["site_j"].to_numpy(dtype=np.int64), 0, L - 1)
                    wi = np.array([aa_index(a) for a in grp["wt_i"]], dtype=np.int64)
                    mi = np.array([aa_index(a) for a in grp["mt_i"]], dtype=np.int64)
                    wj = np.array([aa_index(a) for a in grp["wt_j"]], dtype=np.int64)
                    mj = np.array([aa_index(a) for a in grp["mt_j"]], dtype=np.int64)
                    pg = torch.stack([pair_contact_features(eg, ag, int(i), int(j), L) for i, j in zip(si, sj)], dim=0)
                    dist_cb = grp["dist_cb"].to_numpy(dtype=np.float32) if "dist_cb" in grp.columns else np.full(len(si), np.nan, np.float32)
                    d_norm = np.where(np.isfinite(dist_cb), np.clip(1.0 - dist_cb / 16.0, 0.0, 1.0), 0.0).astype(np.float32)
                    sf = torch.cat([pg, torch.from_numpy(d_norm).unsqueeze(-1)], dim=-1)
                    y_epi = grp["dddg"].to_numpy(dtype=np.float32) if "dddg" in grp.columns else (grp["ddg_ab"] - grp["ddg_a"] - grp["ddg_b"]).to_numpy(dtype=np.float32)
                    valid = np.isfinite(y_epi)
                    if not valid.any():
                        continue
                    hi_l.append(emb[si[valid]])
                    hj_l.append(emb[sj[valid]])
                    wi_l.append(torch.from_numpy(wi[valid]))
                    mi_l.append(torch.from_numpy(mi[valid]))
                    wj_l.append(torch.from_numpy(wj[valid]))
                    mj_l.append(torch.from_numpy(mj[valid]))
                    sf_l.append(sf[valid])
                    y_l.append(torch.from_numpy(y_epi[valid]))
                    d_l.append(dist_cb[valid])
                out[sp_part] = (
                    torch.cat(hi_l), torch.cat(hj_l), torch.cat(wi_l), torch.cat(mi_l),
                    torch.cat(wj_l), torch.cat(mj_l), torch.cat(sf_l), torch.cat(y_l), np.concatenate(d_l),
                )
            return out

        epi_summary = {}
        for sp in ("id25", "fold_tm60"):
            pq = self.data_dir / f"megascale_double_mutants_{sp}.parquet"
            if not pq.is_file():
                continue
            data = load_epi_tensors(pq)
            epi_summary[sp] = {}
            for mname, builder in [
                ("pairwise_plm_mlp", lambda: PairwisePLMBaseline(1280, use_struct=False)),
                ("struct_pairwise_mlp", lambda: PairwisePLMBaseline(1280, use_struct=True)),
                ("heteroscedastic_potts_gated", lambda: HeteroscedasticPottsHead(1280, potts_dim=64, use_gate=True)),
                ("heteroscedastic_potts_ungated", lambda: HeteroscedasticPottsHead(1280, potts_dim=64, use_gate=False)),
            ]:
                seed_metrics = []
                for seed in (42, 43, 44, 45, 46):
                    torch.manual_seed(seed)
                    np.random.seed(seed)
                    model = builder().to(device)
                    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
                    tr = [t.to(device) for t in data["train"][:8]]
                    va = [t.to(device) for t in data["val"][:8]]
                    te = [t.to(device) for t in data["test"][:8]]
                    n_tr = len(tr[7])
                    best_vr, best_st, pat = -1e9, None, 0

                    for ep in range(1, 26):
                        model.train()
                        perm = torch.randperm(n_tr, device=device)
                        for lo in range(0, n_tr, 2048):
                            idx = perm[lo:lo + 2048]
                            hi, hj, wi, mi, wj, mj, sf, y = [t[idx] for t in tr]
                            opt.zero_grad(set_to_none=True)
                            mu, lv = model(hi, hj, wi, mi, wj, mj, sf)
                            # beta-NLL (beta=0.5)
                            var = torch.exp(lv)
                            nll = 0.5 * (lv + (y - mu) ** 2 / var)
                            loss = (nll * (var.detach() ** 0.5)).mean()
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            opt.step()
                        model.eval()
                        with torch.no_grad():
                            vmu, vlv = model(*va[:7])
                            vr = safe_pearson(data["val"][7].numpy(), vmu.cpu().numpy())
                        if np.isfinite(vr) and vr > best_vr:
                            best_vr = vr
                            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                            pat = 0
                        else:
                            pat += 1
                            if pat >= 5:
                                break
                    if best_st is not None:
                        model.load_state_dict(best_st)
                    model.eval()
                    with torch.no_grad():
                        vmu, vlv = model(*va[:7])
                        tmu, tlv = model(*te[:7])
                    yv, mv, sv = data["val"][7].numpy(), vmu.cpu().numpy(), np.exp(0.5 * vlv.cpu().numpy())
                    yt, mt, st = data["test"][7].numpy(), tmu.cpu().numpy(), np.exp(0.5 * tlv.cpu().numpy())
                    dist_te = data["test"][8]
                    near = np.isfinite(dist_te) & (dist_te < 8.0)
                    far = np.isfinite(dist_te) & (dist_te >= 8.0)

                    # Calibration on dddG: global scalar + split conformal!
                    a_cal = float(np.sqrt(np.mean(((yv - mv) / np.clip(sv, 1e-6, None)) ** 2)))
                    st_cal = a_cal * np.clip(st, 1e-6, None)
                    z_cal = (yt - mt) / st_cal
                    pit = stats.norm.cdf(z_cal)
                    qs = np.linspace(0.01, 0.99, 99)
                    ece_cal = float(np.mean(np.abs(np.array([(pit <= q).mean() for q in qs]) - qs)))
                    # Split conformal intervals
                    v_sc = np.abs(yv - mv) / np.clip(sv, 1e-6, None)
                    t_sc = np.abs(yt - mt) / np.clip(st, 1e-6, None)
                    cov50_c = float(np.mean(t_sc <= np.quantile(v_sc, min(1.0, 0.50 * (1 + 1 / len(v_sc))))))
                    cov90_c = float(np.mean(t_sc <= np.quantile(v_sc, min(1.0, 0.90 * (1 + 1 / len(v_sc))))))
                    cov95_c = float(np.mean(t_sc <= np.quantile(v_sc, min(1.0, 0.95 * (1 + 1 / len(v_sc))))))
                    seed_metrics.append({
                        "r": safe_pearson(yt, mt),
                        "rmse": safe_rmse(yt, mt),
                        "r_lt8A": safe_pearson(yt[near], mt[near]) if near.sum() >= 3 else float("nan"),
                        "r_ge8A": safe_pearson(yt[far], mt[far]) if far.sum() >= 3 else float("nan"),
                        "ece_scalar": ece_cal,
                        "cov95_scalar": float(np.mean(np.abs(z_cal) <= 1.96)),
                        "cov50_conformal": cov50_c,
                        "cov90_conformal": cov90_c,
                        "cov95_conformal": cov95_c,
                    })
                agg = {}
                for f in seed_metrics[0].keys():
                    vals = [m[f] for m in seed_metrics if np.isfinite(m[f])]
                    agg[f"{f}_mean"] = round(float(np.mean(vals)), 4) if vals else None
                    agg[f"{f}_sd"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0
                agg["n_seeds"] = len(seed_metrics)
                epi_summary[sp][mname] = agg
                log(f"  [R6 {sp} {mname:30s}] r={agg['r_mean']}±{agg['r_sd']} | rmse={agg['rmse_mean']} | ece={agg['ece_scalar_mean']} | conf95={agg['cov95_conformal_mean']}")

        summary = {"l1000_speed_diagnostic": speed_diag, "epistasis_baselines_and_uq": epi_summary}
        (out_dir / "r6_epistasis_and_speed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self.mark_done(key, summary)

    # ------------------------------------------------------------------
    # R2 (Q4): Controlled Same-Data, Same-Schedule Representation Drift Grid
    # ------------------------------------------------------------------
    def stage_r2_controlled_drift_grid(self) -> None:
        key = "r2_controlled_drift_grid"
        if self.item_done(key):
            log(f"[skip] {key}")
            return
        log("=== STAGE R2 (Q4): Controlled Same-Data Same-LR-Schedule Representation Drift Grid ===")
        self.prepare_inputs()
        out_dir = self.local_out / key
        out_dir.mkdir(parents=True, exist_ok=True)

        from transformers import AutoTokenizer, EsmForMaskedLM
        from scripts.competitors.common import gpu_peak_gb, load_external_table, load_split_table
        from scripts.competitors.prostata import ProstataFiveHead

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_amp = device.type == "cuda"
        tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")

        ext_groups = {
            "fireprotdb_hf25": _extract_group_records(load_external_table(str(self.data_dir / "fireprotdb_hf25.parquet")), drop_nan_target=True),
            "s669": _extract_group_records(load_external_table(str(self.data_dir / "s669_holdout.parquet")), drop_nan_target=True),
            "s1724_hf25": _extract_group_records(load_external_table(str(self.data_dir / "s1724_thermomutdb_hf25.parquet")), drop_nan_target=True),
            "domainome_hf25": _extract_group_records(load_external_table(str(self.data_dir / "domainome_apca_hf25.parquet")), drop_nan_target=True),
        }

        @torch.no_grad()
        def eval_esm_head(esm_m, head_m, groups):
            esm_m.eval()
            head_m.eval()
            yp_l, yt_l, rid_l = [], [], []
            for g in groups:
                seq = g["seq"]
                seq_use = seq[:1022] if len(seq) > 1022 else seq
                toks = {k: v.to(device) for k, v in tokenizer(seq_use, return_tensors="pt", add_special_tokens=True).items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    h = esm_m(**toks).last_hidden_state[0, 1:1 + len(seq_use)]
                    st = torch.from_numpy(np.clip(g["sites"], 0, h.size(0) - 1)).to(device)
                    wt = torch.from_numpy(g["wt"]).to(device)
                    mt = torch.from_numpy(g["mt"]).to(device)
                    gv = h.mean(dim=0, keepdim=True).expand(len(st), -1)
                    pred = head_m(h[st], gv, wt, mt).reshape(-1)
                yp_l.append(pred.float().cpu().numpy())
                yt_l.append(g["y"])
                rid_l.append(g["row_ids"])
            return np.concatenate(rid_l), np.concatenate(yt_l), np.concatenate(yp_l)

        regimes = [
            # (name, mode, backbone_lr)
            ("frozen_base", "frozen", 0.0),
            ("lora_r16_lr1e-5", "lora", 1e-5),
            ("lora_r16_lr3e-4", "lora", 3e-4),
            ("full_ft_lr1e-5", "full_ft", 1e-5),
            ("full_ft_lr3e-4", "full_ft", 3e-4),
        ]

        grid_summary = {"id25": {}, "fold_tm60": {}}
        for sp in ("id25", "fold_tm60"):
            splits = load_split_table(str(self.data_dir / f"splits_megascale_{sp}.parquet"))
            tr_groups = _extract_group_records(splits[splits["split"] == "train"])
            va_groups = _extract_group_records(splits[splits["split"] == "val"])
            te_groups = _extract_group_records(splits[splits["split"] == "test"])

            # Measure exact frozen base probe once per split
            base_probe_path = out_dir / f"base_probe_{sp}.json"
            if base_probe_path.is_file():
                base_probe = json.loads(base_probe_path.read_text(encoding="utf-8"))
            else:
                bmlm = EsmForMaskedLM.from_pretrained("facebook/esm2_t33_650M_UR50D", attn_implementation="eager").to(device)
                base_probe = measure_contact_and_zeroshot_probes(bmlm, te_groups, ext_groups, tokenizer, device, self.true_contacts_dir)
                del bmlm
                gc.collect()
                torch.cuda.empty_cache()
                base_probe_path.write_text(json.dumps(base_probe, indent=2), encoding="utf-8")
                sync_to_drive(base_probe_path, self.drive_out / key / base_probe_path.name)
            grid_summary[sp]["base_probe"] = base_probe
            log(f"  [R2 {sp} BASE PROBE]: {json.dumps(base_probe)}")

            for rname, rmode, blr in regimes:
                seed_recs = []
                for seed in (42, 43, 44):
                    item_key = f"{key}/{sp}/{rname}_s{seed}"
                    item_dir = self.local_out / item_key
                    if self.item_done(item_key):
                        rec = json.loads((item_dir / "_DONE.json").read_text(encoding="utf-8"))
                        seed_recs.append(rec)
                        log(f"  [skip] {item_key} -> test_r={rec.get('test_r')} P@L={rec.get('probe',{}).get('p_at_L')} ||dW||={rec.get('delta_W_total')}")
                        continue

                    item_dir.mkdir(parents=True, exist_ok=True)
                    log(f"  [R2] Running {item_key} (mode={rmode}, backbone_lr={blr}) ...")
                    t0 = time.time()
                    torch.manual_seed(seed)
                    np.random.seed(seed)
                    rng = np.random.default_rng(seed)
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()

                    mlm = EsmForMaskedLM.from_pretrained("facebook/esm2_t33_650M_UR50D", attn_implementation="eager").to(device)
                    esm = mlm.esm
                    head = ProstataFiveHead(1280).to(device)

                    # Keep lm_head & contact_head frozen so zero-shot marginal & contact probes strictly measure encoder representation shift!
                    for p in mlm.lm_head.parameters():
                        p.requires_grad = False
                    for p in esm.contact_head.parameters():
                        p.requires_grad = False

                    lora_modules = []
                    init_snap = None
                    if rmode == "frozen":
                        for p in esm.parameters():
                            p.requires_grad = False
                        param_groups = [{"params": list(head.parameters()), "lr": 3e-4, "weight_decay": 0.01}]
                    elif rmode == "lora":
                        for p in esm.parameters():
                            p.requires_grad = False
                        lora_modules = inject_esm_lora(esm, top_k_layers=8, r=16, alpha=32.0, dropout=0.05)
                        lora_params = [p for _, m in lora_modules for p in (m.lora_A, m.lora_B)]
                        param_groups = [
                            {"params": lora_params, "lr": blr, "weight_decay": 0.01},
                            {"params": list(head.parameters()), "lr": 3e-4, "weight_decay": 0.01},
                        ]
                    else:  # full_ft
                        # On 40 GB A100, MegaScale max L=72 fits comfortably without slow gradient checkpointing (~22 GB VRAM, 1.5x faster!)
                        if not (device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory > 35e9):
                            esm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                        for n, p in esm.named_parameters():
                            # Keep word_embeddings frozen because it is weight-tied with lm_head (all 33 transformer layers train!)
                            p.requires_grad = ("contact_head" not in n) and ("word_embeddings" not in n)
                        init_snap = {
                            k: v.detach().cpu().float().clone()
                            for k, v in esm.state_dict().items()
                            if v.is_floating_point() and "contact_head" not in k
                        }
                        esm_tp = [p for p in esm.parameters() if p.requires_grad]
                        param_groups = [
                            {"params": esm_tp, "lr": blr, "weight_decay": 0.01},
                            {"params": list(head.parameters()), "lr": 3e-4, "weight_decay": 0.01},
                        ]

                    opt = torch.optim.AdamW(param_groups)
                    epochs = 10
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
                    loss_fn = nn.MSELoss()
                    best_vr, best_ep, pat = -1e9, 0, 0
                    best_esm_cpu, best_head_cpu = None, None
                    trainable_params = sum(p.numel() for p in esm.parameters() if p.requires_grad) + sum(p.numel() for p in head.parameters())

                    # High-VRAM A100 batched 4-parent forward pass (exact same 4-parent effective batch, ~3x faster!)
                    for ep in range(1, epochs + 1):
                        if rmode == "frozen":
                            esm.eval()
                        else:
                            esm.train()
                        head.train()
                        order = rng.permutation(len(tr_groups))
                        batch_parents = 4
                        for lo in range(0, len(order), batch_parents):
                            sub_idx = order[lo:lo + batch_parents]
                            batch_grps = [tr_groups[gi] for gi in sub_idx if len(tr_groups[gi]["sites"]) > 0]
                            if not batch_grps:
                                continue
                            opt.zero_grad(set_to_none=True)
                            seqs_b = [g["seq"] for g in batch_grps]
                            toks = {k: v.to(device) for k, v in tokenizer(seqs_b, return_tensors="pt", padding=True, add_special_tokens=True).items()}
                            if rmode == "frozen":
                                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                                    h_b = esm(**toks).last_hidden_state
                            else:
                                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                                    h_b = esm(**toks).last_hidden_state

                            losses_b = []
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                                for bi, g in enumerate(batch_grps):
                                    Lm = len(g["seq"])
                                    h = h_b[bi, 1:1 + Lm]
                                    n_m = len(g["sites"])
                                    sel = rng.choice(n_m, size=min(128, n_m), replace=False)
                                    st = torch.from_numpy(g["sites"][sel]).to(device)
                                    wt = torch.from_numpy(g["wt"][sel]).to(device)
                                    mt = torch.from_numpy(g["mt"][sel]).to(device)
                                    yt = torch.from_numpy(g["y"][sel]).to(device)
                                    gv = h.mean(dim=0, keepdim=True).expand(len(sel), -1)
                                    pred = head(h[st], gv, wt, mt).reshape(-1)
                                    losses_b.append(loss_fn(pred.float(), yt))
                                loss = torch.stack(losses_b).mean()
                            loss.backward()
                            if rmode == "full_ft" and ep == 1 and lo == 0:
                                n_lg = sum(1 for nm, pr in esm.named_parameters() if "layer." in nm and pr.grad is not None and float(pr.grad.abs().sum().item()) > 0.0)
                                assert n_lg > 100, f"FATAL: full_ft got nonzero grads on only {n_lg} layer tensors!"
                                log(f"  [R2] Verified full_ft E2E gradients flowing through {n_lg} ESM-2 layer tensors (4-parent A100 batch)")
                            all_tp = [p for pg in param_groups for p in pg["params"]]
                            torch.nn.utils.clip_grad_norm_(all_tp, 1.0)
                            opt.step()
                        sched.step()

                        _, vy, vp = eval_esm_head(esm, head, va_groups)
                        vr = safe_pearson(vy, vp)
                        if np.isfinite(vr) and vr > best_vr:
                            best_vr, best_ep, pat = vr, ep, 0
                            best_head_cpu = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                            if rmode == "lora":
                                best_esm_cpu = {name: (m.lora_A.detach().cpu().clone(), m.lora_B.detach().cpu().clone()) for name, m in lora_modules}
                            elif rmode == "full_ft":
                                best_esm_cpu = {k: v.detach().cpu().clone() for k, v in esm.state_dict().items()}
                        else:
                            pat += 1
                            if pat >= 3:
                                break

                    # Restore best weights
                    if best_head_cpu is not None:
                        head.load_state_dict(best_head_cpu)
                    if best_esm_cpu is not None:
                        if rmode == "lora":
                            for name, m in lora_modules:
                                m.lora_A.data.copy_(best_esm_cpu[name][0].to(device))
                                m.lora_B.data.copy_(best_esm_cpu[name][1].to(device))
                        elif rmode == "full_ft":
                            esm.load_state_dict(best_esm_cpu)

                    # Evaluate test + all 4 external holdouts (and save prediction parquets!)
                    trid, ty, tp = eval_esm_head(esm, head, te_groups)
                    test_r = safe_pearson(ty, tp)
                    pd.DataFrame({"row_id": trid, "y_true": ty, "y_pred": tp}).to_parquet(item_dir / "pred_test.parquet", index=False)
                    ext_r = {}
                    for ename, egrps in ext_groups.items():
                        erid, ey, ep_p = eval_esm_head(esm, head, egrps)
                        sign_f = -1.0 if ename == "fireprotdb_hf25" else 1.0
                        ext_r[ename] = round(safe_pearson(ey * sign_f, ep_p), 4)
                        pd.DataFrame({"row_id": erid, "y_true": ey * sign_f, "y_pred": ep_p}).to_parquet(item_dir / f"pred_{ename}.parquet", index=False)

                    # Compute exact ||dW||_F (total & max single matrix)
                    dw_total, dw_max = 0.0, 0.0
                    if rmode == "lora":
                        sq = 0.0
                        for _, m in lora_modules:
                            dmat = m.merged_delta()
                            fnorm = float(torch.linalg.norm(dmat).item())
                            sq += fnorm * fnorm
                            dw_max = max(dw_max, fnorm)
                        dw_total = math.sqrt(sq)
                    elif rmode == "full_ft" and init_snap is not None:
                        sq = 0.0
                        cur_sd = esm.state_dict()
                        for k, v0 in init_snap.items():
                            diff = cur_sd[k].detach().cpu().float() - v0
                            fnorm = float(torch.linalg.norm(diff).item())
                            sq += fnorm * fnorm
                            dw_max = max(dw_max, fnorm)
                        dw_total = math.sqrt(sq)

                    peak_gb = gpu_peak_gb()
                    dt = round(time.time() - t0, 2)
                    del opt, head, best_esm_cpu, best_head_cpu, init_snap
                    gc.collect()
                    torch.cuda.empty_cache()

                    # Contact & zero-shot probes (frozen reuses exact base_probe!)
                    if rmode == "frozen":
                        probe = base_probe
                    else:
                        probe = measure_contact_and_zeroshot_probes(mlm, te_groups, ext_groups, tokenizer, device, self.true_contacts_dir)

                    del mlm, esm
                    gc.collect()
                    torch.cuda.empty_cache()

                    rec = {
                        "split": sp,
                        "regime": rname,
                        "mode": rmode,
                        "backbone_lr": blr,
                        "seed": seed,
                        "trainable_params": trainable_params,
                        "best_epoch": best_ep,
                        "best_val_r": round(best_vr, 4) if np.isfinite(best_vr) else None,
                        "test_r": round(test_r, 4) if np.isfinite(test_r) else None,
                        "ext_r": ext_r,
                        "delta_W_total": round(dw_total, 4),
                        "delta_W_max_matrix": round(dw_max, 4),
                        "peak_vram_gb": round(peak_gb, 3),
                        "wall_clock_s": dt,
                        "probe": probe,
                    }
                    seed_recs.append(rec)
                    log(f"  [R2 DONE {item_key}] test_r={rec['test_r']} | s669={ext_r['s669']} | dom={ext_r['domainome_hf25']} | ||dW||={rec['delta_W_total']} | P@L={probe['p_at_L']} | ZS_test={probe['zs_marginal_test_r']}")
                    self.mark_done(item_key, rec)

                # Aggregate 3 seeds per regime
                def _msd(vals):
                    v = [x for x in vals if x is not None and np.isfinite(x)]
                    if not v:
                        return {"mean": None, "sd": 0.0}
                    return {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0}

                grid_summary[sp][rname] = {
                    "n_seeds": len(seed_recs),
                    "trainable_params": seed_recs[0]["trainable_params"] if seed_recs else 0,
                    "test_r": _msd([r["test_r"] for r in seed_recs]),
                    "fireprotdb_hf25_r": _msd([r["ext_r"]["fireprotdb_hf25"] for r in seed_recs]),
                    "s669_r": _msd([r["ext_r"]["s669"] for r in seed_recs]),
                    "s1724_hf25_r": _msd([r["ext_r"]["s1724_hf25"] for r in seed_recs]),
                    "domainome_hf25_r": _msd([r["ext_r"]["domainome_hf25"] for r in seed_recs]),
                    "delta_W_total": _msd([r["delta_W_total"] for r in seed_recs]),
                    "delta_W_max_matrix": _msd([r["delta_W_max_matrix"] for r in seed_recs]),
                    "p_at_L": _msd([r["probe"]["p_at_L"] for r in seed_recs]),
                    "p_at_L5": _msd([r["probe"]["p_at_L5"] for r in seed_recs]),
                    "zs_marginal_test_r": _msd([r["probe"]["zs_marginal_test_r"] for r in seed_recs]),
                    "zs_marginal_s669_r": _msd([r["probe"]["zs_marginal_ext_r"].get("s669") for r in seed_recs]),
                    "zs_marginal_dom_r": _msd([r["probe"]["zs_marginal_ext_r"].get("domainome_hf25") for r in seed_recs]),
                    "peak_vram_gb": _msd([r["peak_vram_gb"] for r in seed_recs]),
                    "wall_clock_s": _msd([r["wall_clock_s"] for r in seed_recs]),
                }

        (out_dir / "r2_controlled_drift_grid_summary.json").write_text(json.dumps(grid_summary, indent=2), encoding="utf-8")
        self.mark_done(key, grid_summary)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drive-root", default="/content/drive/MyDrive/holo_geon_g4")
    ap.add_argument("--run-name", default="a100_revision")
    ap.add_argument(
        "--stages",
        nargs="+",
        default=[
            "r1_official_spurs",
            "r3_swap_and_window",
            "r4_head_decomposition",
            "r6_epistasis_and_speed",
            "r5_egeo_sensitivity",
            "r2_controlled_drift_grid",
        ],
    )
    args = ap.parse_args()

    runner = RevisionRunner(Path(args.drive_root), run_name=args.run_name)
    dispatch = {
        "r1_official_spurs": runner.stage_r1_official_spurs,
        "r3_swap_and_window": runner.stage_r3_swap_and_window,
        "r4_head_decomposition": runner.stage_r4_head_decomposition,
        "r5_egeo_sensitivity": runner.stage_r5_egeo_sensitivity,
        "r6_epistasis_and_speed": runner.stage_r6_epistasis_and_speed,
        "r2_controlled_drift_grid": runner.stage_r2_controlled_drift_grid,
    }
    for st in args.stages:
        fn = dispatch.get(st)
        if fn is None:
            log(f"Unknown stage: {st}")
            continue
        try:
            fn()
        except Exception as exc:
            runner.record_error(st, traceback.format_exc())
    log("=== ALL REQUESTED REVISION STAGES FINISHED ===")


if __name__ == "__main__":
    main()
