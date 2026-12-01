# Holo-GeoN

**Structure-Free Protein Stability Prediction with Frozen Language Models**

Holo-GeoN is a compact, structure-free, MSA-free graph neural network (**1.44 million trainable parameters**) for predicting protein folding stability changes ($\Delta\Delta G$, positive stabilizing), double-mutant epistasis ($\Delta\Delta\Delta G$), and missense variant pathogenicity. A single frozen forward pass of ESM-2 supplies residue embeddings, wild-type marginal log-probabilities, and an attention-derived contact graph ($E_{\mathrm{geo}}$). Six structure-free biophysical burial channels, FiLM conditioning, two Pre-LN residual GATv2 layers, a site-anchored multi-scale readout, and a deterministic swap-antisymmetric substitution head enable complete $20 \times L$ deep mutational scans in milliseconds.

- **Exact symmetry scope:** The default structure-free model enforces exact wild-type/mutant swap antisymmetry ($\Delta\Delta G(b \rightarrow a) = -\Delta\Delta G(a \rightarrow b)$) in evaluation mode under fixed wild-type site context ($|\Delta\Delta G_{\mathrm{fwd}} + \Delta\Delta G_{\mathrm{rev}}| \le 8.94 \times 10^{-7}\text{ kcal mol}^{-1}$). It is **not** $\mathrm{SE}(3)$-equivariant. An optional Regime 2 coordinate stream adds 8-Å C$\beta$ edges with $\mathrm{SE}(3)$-invariant distance and frame features.
- **Data & trained checkpoints:** Curated `Holo-StabBench v1.0` splits, homology-audited external holdouts, benchmark prediction tables, and trained `.pt` checkpoints are archived on **Zenodo** (DOI minted upon publication).

---

## Summary of Same-A100 Benchmark Results

All 12 models were evaluated on identical NVIDIA A100-SXM4-40GB hardware across five paired seeds (`42–46`; three seeds for end-to-end `PROSTATA-FT`; deterministic pass for official pretrained `ThermoMPNN` and `SPURS`). Values report pooled Pearson $r$ (mean $\pm$ s.d.); percentages denote external variant coverage when below 100%.

| Regime | Model | MegaScale `id25` ($N=41{,}805$) | MegaScale `fold_tm60` ($N=38{,}394$) | `S669-HF25` clean ($N=418$) | `Domainome-HF25` ($N=332{,}854$, id25 / tm60) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Regime 1 (Seq-only) | **Holo-GeoN (650M, 1.44M)** | **0.7575 ± 0.0064** | 0.6828 ± 0.0116 | **0.3793** (100%) | 0.5113 / **0.5118** |
| Regime 1 (Seq-only) | **Holo-GeoN (3B, 1.77M)** | 0.7533 ± 0.0112 | **0.7121 ± 0.0122** | **0.3954** (100%) | 0.5002 / 0.5094 |
| Regime 1 (Seq-only) | PROSTATA (frozen) | 0.7512 ± 0.0059 | 0.6816 ± 0.0065 | 0.3728 (100%) | 0.4829 / 0.4938 |
| Regime 1 (Seq-only) | PROSTATA-FT (650M E2E) | 0.7444 ± 0.0042 | 0.7065 ± 0.0031 | 0.3270 (100%) | **0.5197** / 0.5045 |
| Regime 1 (Seq-only) | DDGemb | 0.7312 ± 0.0103 | 0.6680 ± 0.0213 | 0.3393 (100%) | 0.4388 / 0.4365 |
| Regime 2 (3D Coord.) | Holo-GeoN + 8 Å (650M / 3B) | 0.7658 / 0.7557 | 0.6993 / 0.7248 | 0.3757 / 0.3523 | 0.5189 / 0.5152 |
| Regime 2 (3D Coord.) | ThermoMPNN (retrained) | **0.7724 ± 0.0053** | **0.7588 ± 0.0048** | 0.3478 (62.7%) | — |
| Regime 2 (3D Coord.) | Official ThermoMPNN | — | — | 0.3138 (62.7%) | — |
| Regime 2 (3D Coord.) | Official SPURS | — | — | 0.3558 (85.6%) | — |
| Regime 2 (3D Coord.) | SPURS-local (retrained) | 0.7372 ± 0.0055 | 0.6880 ± 0.0040 | 0.3395 (100%) | — |
| Regime 2 (3D Coord.) | RaSP (retrained) | 0.6088 ± 0.0066 | 0.5468 ± 0.0074 | 0.1292 (85.4%) | — |

- **Single-pass throughput (A100):** Complete $20 \times 500$ scan (`10,000` variants) finishes in **73.68 ms** (`135,729` mutations/s end-to-end; `772,414` mutations/s cached head), using `5.35 GB` peak head VRAM.
- **Calibration:** Validation temperature scaling ($\times 2.122$ for the released checkpoint) lowers `id25` ECE to `0.0265` (`95.9%` empirical 95% coverage); split-conformal and leave-one-fold-out (LOFO) conformal coverage aligns nominal targets (`95.4%` on `id25`, `93.5%–94.2%` on `fold_tm60`).

---

## Quick Start for Peer Reviewers

### 1. Environment setup

```bash
git clone https://github.com/MdAhbab/Holo-GeoN.git
cd Holo-GeoN
python run.py setup
# For NVIDIA CUDA GPUs, install the matching PyTorch wheel first, e.g.:
# python run.py setup --torch-index-url https://download.pytorch.org/whl/cu128
```

Core dependencies: Python 3.10+, PyTorch, `torch_geometric`, `transformers` / `fair-esm`, `pandas`, `pyarrow`, `scipy`, `pyyaml`, `fastapi`, `uvicorn`. `MMseqs2` and `TM-align` are required only when regenerating homology/fold splits from scratch.

### 2. Verify offline unit and invariant tests (< 1 minute, no GPU or data required)

```bash
python -m pytest tests/test_v2.py tests/test_invariants.py tests/test_round2_fixes.py
# Or run the built-in test runner:
python run.py test
```

The test suite verifies exact fixed-context swap antisymmetry (`eval()` mode), three-state swap equivariance, symmetric pairwise epistasis invariance, contact-burial channel computation, centered mutation windowing, CDS-dropout fallback, and split leakage checks.

### 3. CLI inference with a trained checkpoint (from Zenodo)

Download the trained checkpoints (`v2_lean_id25_s42.pt`, `v2_lean_str_only_id25_s42.pt`, `epistasis_egeo_id25_s42.pt`) from the companion Zenodo release, then run:

```bash
# Check environment and detected GPU
python holo.py doctor

# Predict single mutations (structure-free)
python holo.py predict --sequence <WT_SEQUENCE> --mutation R175H --weights <PATH_TO_CKPT.pt>

# Full 20 x L deep mutational scan (single ESM-2 pass)
python holo.py scan --sequence <WT_SEQUENCE> --weights <PATH_TO_CKPT.pt> --output scan_results.csv

# Double-mutant epistasis (Delta-Delta-Delta G)
python holo.py epistasis --sequence <WT_SEQUENCE> --pairs V39A+D40A,G41A+V54A --weights <PATH_TO_EPI_CKPT.pt>
```

### 4. Interactive web platform

```bash
python runapp.py --weights <PATH_TO_CKPT.pt>
# Opens FastAPI backend + React/3Dmol.js frontend at http://127.0.0.1:8000
```

Supported interactive workflows include single-variant $\Delta\Delta G$ with calibrated 95% intervals, full $20 \times L$ mutational heatmaps, double-mutant epistasis exploration, structure-free vs. optional $\mathrm{SE}(3)$-invariant 3D comparison, and live AlphaFold Database pLDDT vs. $\Delta\Delta G$ overlays. See [`app/API_V2.md`](app/API_V2.md) for REST endpoint documentation.

---

## Reproducing Benchmarks and Splits

### Building normalized tables and homology-free splits (`Holo-StabBench v1.0`)

```bash
python -m scripts.build_megascale_table      # -> data/megascale_ddg_pairs.parquet
python -m scripts.build_contact_maps         # -> data/true_contacts/
python -m scripts.build_fireprot_table       # -> data/fireprotdb_holdout.parquet
python -m scripts.build_external_holdouts    # -> S669, S1724-HF25, Domainome-HF25
python -m scripts.build_clinvar_table        # -> data/clinvar_protein_pairs.parquet
python -m scripts.build_epistasis_table      # -> MegaScale double-mutant epistasis
```

### Training, evaluation, and competitor parity

Default Holo-GeoN hyperparameters live in `configs/benchmark_v2.yaml` (`arch: v2`, `hidden: 256`, `gat_heads: 4`, `geo_threshold: 0.30`, `graph_top_k: 16`, `lr: 5e-4`, `weight_decay: 0.01`, `nll_beta: 0.5`, `cds_dropout: 0.5`, `early_stop_patience: 6`).

```bash
# Inspect dataset alignment and mutation-position coverage
python -m scripts.inspect_data --data data/megascale_ddg_pairs.parquet

# Run full modular pipeline (precompute -> splits -> train -> calibration -> external -> results)
python run.py all --config configs/benchmark_v2.yaml

# Run competitor baselines and controlled A100 benchmark suites
python -m scripts.competitors.run_all --help
ls remote/gpu_jobs/   # A100 parity, 30-run drift grid, 42-run E_geo sweep, epistasis UQ, latency microbench
```

---

## Repository Layout

```text
Holo-GeoN/
├── holo.py              # Command-line interface (doctor, predict, scan, epistasis, compare)
├── run.py               # Modular training and evaluation pipeline entrypoint
├── runapp.py            # FastAPI + React/3Dmol.js web platform launcher
├── configs/             # benchmark_v2.yaml, benchmark.yaml, run.yaml, data.yaml
├── src/                 # Core architecture: encoder, graphs, backbone, readout, heads, substitution, losses, splits
├── scripts/             # Dataset ETL, splits, calibration, ablations, competitors/, scoring, figures
├── remote/              # Reproducible A100/T4/CPU benchmark runners (cpu_jobs/, gpu_jobs/)
├── app/                 # Web platform (backend/ FastAPI + frontend/ React & 3Dmol.js + API_V2.md)
├── tests/               # Offline unit, symmetry invariant, pipeline, and API tests
├── results/             # Output directory populated by pipeline runs
├── LICENSE              # OSI-approved MIT License
└── README.md            # Project overview and reviewer reproduction guide
```

---

## Authors

Md Ahbab Hamid Khan, Md Wali Ullah Khan, Jamiul Hasan, Shadhin Nandi, Ahnaf Atique, Akib Bari, and Riasat Azim\*  
Department of Computer Science & Engineering, United International University, Dhaka 1212, Bangladesh.  
*\*Corresponding author.*

## License

Released under the **MIT License**. See [`LICENSE`](LICENSE) for full terms.
