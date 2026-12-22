# PHOTON AI
### Radar Perception, Signal Intelligence, and Physics-Aware Learning

**Photon AI** is a radar-focused research codebase exploring a modular perception pipeline spanning radar data ingestion, sensor DSP, sensor fusion, temporal modeling, learned representations, physics-informed constraints, and target-level analysis.

The repository contains Python/PyTorch training and evaluation entry points, configuration files, model modules, experiments, result directories, and figure-generation scripts. It is a research and prototyping codebase; the presence of a module or experiment script does not by itself establish benchmark performance or field readiness.

**Repository:** [github.com/callmetechnophile/radar](https://github.com/callmetechnophile/radar)

---

## Research objective

Radar perception systems must operate under noisy measurements, clutter, changing target dynamics, and limited compute budgets. Photon AI investigates how signal-processing methods and learned temporal representations can be combined with physics-aware constraints and efficient inference techniques.

## Research pipeline

```mermaid
flowchart TD
    I[Radar input and dataset adapter] --> S[Sensor DSP]
    S --> F[Sensor fusion]
    F --> T[Temporal / Mamba-based modeling]
    T --> P[Perception and target classification]
    T --> D[Latent diffusion research path]
    P --> C[Physics constraints and evaluation]
    D --> C
    C --> E[Metrics, ablations, and result artifacts]
```

## Repository-backed engineering areas

| Area | Research and implementation footprint |
|---|---|
| Radar input | Dataset and radar-input modules |
| Sensor DSP | Signal-processing module and range-Doppler visualization scripts |
| Sensor fusion | Fusion modules and RaDICaL dataset adapter |
| Temporal learning | Mamba-hybrid model module |
| Generative modeling | Latent-diffusion module and V1 training entry point |
| Efficient inference | BitNet-related profiling and UNO Q profiling utilities |
| Physics-aware learning | Physics modules and composite PINN constraint references in training |
| Decision and tracking research | Decision, temporal, PINN/RL, and tracking-related modules/scripts |
| Evaluation | Training/evaluation scripts for classification metrics, AUROC, latency, memory, and result artifacts |
| Visualization | Ablation, residual, range-Doppler, tracking, and architecture figure scripts |

## Training and evaluation workflow

The repository includes separate Photon V0 and V1 diffusion training entry points.

```bash
# Photon V0 training
python train_photon_v0.py --config configs/photon_v0.yaml

# Photon V0 evaluation
python evaluate_photon_v0.py \
  --config configs/photon_v0.yaml \
  --checkpoint checkpoints/photon_v0/best_model.pt

# Photon V1 latent-diffusion training
python train_photon_v1_diffusion.py \
  --config configs/photon_v1_diffusion.yaml
```

The scripts implement evaluation paths for classification accuracy, macro/per-class F1, confusion matrices, AUROC, anomaly MAE, latency statistics, and memory-footprint measurements. Actual scores must be taken from committed result artifacts and reproduced with the documented dataset and checkpoint; this README does not assert unverified performance numbers.

## Reproducibility considerations

The training code includes deterministic seed setup across Python, NumPy, and PyTorch, and config-driven dataset/model parameters. The V1 diffusion path disables synthetic dataset fallback and expects configured RaDICaL data splits and a V0 checkpoint.

For a defensible experiment report, record:

- Dataset version and split files.
- Model/checkpoint revision and configuration.
- Random seed and software versions.
- Hardware, device selection, and precision settings.
- Detection/classification metrics and per-class results.
- Latency distribution and peak memory.
- Baselines, ablations, and failure cases.

## Technology stack

- Python
- PyTorch
- NumPy
- Matplotlib
- PyYAML
- Radar dataset adapters and modular research components

## Current research status

Photon AI should be evaluated as a collection of research modules and experiment pipelines. Synthetic trajectory/plot-generation scripts are visual or simulation utilities, not proof of a validated multi-target tracker. Likewise, model names such as Mamba, diffusion, PINN, or BitNet identify research directions in the source tree; their inclusion does not establish an integrated or production-qualified end-to-end system.

**Research focus:** radar signal processing · sensor fusion · temporal deep learning · generative modeling · physics-informed ML · efficient inference · experimental evaluation
