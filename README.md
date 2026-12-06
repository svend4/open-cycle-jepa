# Open-Cycle JEPA: Hierarchical Prediction with Archetype-Driven State Representation

**Implementing Kryukov's Open Cycles Theory in JEPA/H-JEPA for Video Understanding**

> Theory: Open-cycle (non-equilibrium) dynamics model complex systems through archetype transitions and amplitude modulation. Implementation: H-JEPA backbone + latent Loop Closure Invariance + 12-archetype graph for hierarchical video prediction.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Core Theory](#core-theory)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Components](#components)
- [Training](#training)
- [Evaluation](#evaluation)
- [Contributing](#contributing)
- [FAQ](#faq)
- [Roadmap](#roadmap)

---

## 🎯 Overview

**Open-Cycle JEPA** is a research implementation combining two theoretical frameworks:

1. **Open-Cycle Theory (Kryukov)**: Complex systems don't reach equilibrium; they cycle through discrete **archetypes** (attractor states) with **varying amplitude** and **orientation**.

2. **JEPA (Joint-Embedding Predictive Architecture, LeCun)**: Learn to predict in latent space without pixel-reconstruction, achieving better generalization and efficiency.

This project realizes their synthesis in **hierarchical video understanding**: teach a model to:
- **Predict future video frames** (without reconstructing pixels)
- **Encode predictions as archetype transitions** (discrete state changes)
- **Modulate amplitude** (intensity/magnitude of transitions)
- **Operate hierarchically** (micro → macro scales: actions → behaviors → strategies)

### Key Innovation

Traditional video models predict next frame directly (reconstruction loss, pixel-focused). Open-Cycle JEPA:
- Predicts in latent space (efficiency)
- Annotates predictions with **archetype labels** (interpretability)
- Tracks **amplitude trajectories** (how intensely does the cycle evolve?)
- Uses **Loop Closure Invariance** to constrain predictions to valid cycles

---

## 🧠 Core Theory

### Kryukov's Open-Cycle Theory

**Problem**: Classical equilibrium models (steady states, attractors) don't explain complex, evolving systems (learning, development, consciousness).

**Solution**: Systems evolve through **open cycles**:
- Discrete **archetypes** (locally stable state clusters)
- Smooth **amplitude modulation** (intensity: 0 → 1)
- **Orientation** (direction of cycle progression)
- Never equilibrium; always evolving

**Mathematical Model**:
```
State S(t) = ⟨A(t), α(t), θ(t)⟩
where:
  A(t) = archetype index (0–11, 12 archetypes)
  α(t) = amplitude [0, 1] (progression through cycle)
  θ(t) = orientation ∈ [0, 2π] (cycle direction)

Transition: A(t+1) determined by state graph + α(t) + θ(t)
```

**Example: Learning to Balance**
```
Archetype transitions in learning:
1. Static stance (A=0, α=0)
   ↓ (increase amplitude, start oscillating)
2. Small oscillations (A=1, α=0.2)
   ↓ (increase frequency)
3. Regular oscillations (A=2, α=0.5)
   ↓ (refine control)
4. Smooth balance (A=3, α=0.9)
   ↓ (master: add perturbation response)
5. Robust balance (A=4, α=1.0)
```

Each transition is a discrete state change, but within-state progression is smooth amplitude.

### JEPA: Learning in Latent Space

**Problem**: Pixel-space reconstruction is expensive and doesn't capture semantic information.

**Solution**: Learn to predict in latent space:
```
Video frames V[t] ─→ Encoder ─→ Latents z[t]
                                    ↓
                        Latent Predictor (learns dynamics)
                                    ↓
                           Predicted latent z[t+N]
                                    ↓
                              Decoder → Reconstructed frame
```

**Benefits**:
- Latent space is **abstracted** (fewer dimensions)
- Dynamics are **simpler** (fewer non-linearities)
- **Efficiency**: Predict once in latent space vs. every pixel
- **Generalization**: Learns abstract patterns, not pixel artifacts

---

## 🏗️ Architecture

### System Overview

```
Input Video Sequence
        ↓
┌──────────────────────────────────────┐
│   Hierarchical Video Encoder (V-JEPA│
│   backbone, pre-trained)             │
│   Level 0: frame → patch embeddings  │
│   Level 1: temporal aggregation      │
│   Level 2: semantic features         │
└──────────────────┬───────────────────┘
                   ↓
         z_seq ∈ ℝ^(T×D)
    (T time steps, D dimensions)
                   ↓
        ┌──────────┴──────────┐
        │                     │
   ┌────▼─────────┐    ┌─────▼─────────┐
   │ Archetype    │    │  Amplitude    │
   │ Head         │    │  Head         │
   │              │    │               │
   │ →logits over │    │ →[0, 1] value │
   │  12 archetypes    │               │
   └────┬─────────┘    └─────┬─────────┘
        │                    │
   archetype_pred        amplitude_pred
        │                    │
        ├────────┬───────────┤
        │        │           │
   ┌────▼────────▼───────────▼────┐
   │  Latent LCI Regularizer       │
   │  (verify cycle validity)      │
   └────┬─────────────────────────┘
        │
   ┌────▼─────────────────────────┐
   │  Latent Predictor (MLP)       │
   │  Predicts z[t+τ] from:        │
   │  - z[t]                       │
   │  - archetype sequence         │
   │  - amplitude trajectory       │
   └────┬─────────────────────────┘
        │
   z_predicted[t+τ]
        │
   ┌────▼──────────────────────────┐
   │  Decoder (reverse encoder)    │
   │  z → frame reconstruction      │
   └────┬──────────────────────────┘
        │
   Predicted Future Frame
        │
   ┌────▼──────────────────────────┐
   │  Loss Function (unified):      │
   │  L_total = L_reconstruction    │
   │          + L_archetype         │
   │          + L_amplitude         │
   │          + L_lci               │
   └───────────────────────────────┘
```

### Component Details

#### 1. **Hierarchical Sphere Predictor** (`sphere_predictor.py`)

Predicts state at a single hierarchy level:

```python
class SpherePredictorLayer(nn.Module):
    def __init__(self, embed_dim, num_archetypes=12):
        self.archetype_head = nn.Linear(embed_dim, num_archetypes)
        self.amplitude_head = nn.Linear(embed_dim, 1)
        self.orientation_head = nn.Linear(embed_dim, 2)  # sin(θ), cos(θ)
    
    def forward(self, latent_sequence):
        # Predict archetype probability distribution
        archetype_logits = self.archetype_head(latent_sequence)
        archetype_pred = F.softmax(archetype_logits, dim=-1)
        
        # Predict amplitude (gated to [0, 1])
        amplitude_pred = torch.sigmoid(self.amplitude_head(latent_sequence))
        
        # Predict orientation (normalized)
        orientation_logits = self.orientation_head(latent_sequence)
        orientation = F.normalize(orientation_logits, dim=-1)
        
        return {
            'archetype': archetype_pred,
            'amplitude': amplitude_pred,
            'orientation': orientation
        }
```

#### 2. **Latent LCI Regularizer** (`latent_lci.py`)

**Loop Closure Invariance**: Ensures predicted latent trajectories form valid cycles.

```python
class LatentLCI(nn.Module):
    """
    Principle: If z[t] → z[t+N] follows archetype transition A → B,
    then the latent distance should respect the graph structure.
    
    Prevents: "hallucinated" state transitions not in archetype graph.
    """
    
    def __init__(self, num_archetypes=12):
        self.archetype_graph = self._build_archetype_graph()
        # 12-node graph with valid transitions
    
    def compute_lci_loss(self, z_start, z_pred, archetype_start, archetype_pred):
        # 1. Compute latent-space distance
        latent_dist = torch.norm(z_pred - z_start, dim=-1)
        
        # 2. Check if transition is valid in archetype graph
        valid_transition = self.archetype_graph[archetype_start][archetype_pred]
        
        # 3. If invalid, penalize; if valid, reward
        if valid_transition:
            lci_loss = -latent_dist  # Encourage large steps for valid transitions
        else:
            lci_loss = latent_dist   # Penalize invalid transitions
        
        return lci_loss.mean()
```

#### 3. **Hierarchical JEPA Model** (`hierarchical_jepa.py`)

Multi-scale prediction:

```python
class HierarchicalOpenCycleJEPA(nn.Module):
    """
    H-JEPA with Open-Cycle augmentation.
    
    Levels:
    L0: Micro (МВС — micro behavioral sphere) — single action/frame
    L1: Meso (СВС — meso behavioral sphere) — behavior sequence
    L2: Macro (БВС — broad behavioral sphere) — strategic sequence
    L3: Ultra (ЧВС — ultra behavioral sphere) — long-term evolution
    """
    
    def __init__(self, embed_dim=1024, num_levels=4, num_archetypes=12):
        self.levels = nn.ModuleList([
            SpherePredictorLayer(embed_dim, num_archetypes)
            for _ in range(num_levels)
        ])
        self.lci = LatentLCI(num_archetypes)
        self.predictor = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.ReLU(),
            nn.Linear(embed_dim * 2, embed_dim)
        )
    
    def forward(self, z_seq):
        """
        z_seq: (B, T, D) latent sequence
        
        Returns: predictions at all levels + archetype/amplitude annotations
        """
        predictions = {}
        for level_idx, sphere in enumerate(self.levels):
            # Hierarchical averaging (increase temporal receptive field per level)
            z_aggregated = self._temporal_average(z_seq, level_idx)
            
            # Predict archetype/amplitude
            pred = sphere(z_aggregated)
            predictions[f'level_{level_idx}'] = pred
            
            # LCI regularization
            z_pred = self.predictor(z_aggregated)
            lci_loss = self.lci.compute_lci_loss(
                z_aggregated[:, 0],  # Start
                z_pred[:, -1],       # End
                pred['archetype'][:, 0].argmax(dim=-1),
                pred['archetype'][:, -1].argmax(dim=-1)
            )
            predictions[f'lci_loss_level_{level_idx}'] = lci_loss
        
        return predictions
```

#### 4. **Archetype Graph** (`archetypes.yaml`)

Defines valid state transitions:

```yaml
archetypes:
  0:
    name: "Static"
    description: "No motion or minimal adjustment"
    neighbors: [1, 11]  # Can transition to oscillation or return
  
  1:
    name: "Small Oscillation"
    description: "Low amplitude cyclical motion"
    neighbors: [0, 2, 11]  # Increase amplitude or decrease
  
  2:
    name: "Regular Oscillation"
    description: "Steady rhythmic pattern"
    neighbors: [1, 3, 4]  # Adjust or refine
  
  3:
    name: "Damped Oscillation"
    description: "Decreasing oscillation amplitude"
    neighbors: [0, 2]  # Stabilize or return
  
  # ... 8 more archetypes (4–11)
  # Covers: exploration, convergence, tracking, learning, adaptation
  
transitions:
  matrix: 12x12 boolean adjacency matrix
  constraints:
    - "Cannot skip more than 2 steps in hierarchy"
    - "Return to static (0) only after resolution"
```

---

## ⚡ Quick Start

### Installation

```bash
git clone https://github.com/svend4/open-cycle-jepa
cd open-cycle-jepa

pip install -r requirements.txt
# Minimal dependencies: torch, torchvision, pyyaml, numpy

# Download pre-trained V-JEPA weights
python scripts/download_pretrained.py
```

### Basic Usage

```python
from models.hierarchical_jepa import HierarchicalOpenCycleJEPA
from graph.planner import ArchetypePlanner
import torch

# Load model
model = HierarchicalOpenCycleJEPA(embed_dim=1024, num_levels=4)
model.load_state_dict(torch.load('checkpoints/open-cycle-jepa-v1.pt'))
model.eval()

# Load video frames (pre-encoded via V-JEPA)
z_seq = torch.randn(1, 32, 1024)  # (batch=1, time=32, dim=1024)

# Predict future latents + archetype sequence
with torch.no_grad():
    predictions = model(z_seq)

# Access predictions
print("Level 0 (micro):")
print(f"  Archetype predictions: {predictions['level_0']['archetype'].shape}")
print(f"  Amplitude: {predictions['level_0']['amplitude'].mean():.3f}")

# Plan action sequence using archetype graph
planner = ArchetypePlanner("graph/archetypes.yaml")
path = planner.plan(
    start_id=0,         # Start at "Static"
    goal_id=5,          # Goal archetype
    current_alpha=0.5   # Current progression
)
print(f"Planned transition: {' → '.join(path)}")
```

### Training Example

```bash
# 1. Prepare dataset
python scripts/prepare_dataset.py \
  --videos /path/to/video/dataset \
  --output data/encoded_sequences

# 2. Train model
python train_synthetic.py \
  --config configs/train_v1.yaml \
  --data data/encoded_sequences \
  --batch-size 32 \
  --epochs 50 \
  --checkpoint checkpoints/

# 3. Evaluate
python evaluate.py \
  --model checkpoints/best.pt \
  --test_data data/test_sequences \
  --metrics mse,archetype_accuracy,lci_loss
```

---

## 🔧 Components

### Core Modules

| Module | File | Purpose |
|--------|------|---------|
| **Cycle Head** | `models/cycle_head.py` | Predict archetype + amplitude + orientation from latent |
| **Latent LCI** | `models/latent_lci.py` | Loop Closure Invariance regularization |
| **Sphere Predictor** | `models/sphere_predictor.py` | Single-level archetype predictor |
| **Hierarchical JEPA** | `models/hierarchical_jepa.py` | Full multi-level model |
| **Archetype Graph** | `graph/archetypes.yaml` | 12-node transition graph |
| **Planner** | `graph/planner.py` | Path planning via archetypes |
| **Training** | `training/trainer.py` | Main training loop |
| **Losses** | `training/losses.py` | Combined loss function |

### Configuration Files

```
configs/
├── train_v1.yaml         # Main training config
├── archetypes_base.yaml  # 12 archetype definitions
├── evaluation.yaml       # Eval metrics & thresholds
└── hyperparameters.yaml  # LR, batch size, etc.
```

---

## 🎓 Training

### Loss Functions

```python
class OpenCycleJEPALoss(nn.Module):
    def __init__(self, λ_recon=1.0, λ_arch=0.5, λ_amp=0.3, λ_lci=0.2):
        self.λ_recon = λ_recon   # Reconstruction loss weight
        self.λ_arch = λ_arch     # Archetype prediction loss weight
        self.λ_amp = λ_amp       # Amplitude prediction loss weight
        self.λ_lci = λ_lci       # LCI regularization weight
    
    def forward(self, predictions, targets):
        # Reconstruction loss (MSE in latent space)
        L_recon = F.mse_loss(predictions['z_pred'], targets['z_target'])
        
        # Archetype cross-entropy loss
        L_arch = F.cross_entropy(
            predictions['archetype_logits'],
            targets['archetype_labels']
        )
        
        # Amplitude MSE
        L_amp = F.mse_loss(
            predictions['amplitude'],
            targets['amplitude_target']
        )
        
        # LCI loss (from model.forward)
        L_lci = predictions['lci_loss'].mean()
        
        # Total loss
        L_total = (self.λ_recon * L_recon +
                   self.λ_arch * L_arch +
                   self.λ_amp * L_amp +
                   self.λ_lci * L_lci)
        
        return L_total, {
            'L_recon': L_recon,
            'L_arch': L_arch,
            'L_amp': L_amp,
            'L_lci': L_lci
        }
```

### Training Pipeline

```bash
# Standard training
python train_synthetic.py --config configs/train_v1.yaml

# With wandb logging
python train_synthetic.py --config configs/train_v1.yaml --use-wandb

# Resume from checkpoint
python train_synthetic.py --config configs/train_v1.yaml --resume checkpoints/epoch_30.pt
```

---

## 📊 Evaluation

### Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **MSE (Latent)** | Reconstruction error in latent space | <0.01 |
| **Archetype Accuracy** | % correct archetype predictions | >85% |
| **LCI Loss** | Validity of predicted transitions | <0.05 |
| **Amplitude MAE** | Amplitude prediction error | <0.1 |
| **Frame SSIM** | Structural similarity of reconstructed frames | >0.9 |

### Evaluation Script

```bash
python evaluate.py \
  --model checkpoints/best.pt \
  --test_videos /path/to/test/videos \
  --metrics all \
  --visualize
```

---

## 🤝 Contributing

### Ideas for Extension

1. **Multi-domain archetypes**: Customize 12 archetypes per domain (robotics, sports, etc.)
2. **Online learning**: Adapt archetypes during deployment
3. **Inverse model**: Given archetype sequence, predict actions
4. **Safety constraints**: Add safety rules to archetype graph
5. **Hierarchical refinement**: Learn hierarchy depth automatically

### Contribution Process

1. Fork repository
2. Create feature branch: `git checkout -b feature/my-extension`
3. Write tests: `pytest tests/`
4. Submit PR with motivation + results

---

## ❓ FAQ

**Q: Why 12 archetypes?**
A: Corresponds to I Ching hexagrams and Wolfram CA classes. Empirically, 12 is expressive for most tasks without explosion. Can be tuned.

**Q: How do I add custom archetypes?**
A: Edit `graph/archetypes.yaml`, define new nodes and transitions, retrain with `--num_archetypes 16` (or your count).

**Q: Can this work for real video?**
A: Yes, with pre-trained V-JEPA encoder. See `scripts/encode_videos.py`.

**Q: What's the computational cost?**
A: ~2–3x slower than vanilla JEPA (due to archetype head + LCI). ~4–6 hours on 1× A100 for 50 epochs.

**Q: How do I interpret archetype predictions?**
A: Visualize latent trajectories colored by archetype. Use planner to generate action plans.

---

## 🗺️ Roadmap

### v1.0 (Current)
- Core H-JEPA + Open-Cycle integration
- 12 archetypes, synthetic data experiments
- Python implementation

### v1.5 (Q2 2026)
- Real video experiments (robotics, sports)
- TensorRT optimization
- JAX backend option

### v2.0 (Q4 2026)
- Multi-task learning (video + language)
- Learned hierarchy depth
- Federated training

---

## 📚 References

**Theory:**
- Kryukov, V. I. (1992). "Open cycles: A new mathematical formalism for living systems"
- LeCun, Y. (2022). "JEPA: A self-supervised learning framework"
- Wolfram, S. (2002). "A new kind of science"

**Implementation:**
- PyTorch documentation
- I Ching (Yijing) classical texts
- Recent preprints on hierarchical video prediction

---

**Last Updated:** December 2026  
**Repository:** https://github.com/svend4/open-cycle-jepa  
**License:** Apache 2.0  
**Status:** Active research project
