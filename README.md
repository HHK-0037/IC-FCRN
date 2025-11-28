# IC-FCRN: Improved Crystal-Focused Fully Convolutional Regression Network

## Overview

IC-FCRN is a deep learning model specifically optimized for density map counting of pork ice crystal microscopic images. With six core improvements, this model significantly enhances the accuracy of ice crystal counting, especially in high-density regions.

## Key Features

1. **Crystal-Aware Module**: Extracts edge, corner, and shape features of ice crystals
2. **Deformable Convolution Encoder**: Adaptive receptive field with dual attention mechanism (CBAM)
3. **ASPP Multi-scale Pyramid**: Captures multi-scale context information
4. **Global-Local Context Fusion**: Combines global and local features
5. **Feature Alignment Fusion**: Spatial alignment and channel calibration
6. **Density Separation Attention**: Three specialized heads for different density regions with confidence estimation

## Project Structure

```
IC-FCRN/
├── models/                 # Model definitions
│   └── ic_fcrn_models.py   # IC-FCRN model implementation
├── scripts/                # Training and evaluation scripts
│   ├── train_ic_fcrn.py    # Training script
│   ├── evaluate_ic_fcrn.py # Evaluation script
│   ├── quick_start.py      # Quick start script
│   ├── run_train.sh        # Training shell script
│   └── run_evaluation.sh   # Evaluation shell script
├── utils/                  # Utility functions
│   ├── dataset.py          # Dataset loader
│   ├── helper_functions.py # Helper functions
│   └── load_dataset_splits.py # Dataset split loader
├── configs/                # Configuration files
│   └── train_config.json   # Training configuration
├── requirements.txt        # Dependencies
├── LICENSE                 # License file
└── README.md               # Project documentation
```

## Installation

### Environment Requirements

- Python >= 3.8
- PyTorch >= 1.10.0
- CUDA >= 11.1 (GPU acceleration recommended)

### Installation Steps

1. Clone the repository
   ```bash
   git clone https://github.com/your_username/IC-FCRN.git
   cd IC-FCRN
   ```

2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

3. (Optional) Install additional dependencies for visualization
   ```bash
   pip install matplotlib seaborn
   ```

## Quick Start

### Run Training

**Using command line arguments:**
```bash
python scripts/train_ic_fcrn.py --dataset_dir path/to/dataset --model IC_FCRN --batch_size 4 --epochs 150 --lr 5e-5
```

**Using configuration file:**
```bash
python scripts/train_ic_fcrn.py --config configs/train_config.json
```

**Using quick start script:**
```bash
python scripts/quick_start.py
```

**Using shell script:**
```bash
bash scripts/run_train.sh
```

### Run Evaluation

**Using command line arguments:**
```bash
python scripts/evaluate_ic_fcrn.py --checkpoint path/to/checkpoint.pth --dataset_dir path/to/dataset --output_dir ./eval_results --visualize
```

**Using shell script:**
```bash
bash scripts/run_evaluation.sh
```

## Detailed Usage

### Training Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | Model architecture (IC_FCRN or IC_FCRN_NoDeform) | IC_FCRN |
| `--dataset_dir` | Path to dataset directory | - |
| `--split_file` | Path to dataset split JSON file | - |
| `--input_size` | Input image size | 512 |
| `--batch_size` | Batch size | 4 |
| `--epochs` | Number of training epochs | 150 |
| `--lr` | Learning rate | 5e-5 |
| `--scheduler` | Learning rate scheduler (plateau or cosine) | plateau |
| `--use_focal_loss` | Use Focal MSE loss | False |
| `--use_weighted_loss` | Use weighted loss | True |
| `--use_consistency_loss` | Use consistency loss | True |
| `--config` | Path to configuration file | - |

### Evaluation Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--checkpoint` | Path to model checkpoint | - |
| `--dataset_dir` | Path to dataset directory | - |
| `--output_dir` | Output directory for results | ./eval_results |
| `--visualize` | Generate visualization results | False |
| `--num_vis` | Number of samples to visualize | 10 |

## Model Architecture

![IC-FCRN Structural Diagram](Structural Diagram.png)

IC-FCRN consists of the following components:

1. **Crystal-Aware Module**: Extracts ice crystal morphology features
2. **Improved Encoder**: Uses deformable convolution and dual attention mechanism
3. **ASPP Module**: Captures multi-scale context information
4. **Global-Local Context Module**: Fuses global and local features
5. **Improved Decoder**: Restores spatial resolution with feature alignment
6. **Density Separation Module**: Three heads for different density regions with confidence estimation

### Model Specifications

- **Total Parameters**: ~3.30M
- **Inference Time**: ~100ms (RTX 4090, 512×512)
- **Memory Usage**: ~1.8GB
- **FLOPs**: ~24G

## Dataset Structure

```
dataset/
├── images/   # Input images
│   ├── sample1.png
│   ├── sample2.png
│   └── ...
├── labels/   # Annotation files (txt format, one coordinate per line)
│   ├── sample1.txt
│   ├── sample2.txt
│   └── ...
└── gt/      # Precomputed density maps (optional)
    ├── sample1.npy
    ├── sample2.npy
    └── ...
```

### Dataset Split File

Create `dataset_splits.json` to define train/val/test splits:

```json
{
    "train": ["sample1", "sample2", ...],
    "val": ["sample10", "sample11", ...],
    "test": ["sample20", "sample21", ...]
}
```

## Performance

### Main Results

| Metric | C-FCRN-Aux | IC-FCRN | Improvement |
|--------|------------|---------|-------------|
| MAE    | 11.3       | 7.8     | ↓31%        |
| MSE    | 21.7       | 14.5    | ↓33%        |
| PSNR   | 35.6 dB    | 38.4 dB | ↑8%         |
| SSIM   | 0.918      | 0.947   | ↑3%         |

### Performance by Density Scenario

- Low density (15-40): MAE 5.1 (↓38%)
- Medium density (41-70): MAE 7.3 (↓31%)
- High density (71-100): MAE 9.6 (↓35%)
- Very high density (>100): MAE 13.2 (↓48%)

## Usage Examples

### Training with Command Line

```bash
# Basic training
python scripts/train_ic_fcrn.py --dataset_dir ./dataset --batch_size 4 --epochs 150

# Training with focal loss
python scripts/train_ic_fcrn.py --dataset_dir ./dataset --batch_size 4 --epochs 150 --use_focal_loss

# Training without deformable convolution
python scripts/train_ic_fcrn.py --dataset_dir ./dataset --batch_size 4 --epochs 150 --model IC_FCRN_NoDeform
```

### Evaluation with Visualization

```bash
python scripts/evaluate_ic_fcrn.py --checkpoint ./checkpoints/best_model.pth --dataset_dir ./dataset --output_dir ./eval_results --visualize --num_vis 20
```

### Using Configuration File

```bash
python scripts/train_ic_fcrn.py --config configs/train_config.json
```

## Troubleshooting

### Memory Issues

- Reduce batch size (4→2→1)
- Reduce input size (512→256)
- Use gradient accumulation
- Disable deformable convolution (`--model IC_FCRN_NoDeform`)

### Different Input Sizes

- The model supports arbitrary input sizes (preferably multiples of 512)
- During training, resize images to a uniform size
- During inference, use original size if needed

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Citation

If you use this project in your research, please cite the following paper:

```
@article{your_paper_2025,
  title={Improved Crystal-Focused Fully Convolutional Regression Network for Pork Ice Crystal Counting},
  author={Your Name and Co-authors},
  journal={Journal Name},
  year={2025},
  volume={XX},
  number={XX},
  pages={XX-XX},
  doi={XXXX.XXXX/XXXXXXX}
}
```
