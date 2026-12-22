# Visual Domain Adaptation: MNIST to USPS

## 1. Project Overview

This project investigates **Unsupervised Visual Domain Adaptation (UDA)** using deep learning, with the objective of transferring digit classification knowledge from a labeled source domain (MNIST) to an unlabeled target domain (USPS).

Although both datasets contain handwritten digits from 0 to 9, they differ in image characteristics, handwriting styles, resolution, and data distributions. A model trained exclusively on MNIST may therefore struggle to generalize to USPS.

This study implements and compares multiple domain adaptation strategies using PyTorch, including adversarial learning, feature distribution alignment, and pseudo-labeling.

**Repository:** [visual_domain_adaptation](https://github.com/akashpujara/visual_domain_adaptation)

## 2. Problem Statement

Traditional supervised learning assumes that training and testing data follow similar distributions. In real-world applications, this assumption often does not hold.

Visual Domain Adaptation addresses this challenge by transferring knowledge from a labeled source domain to a different, unlabeled target domain.

In this project:

- **Source domain:** MNIST (labeled handwritten digit images).
- **Target domain:** USPS (unlabeled handwritten digit images during training).
- **Task:** Classify USPS handwritten digits using knowledge learned from MNIST.
- **Learning paradigm:** Unsupervised Domain Adaptation.

The target training labels are not used for gradient updates or pseudo-label generation.

## 3. Methodologies Implemented

Eight experimental configurations are evaluated.

| ID | Configuration | Description |
|---|---|---|
| 00 | Source Only | Baseline trained exclusively on labeled MNIST data. |
| 01 | DANN | Domain-Adversarial Neural Network using adversarial domain learning. |
| 02 | MMD | Maximum Mean Discrepancy for feature distribution alignment. |
| 03 | PL | Confidence-based pseudo-labeling on unlabeled USPS samples. |
| 04 | DANN + MMD | Combines adversarial and statistical feature alignment. |
| 05 | DANN + PL | Combines adversarial learning and pseudo-labeling. |
| 06 | MMD + PL | Combines distribution alignment and pseudo-labeling. |
| 07 | DANN + MMD + PL | Integrates all three adaptation strategies. |

### DANN — Domain-Adversarial Neural Network

DANN encourages the feature extractor to learn representations that are useful for digit classification while reducing the ability to distinguish between source and target domains.

A Gradient Reversal Layer is used to implement adversarial domain learning.

### MMD — Maximum Mean Discrepancy

MMD measures the difference between source and target feature distributions using a kernel-based statistical distance.

The objective is to encourage the feature extractor to learn domain-invariant representations.

### Pseudo-Labeling

The model generates predictions for unlabeled USPS samples. Predictions exceeding a predefined confidence threshold are selected as pseudo-labels and used for additional training.

This enables the model to learn from target-domain samples without directly accessing their ground-truth labels.

## 4. Experimental Design

Experiment 2 evaluates all eight configurations across three independent random seeds.

| Parameter | Configuration |
|---|---|
| Source dataset | MNIST |
| Target dataset | USPS |
| Framework | PyTorch |
| Image size | 28 × 28 |
| Number of classes | 10 |
| Random seeds | 42, 123, 2026 |
| Configurations | 8 |
| Total training runs | 24 |
| Training epochs | 10 |
| Batch size | 128 |
| Device | NVIDIA Tesla T4 GPU |
| Mixed precision | Enabled |
| Checkpoint selection | Final epoch |

### Evaluation Protocol

To avoid target-test leakage:

1. USPS training labels are hidden during adaptation.
2. Target-test data is not used for gradient updates.
3. Model checkpoints are selected using the predetermined final-epoch policy.
4. The USPS test set is loaded only after all 24 training runs are complete.
5. Final performance is evaluated using the held-out USPS test labels.

## 5. Experimental Results

The following table presents the USPS test accuracy across three random seeds.

Results are reported as mean ± sample standard deviation.

| Configuration | USPS Accuracy |
|---|---:|
| Source Only | 41.47 ± 14.33% |
| DANN | 65.25 ± 14.89% |
| MMD | 79.04 ± 2.29% |
| Pseudo-Labeling | **88.56 ± 1.41%** |
| DANN + MMD | 76.05 ± 4.06% |
| DANN + PL | 85.72 ± 7.49% |
| MMD + PL | 87.18 ± 0.72% |
| DANN + MMD + PL | 80.67 ± 5.91% |

### Key Observations

- Pseudo-labeling achieved the highest average USPS accuracy at 88.56%.
- MMD + pseudo-labeling achieved 87.18% accuracy with the lowest standard deviation among the eight configurations.
- MMD substantially improved upon the source-only baseline.
- DANN showed considerable variation across random seeds.
- Combining multiple adaptation techniques did not consistently improve performance over individual methods.
- The results highlight the importance of evaluating domain adaptation methods across multiple random seeds rather than relying on a single experiment.

## 6. Evaluation Metrics

The project includes the following evaluation outputs:

- USPS classification accuracy.
- Macro F1-score.
- Per-class precision, recall, and F1-score.
- Confusion matrices.
- Per-seed performance.
- Aggregate mean and standard deviation.

These metrics provide a broader understanding of model performance beyond overall classification accuracy.

## 7. Repository Structure

```text
Visual_Domain_Adaptation/
│
├── README.md
├── .gitignore
│
├── MNIST_USPS_VDA_Experiment2_3Seeds_GPU.ipynb
│
└── MNIST_USPS_VDA_Experiment2_Results/
    │
    ├── seed_42/
    ├── seed_123/
    ├── seed_2026/
    │
    ├── aggregate_mean_std.csv
    ├── aggregate_usps_accuracy_mean_std.png
    ├── experiment_metadata.json
    ├── per_class_metrics_all_runs.csv
    ├── per_class_metrics_mean_std.csv
    ├── per_seed_metrics.csv
    └── per_seed_usps_accuracy.png
```

Each seed directory contains results for the eight experimental configurations, including training histories, classification reports, and confusion matrices.

## 8. Getting Started

### Requirements

- Python 3.x
- PyTorch
- torchvision
- NumPy
- pandas
- scikit-learn
- Matplotlib
- Jupyter Notebook

### Clone the Repository

```bash
git clone https://github.com/akashpujara/visual_domain_adaptation.git

cd visual_domain_adaptation
```

### Install Dependencies

```bash
pip install torch torchvision numpy pandas scikit-learn matplotlib jupyter
```

### Run the Experiment

Open the notebook:

```bash
jupyter notebook MNIST_USPS_VDA_Experiment2_3Seeds_GPU.ipynb
```

The notebook is designed for GPU execution in Kaggle with CUDA support.

For reproducible execution, use the recorded experiment settings and random seeds.

## 9. Limitations

- Experiments are conducted on handwritten digit datasets and may not directly generalize to more complex visual domains.
- Only three random seeds are included in the current multi-seed experiment.
- Pseudo-label confidence does not guarantee pseudo-label correctness.
- The USPS test set has been used for the reported evaluation. Further hyperparameter tuning should use a separate validation protocol and an untouched final test set.
- Results are dependent on the selected architecture, optimization settings, and training duration.

## 10. Future Work

Potential directions for extending this research include:

- Evaluating additional random seeds.
- Investigating pseudo-label quality and confidence calibration.
- Exploring alternative domain adaptation architectures.
- Comparing different feature alignment techniques.
- Studying class-wise domain adaptation performance.
- Extending experiments to more challenging visual domain adaptation benchmarks.
- Investigating domain adaptation for real-world industrial computer vision applications.

## 11. Acknowledgements

This project is an experimental study of unsupervised visual domain adaptation using PyTorch and publicly available MNIST and USPS handwritten digit datasets.

---

**Author:** Akash Pujara

**GitHub:** [@akashpujara](https://github.com/akashpujara)

**Repository:** [Visual Domain Adaptation](https://github.com/akashpujara/visual_domain_adaptation)