# Parkinson’s Disease Voice Analysis with Neural Networks

## Overview

**Parkinson’s disease** is a progressive neurological disorder that primarily affects movement. It is the second most common neurodegenerative condition in Germany, after Alzheimer’s disease. The disease develops when specific nerve cells in the substantia nigra are damaged or destroyed, reducing production of **dopamine**—a neurotransmitter essential for smooth, coordinated muscle movement.

Motor symptoms often include tremors in the hands or legs, stooped posture, and reduced arm swing. Non-motor symptoms may include fatigue, vocal changes (e.g., voice jitter), and urinary problems. While there is no cure, symptoms can be managed through treatments such as dopamine replacement therapy in early stages and deep brain stimulation (“brain pacemaker”) in advanced cases.

Early diagnosis can greatly improve quality of life and slow disease progression. Advanced diagnostic tools—such as **neural network–based models**—can assist in this process.

<!-- ![alt text](resources/images/parkinsons_symptoms.jpeg) -->

<p align="center">
<img width="300" src="resources/images/parkinsons_symptoms.jpeg">
</p>

## Project Motivation

One common diagnostic approach for Parkinson’s disease is to detect irregularities in **vocal recordings**. Experts can do this with high precision, but the process is time-intensive. By framing this as a **machine learning** problem, we can automate parts of the diagnosis process, making it faster and more scalable.

This repository demonstrates a complete **deep learning pipeline** for predicting the severity of Parkinson’s disease from vocal features, using the **Oxford Parkinson’s Disease Telemonitoring Dataset**.

---

## Dataset

* **Source:** Oxford Parkinson’s Disease Telemonitoring Dataset
* **Subjects:** 42 individuals (varied ages, early-stage symptoms)
* **Samples:** 5,875 voice recordings collected over six months
* **Features (18 total):**

  * Demographics: age, gender
  * Voice analysis: variation in fundamental frequency and amplitude
  * Noise metrics: ratio of noise to tonal components
  * Nonlinear measures: fundamental frequency variation, etc.
* **Target:** Total UPDRS (Unified Parkinson’s Disease Rating Scale)

  * Combines **Motor UPDRS** (motor symptoms) and additional non-motor symptoms
  * Widely used by practitioners to quantify disease severity and progression

> Note: Age and gender are known to correlate with disease severity. Men are \~50% more likely to be affected, and most diagnoses occur after age 60.

---

## Machine Learning Approach

**Workflow:**

1. **Data preprocessing**

   * Remove irrelevant dimensions
   * Standardize features to a common scale
2. **Model training**

   * Configurable architecture via YAML configs
   * Extendable to other model types
3. **Evaluation**

   * Assess predictive performance for Total UPDRS

**Objective:** Approximate the Total UPDRS score from the 18 extracted vocal features.

---

## Repository Features

* Fully configurable via **YAML** configuration files
* Easily extendable with new model types
* Full training and evaluation framework
* SLURM integration for training on compute clusters
* Support for **Distributed Data Parallel (DDP)** training
* Automized hyperparameter tuning using **Ray Tune**

---

## Repository Structure

```
.
├── configs/               # YAML configuration files for experiments
├── data/                  # Dataset storage (ignored in .gitignore by default)
├── resources/             # Further material
│   ├── images/            # Figures and images for README/docs
│   └── paper/             # Relevant papers
├── results/               # Where the training and inference results are saved
│   ├── logs/              # Logs from the training runs
│   ├── plots/             # Location of the plots after running main_evaluate
│   └── tmp/               # Folder for temporary files used by ray for hyperparameter tuning
├── scripts/               # Bash scripts for running experiments (local/SLURM)
├── src/                   # Source code
│   ├── arg_parser.py      # Parser for command line arguments
│   ├── checkpoint_manager.py # Save/load model checkpoints
│   ├── data/              # Contains code for data loading and preprocessing
│   ├── logger.py             # Logging utilities
│   ├── models/               # Model definitions
│   ├── runner.py             # Central controler for running the training
│   ├── plotter.py             # Visualization and plotting tools
│   ├── trainer.py             # Training loop implementation
│   └── utils.py           # Utility functions
├── CONTRIBUTORS.md        # Code contributions and credits
├── install-requirements.sh # Helper function for SLURM dependency installation
├── main.py                # Main training entrypoint
├── main_evaluate.py       # Generate plots from logs
├── README.md              # Project description and usage
└── requirements.txt       # Python dependencies
```

---

## Getting Started

### Prerequisites

* Python 3.10+
* Install dependencies:

```bash
pip install -r requirements.txt
```

### Example usage

Run training with a specific config:

```bash
python main.py --config configs/mlp_baseline.yml
```

Run on a SLURM cluster: cf. ```scripts/Readme.md```

---

## Acknowledgements

This work uses the **Oxford Parkinson’s Disease Telemonitoring Dataset**.
Portions of the code are adapted from a student project—see [CONTRIBUTORS.md](CONTRIBUTORS.md) for credits.

---
