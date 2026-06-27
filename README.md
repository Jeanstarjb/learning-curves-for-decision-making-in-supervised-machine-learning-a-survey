# Learning Curves for Decision Making in Supervised Machine Learning: A Survey

This repository contains an implementation of concepts and methodologies discussed in the research paper ["Learning Curves for Decision Making in Supervised Machine Learning: A Survey"](https://arxiv.org/pdf/2201.12150v2) by Felix Mohr and Jan N. van Rijn. The paper explores the use of learning curves for decision-making in machine learning tasks such as model selection, early stopping, and data acquisition. It introduces a framework that categorizes learning curve approaches based on decision-making scenarios, intrinsic questions they answer, and resource types they utilize.

## Table of Contents
- [Overview](#overview)
- [Core Concepts](#core-concepts)
- [Code Features](#code-features)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset Requirements](#dataset-requirements)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

Learning curves are tools to visualize and predict the performance of machine learning models relative to increasing computational resources, such as training data size or training iterations. By modeling these curves, we can optimize several aspects of machine learning workflows:

1. **Data Acquisition**: Decide how much additional data is needed to improve performance.
2. **Early Stopping**: Terminate training when additional iterations result in diminishing returns.
3. **Model Selection**: Compare different models or hyperparameter configurations efficiently.

The paper surveys existing approaches to learning curve modeling and categorizes them based on their decision-making goals, the nature of the learning curve questions they address, and the types of resources considered.

---

## Core Concepts

### What are Learning Curves?
Learning curves represent the relationship between a machine learning model's performance (e.g., accuracy or loss) and a resource, such as:
- **Number of training examples**: How does the model's performance improve as more data is added?
- **Number of training iterations**: How does performance change as training progresses?
- **Computational budget**: How does performance scale with available compute resources?

### Applications of Learning Curves
1. **Prediction of Algorithm Performance**: Estimate final performance without running the full training process.
2. **Binary Decision Making**: Answer whether a model will outperform a baseline within a given budget.
3. **Curve Fitting**: Predict the entire learning curve for a given dataset or algorithm.

### Framework for Categorization
The paper introduces a comprehensive framework to classify learning curve methodologies using three criteria:
1. **Decision-Making Situation**: What problem does the learning curve help solve (e.g., model selection, early stopping)?
2. **Intrinsic Learning Curve Question**: Does the approach predict the full curve or answer a specific binary question?
3. **Type of Resources**: What resources are being analyzed (e.g., training data, iterations)?

---

## Code Features

This repository provides Python/PyTorch implementations for:
1. **Learning Curve Modeling**: Fit and predict learning curves using various mathematical models.
2. **Early Stopping**: Implement early stopping mechanisms based on predicted learning curves.
3. **Model Selection**: Compare algorithms or hyperparameter configurations using learning curve predictions.
4. **Resource Utilization Analysis**: Simulate and analyze the relationship between model performance and resource allocation.

### Key Modules:
- `curve_fit.py`: Provides utilities for fitting mathematical models to learning curve data.
- `early_stopping.py`: Implements early stopping logic based on learning curve predictions.
- `model_selection.py`: A tool for comparing multiple models and selecting the best one using learning curves.
- `data_loader.py`: Handles dataset preparation and resource allocation for learning curve simulation.

---

## Installation

To use this code, follow these steps:

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/learning-curves.git
   cd learning-curves
   ```

2. Set up a Python virtual environment (optional but recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

Here is a basic example of how to use the provided code:

### Step 1: Fit a Learning Curve
Load your dataset and fit a learning curve model:
```python
from curve_fit import fit_learning_curve

data = load_data("path_to_dataset.csv")
model = fit_learning_curve(data, model_type="exponential")
```

### Step 2: Predict Performance
Predict future performance based on the fitted learning curve:
```python
predicted_performance = model.predict(resource=1000)  # Predict for 1000 training examples
print(f"Predicted performance: {predicted_performance}")
```

### Step 3: Early Stopping
Use the early stopping mechanism to terminate inefficient training:
```python
from early_stopping import should_stop_training

current_performance = 0.85
stop = should_stop_training(current_performance, model)
if stop:
    print("Stop training: Further improvement is unlikely.")
```

### Step 4: Model Selection
Compare multiple models using their learning curves:
```python
from model_selection import select_best_model

models = [model1, model2, model3]
best_model = select_best_model(models, resource_budget=500)
print(f"Best model: {best_model.name}")
```

---

## Dataset Requirements

The code requires datasets in a standard format (e.g., CSV files). Each dataset should include:
- **Training examples**: A set of labeled data used for training.
- **Performance metrics**: Metrics such as accuracy, precision, recall, or loss recorded at different resource levels.

Custom datasets can be loaded using the `data_loader.py` module. Refer to the module's documentation for detailed instructions.

---

## Contributing

We welcome contributions to improve, extend, or refine this implementation. If you'd like to contribute:
1. Fork the repository.
2. Create a new feature branch.
3. Submit a pull request with your changes.

For major changes, please open an issue first to discuss your ideas.

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

For questions or feedback, feel free to open an issue or contact the repository maintainers.