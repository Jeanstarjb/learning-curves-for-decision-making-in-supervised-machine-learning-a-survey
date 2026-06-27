import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

class LearningCurveModel(nn.Module):
    """
    A simple neural network model to predict learning curves.
    The model takes as input the training budget (e.g., number of training examples)
    and predicts the performance metric (e.g., accuracy).
    """
    def __init__(self, input_dim=1, hidden_dim=32, output_dim=1):
        super(LearningCurveModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

def generate_synthetic_data(num_points=100):
    """
    Generate synthetic learning curve data.
    The performance metric follows a logarithmic growth pattern.
    """
    x = np.linspace(1, 100, num_points).reshape(-1, 1)  # Training budget
    y = np.log(x) / np.log(100) + 0.05 * np.random.randn(num_points, 1)  # Performance metric
    return x, y

def train_model(model, criterion, optimizer, train_loader, num_epochs=100):
    """
    Train the learning curve model.
    """
    model.train()
    for epoch in range(num_epochs):
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

def evaluate_model(model, x, y):
    """
    Evaluate the model on the test data.
    """
    model.eval()
    with torch.no_grad():
        predictions = model(torch.tensor(x, dtype=torch.float32))
        mse = nn.MSELoss()(predictions, torch.tensor(y, dtype=torch.float32))
    return predictions.numpy(), mse.item()

if __name__ == '__main__':
    # Generate synthetic data
    x, y = generate_synthetic_data(num_points=100)

    # Split data into training and testing sets
    split_idx = int(0.8 * len(x))
    x_train, x_test = x[:split_idx], x[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # Convert data to PyTorch tensors
    train_dataset = torch.utils.data.TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32)
    )
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=16, shuffle=True)

    # Initialize the model, loss function, and optimizer
    model = LearningCurveModel(input_dim=1, hidden_dim=32, output_dim=1)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    # Train the model
    train_model(model, criterion, optimizer, train_loader, num_epochs=200)

    # Evaluate the model
    predictions, mse = evaluate_model(model, x_test, y_test)
    print(f"Mean Squared Error on Test Data: {mse:.4f}")

    # Plot the results
    plt.figure(figsize=(10, 6))
    plt.scatter(x, y, label="True Data", color="blue", alpha=0.6)
    plt.plot(x, model(torch.tensor(x, dtype=torch.float32)).detach().numpy(), label="Predicted Curve", color="red")
    plt.xlabel("Training Budget")
    plt.ylabel("Performance Metric")
    plt.title("Learning Curve Prediction")
    plt.legend()
    plt.show()