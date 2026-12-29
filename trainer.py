from torch import optim
from torch import nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from networks import select_network
import torch

def train(model, train_loader, optimizer, criterion, device):
    model.train()
    train_loss = 0.0
    num_samples = 0
    for images, labels in train_loader:
        # Move image and label to the device (GPU/CPU)
        images = images.to(device)
        labels = labels.to(device)
        labels = labels.unsqueeze(1)
        optimizer.zero_grad()
        # Forward pass: compute the model output
        outputs = model(images)
        loss = criterion(outputs, labels)
        # Backward pass: compute the gradients
        loss.backward()
        # Optimization step: update the model parameters
        optimizer.step()
        train_loss += loss.item() * labels.size(0)
        num_samples += labels.size(0)
    train_loss /= num_samples
    return train_loss

def train_model_cv(model_name, train_dataset, validation_dataset, num_epochs, learning_rate, batch_size, device, seed):
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    fold_val_losses = []
    for fold, (train_idx, val_idx) in enumerate(kf.split(validation_dataset)):
        train_subset = Subset(train_dataset, train_idx)
        val_subset = Subset(validation_dataset, val_idx)
        train_loader = DataLoader(train_subset, batch_size, shuffle=True)
        model = select_network(model_name, device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        best_val_loss = float('inf')
        patience = 5
        epochs_without_improvement = 0
        for epoch in range(num_epochs):
            _ = train(model, train_loader, optimizer, criterion, device)
            print(f"Epoch [{epoch + 1}]")
            # Evaluate model for early stopping
            val_loss, _, _ = evaluate(model, val_subset, batch_size, device)
            # Save the best loss
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            # Early stopping
            if epochs_without_improvement >= patience:
                break
        print(f"Fold {fold + 1} finished. Best validation loss: {best_val_loss:.2f}")
        fold_val_losses.append(best_val_loss)
    return fold_val_losses

def train_model(model_name, train_dataset, validation_dataset, num_epochs, learning_rate, batch_size, augmentation, device):
    train_loader = DataLoader(train_dataset, batch_size, shuffle=True)
    model = select_network(model_name, device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    epochs = []
    patience = 5
    epochs_without_improvement = 0
    for epoch in range(num_epochs):
        train_loss = train(model, train_loader, optimizer, criterion, device)
        print(f"Epoch [{epoch + 1}], Train loss: {train_loss:.2f}")
        epochs.append(epoch + 1)
        train_losses.append(train_loss)
        # Evaluate model for early stopping
        val_loss, _, _ = evaluate(model, validation_dataset, batch_size, device)
        val_losses.append(val_loss)
        # Save the best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save('Models', learning_rate, augmentation)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        # Early stopping
        if epochs_without_improvement >= patience:
            break
    print(f"Training finished. Best validation loss: {best_val_loss:.2f}")
    return best_val_loss, epochs, train_losses, val_losses

def evaluate(model, test_dataset, batch_size, device):
    test_loader = DataLoader(test_dataset, batch_size, shuffle=False)
    criterion = nn.MSELoss()
    model.eval()
    label_list = []
    prediction_list = []
    test_loss = 0.0
    num_samples = 0
    with torch.no_grad():
        for images, labels in test_loader:
            # Move image and label to the device (GPU/CPU)
            images = images.to(device)
            labels = labels.to(device)
            labels = labels.unsqueeze(1) # Add an extra dimension to compute the loss
            outputs = model(images)
            label_list.extend(labels.squeeze(1).cpu().tolist())
            prediction_list.extend(outputs.squeeze(1).cpu().tolist())
            loss = criterion(outputs, labels)
            test_loss += loss.item() * labels.size(0) # Add losses without dividing by batch_size
            num_samples += labels.size(0)
    test_loss /= num_samples
    print(f"Test Loss: {test_loss:.2f}")
    return test_loss, label_list, prediction_list

def test_model_no_labels(model, test_dataset, batch_size, device):
    test_loader = DataLoader(test_dataset, batch_size, shuffle=False)
    model.eval()
    predictions = {}
    with torch.no_grad():
        for images, image_names in test_loader:
            images = images.to(device)
            predicts = model(images)
            for name, pred in zip(image_names, predicts):
                predictions[name] = pred.item()
    print(f"Predictions: {predictions}")
    return predictions