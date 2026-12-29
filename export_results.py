import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import numpy as np
import pandas as pd

def plot_losses(model_name, epochs, train_losses, val_losses, learning_rate, augmentation, base_dir):
    plt.plot(epochs, train_losses, label='Train', color='blue', marker='o', linestyle='--')
    plt.plot(epochs, val_losses, label='Validation', color='orange', marker='o')
    plt.xlabel("Epoch", fontsize='x-large')
    plt.ylabel("Loss", fontsize='x-large')
    plt.legend(fontsize='x-large', loc='upper right')
    plt.savefig(f'{base_dir}/{model_name}_lr{learning_rate}_aug{augmentation}_losses.png')
    plt.show()
    return

def calculate_metrics(model_name, targets, predictions):
    targets = np.array(targets)
    predictions = np.array(predictions)
    #r2 = r2_score(targets, predictions)
    mae = mean_absolute_error(targets, predictions)
    r_mse = root_mean_squared_error(targets, predictions)
    print(f'Model: {model_name}, RMSE: {r_mse:.2f}, MAE: {mae:.2f}')
    return r_mse, mae

def export_excel(model_name, learning_rate, augmentation, test_loss, targets, predictions, baseline, base_dir):
    r_mse, mae = calculate_metrics(model_name, targets, predictions)
    predictions_base = baseline * np.ones(len(targets))
    r_mse_base, mae_base = calculate_metrics('Baseline', targets, predictions_base)
    mse_base = r_mse_base ** 2
    df = pd.DataFrame({'Model': [model_name, 'Baseline'],
                       'Augmentation': [augmentation, '-'],
                       'Learning rate': [learning_rate, '-'],
                       'Test loss': [test_loss, mse_base],
                       'RMSE': [r_mse, r_mse_base],
                       'MAE': [mae, mae_base]})
    df.to_excel(f'{base_dir}/{model_name}_lr{learning_rate}_aug{augmentation}_results.xlsx', index=False)
    print(f'Excel file saved in {base_dir}')
    return

def export_excel_cv(model_name, augmentation, fold_val_losses, base_dir):
    mean = np.mean(fold_val_losses)
    std = np.std(fold_val_losses)
    print(f'Model: {model_name}, mean validation loss: {mean:.2f}, std validation loss: {std:.2f}')
    df = pd.DataFrame({'Model': [model_name],
                       'Augmentation': [augmentation],
                       'Mean': [mean],
                       'Std': [std]})
    df.to_excel(f'{base_dir}/{model_name}_aug{augmentation}_cv_results.xlsx', index=False)
    print(f'Excel file saved in {base_dir}')
    return

def export_excel_test(model_name, predictions, base_dir):
    df = pd.DataFrame(list(predictions.items()), columns=['Image', 'Prediction'])
    df.to_excel(f'{base_dir}/{model_name}_test_no_labels.xlsx', index=False)
    print(f'Excel file saved in {base_dir}')
    return