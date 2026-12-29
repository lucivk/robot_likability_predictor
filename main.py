import argparse
from image_dataset import split_data, save_split, load_split, split_data_cv, split_data_cv_aug, dataset_no_labels
from networks import select_network
from trainer import train_model, train_model_cv, evaluate, test_model_no_labels
from export_results import plot_losses, export_excel, export_excel_cv, export_excel_test
import torch

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--method", choices=["ho", "cv"], default="ho")
    parser.add_argument("--split", choices=["new", "load", "none"], default="load")
    parser.add_argument("--model", choices=["SimpleNet", "EfficientNet", "DenseNet"])
    parser.add_argument("--aug", choices=["Y", "N"], default="N")
    return parser.parse_args()

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = 66
    test_size = 12
    validation_size = 12
    img_size = 224
    batch_size = 16
    learning_rate = 0.001 # 0.001 SimpleNet, 0.01 EfficientNet, 0.001 DenseNet
    num_epochs = 50

    # Train mode
    if args.mode == 'train':
        # New split in training/validation/test datasets
        if args.split == 'new':
            train_dataset, validation_dataset, test_dataset = split_data('Robot_images',
           'data_Uncanny_Valley.xlsx', validation_size, test_size, img_size, args.aug, seed)
            save_split('Dataset', train_dataset, validation_dataset, test_dataset, args.aug)
        # Load split
        elif args.split == 'load':
            train_dataset, validation_dataset, test_dataset = load_split('Dataset', args.aug)
        else:
            raise Exception('Must specify a split in train mode')

        # Holdout method for training
        if args.method == 'ho':
            val_loss, epochs, train_losses, val_losses = train_model(args.model, train_dataset, validation_dataset,
                    num_epochs, learning_rate, batch_size, args.aug, device)
            plot_losses(args.model, epochs, train_losses, val_losses, learning_rate, args.aug, 'Results/Plots')
        # Cross-validation method for training
        elif args.method == 'cv':
            # Use data augmentation
            if args.aug == 'Y':
                train_dataset_aug, train_dataset = split_data_cv_aug('Robot_images',
                        'data_Uncanny_Valley.xlsx', test_size, img_size, seed)
                fold_val_losses = train_model_cv(args.model, train_dataset_aug, train_dataset, num_epochs, learning_rate,
                        batch_size, device, seed)
            # Not use data augmentation
            else:
                train_dataset = split_data_cv('Robot_images','data_Uncanny_Valley.xlsx',
                        test_size, img_size, seed)
                fold_val_losses = train_model_cv(args.model, train_dataset, train_dataset, num_epochs, learning_rate,
                        batch_size, device, seed)
            export_excel_cv(args.model, args.aug, fold_val_losses, 'Results/Tables')
        else:
            raise Exception('Must specify a splitting method in train mode')

    # Test mode
    else:
        model = select_network(args.model, device)
        model.load('Models', learning_rate, args.aug)
        if args.split == 'new':
            raise Exception('Cannot split in test mode')
        # Load training/validation/test datasets
        elif args.split == 'load':
            train_dataset,_, test_dataset = load_split('Dataset', args.aug)
            test_loss, targets, predictions = evaluate(model, test_dataset, batch_size, device)
            print(f'Targets: {targets}, Predictions: {predictions}')
            # Compare with baseline model that predicts the mean of the training dataset
            train_labels = train_dataset.dataset.labels[train_dataset.indices]
            baseline = torch.tensor(train_labels).float().mean()
            export_excel(args.model, learning_rate, args.aug, test_loss, targets, predictions, baseline, 'Results/Tables')
        # Test with unlabeled images
        elif args.split == 'none':
            test_dataset = dataset_no_labels('Test_images', img_size)
            predictions = test_model_no_labels(model, test_dataset, batch_size, device)
            export_excel_test(args.model, predictions, 'Results/Tables')
        else:
            raise Exception('Must specify a split in test mode')
    return

if __name__ == '__main__':
    main()