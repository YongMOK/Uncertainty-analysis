import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision.models import resnet18
import torchvision.transforms as transforms
import torchvision
import logging
from tqdm import tqdm
import time
import matplotlib.pyplot as plt




# Data transformation

train_transforms = transforms.Compose(
    [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        )

    ]
)

test_transforms = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        )

    ]
)

# Define the models

class ResNet18(nn.Module):
    def __init__(self, num_classes = 100):
        super(ResNet18, self).__init__()
        self.model = resnet18(pretrained=False)
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        # remove the max pooling layer
        self.model.maxpool = nn.Identity()
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)
    

# plot the training and validation loss and accuracy curves
def plot_curves(training_losses, val_losses, training_accuracies, val_accuracies):
    epochs = len(training_losses)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs+1), training_losses, label='Training Loss')
    plt.plot(range(1, epochs+1), val_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss Curves')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs+1), training_accuracies, label='Training Accuracy')
    plt.plot(range(1, epochs+1), val_accuracies, label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.title('Training and Validation Accuracy Curves')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'Training_Validation_Curves_at_{time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())}.png')
    plt.show()


# Define the training and testing functions
def train(model, device, train_loader, val_loader, optimizer, criterion, epochs, scheduler=None):
    logging.info('Training ResNet18 on CIFAR-100 - Epochs: %d', epochs)
    logging.info('Using device: %s', device)
    start_time = time.time()
    logging.info('Training started at: %s', time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    training_loss = 0.0
    val_loss = 0.0
    training_losses = []
    val_losses = []
    training_accuracies = []
    val_accuracies = []

    for epoch in range(epochs):
        model.train()
        # training loop
        running_loss = 0.0
        correct = 0
        total = 0
        bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}', unit='batch')
        for batch_idx, (data, target) in enumerate(bar):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            if scheduler is not None:
                scheduler.step()

            running_loss += loss.item()
            bar.set_postfix(loss=running_loss/(batch_idx+1))
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
        training_loss = running_loss / len(train_loader)
        training_losses.append(training_loss)
        training_accuracies.append(100. * correct / total)
        logging.info('Epoch: %d, Training Loss: %.4f, Training Accuracy: %.2f%%', epoch+1, training_loss, 100. * correct / total)

        # validation loop 
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)
                val_loss += loss.item()
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        val_accuracies.append(100. * correct / total)
        logging.info('Epoch: %d, Validation Loss: %.4f, Validation Accuracy: %.2f%%', epoch+1, val_loss, 100. * correct / total)
    end_time = time.time()
    logging.info('Training finished at: %s', time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    logging.info('Total training time: %.2f seconds', end_time - start_time)
    # plot the training and validation loss and accuracy curves
    plot_curves(training_losses, val_losses, training_accuracies, val_accuracies)



def test(model, device, test_loader, criterion):
    logging.info('Testing ResNet18 on CIFAR-100')
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            test_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    test_loss /= len(test_loader)
    logging.info('Test Loss: %.4f, Test Accuracy: %.2f%%', test_loss, 100. * correct / total)


if __name__ == '__main__':

    # Set up logging and save logs to a file as TrainResNet18_at_day_month_year_hour_minute_second.log
    logging.basicConfig(
        filename=f'TrainResNet18_at_{time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())}.log', 
        level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s'
        )
    
    # 
    logging.info('Training ResNet18 on CIFAR-100 dataset with 100 classes')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info('Using device: %s', device)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


    # Load the CIFAR-100 dataset
    train_dataset = torchvision.datasets.CIFAR100(
        root='./data',
        train=True,
        download=True, 
        transform=train_transforms)
    test_dataset = torchvision.datasets.CIFAR100(
        root='./data',
        train=False,
        download=True, 
        transform=test_transforms
    )
    # splite the testing dataset into validation and testing datasets
    val_size = len(test_dataset) // 2
    test_size = len(test_dataset) - val_size
    val_dataset, test_dataset = random_split(test_dataset, [val_size, test_size])

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4)

    # Initialize the model, loss function, and optimizer
    model = ResNet18(num_classes=100).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    # scheduler = optim.lr_scheduler.MultiStepLR(
    #                 optimizer,
    #                 milestones=[60, 120, 160],
    #                 gamma=0.2
    #             )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
    
    # Train the model
    train(model, device, train_loader, val_loader, optimizer, criterion, epochs=200, scheduler=scheduler)
    # Test the model
    test(model, device, test_loader, criterion)
    # Save the model
    torch.save(model.state_dict(), 
               f'ResNet18_CIFAR100_at_{time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())}.pth'
               )


    




