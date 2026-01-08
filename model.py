import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms




def get_data_loader(training = True):
    """

    INPUT: 
        An optional boolean argument (default value is True for training dataset)

    RETURNS:
        Dataloader for the training set (if training = True) or the test set (if training = False)
    """
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
        ])
    
    # Load the dataset
    if training:
        dataset = datasets.FashionMNIST('./data', train=True, download=True, transform=transform)
        loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
    else:
        dataset = datasets.FashionMNIST('./data', train=False, download=True, transform=transform)
        loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False)
    
    return loader

def build_model():
    """

    INPUT: 
        None

    RETURNS:
        An untrained neural network model
    """
    
    model = nn.Sequential(
        nn.Flatten(),            # 1x28x28 -> 784
        nn.Linear(28*28, 128),   # 784 -> 128
        nn.ReLU(),
        nn.Linear(128, 64),      # 128 -> 64
        nn.ReLU(),
        nn.Linear(64, 10)        # 64 -> 10 classes
    )
    return model



def build_deeper_model():
    """

    INPUT: 
        None

    RETURNS:
        An untrained neural network model
    """
    model = nn.Sequential(
        nn.Flatten(),            # 1x28x28 -> 784
        nn.Linear(28*28, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 10)
    )
    return model

def train_model(model, train_loader, criterion, T):
    """
    INPUT: 
        model - the model produced by the previous function
        train_loader  - the train DataLoader produced by the first function
        criterion   - cross-entropy 
        T - number of epochs for training

    RETURNS:
        None
    """
    
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    for epoch in range(T):
        model.train()
        running_loss = 0.0      # accumulate *total* loss over all images
        correct = 0
        total = 0

        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # accumulate stats
            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size   # convert mean batch loss -> sum over images
            _, preds = outputs.max(1)
            correct += (preds == labels).sum().item()
            total += batch_size

        avg_loss = running_loss / total               # average loss per image (3 decimals when printed)
        acc_pct = 100.0 * correct / total
        print(f"Train Epoch: {epoch}  Accuracy: {correct}/{total} ({acc_pct:.2f}%)  Loss: {avg_loss:.3f}")
    


def evaluate_model(model, test_loader, criterion, show_loss = True):
    """

    INPUT: 
        model - the the trained model produced by the previous function
        test_loader    - the test DataLoader
        criterion   - cropy-entropy 

    RETURNS:
        None
    """
    model.eval()
    total = 0
    correct = 0
    total_loss = 0.0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total += batch_size

            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total

    # Formatting based on show_loss
    if show_loss:
        print(f"Average loss: {avg_loss:.4f}")
        print(f"Accuracy: {accuracy:.2f}%")
    else:
        print(f"Accuracy: {accuracy:.2f}%")
    


def predict_label(model, test_images, index):
    """

    INPUT: 
        model - the trained model
        test_images   -  a tensor. test image set of shape Nx1x28x28
        index   -  specific index  i of the image to be tested: 0 <= i <= N - 1


    RETURNS:
        None
    """
    class_names = [
        'T-shirt/top','Trouser','Pullover','Dress','Coat',
        'Sandal','Shirt','Sneaker','Bag','Ankle Boot'
    ]

    model.eval()
    with torch.no_grad():
        x = test_images[index].unsqueeze(0)        # 1 x 1 x 28 x 28
        logits = model(x)                           # 1 x 10
        probs = F.softmax(logits, dim=1).squeeze(0)  # 10

        top_p, top_i = torch.topk(probs, 3)        # 3 best classes
        top_p = top_p.tolist()
        top_i = top_i.tolist()

    # Print in descending order of probability (3 lines total)
    for cls, p in zip(top_i, top_p):
        print(f"{class_names[cls]}: {p*100:.2f}%")






