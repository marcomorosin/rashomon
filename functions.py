import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt
import copy
from scipy.special import softmax
from skimage.transform import resize
from sklearn.preprocessing import StandardScaler, normalize
import matplotlib.pyplot as plt

############################################################
### DATASET LOADING ########################################

def mnist_loader(standardize=False, resized=False):
    (X, y), (X_test, y_test) = mnist.load_data()

    if resized:
        X = X[:,2:-2,2:-2]
        
        X = resize(
            X,
            (X.shape[0], 8, 8),
            #(X.shape[0], 14, 14),
            anti_aliasing=False,
            preserve_range=True
        )
    
    X = X.reshape(X.shape[0],-1)/255

    #if standardize:
    #    scaler = StandardScaler()
    #    X = scaler.fit_transform(X)
    #    X = normalize(X)

    np.random.seed(42)
    shuffled_idx    = np.random.permutation(len(X))
    X = X[shuffled_idx][:]
    y = y[shuffled_idx][:]

    return X,y

def mnist_evenodd(standardize=False, resized=False):
    X,y = mnist_loader(standardize=False, resized=False)
    y = y%2
    return X,y

def mnist_two_classes(class_1,class_2,standardize=False,resized=False):
    assert class_1!=class_2 and class_2!=0
    
    X,y = mnist_loader(standardize=False, resized=resized)
    X = X[(y==class_1) | (y==class_2)]
    y = y[(y==class_1) | (y==class_2)]

    y[y==class_1]=0
    y[y==class_2]=1

    #if standardize:
    #    scaler = StandardScaler()
    #    X = scaler.fit_transform(X)
    #    X = normalize(X)
    
    return X,y
    
def cifar_loader(resized = False):
    def unpickle(file):
        import pickle
        with open(file, 'rb') as fo:
            dict = pickle.load(fo, encoding='bytes')
        return dict
    
    unpickled = unpickle('ignore/cifar/data_batch_1');
    X = unpickled[b'data'].reshape(-1, 3, 32,32).transpose(0, 2, 3, 1)
    y = np.array(unpickled[b'labels'])

    for i in range(2,6):
        unpickled = unpickle(f'ignore/cifar/data_batch_{i}');
        X = np.concatenate([
            X, unpickled[b'data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        ])
        y = np.concatenate([
            y, np.array(unpickled[b'labels'])
                       ])
    if resized:
        X = resize(
            X,
            (X.shape[0], 16, 16, 3),
            anti_aliasing=False,
            preserve_range=True
        )

    X = X.reshape(X.shape[0],-1)/255
        
    return X,y

def cifar_two_classes(class_1,class_2,standardize=False,resized=False):
    assert class_1!=class_2 and class_2!=0
    X, y = cifar_loader(resized=resized)
    
    X = X[(y==class_1) | (y==class_2)]
    y = y[(y==class_1) | (y==class_2)]

    y[y==class_1]=0
    y[y==class_2]=1

    #if standardize:
    #    scaler = StandardScaler()
    #    X = scaler.fit_transform(X)
    #    X = normalize(X)
    
    np.random.seed(42)
    shuffled_idx    = np.random.permutation(len(X))
    X = X[shuffled_idx][:]
    y = y[shuffled_idx][:]

    return X,y

############################################################
### NEURAL NETWORKS ########################################

def get_loaders(X,y,batch_size,shuffle):

    X = torch.from_numpy(X).float() 
    y = torch.from_numpy(y).float()
    
    tensor = torch.utils.data.TensorDataset(X, y)
    loader = torch.utils.data.DataLoader(tensor, batch_size=batch_size, shuffle=shuffle)
    
    return loader

class twolayer(nn.Module):
    def __init__(self,input_size,n_hidden,n_classes, bias):
        self.input_size=input_size
        
        super().__init__()
        self.fc1 = nn.Linear(in_features=input_size, out_features=n_hidden, bias=bias)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(n_hidden, n_classes, bias=bias)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x
    
def evaluate(model, data_loader, loss_function, device):
    model.eval()

    loss_sum = 0.0
    correct = 0
    num_samples = 0

    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)

            if isinstance(loss_function, nn.MSELoss):
                loss_function = nn.MSELoss()
                y = y.float()
                y_cat = y.argmax(axis=1).long()
            
            elif isinstance(loss_function, nn.CrossEntropyLoss):
                loss_function = nn.CrossEntropyLoss()
                y = y.long()
                y_cat = y.long()

            logits = model(x)
            loss = loss_function(logits, y)

            batch_size = y.size(0)

            loss_sum += loss.item() * batch_size
            correct += (
                logits.argmax(dim=1) == y_cat
            ).sum().item()
            num_samples += batch_size

    if num_samples == 0:
        raise ValueError("The data loader produced no samples.")

    epoch_loss = loss_sum / num_samples
    epoch_acc = correct / num_samples

    return epoch_loss, epoch_acc

def run_training(train_loader,val_loader,epochs,model,loss_function=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    if loss_function is None:
        loss_function = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }

    best_state_dict = None
    best_acc = 0
    epoch = 0
    no_improv = 0
    
    while epoch < epochs and no_improv < 100:
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            if isinstance(loss_function, nn.MSELoss):
                y = y.float()
            elif isinstance(loss_function, nn.CrossEntropyLoss):
                y = y.long()
            
            # Forward pass
            outputs = model(x)
            loss = loss_function(outputs, y)
            
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        train_loss, train_acc = evaluate(model, train_loader, loss_function, device)        
        val_loss, val_acc = evaluate(model, val_loader, loss_function, device)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        #save best model
        if val_acc > best_acc:
            best_acc = val_acc
            best_state_dict = copy.deepcopy(model.state_dict())
            no_improv = 0
        elif val_acc <= best_acc:
            no_improv +=1
            
        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"train_loss: {train_loss:.3f} | "
            f"val_loss: {val_loss:.3f} | "
            f"train_acc: {train_acc:.3f} | "
            f"val_acc: {val_acc:.3f}", end='\r'
        )
        epoch+=1
        
    model.load_state_dict(best_state_dict)
    print('')
    print(f'Best: {best_acc}')
    return model,best_acc,history
    
############################################################
### OTHER FUNCTIONS ########################################

def predict(X,y,W1,W2):
    hidden = np.maximum(0, W1 @ X.T)
    out = softmax((W2 @ hidden).T,axis=1)
    preds = out.argmax(axis=1).astype(int)

    y_onehot = onehot_encoder(y,out.shape[1])
    mse = np.mean((out-y_onehot)**2)

    mcr = np.mean(preds != y)
        
    return {'preds':preds, 'mcr':mcr, 'mse':mse}
                    
def get_weights(model):
    weights = [layer.weight.detach().numpy() for layer in model.modules()
           if isinstance(layer, nn.Linear)]
    return weights

def onehot_encoder(y,n_classes):
    Y = np.zeros(shape=(y.shape[0],n_classes),dtype='uint8')
    for i in range(len(y)):
        Y[i,y[i]] = 1
    return Y