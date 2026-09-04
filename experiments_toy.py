from functions import *

def train_per_size(X,y,m,n_classes,train_sizes,epochs,val=True):
    models = []
    accuracies = np.zeros(shape=(len(train_sizes),2))
    X = normalize(X)    
    for i in range(len(train_sizes)):
        train_size = train_sizes[i]
        X_train = X[:train_size]
        y_train = y[:train_size]
        X_val = X[train_size:2*train_size]
        y_val = y[train_size:2*train_size]
        X_test = X[-500:]
        y_test = y[-500:]
        
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)

        batch_size = 256
        train_loader = get_loaders(X_train,y_train, batch_size,shuffle=True)
        val_loader = get_loaders(X_val,y_val,batch_size,shuffle=False)
        test_loader = get_loaders(X_test,y_test,batch_size,shuffle=False)
        
        d = X_train.shape[1]

        model = twolayer(input_size=d, n_hidden=m, n_classes=n_classes, bias=False)
        if val:
            run_training(train_loader,val_loader,epochs,model);
        else:
            run_training(train_loader,train_loader,epochs,model); #final model chosen without looking at validation error

        models.append(model)
        
        W1, W2 = get_weights(model)
        accuracies[i]  = accuracy(X_train,y_train,W1,W2), accuracy(X_test,y_test,W1,W2)
        
    return models, accuracies



def sample_accuracies(X_train, y_train, W1, W2, scale, n_trials):
    random_accs = np.zeros(n_trials)
    prior_accs = np.zeros(n_trials)
    d = X_train.shape[1]
    for t in range(n_trials):
        trial_rng = np.random.default_rng(t)
        
        S1 = scale*trial_rng.normal(loc = 0, scale=1, size=W1.shape) #m,d
        #S2 = scale*trial_rng.normal(loc = 0, scale=1, size=W2.shape) #n_classes, m
        S2 = 2*(trial_rng.binomial(1, 0.5, size=W2.shape) - 0.5)

        W1_p = W1 + S1
        W2_p = W2 + S2
        
        random_acc = accuracy(X_train,y_train,S1,S2)
        prior_acc = accuracy(X_train,y_train,W1_p,W2_p)
        
        random_accs[t] = random_acc
        prior_accs[t] = prior_acc
    return {'random':random_accs, 'prior':prior_accs}


def sample_from_top(X_val,y_val,accs,W1, W2, scale, n_subset,n_picked, rng):
    picked = np.zeros((n_picked, 2))
    
    top_idx = np.argsort(-accs)[:n_subset]
    picked_idx = rng.choice(top_idx, size=n_picked, replace=False)
    
    for i,idx in enumerate(picked_idx):
        trial_rng = np.random.default_rng(idx)
        S1 = scale*trial_rng.normal(loc = 0, scale=1, size=W1.shape)
        S2 = scale*trial_rng.normal(loc = 0, scale=1, size=W2.shape)
        W1_p = W1 + S1
        W2_p = W2 + S2
        val_acc = accuracy(X_val,y_val,W1_p,W2_p)
        picked[i,:] = accs[idx], val_acc
    return picked

############################################################
### PLOTTING####### ########################################


    
def compared(trained_net,
             picked_random,
             picked_prior,
             ax):
    
    xlabels = ['Train', 'Test']
    linelabels = ['trained on 500','trained on 5000']    
    
    colors = plt.cm.Blues(np.linspace(0.5, 1, len(trained_net)))
    for i,ar in enumerate(trained_net[1]):
        ax.plot(xlabels, ar, marker='o', markersize=4, c=colors[i], label=linelabels[i])

    for i in range(len(picked_random)):
        ax.plot(xlabels, picked_random[i], marker='o', markersize=4, c='C1', label='empirical Rashomon set', alpha=.5)
        ax.plot(xlabels, picked_prior[i], marker='o', markersize=4, c='C2', ls='-', label='with prior', alpha=.5)    
    
    ax.set_ylim(.5,1.03)