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
        
        W1_ = trial_rng.normal(loc = 0, scale=1, size=W1.shape) #m,d
        W2_ = trial_rng.normal(loc = 0, scale=1, size=W2.shape) #n_classes, m
        #W2_ = 2*(rng.binomial(1, 0.5, size=(n_classes, m)) - 0.5)

        W1_p = W1 + scale*W1_
        W2_p = W2 + scale*W2_
        
        random_acc = accuracy(X_train,y_train,W1_,W2_)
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
        W1_ = trial_rng.normal(loc = 0, scale=1, size=W1.shape)
        W2_ = trial_rng.normal(loc = 0, scale=1, size=W2.shape)
        W1_p = W1 + scale*W1_
        W2_p = W2 + scale*W2_
        val_acc = accuracy(X_val,y_val,W1_p,W2_p)
        picked[i,:] = accs[idx], val_acc
    return picked

############################################################
### PLOTTING####### ########################################

def plot_ratios(accs_list, range_start = 75, labels = None):
    fig, ax = plt.subplots()
    
    levels = np.linspace(range_start/100, 1, 100)
    ax.invert_xaxis()

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    for i,accs in enumerate(accs_list):
        ratios = dict()
        for x in levels:
            ratios[x] = (accs>x).mean()            
        ax.plot(list(ratios.keys()), list(ratios.values()), label=labels[i], c=colors[i])
    
    ax.margins(x=0,y=0.03)
    ax.set_yscale("log")
    
    ax.set_xlabel("Accuracy")
    ax.set_ylabel("Rashomon ratio")
    ax.set_yscale("log")
    ax.legend()

    return fig, ax
    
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