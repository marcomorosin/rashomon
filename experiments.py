from functions import *



def train_per_size(X,y,m,n_classes,train_sizes,epochs,val=True):
    models = []
    accuracies = np.zeros(shape=(len(train_sizes),2))
    for i in range(len(train_sizes)):
        train_size = train_sizes[i]
        X_train = X[:train_size]
        y_train = y[:train_size]
        X_val = X[train_size:2*train_size]
        y_val = y[train_size:2*train_size]
        X_test = X[-500:]
        y_test = y[-500:]
        
        scaler = StandardScaler()
        X_train = normalize(scaler.fit_transform(X_train))
        X_val = normalize(scaler.transform(X_val))
        X_test = normalize(scaler.transform(X_test))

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
        accuracies[i]  = 1-predict(X_train,y_train,W1,W2)['mcr'], 1-predict(X_test,y_test,W1,W2)['mcr']
        
    return models, accuracies




def sample_losses(X_train, y_train, W1, W2, scale, n_trials, normal=False):
    
    random_mcrs = np.zeros(n_trials)
    prior_mcrs = np.zeros(n_trials)
    random_mses = np.zeros(n_trials)
    prior_mses = np.zeros(n_trials)

    d = X_train.shape[1]
    for t in range(n_trials):
        trial_rng = np.random.default_rng(t)
        
        S1 = scale*trial_rng.normal(loc = 0, scale=1, size=W1.shape) #m,d
        if normal:
            S2 = scale*trial_rng.normal(loc = 0, scale=1, size=W2.shape) #n_classes, m
        else:
            S2 = 2*(trial_rng.binomial(1, 0.5, size=W2.shape) - 0.5)

        W1_p = W1 + S1
        W2_p = W2 + S2

        random = predict(X_train,y_train,S1,S2)
        random_mcr = random['mcr']
        random_mse = random['mse']

        prior = predict(X_train,y_train,W1_p,W2_p)
        prior_mcr = prior['mcr']
        prior_mse = prior['mse']
        
        random_mcrs[t] = random_mcr
        prior_mcrs[t] = prior_mcr
        random_mses[t] = random_mse
        prior_mses[t] = prior_mse
        
    return {'random_mcrs':random_mcrs, 'prior_mcrs':prior_mcrs,
            'random_mses':random_mses, 'prior_mses':prior_mses}


def sample_from_top(X_val,y_val,mcrs,W1, W2, scale, n_subset,n_picked, rng):
    picked = np.zeros((n_picked, 2))
    
    top_idx = np.argsort(mcrs)[:n_subset]
    picked_idx = rng.choice(top_idx, size=n_picked, replace=False)
    
    for i,idx in enumerate(picked_idx):
        trial_rng = np.random.default_rng(idx)
        S1 = scale*trial_rng.normal(loc = 0, scale=1, size=W1.shape)
        S2 = scale*trial_rng.normal(loc = 0, scale=1, size=W2.shape)
        W1_p = W1 + S1
        W2_p = W2 + S2
        val_mcr = predict(X_val,y_val,W1_p,W2_p)['mcr']
        picked[i,:] = mcrs[idx], val_mcr
    return picked

