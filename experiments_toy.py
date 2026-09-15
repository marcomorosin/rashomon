from functions import *

def sample_losses(X_train, y_train, W1, W2, scale, n_trials):
    
    random_mcrs = np.zeros(n_trials)
    prior_mcrs = np.zeros(n_trials)
    random_mses = np.zeros(n_trials)
    prior_mses = np.zeros(n_trials)

    d = X_train.shape[1]
    for t in range(n_trials):
        trial_rng = np.random.default_rng(t)
        
        S1 = scale*trial_rng.normal(loc = 0, scale=1, size=W1.shape) #m,d
        #S2 = scale*trial_rng.normal(loc = 0, scale=1, size=W2.shape) #n_classes, m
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
    
    top_idx = np.argsort(-mcrs)[:n_subset]
    picked_idx = rng.choice(top_idx, size=n_picked, replace=False)
    
    for i,idx in enumerate(picked_idx):
        trial_rng = np.random.default_rng(idx)
        S1 = scale*trial_rng.normal(loc = 0, scale=1, size=W1.shape)
        S2 = scale*trial_rng.normal(loc = 0, scale=1, size=W2.shape)
        W1_p = W1 + S1
        W2_p = W2 + S2
        val_mcr = mcruracy(X_val,y_val,W1_p,W2_p)
        picked[i,:] = mcrs[idx], val_mcr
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