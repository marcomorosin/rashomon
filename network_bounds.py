import numpy as np
from scipy.stats import chi2
from mpmath import jtheta
import matplotlib.pyplot as plt
from scipy.special import gamma, gammaln #gamma function
import mpmath as mp


def compute_H_infty(X):
    # n is the number of samples, X is the matrix of data with size (n,d)
    n = X.shape[0]
    H_infty_matrix = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            dot_product = np.dot(X[i,:],X[j,:])
            if dot_product<-1:
                dot_product=-1
            if dot_product>1:
                dot_product=1
            H_infty_matrix[i,j] = dot_product*(np.pi-np.arccos(dot_product))/(2*np.pi)
        # here needed to add rounding to the dot product, since arccos is not defined for >1
    return H_infty_matrix


def compute_epsilon(X,y,lam=1e-06):
    H_infty_matrix = compute_H_infty(X)
    H_infty_inverse = np.linalg.inv(H_infty_matrix + lam * np.eye(X.shape[0]))
    return np.sqrt(np.matmul(y,np.matmul(H_infty_inverse,y)))




def bound_orange(d,m,gam,eps,kappa,delta):
    q = np.exp(-9 * eps**2 / kappa**2)

    exp_constant = np.exp(-(eps+gam/2)**2 / kappa**2)   
    k_term = kappa*2**(3/2)
    
    vol_term = (1-3*delta/2)
    constant = ( vol_term * gam**(d*m) ) / ( (k_term)**(d*m) * gamma(d*m/2+1)) 
    result = constant * exp_constant * (1+jtheta(3,0,q))**(d*m)
    return result


def bound_blue(d,m,gam,eps,kappa,delta):
    q = np.exp(-9 * eps**2 / kappa**2)
    exp_constant = np.exp(-(eps+gam/2)**2 / kappa**2)   
    k_term = kappa*2**(3/2)

    R = kappa*np.sqrt(chi2.ppf(1-3*delta/2, d*m))    
    N = np.floor(R/(3*eps*np.sqrt(d*m)))
    tail = (2*q**((N+1)**2)) / (1-q**(2*N +3))

    constant = ( gam**(d*m) ) / ( (k_term)**(d*m) * gamma(d*m/2+1)) 
    result = constant * exp_constant * (jtheta(3,0,q)-tail)**(d*m)
    return result


def bound_orange(d, m, gam, eps, kappa, delta):
    dm = d * m

    # q = exp(-9 eps^2 / kappa^2)
    log_q = -9 * eps**2 / kappa**2
    q = np.exp(log_q)

    theta = float(jtheta(3, 0, q))

    log_result = (
        # log(1 - 3 delta / 2)
        np.log1p(-3 * delta / 2)

        # log(gam^(dm))
        + dm * np.log(gam)

        # -log((2^(3/2) kappa)^(dm))
        - dm * (1.5 * np.log(2) + np.log(kappa))

        # -log Gamma(dm/2 + 1)
        - gammaln(dm / 2 + 1)

        # exponential factor
        - (eps + gam / 2)**2 / kappa**2

        # log((1 + theta)^(dm))
        + dm * np.log1p(theta)
    )

    return np.exp(log_result)


def bound_blue(d, m, gam, eps, kappa, delta):
    dm = d * m

    R = kappa * np.sqrt(
        chi2.ppf(1 - 3 * delta / 2, dm)
    )

    N = np.floor(
        R / (3 * eps * np.sqrt(dm))
    )

    # q = exp(-9 eps^2 / kappa^2)
    log_q = -9 * eps**2 / kappa**2
    q = np.exp(log_q)

    theta = float(jtheta(3, 0, q))

    # tail = 2 q^((N+1)^2) / (1 - q^(2N+3))
    #
    # -expm1(x) computes 1 - exp(x) accurately when x is near zero.
    tail = (
        2 * np.exp((N + 1)**2 * log_q)
        / (-np.expm1((2 * N + 3) * log_q))
    )

    theta_minus_tail = theta - tail

    if theta_minus_tail <= 0:
        raise ValueError(
            "jtheta(3, 0, q) - tail must be positive "
            "to evaluate the logarithm."
        )

    log_result = (
        # log(gam^(dm))
        dm * np.log(gam)

        # -log((2^(3/2) kappa)^(dm))
        - dm * (1.5 * np.log(2) + np.log(kappa))

        # -log Gamma(dm/2 + 1)
        - gammaln(dm / 2 + 1)

        # exponential factor
        - (eps + gam / 2)**2 / kappa**2

        # log((theta - tail)^(dm))
        + dm * np.log(theta_minus_tail)
    )

    return np.exp(log_result)