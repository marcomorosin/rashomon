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



def bound_blue(d,m,gam,eps,kappa,delta):
    R = kappa*np.sqrt(chi2.ppf(1-3*delta/2, d*m))    
    N = np.floor(R/(3*eps*np.sqrt(d*m)))
    q = np.exp(-9 * eps**2 / kappa**2)
    tail = (2*q**((N+1)**2)) / (1-q**(2*N +3))

    exp_constant = np.exp(-(eps+gam)**2 / kappa**2)   
    vol_term = (1-3*delta/2)
    k_term = kappa*2**(3/2)
    constant = ( vol_term * gam**(d*m) ) / ( (k_term)**(d*m) * gamma(d*m/2+1)) 
    result = constant * exp_constant * (1+jtheta(3,0,q))**(d*m)
    return result



def bound_red(d,m,gam,eps,kappa,delta):
    R = kappa*np.sqrt(chi2.ppf(1-3*delta/2, d*m))    
    N = np.floor(R/(3*eps*np.sqrt(d*m)))
    q = np.exp(-9 * eps**2 / kappa**2)
    tail = (2*q**((N+1)**2)) / (1-q**(2*N +3))

    exp_constant = np.exp(-(eps+gam)**2 / kappa**2)   
    k_term = kappa*2**(3/2)
    constant = ( gam**(d*m) ) / ( (k_term)**(d*m) * gamma(d*m/2+1)) 
    result = constant * exp_constant * (jtheta(3,0,q)-tail)**(d*m)
    return result


def bound_wrong(d,m,gamma_number,epsilon,kappa, delta):
    repeated_value = epsilon**2/(2*kappa**2)
    jacobi_theta = mp.jtheta(3, 0, mp.exp(-9 * repeated_value))
    result = np.exp(
        np.log1p(-delta)
        + (d * m / 2) * np.log(gamma_number)
        - np.log(kappa)
        - gammaln(d * m / 2 + 1)
        - repeated_value
        + (d * m) * np.log1p(0.5 * float(jacobi_theta) + 1)
    )
    return result
