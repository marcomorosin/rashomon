## used logs in the lower bound calculation so that it doesn't go to 0 for very small values.

import numpy as np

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

from scipy.special import gamma, gammaln #gamma function

import mpmath as mp

def lemma8_lowerbound(d,m,gamma_number,epsilon,kappa, delta):
    repeated_value = epsilon**2/(2*kappa**2)
    jacobi_theta = mp.jtheta(3, 0, mp.exp(-9 * repeated_value))
    result = np.exp(
        np.log1p(-delta)
        + (d * m / 2) * np.log(gamma_number)
        - np.log(kappa)
        - gammaln(d * m / 2 + 1)
        - repeated_value
        + (d * m) * np.log1p(0.5 * float(jacobi_theta))
    )
    return result



def compute_bound(X,y):
    H_infty_matrix = compute_H_infty(X)
    #H_infty_inverse = np.linalg.pinv(H_infty_matrix)
    H_infty_inverse = np.linalg.inv(H_infty_matrix+1e-06*np.eye(X.shape[0]))
    print(H_infty_inverse)
    
    
    epsilon =  np.sqrt(np.matmul(y,np.matmul(H_infty_inverse,y)))
    print('epsilon: ', epsilon)
    
    
    #trying different values of lambda to see if matrix is unstable
    n = X.shape[0]
    for lam in [1e-6, 1e-5, 1e-4, 1e-3]:
        H_inv = np.linalg.inv(H_infty_matrix + lam * np.eye(n))
        eps = np.sqrt(np.matmul(y, np.matmul(H_inv, y)))
        print(f'lambda={lam:.0e}, epsilon={eps:.4f}')
    #epsilon does not change much
    
    
    length = 1000
    lower_bound = np.zeros((3,length))
    kappa_value = np.linspace(1, 10, length)
    
    dimension = X.shape[1] # for iris dataset the data come from 4 dimensional space
    delta=0.1
    m = 4 #width of the network
    for i in range(length):
      lower_bound[0,i]=lemma8_lowerbound(dimension,m,0.1,epsilon,kappa_value[i],delta)
      lower_bound[1,i]=lemma8_lowerbound(dimension,m,0.2,epsilon,kappa_value[i],delta)
      lower_bound[2,i]=lemma8_lowerbound(dimension,m,0.5,epsilon,kappa_value[i],delta)
    print(lower_bound)
    
