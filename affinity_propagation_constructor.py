import numpy as np

class AffinityPropagationFromScratch:
    def __init__(self, damping=0.5, max_iter=200, convergence_iter=15, preference=None, verbose=True):
        self.damping = damping
        self.max_iter = max_iter
        self.convergence_iter = convergence_iter
        self.preference = preference
        self.verbose = verbose                
        self.cluster_centers_indices_ = None
        self.labels_ = None
        self.n_iter_ = 0

    def _similarity_matrix(self, X):
        n = X.shape[0]
        S = np.zeros((n, n))
        for i in range(n):
            for k in range(n):
                if i != k:
                    S[i, k] = -np.sum((X[i] - X[k])**2)
        if self.preference is None:
            self.preference = np.median(S)
        np.fill_diagonal(S, self.preference)
        return S
    
    def _update_responsibilities(self, S, A, R):
        n = S.shape[0]
        new_R = np.zeros_like(R)
        for i in range(n):
            for k in range(n):
                temp = A[i] + S[i]
                temp[k] = -np.inf  
                max_val = np.max(temp)
                new_R[i, k] = S[i, k] - max_val        
        R = self.damping * R + (1 - self.damping) * new_R
        return R    
    def _update_availabilities(self, R, A):
        n = R.shape[0]
        new_A = np.zeros_like(A)
        for k in range(n):
            Rp = np.maximum(0, R[:, k])
            Rp[k] = R[k, k]
            for i in range(n):
                if i == k:
                    new_A[k, k] = np.sum(Rp) - Rp[k]
                else:
                    new_A[i, k] = min(0, R[k, k] + np.sum(Rp) - Rp[i] - Rp[k])        
        A = self.damping * A + (1 - self.damping) * new_A
        return A
    
    def fit(self, X):
        X = np.array(X)
        n = X.shape[0]
        S = self._similarity_matrix(X)
        A = np.zeros((n, n))
        R = np.zeros((n, n))
        e = np.zeros((self.convergence_iter, n), dtype=int)        
        for it in range(self.max_iter):
            R = self._update_responsibilities(S, A, R)
            A = self._update_availabilities(R, A)
            E = (A + R) > 0
            e[it % self.convergence_iter] = np.diag(E)            
            if it >= self.convergence_iter:
                if np.all(e.sum(axis=0) == 0) or np.all(e.sum(axis=0) == self.convergence_iter):
                    if self.verbose:
                        print(f"Converged at iteration {it}")
                    break                
        exemplars = np.where(np.diag(A + R) > 0)[0]
        self.cluster_centers_indices_ = exemplars        
        if len(exemplars) == 0:
            self.labels_ = np.zeros(n, dtype=int)
        else:
            self.labels_ = np.argmax(S[:, exemplars], axis=1)
        
        self.n_iter_ = it + 1
        if self.verbose:
            print("Exemplars:", exemplars)
            print("Labels:", self.labels_)
        return self

    def predict(self, X_new):
        if self.cluster_centers_indices_ is None:
            raise ValueError("Model not fitted.")
        exemplars = self.cluster_centers_indices_
        centers = X[exemplars]
        labels = []
        for x in X_new:
            sims = [-np.sum((x - c)**2) for c in centers]
            labels.append(np.argmax(sims))
        return np.array(labels)
