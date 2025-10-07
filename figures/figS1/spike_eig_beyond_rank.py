#%%
import numpy as np
from math import comb
from scipy.optimize import least_squares
import sys
import matplotlib.pyplot as plt
sys.path.append('../../src/')
import eig_mom as em

def eig_mom_p(Y, k_moms=10, center=False):
    # simulations are run in the noiseless case so no need for split half product like in main paper.
    # Y is a matrix of shape (n_stim, n_neur) where each row is a stimulus and each column is a neuron
    n_stim, n_neur = Y.shape
    # this step sets mean to 0 while preserving covariance see section in paper: 'Extension to noisy data' 2nd paragraph 
    if center:
        if n_stim%2>0:
            Y = Y[:-1]
        Y = (Y[::2] - Y[1::2]) * (1/np.sqrt(2))
    A = Y @ Y.T
    # plugged into the eigenmoment estimator it gives an unbiased estimate of the eigenmoments
    k_eig_mom_ests = em.p_moms(A, k_moms, n_neur)
    return k_eig_mom_ests

# generate spiked eigenvlalue distribution
def generate_spiked_covariance_matrix(n, b2, x_0):
    # generate a random covariance matrix
    A = np.random.randn(n, n)
    cov_matrix = np.dot(A, A.T)

    # force eigenvalues to be b1 and b2 based on x_0
    eigvals, eigvecs = np.linalg.eigh(cov_matrix)
    eigvals[:x_0] = 1
    eigvals[x_0:] = b2
    # reconstruct the covariance matrix with the new eigenvalues
    spiked_cov_matrix = np.dot(eigvecs, np.dot(np.diag(eigvals), eigvecs.T))
    
    return spiked_cov_matrix

# cost function for spiked eigenvalue model
def spiked_eigenvalue_function(x, break_point, ind):
    b2 = x
    lam = np.zeros(len(ind))
    lam[:break_point] = 1
    lam[break_point:] = b2
    return lam

def spiked_eigenvalue_cost(x, est_eig_mom, break_point, ind, W=None):
    lam = np.zeros(len(ind))
    b2 = x
    lam[:break_point] = 1
    lam[break_point:] = b2
    
    fit_eig_moms = np.array([np.mean(lam**(p+1)) for p in range(len(est_eig_mom))])
    
    r = W @ (fit_eig_moms - est_eig_mom) / len(est_eig_mom)
    return r

np.random.seed(42)
k_moms = 5  # set the number of moments to estimate
n_sims = 100  # number of simulations to run
n_stimuli = 200   # number of stimuli to generate for each simulation
n_neuron =  400  # number of neurons
x_0 = int(n_neuron / 2)

# create figure with 2x2 subplots
fig, axs = plt.subplots(2, 2, figsize=(8, 6), dpi=400)
#fig.suptitle('Comparison of Eigenvalue Estimation Methods', fontsize=16)

# define a common y-limit range for all plots
y_lim_range = (-0.1, 2)

# parameters for two conditions
conditions = [
    {'b1': 1.0, 'b2': 1.0, 'title': r'$\lambda_{1:400} = 1$'},
    {'b1': 1.0, 'b2': 0.5, 'title': r'$\lambda_{1:200} = 1, \lambda_{200:400} = 0.5$'}
]

# define labels for subplots
subplot_labels = ['A', 'B', 'C', 'D']

for row, cond in enumerate(conditions):
    b1, b2 = cond['b1'], cond['b2']
    
    # generate spiked covariance matrix
    spiked_cov_matrix = generate_spiked_covariance_matrix(n_neuron, b2, x_0)
    eigvals = np.linalg.eigvalsh(spiked_cov_matrix)[::-1]  # sort in descending order
    
    # draw samples
    X = np.random.multivariate_normal(np.zeros(n_neuron), spiked_cov_matrix, (n_sims, n_stimuli)).T
    
    # estimate eigenmoments
    est_eig_moms = np.array([eig_mom_p(X[:,:,i].T, k_moms=k_moms, center=False) for i in range(n_sims)])
    cov_est_eig_moms = np.cov(est_eig_moms, rowvar=False)
    W = np.linalg.inv(np.linalg.cholesky(cov_est_eig_moms)).T
    
    # fit spiked eigenvalue model
    estimates = []
    x0 = np.array([1,])
    bounds = ([0,], [np.inf, ])
    ind = np.arange(n_neuron)
    
    for sim_ind in range(n_sims):
        est_eig_mom = est_eig_moms[sim_ind]
        res = least_squares(spiked_eigenvalue_cost, x0, args=(est_eig_mom, x_0, ind, W), bounds=bounds)
        estimates.append(res.x)
    
    estimates = np.array(estimates)
    
    # plot 1: comparison of estimates
    axs[row, 0].plot(range(1, n_neuron + 1), eigvals, 'b-', label='True eigenvalues')
    
    # sample covariance estimate
    cov_X_i = np.cov(X[:, :, 0])
    eigvals_sample = np.linalg.eigvalsh(cov_X_i)[::-1]
    axs[row, 0].plot(range(1, n_neuron + 1), eigvals_sample, 'g-', alpha=0.5, label='Eigenvalues of sample covariance')
    
    # eigenmoment-based estimate
    estimated_eigvals = spiked_eigenvalue_function(estimates[0], x_0, ind)
    estimated_eigvals_sorted = np.sort(estimated_eigvals)[::-1]
    axs[row, 0].plot(range(1, n_neuron + 1), estimated_eigvals_sorted, 'r--', label='MEME estimate')
    
    if row == 0:
        #axs[row, 0].set_title(f'Estimation Comparison\n{cond["title"]}', fontsize=12)
        axs[row, 0].legend(fontsize=8)
    else:
       
        axs[row, 0].set_xlabel('Eigenvalue index', fontsize=10)
        axs[row, 0].set_ylabel('Eigenvalue', fontsize=10)
    
    axs[row, 0].set_title(cond["title"], fontsize=12)
    axs[row, 0].set_ylim(y_lim_range)  # use common y-limits
    #axs[row, 0].text(-0.1, 1.1, subplot_labels[row * 2], transform=axs[row, 0].transAxes, fontsize=12, fontweight='bold', va='top', ha='right')
    
    # plot 2: eigenmoments with error bars
    mean_est_eig_moms = np.mean(est_eig_moms, axis=0)
    std_est_eig_moms = np.std(est_eig_moms, axis=0)
    true_eig_moms = np.array([np.mean(eigvals**(p+1)) for p in range(k_moms)])
    
    axs[row, 1].errorbar(range(1, 1+len(mean_est_eig_moms)), mean_est_eig_moms, 
                        yerr=std_est_eig_moms, fmt='o', capsize=5, color='r', label='Estimated')
    axs[row, 1].plot(range(1, 1+len(true_eig_moms)), true_eig_moms, 'b-', label='True')
    
    if row == 0:
        axs[row, 1].set_title('Eigenmoments', fontsize=12)
        axs[row, 1].legend(fontsize=8)
    else:
        axs[row, 1].set_xlabel('Moment Index', fontsize=10)
        axs[row, 1].set_ylabel('Eigenmoment', fontsize=10)
    axs[row, 1].set_ylim(y_lim_range)  # use common y-limits
    axs[row, 1].set_xticks(range(1, k_moms + 1))  # ensure integer ticks
    #axs[row, 1].text(-0.1, 1.1, subplot_labels[row * 2 + 1], transform=axs[row, 1].transAxes, fontsize=12, fontweight='bold', va='top', ha='right')

plt.tight_layout()
plt.savefig('./fig_S1_AB.pdf', bbox_inches='tight', transparent=True)
#%%
k_moms = 5                # number of eigenmoments
n_sims = 1000               # number of simulations at each setting
b1_true = 1.0             # for the spiked model
b2_true = 0.5
# we'll define n_neurons_list in ascending order
n_neurons_list = [10, 50, 100, 500, 1000]

b2_means = []
b2_stds = []

for n_neuron in n_neurons_list:
    n_stimuli = n_neuron // 2  # ratio = 1/2
    
    # break point: half the eigenvalues are b1, half are b2
    x_0 = n_neuron // 2
    
    # generate a single spiked covariance matrix for reference
    # (alternatively, you could generate a new one for each sim, but let's keep it consistent.)
    spiked_cov_matrix = generate_spiked_covariance_matrix(n_neuron, b2_true, x_0)
    
    # collect estimates of b2
    spike2_estimates = []
    
    # we'll store the eigenmoments for each simulation to compute W
    all_est_eig_moms = []
    
    for sim_idx in range(n_sims):
        # generate X ~ N(0, spiked_cov_matrix) with shape (n_stimuli, n_neuron)
        X = np.random.multivariate_normal(
            mean=np.zeros(n_neuron),
            cov=spiked_cov_matrix,
            size=n_stimuli
        )
        # estimate the eigenmoments
        est_eig_mom = eig_mom_p(X, k_moms=k_moms, center=False)
        all_est_eig_moms.append(est_eig_mom)
    all_est_eig_moms = np.array(all_est_eig_moms)  # shape: (n_sims, k_moms)
    # compute the covariance of the eigenmoments across sims with only 5 simulations, might be near-singular, so be cautious.
    cov_est_eig_moms = np.cov(all_est_eig_moms, rowvar=False)
    try:
        W = np.linalg.inv(np.linalg.cholesky(cov_est_eig_moms)).T
    except np.linalg.LinAlgError:
        # if Cholesky fails, fall back to no weighting
        W = None
    # now fit spiked eigenvalue model for each sim
    for sim_idx in range(n_sims):
        est_eig_mom = all_est_eig_moms[sim_idx]
        x0 = np.array([1.0,])
        bounds = ([0,], [np.inf, ])
        res = least_squares(
            spiked_eigenvalue_cost, 
            x0, 
            args=(est_eig_mom, x_0, np.arange(n_neuron), W),
            bounds=bounds
        )
        b2_est = res.x
        spike2_estimates.append(b2_est)
    spike2_estimates = np.array(spike2_estimates)
    # store the mean & std of these b2 estimates
    b2_means.append(np.mean(spike2_estimates))
    b2_stds.append(np.std(spike2_estimates))
#%% plot estimate of 2nd spike eigenvalues (spike2) vs number of neurons (keeping ratio of stimuli to neurons at 0.5)
plt.figure(figsize=(4,3), dpi=400)
plt.errorbar(
    n_neurons_list, 
    b2_means, 
    yerr=b2_stds, 
    fmt='o--', 
    capsize=5, 
    color='red',
    label='Estimate avg $\pm$ SD'
)
# plot the true b2 as a reference
plt.axhline(b2_true, color='blue', linestyle='-', label=f'True ' + r'$\lambda_{n//2:n}$')

plt.xlabel('# neurons (n)')
plt.ylabel('2nd spike ' r'$(\lambda_{n//2:n}$)')
plt.title('# stimuli / # neurons=  0.5')
plt.legend(loc='best')
plt.tight_layout()
plt.semilogx()
plt.savefig('./fig_S1_C.pdf', bbox_inches='tight', transparent=True)

# %%
