#%%
from scipy.optimize import least_squares
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
import xarray as xr
import cvxpy as cp

def smooth_broken_power_law(x, alpha, beta, x_break, sigma, log_c=1):
    """
    Evaluate a smooth broken power-law function.
    """
    x = np.asarray(x)
    log_x = np.log(x)
    log_x_break = np.log(x_break)
    transition_up = 1 / (1 + np.exp(np.clip((log_x - log_x_break) / sigma, -100, 100)))
    transition_down = 1 / (1 + np.exp(np.clip((log_x_break - log_x) / sigma, -100, 100)))
    normalization_factor = x_break**(alpha - beta)
    y = np.exp(log_c) * ((x**alpha) * transition_up +
                         (normalization_factor * x**beta) * transition_down)
    return y
def smooth_broken_exponential(x, alpha, beta, x_break, log_c=1, return_components=False):
    """
    Evaluate a smooth broken exponential function.
    """
    eps = 1e-20
    sigma = eps  # approximate broken exponential
    x = np.asarray(x)
    log_x = np.log(x)
    log_x_break = np.log(x_break)
    transition_up = 1 / (1 + np.exp(np.clip((log_x - log_x_break) / sigma, -100, 100)))
    transition_down = 1 / (1 + np.exp(np.clip((log_x_break - log_x) / sigma, -100, 100)))
    transition_up[transition_up < eps] = 0.
    transition_down[transition_down < eps] = 0.
    transition_up[transition_up > (1 - eps)] = 1.
    transition_down[transition_down > (1 - eps)] = 1.
    normalization_factor = np.exp((alpha - beta) * x_break)
    y_left = np.exp(alpha * x)
    y_right = normalization_factor * np.exp(beta * x)
    y = np.exp(log_c) * (y_left * transition_up + y_right * transition_down)
    if return_components:
        return y, y_left, y_right, transition_up, transition_down
    return y
def calculate_eigenmoments(lam, num_moments):
    """
    Calculate eigenmoments from a given eigenvalue distribution.
    """
    return np.array([np.mean(lam**(p + 1)) for p in range(num_moments)])
def compute_cost(lam, est_eig_mom, W):
    """
    Compute the cost (residual vector) as:
    
        r = W @ (fit_eig_moms - est_eig_mom) / len(est_eig_mom)
    
    where fit_eig_moms are computed from lam.
    
    Parameters
    ----------
    lam : array-like
        Predicted eigenvalues.
    est_eig_mom : array-like
        Estimated eigenmoments.
    W : ndarray
        Weighting matrix.
    
    Returns
    -------
    r : ndarray
        Residual vector.
    """
    M = len(est_eig_mom)
    fit_eig_moms = calculate_eigenmoments(lam, M)
    r = W @ (fit_eig_moms - est_eig_mom) / M
    return r
def estimate_spectrum_with_moments(est_eig_mom, n_neur, W, t=10000):
    """
    Estimate the eigenvalue spectrum from the given moments using a convex program.
    see Kong and Valiant (2016) for details on the method.
    """
    x_vals = np.linspace(0, 1, t) #fine grid for the eigenvalues
    k = len(est_eig_mom) # number of moments
    V = np.array([[x**j for j in range(1, k + 1)] for x in x_vals])#matrix to calculate moments of putative eigenvalues
    p = cp.Variable(t, nonneg=True) # eigenvalue 'distribution' e.g. proportion of eigenvalues at each point in x_vals
    objective = cp.Minimize(cp.norm(W @ (V.T @ p - est_eig_mom), 1)) #find p to  minimize the difference between the estimated moments and the moments of the putative eigenvalues
    constraints = [cp.sum(p) == 1]# # ensure that the sum of the distribution is 1
    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.ECOS, verbose=False)
    if p.value is None:
        raise ValueError("Optimization did not converge.")
    p_opt = p.value
    cdf = np.cumsum(p_opt)
    estimated_spectrum = np.array([x_vals[np.searchsorted(cdf, (i + 1) / (n_neur + 1))]
                                   for i in range(n_neur)][::-1])#invert CDF to get the eigenvalues in descending order
    return estimated_spectrum

#%% load data
data_dir = '../../data/stringer_2019/'
orig_data_dir = os.path.join(data_dir, 'orig_stringer2019_data/')
resp_data_dir = os.path.join(data_dir, 'processed_data/neural_responses/')
raw_data_dir = os.path.join(data_dir, 'orig_stringer2019_data/')


fig3_dir = os.path.join('..', '..', 'figures', 'fig3')
sim_dir = 'meme_vs_cvpca_pl_est_match_str_sim/'
if not os.path.exists(sim_dir):
    os.makedirs(sim_dir)
        # ------------------------------
k_moms = 7
k = 50 # number of eigenvalues to estimate

n_bs = 5  # number of simulations per recording
fit_df = pd.read_csv(os.path.join(fig3_dir, 'str_pt_estimates.csv'))
mom_dist = xr.open_dataarray(os.path.join(fig3_dir, 'mom_dist.nc'))
mom_est = xr.open_dataarray(os.path.join(fig3_dir, 'mom_est.nc'))

np.random.seed(42)  # for reproducibility
#%%
# Data Loading & Preprocessing
rec = 2
nm = mom_est.coords['recording'][rec].values.item()
ds = xr.open_dataset(os.path.join(resp_data_dir, nm + '.nc'))
resp = ds['resp']
n_rep, n_stim, n_neur = resp.shape
ind = np.arange(1, n_neur + 1)

est_eig_mom = mom_est[rec].values[:k_moms]
# get whitening matrix from bootstrap estimates
bs_est_eig = mom_dist[rec].values[:, :k_moms]
bC = np.cov(bs_est_eig.T)
u, s, vh = np.linalg.svd(bC)
W = np.real(u @ np.diag(s ** (-0.5)) @ vh)

#fit different models to the estimated eigenmoments
# --- Exponential Model Fit ---
x0_exp = [1, -0.000001]
bounds_exp = ([-np.inf, -np.inf], [np.inf, 0])
kwargs_exp = {'est_eig_mom': est_eig_mom, 'ind': ind, 'W': W}
res_exp = least_squares(
    lambda x: compute_cost(np.exp(x[0]) * np.exp(x[1] * ind), est_eig_mom, W),
    x0_exp, bounds=bounds_exp, max_nfev=1000, method='dogbox',
    x_scale='jac', jac='3-point', ftol=None, gtol=None)
fit_lam_exp = np.exp(res_exp.x[0]) * np.exp(res_exp.x[1] * ind)

# --- Smooth Broken Power Law Fit ---
alpha_sbpl, beta_sbpl, x_break_sbpl, sigma_sbpl, log_c_sbpl = -0.5, -1., 10., 0.5, -0.5
x0_sbpl = [alpha_sbpl, beta_sbpl, x_break_sbpl, sigma_sbpl, log_c_sbpl]
bounds_sbpl = ([-np.inf, -np.inf, 2, 0.01, -np.inf],
                [0, 0, n_neur, 100, np.inf])
kwargs_sbpl = {'est_eig_mom': est_eig_mom, 'ind': ind, 'W': W}
res_sbpl = least_squares(
    lambda x: compute_cost(smooth_broken_power_law(ind, x[0], x[1], x[2], x[3], x[4]),
                            est_eig_mom, W),
    x0_sbpl, bounds=bounds_sbpl, max_nfev=500, method='dogbox',
    x_scale='jac', jac='3-point', ftol=None, gtol=None)
fit_lam_sbpl = smooth_broken_power_law(ind, res_sbpl.x[0], res_sbpl.x[1],
                                        res_sbpl.x[2], res_sbpl.x[3], res_sbpl.x[4])


# --- KV Spectrum Estimation ---
kv_est = estimate_spectrum_with_moments(est_eig_mom, n_neur, W)

#calculate costs for each model
cost_exp     = np.sum(compute_cost(fit_lam_exp, est_eig_mom, W)**2)
cost_sbpl    = np.sum(compute_cost(fit_lam_sbpl, est_eig_mom, W)**2)
cost_kv      = np.sum(compute_cost(kv_est,      est_eig_mom, W)**2)

# --- Load Broken Power Law Parameters from CSV & Compute Its Cost ---
bpl_params = fit_df.iloc[rec][['pl_b1_raw_alpha1', 'pl_b1_raw_alpha2',
                                'pl_b1_raw_b1', 'pl_b1_raw_log_c1']]
alpha_1, alpha_2, x_break_csv, log_c_csv = bpl_params
x_bpl = np.array([-alpha_1, -alpha_2, x_break_csv, 0.0001, log_c_csv])
lam_bpl = smooth_broken_power_law(ind, -alpha_1, -alpha_2, x_break_csv, 0.0001, log_c_csv)
cost_bpl = np.sum(compute_cost(lam_bpl, est_eig_mom, W)**2)

#%%
# fig S4
fig, axes = plt.subplots(1, 2, figsize=(10, 3), dpi=400)
ax1, ax2 = axes
# Subplot 1: Fit Models to Eigenvalues (including KV spectrum)
ax1.plot(ind, lam_bpl,
            label=rf'Broken Power Law (CSV): $\alpha_1={-alpha_1:.2f}$, $\alpha_2={-alpha_2:.2f}$, '
                rf'$x_{{break}}={x_break_csv:.2f}$, $\log(c)={log_c_csv:.2f}$',
            color='red')
ax1.plot(ind, fit_lam_sbpl,
            label=rf'Smooth Broken Power Law: $\alpha_1={res_sbpl.x[0]:.2f}$, $\alpha_2={res_sbpl.x[1]:.2f}$, '
                rf'$x_{{break}}={res_sbpl.x[2]:.2f}$, $\sigma={res_sbpl.x[3]:.2f}$, '
                rf'$\log(c)={res_sbpl.x[4]:.2f}$',
            color='blue')
ax1.plot(ind, fit_lam_exp,
            label=rf'Exponential: $\log(c)={res_exp.x[0]:.2f}$, $\alpha={res_exp.x[1]:.2f}$',
            color='orange')
ax1.plot(ind, kv_est, label='KV-est', color='green')

ax1.set_xlabel('Eigenvalue index')
ax1.set_ylabel('Eigenvalue')
ax1.set_title('Model fits to eigenvalues')
ax1.set_ylim(5e-5, 1)
ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_xticks([1, 10, 100, 1000, 10000])
ax1.text(0.01, 0.01, nm, transform=ax1.transAxes, fontsize=4,
            verticalalignment='bottom', horizontalalignment='left')
ax1.grid()
# Subplot 2: Moments Comparison
eig_order_inds = range(1, k_moms + 1)
ax2.plot(eig_order_inds,
            [np.mean(smooth_broken_power_law(ind, -alpha_1, -alpha_2, x_break_csv, 0.0001, log_c_csv)**(p + 1))
            for p in range(k_moms)],
            'x', label='Broken Power Law Moments', color='red')
ax2.plot(eig_order_inds,
            [np.mean(fit_lam_sbpl**(p + 1)) for p in range(k_moms)],
            '+', label='Smooth Broken Power Law Moments', color='blue')
ax2.plot(eig_order_inds,
            [np.mean(fit_lam_exp**(p + 1)) for p in range(k_moms)],
            'x', label='Exponential Moments', color='orange')
ax2.plot(eig_order_inds,
            [np.mean(kv_est**(p + 1)) for p in range(k_moms)],
            '*', label='KV-est Moments', color='green')

ax2.errorbar(eig_order_inds, est_eig_mom, yerr=np.sqrt(np.diag(bC)) * 2,
                label='Estimated Moments', color='k', markerfacecolor='none', alpha=0.5)
ax2.set_xticks(list(eig_order_inds))
ax2.set_xlabel('Moment Order')
ax2.set_ylabel('Eigenmoment')
ax2.legend(loc=(1.1,0))
ax2.set_title('Model vs. estimated moments')
ax2.set_yscale('log')
ax2.set_ylim(1e-7, 1)
ax2.grid()
plt.tight_layout()
plt.savefig('./figS4_eigspec_models_vs_est_moments.pdf', dpi=300)
#%%Fig S3: power-law fits to average kv_est
# kv spectrum estimation using moments for all recordings
k_moms = 7 
kv_est_all = []
for rec in range(len(mom_est.coords['recording'])):
    nm = mom_est.coords['recording'][rec].values.item()
    ds = xr.open_dataset(os.path.join(resp_data_dir, nm + '.nc'))
    resp = ds['resp']
    n_rep, n_stim, n_neur = resp.shape
    est_eig_mom = mom_est[rec].values[:k_moms]
    bs_est_eig = mom_dist[rec].values[:, :k_moms]
    bC = np.cov(bs_est_eig.T)
    u, s, vh = np.linalg.svd(bC)
    W = np.real(u @ np.diag(s ** (-0.5)) @ vh)
    kv_est = estimate_spectrum_with_moments(est_eig_mom, n_neur, W)
    kv_est_all.append(kv_est)

min_len = min(len(kv) for kv in kv_est_all)
# Truncate each spectrum to the minimum length
kv_est_truncated = [kv[:min_len] for kv in kv_est_all]
# Normalize each truncated spectrum so its sum equals 1
kv_est_normalized = np.array([kv / np.sum(kv) for kv in kv_est_truncated])
# Compute average and standard deviation across recordings
average_kv_est = np.nanmean(kv_est_normalized, axis=0)
std_kv_est = np.nanstd(kv_est_normalized, axis=0)
x_indices = np.arange(1, min_len + 1)
# Fit a log-log power-law to the points between 1 and 10 of the average
alpha_1, intercept1 = np.polyfit(np.log10(x_indices[0:10]), np.log10(average_kv_est[0:10]), 1)
# Fit a log-log power-law to the points between 10 and 1000 of the average
alpha_2, intercept2 = np.polyfit(np.log10(x_indices[10:10000]), np.log10(average_kv_est[10:10000]), 1)
# Report the power-law fits
print(f"Power-law fit between 1 and 10: $\\alpha_1={alpha_1:.2f}$")
print(f"Power-law fit between 10 and 10,000: $\alpha_2={alpha_2:.2f}$")
# Plot the fitted lines on top of the average
plt.figure(figsize=(4, 4), dpi=400)
plt.loglog(x_indices, average_kv_est, label='Average non-parametric estimate ± SD')
for i, kv in enumerate(kv_est_normalized):
    if i == len(kv_est_normalized) - 1:
        plt.loglog(x_indices, kv, color='grey', alpha=0.9, linewidth=0.5, label='Individual Recordings')
    else:
        plt.loglog(x_indices, kv, color='grey', alpha=0.9, linewidth=0.5)
plt.fill_between(x_indices, average_kv_est - std_kv_est,
                 average_kv_est + std_kv_est, color='blue', alpha=0.3)
# Plot the fitted power-law lines
plt.loglog(x_indices[0:10], 10**(intercept1 + alpha_1 * np.log10(x_indices[0:10])), 
           label=rf'Power-law Fit 1-10: $\alpha_1={alpha_1:.2f}$', linestyle='dashed', color='green')
plt.loglog(x_indices[10:10000], 10**(intercept2 + alpha_2 * np.log10(x_indices[10:10000])), 
           label=rf'Power-law Fit 10-10,000: $\alpha_2={alpha_2:.2f}$', linestyle='dashed', color='purple')
plt.xlim(0.5e0, 2e4)
plt.ylim(0.5e-5, 2e-1)
plt.xlabel('Eigenvalue index')
plt.ylabel('Eigenvalue')
plt.title('Non-parametric eigenspectrum estimate\nwith power-law fits')
plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
plt.grid(True)
plt.gca().set_aspect('equal', adjustable='box')
plt.xticks([1, 10, 100, 1000, 10000], ['1', '10', '100', '1,000', '10,000'], )
plt.tight_layout()
plt.savefig('./figS3_non_parametric_eigenspectrum.pdf', dpi=300, bbox_inches='tight')
#%% fig S5: cumulative fraction variance explained by eigenvalues for broken power law and power law
sig_eigs_bpl = []
for rec in range(len(fit_df)):
    nm = fit_df.iloc[rec]['recording']
    ds = xr.open_dataset(os.path.join(resp_data_dir, nm + '.nc'))
    resp = ds['resp']
    n_rep, n_stim, n_neur = resp.shape
    # --- Load Broken Power Law Parameters from CSV & Compute Its Cost ---
    bpl_params = fit_df.iloc[rec][['pl_b1_raw_alpha1', 'pl_b1_raw_alpha2',
                                    'pl_b1_raw_b1', 'pl_b1_raw_log_c1']]
    alpha_1, alpha_2, x_break_csv, log_c_csv = bpl_params
    x_bpl = np.array([-alpha_1, -alpha_2, x_break_csv, 0.0001, log_c_csv])
    ind = np.arange(1, 1 + n_neur).astype(int)
    lam_bpl = smooth_broken_power_law(ind, -alpha_1, -alpha_2, x_break_csv, 0.0001, log_c_csv)
    sig_eigs_bpl.append(lam_bpl)

# plot the cumulative distributions for each recording
plt.figure(figsize=(4,3), dpi=400)
frac_var = 0.75
ind_frac_vars_bpl = []
ind_frac_vars_pl = []
for i, eig_spec in enumerate(sig_eigs_bpl):
    ind = np.arange(1, len(eig_spec)+1)
    eig_spec = eig_spec/eig_spec.sum()
    plt.plot(ind, eig_spec.cumsum(), label='Fit broken power laws', c='r',)
    ind_frac_var = ind[eig_spec.cumsum() < frac_var][-1]
    ind_frac_vars_bpl.append(ind_frac_var)
    plt.grid()
    plt.semilogx()
    
    eig_spec = ind**-1.
    eig_spec = eig_spec/eig_spec.sum()
    #plot a vertical line where the variance explained is 0.8
    ind_frac_var_pl = ind[eig_spec.cumsum() < frac_var][-1]
    ind_frac_vars_pl.append(ind_frac_var_pl)
    if i ==0:    
        #plot for example visualizations without too much crowding.
        
        ind = np.arange(1, 10000)
        eig_spec = ind**-1.
        eig_spec = eig_spec/eig_spec.sum()
        plt.plot(ind, eig_spec.cumsum(), label='Power law slope=1', c='k',)
        plt.legend()

    plt.xlabel('Eigenvalue index')
    plt.ylabel('Cumulative fraction variance \n explained')
plt.yticks([0, 0.25, 0.5, 0.75, 1], [0, 0.25, 0.5, 0.75, 1], )
plt.xticks([1, 10, 100, 1000, 10000], ['1', '10', '100', '1,000', '10,000'], )
plt.savefig('./figS5_cdf_bpl_v_pl.pdf',
                                bbox_inches='tight', transparent=True)
# %%
# %%
plt.plot(ind_frac_vars_bpl, 'o')
plt.plot(ind_frac_vars_pl, 'o')
plt.ylabel('i where cumulative frac var = 0.8')
plt.xlabel('Recording')

plt.ylim(0, None)
#get the average ratio of ind_frac_var_pl to ind_frac_var
print('Average ratio of PL to BPL:', np.round((np.array(ind_frac_vars_bpl)/np.array(ind_frac_var_pl)).mean(), 2))
# %%
#average number for bpl
print('Average number of eigenvectors for BPL:', np.round(np.array(ind_frac_vars_bpl).mean(), 2))
print('Average number of eigenvectors for PL:', np.round(np.array(ind_frac_vars_pl).mean(), 2))
# %%

