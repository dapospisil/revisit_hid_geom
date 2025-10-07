#%%
import xarray as xr
import pandas as pd
import numpy as np
import sys
import matplotlib.pyplot as plt
from scipy.stats import chi2
sys.path.append('../../src/')
import eig_mom as em

# Define data directories and load the estimates dataframe
data_dir = '../../data/stringer_2019/'
resp_data_dir = data_dir + 'processed_data/neural_responses/'
fig3_data_dir = '../fig3/'
fit_df = pd.read_csv(fig3_data_dir + 'str_pt_estimates.csv', index_col=1)
mom_dist = xr.open_dataarray(fig3_data_dir + 'mom_dist.nc')
mom_est = xr.open_dataarray(fig3_data_dir + 'mom_est.nc')

#%% Fig S2 SI for X^2 test
colors = ['blue', 'pink', 'red']
k_moms = 10 #10 is max number of moments to use
dof = [2, 2, 4] # degrees of freedom for cvPCA, MEME, and MEME with broken power law
stats = []
# Loop through each recording in the fit_df get parameters and perform the chi-squared test
for nm in fit_df.index:
    raw_data = xr.open_dataset(resp_data_dir + nm + '.nc')['resp']
    n_neur = raw_data.coords['unit'].shape[0]
    est_eig = mom_est.loc[nm][..., :k_moms].values
    bs_est_eig = mom_dist.loc[nm][..., :k_moms].values
    # covariance matrix estimated from bootstrap for whitening error.
    W = em.bs_eig_mom_cov_W(transform='raw', bs_est_eig=bs_est_eig, return_W=True)
    # cvPCA
    A = [fit_df.loc[nm, 'fit_cvpca_w_alpha1']]
    B = []
    log_c1 = fit_df.loc[nm, 'fit_cvpca_w_log_c1']
    ind = np.arange(1, n_neur + 1)
    cvpca_pl = np.exp(em.get_bpl_func_all(A, log_c1, B, ind))
    # MEME power law
    A = [fit_df.loc[nm, 'pl_b0_raw_alpha1']]
    log_c1 = fit_df.loc[nm, 'pl_b0_raw_log_c1']
    meme_pl = np.exp(em.get_bpl_func_all(A, log_c1, B, ind))
    # MEME with broken power law
    A = [fit_df.loc[nm, 'pl_b1_raw_alpha1'], fit_df.loc[nm, 'pl_b1_raw_alpha2']]
    B = [int(fit_df.loc[nm, 'pl_b1_raw_b1'])]
    log_c1 = [fit_df.loc[nm, 'pl_b1_raw_log_c1']]
    meme_bpl = np.exp(em.get_bpl_func_all(A, log_c1, B, ind))
    # perform chi-squared test
    pls = [cvpca_pl, meme_pl, meme_bpl]
    eig_mom = np.array([[np.mean(pl**(p+1)) for p in range(k_moms)] for pl in pls])
    chi2_stats = []
    for i, pl in enumerate(pls):
        a_eig_mom = eig_mom[i]
        chi2_stat = ((W @ (est_eig - a_eig_mom)[:, None])**2).sum()
        p_val = 1 - chi2.cdf(chi2_stat, k_moms - dof[i])
        chi2_stats.append([p_val, chi2_stat])
    stats.append(chi2_stats)
stats = np.array(stats)

#%% 
plt.figure(figsize=(2,2))
plt.plot(stats[:,0,1], label='cvPCA', color=colors[0], lw=1)
plt.plot(stats[:,1,1], label='MEME', color=colors[1], lw=1)
plt.plot(stats[:,2,1], label='MEME with broken power law', color=colors[2], lw=1)
plt.semilogy()
plt.xlabel('Recording')
plt.ylabel(r'$\chi^2$')
plt.ylim(0.1, 10 * stats.max())
for i in range(stats.shape[0]):
    for j in range(stats.shape[1]):
        if stats[i, j, 0] > 0.001:
            plt.scatter(i, stats[i, j, 1], marker='x', color='k', s=10, zorder=10)
        else:
            plt.scatter(i, stats[i, j, 1], marker='.', color='k', s=5, zorder=10)
plt.xticks(np.arange(0, stats.shape[0], 1))
labels = fit_df.index
labels = [l.split('_')[-2] + '_' + l.split('_')[-1] for l in labels]
plt.gca().set_xticklabels(labels, rotation=90, fontsize=6)
plt.yticks([1, 1e6, 1e12, 1e18])
plt.legend(handles=[plt.Line2D([0], [0], marker='.', color='k', lw=0, markersize=5, label=r'$p \leq 0.001$'),
                    plt.Line2D([0], [0], marker='x', color='k', lw=0, markersize=5, label=r'$p > 0.001$')],
           loc=(1.01, 0.), framealpha=1, title=r'$\chi^2$' + ' test')
plt.savefig('./chi_squared_eig_mom_fits.pdf', bbox_inches='tight', transparent=True)
