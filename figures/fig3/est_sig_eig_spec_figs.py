#%%
import xarray as xr
import pandas as pd
import os
import numpy as np
import sys
import matplotlib.pyplot as plt
from matplotlib import rc
rc('font',**{'family':'sans-serif','sans-serif':['Helvetica']})
from scipy.stats import chi2


from tqdm import tqdm
from scipy.stats import multivariate_normal as mn
sys.path.append('../../src/')
import eig_mom as em

data_dir = '../../data/stringer_2019/'
resp_data_dir =  data_dir + 'processed_data/neural_responses/'
ci_dir = './bpl2_sims/'

#get names of all csv files in ci_dir
#these are parameteric bootstrap simulation for CI to be used for point wise estimates
ci_files = os.listdir(ci_dir)
ci_files = [f for f in ci_files if  '.csv' in f]
#these are the actual point estimates of the parameters
fit_df = pd.read_csv('str_pt_estimates.csv', index_col='recording', usecols=lambda col: col != 'Unnamed: 0')
#%%
#read csv in ci_file
n_recs = len(fit_df)
ci_dfs = []
for rec in range(n_recs):
    fn_nm = fit_df.index[rec] # file name
    ci_file = [f for f in ci_files if fn_nm in f][0] #get the ci_file for this recording
    ci_df = pd.read_csv(ci_dir + ci_file, usecols=lambda col: col != 'Unnamed: 0')
    ci_dfs.append(ci_df)
# combine and set multiindex with names 'recording' and 'bootstrap'
ci_df = pd.concat(ci_dfs, keys=fit_df.index, names=['recording', 'bootstrap'])
#%%
#get raw data file with nm and get the number of n_neur
nm = 'raw_natimg2800_M170717_MP034_2017-09-11' #example recording name
resp_data_file = [f for f in os.listdir(resp_data_dir) if nm in f and '.nc' in f][0]
raw_data = xr.open_dataset(resp_data_dir + resp_data_file)['resp']
n_neur = raw_data.coords['unit'].shape[0]

scale = 1.5 # did this by hand for visualization so cvPCA and MEME eigenmoments are on same scale
n_neur = raw_data.coords['unit'].shape[0]
# powerlaw from cvPCA
params = fit_df.loc[nm, ['fit_cvpca_w_log_c1', 'fit_cvpca_w_alpha1', ]]
A = list(params[['fit_cvpca_w_alpha1',]])
B = []
log_c1 = params['fit_cvpca_w_log_c1']
ind = np.arange(1, 1 + n_neur).astype(int)
cvpca_pl = np.exp(em.get_bpl_func_all(A, log_c1, B, ind))

# power law from MEME
params = fit_df.loc[nm, ['pl_b0_raw_log_c1', 'pl_b0_raw_alpha1', ]]
A = list(params[['pl_b0_raw_alpha1',]])
B = []
log_c1 = params['pl_b0_raw_log_c1']
ind = np.arange(1, 1 + n_neur).astype(int)
meme_pl = np.exp(em.get_bpl_func_all(A, log_c1, B, ind))

# broken power law from MEME
params = fit_df.loc[nm, ['pl_b1_raw_log_c1', 'pl_b1_raw_alpha1', 'pl_b1_raw_b1', 'pl_b1_raw_alpha2']]
A = list(params[['pl_b1_raw_alpha1', 'pl_b1_raw_alpha2']])
B = [int(params['pl_b1_raw_b1']),]
log_c1 = params['pl_b1_raw_log_c1']
ind = np.arange(1, 1 + n_neur).astype(int)
meme_bpl = np.exp(em.get_bpl_func_all(A, log_c1, B, ind))
# scale the eigenmoments put in one list
sig_eigs = [cvpca_pl*scale**2, meme_pl*scale**2, meme_bpl*scale**2]

#load eigenmoments
mom_dist = xr.open_dataarray('./mom_dist.nc')
mom_est = xr.open_dataarray('./mom_est.nc')

k_moms = 10
eig_mom = mom_est.loc[nm][:k_moms]
eig_mom_bs = mom_dist.loc[nm][..., :k_moms]
eig_ind = np.arange(1, k_moms+1)

eig_mom = em.rescale_eig_mom(eig_mom, scale**(-1))
eig_mom_bs_resc = np.array([em.rescale_eig_mom(eig_mom_bs[i], scale**(-1)) for i in range(eig_mom_bs.shape[0])])

#% FIG 3E-H
eig_nms = ['cvPCA power law', 'MEME power law', 'MEME broken power law']
#plot sig_eigs next to each other
for legends in [False]:
    plt.figure(figsize=(8,2.6))
    plt.subplot(141)
    plt.title('Example recording\nfit eigenspectra')
    colors = ['blue', 'pink', 'red']
    alphas = [1, 1., 1]
    for i, eig_spec in enumerate(sig_eigs):
        ind = np.arange(1, len(eig_spec)+1)
        plt.loglog(ind, eig_spec, label=eig_nms[i], color=colors[i], alpha=alphas[i])
        #plt.loglog(ind, eig_spec, label=eig_nms[i], color=colors[i])
    if legends:
        plt.legend(loc=(0,2), framealpha=1)
    plt.ylabel(r'$\lambda_i$')
    plt.xlabel(r'i (rank)')
    plt.axis('square')

    plt.xticks([10**float(i) for i in range(-1, 6, 2)])
    plt.yticks([10**float(i) for i in range(-4, 2, 2)])
    plt.xlim(1e-1, 1e5)
    plt.ylim(1e-5, 10)
    plt.grid()
    #small annotation in bottom left of fn
    #plt.annotate(nm, xy=(0.01, 0.01), xycoords='axes fraction', fontsize=3)

    plt.subplot(142)
    #set face color to none
    plt.errorbar(eig_ind, eig_mom, yerr=eig_mom_bs_resc.std(0)*1.94, c='grey', marker='none', mfc='none', zorder=10);
    plt.semilogy()
    if legends:
        plt.legend(['Unbiased estimate ' r'$\pm$' ' 95% CI'], loc=(1,1.5), framealpha=1)
    for i, eig_spec in enumerate(sig_eigs):
        fit_eig_mom = [(eig_spec**p).mean() for p in range(1, k_moms+1)]
        plt.plot(eig_ind, fit_eig_mom, c=colors[i], marker='.', alpha=alphas[i]);plt.semilogy()

    plt.ylabel('Eigenmoment')
    plt.xlabel('Eigenmoment power')
    plt.title('Model vs data \n eigenmoments')
    plt.ylim(1e-4, 1e-1)
    plt.xlim(0, 11)

    sig_eigs_bpl = []
    for i in range(len(fit_df)):
        nm = fit_df.index[i]
        raw_data = xr.open_dataset(resp_data_dir + nm + '.nc')['resp']
        n_neur = raw_data.coords['unit'].shape[0]

        params = fit_df.loc[nm].loc[['pl_b1_raw_log_c1', 'pl_b1_raw_alpha1', 'pl_b1_raw_b1', 'pl_b1_raw_alpha2']]
        A = list(params[['pl_b1_raw_alpha1', 'pl_b1_raw_alpha2']])
        B = [int(params['pl_b1_raw_b1']),]
        log_c1 = params['pl_b1_raw_log_c1']
        ind = np.arange(1, 1 + n_neur).astype(int)
        meme_bpl = np.exp(em.get_bpl_func_all(A, log_c1, B, ind))

        sig_eigs_bpl.append(meme_bpl*scale**2)
    plt.xticks(range(1, k_moms+1, 2))
    plt.subplot(143)
    for i, eig_spec in enumerate(sig_eigs_bpl):
        ind = np.arange(1, len(eig_spec)+1)
        eig_spec /= eig_spec.max() #normalize to max for easier comparison of slopes
        plt.loglog(ind, eig_spec, label=fit_df.index[i].split('raw_')[1], c='r', lw=0.25)
        #plt.loglog(ind, eig_spec, label=eig_nms[i], color=colors[i])

    plt.annotate(r'$\alpha_1$', xy=(3, 1), fontsize=12, xycoords='data')
    plt.annotate(r'$\alpha_2$', xy=(500, 0.01), fontsize=12, xycoords='data')
    #plt.legend(fontsize=4, loc=(0.5,0.6))
    plt.ylabel(r'$\lambda_i$')
    plt.xlabel(r'i (rank)')
    plt.axis('square')
    plt.xlim(1e-1, 1e5)
    plt.ylim(1e-5, 10)
    plt.xticks([10**float(i) for i in range(-1, 6, 2)])
    plt.yticks([10**float(i) for i in range(-4, 2, 2)])
    plt.title('Broken power law\nacross recordings')
    plt.grid()

    plt.subplot(144)
    plt.errorbar(fit_df['fit_cvpca_w_alpha1'], fit_df['pl_b1_raw_alpha2'], 
                yerr=ci_df['pl_b1_raw_alpha2'].groupby(level=0).std()*1.94, linestyle='none', marker='.', c='k',
                ecolor='k', elinewidth=0.5, capsize=0.5, markeredgewidth=0.5, markeredgecolor='w', zorder=10)

    ll = 0.9
    ul =1.3
    plt.axis('square')
    plt.ylim(ll,ul);plt.xlim(ll, ul)
    ticks = np.linspace(ll, ul, 5)
    ticks = [0.9, 1, 1.1, 1.2, 1.3]
    plt.yticks(ticks)
    plt.xticks(ticks)
    plt.plot([ll,ul], [ll,ul], c='k')
    plt.grid()
    plt.xlabel('cvPCA ' r'$\alpha$')
    plt.ylabel('MEME ' r'$\alpha_2$')
    plt.title('Comparison of\ntail slope')
    plt.tight_layout()

    plt.savefig('./fit_str_data_legend=' + str(legends) + '.pdf', 
                                    bbox_inches='tight', transparent=True)



# %%
