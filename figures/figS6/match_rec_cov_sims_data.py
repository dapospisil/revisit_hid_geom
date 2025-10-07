#%%
import xarray as xr
import pandas as pd
import os
import numpy as np
from tqdm import tqdm
from scipy.stats import multivariate_normal as mn
import sys
sys.path.append('../../src/')
import eig_mom as em
from scipy.sparse.linalg import svds

def stim_hat_eig(Y_r, k=10):
    # --- Method 1: "stim" ---
    sig_hat_stim = Y_r[0] @ Y_r[1].T
    sig_hat_stim = 0.5 * (sig_hat_stim + sig_hat_stim.T)
    u_stim = svds(sig_hat_stim, k=k)[0][:, ::-1]
    hat_eig_modes_stim = u_stim  # shape: (n_stim, n_stim)
    return hat_eig_modes_stim
def neur_hat_eig(Y_r, k=10):
    # --- Method 2: "neur" ---
    sig_hat_neur = Y_r[0].T @ Y_r[1]
    sig_hat_neur = 0.5 * (sig_hat_neur + sig_hat_neur.T)
    vh_neur = svds(sig_hat_neur, k=k)[-1][::-1]
    hat_eig_modes_neur =  Y_r.mean(axis=0) @ vh_neur.T
    hat_eig_modes_neur = hat_eig_modes_neur / np.linalg.norm(hat_eig_modes_neur, axis=0)
    return hat_eig_modes_neur


data_dir = '../../data/stringer_2019/'
raw_data_dir =  data_dir + 'orig_stringer2019_data/'
resp_data_dir = data_dir + 'processed_data/neural_responses/'
cov_data_dir = data_dir + 'processed_data/stringer_sn_covs/'
fig3_dir = '../../figures/fig3/'#this is to get original estimates from data
sim_dir = 'meme_vs_cvpca_pl_est_match_str_sim/'
if not os.path.exists(sim_dir):
    os.makedirs(sim_dir)
    
k = 50
np.random.seed(42)
n_bs = 5 # how many simulations to run per recordings
fit_df = pd.read_csv(fig3_dir + 'str_pt_estimates.csv')

# Define dimensions
dims = ('bootstrap', 'cov_type', 'est_type', 'stimulus', 'mode')

#%% comparing two different methods of estimating eigenmode tuning in simulations matching moments of original data
for rec in tqdm(range(len(fit_df))):

    nm = fit_df['recording'][rec]
    output_file = sim_dir + f'eig_mode_tuning_ds_{nm}.nc'
    fn = resp_data_dir + nm + '.nc'
    # check if the output file exists and skip if it does
    if os.path.exists(output_file):
        print(f"Output file {output_file} already exists. Skipping...")
        continue

    ds = xr.open_dataset(fn)['resp']
    
    n_rep,  n_stim, n_neur = ds.shape
    eig_mode_tuning_ds = xr.DataArray(
            data=np.zeros((n_bs, 3, 3, n_stim, k)),  # 3 cov types, 3 estimate types
            dims=dims,
            coords={
                'bootstrap': np.arange(n_bs),
                'cov_type': ['orig', 'aligned', 'ind'],
                'est_type': ['true', 'stim', 'neur'],
                'stimulus': np.arange(n_stim),
                'mode': np.arange(k)
            },
            name='eig_mode_tuning'
            )
    #get estimated signal and noise covariance matrices
    da = xr.open_dataset(cov_data_dir + nm +'.nc')['est_mean_SNR_cov_stringer']
    sig_cov, sig_v, noise_cov = [da[i].values for i in range(3)]
    #set power law parameters from direct fits estimated in fig 3
    ground_truth_params = fit_df.set_index('recording').loc[nm, ['fit_cvpca_w_log_c1', 'fit_cvpca_w_alpha1', ]]
    A = list(ground_truth_params[['fit_cvpca_w_alpha1', ]])
    log_c1 = ground_truth_params['fit_cvpca_w_log_c1']
    ind = np.arange(1, 1 + n_neur).astype(int)
    log_cs = [log_c1,]
    B = []
    sig_eig = np.exp(em.get_bpl_func_all(A, log_c1, B, ind))
    resp = ds[..., :n_neur]
    # construct signal covariance matrix
    sig_eig_sc = sig_eig #this will be ground truth eigenspectra
    sig_mean =  resp.mean('stim').mean('rep').values

    noise_eig = np.linalg.svd(noise_cov, compute_uv=False)#noise eig will be kept the same for simulations
    for cov_type in tqdm(['orig', 'aligned', 'ind']):
        if cov_type == 'orig':
            sig_cov_sim = sig_v @ np.diag(sig_eig_sc) @ sig_v.T # create signal covariance matrix with specified eigenvalues
            noise_cov_sim = noise_cov.copy()
            print('orig')
        elif cov_type == 'aligned':
            sig_cov_sim = sig_v @ np.diag(sig_eig_sc) @ sig_v.T
            noise_cov_sim = sig_v @ np.diag(noise_eig) @ sig_v.T
            print('aligned')
        elif cov_type == 'ind':
            re_sample_ind = np.random.choice(n_neur, replace=False, size=n_neur)
            shuffled_sig_v = sig_v[:, re_sample_ind]
            sig_cov_sim = shuffled_sig_v @ np.diag(sig_eig_sc) @ shuffled_sig_v.T
            noise_cov_sim = noise_cov.copy()
            print('ind')

        noise = mn.rvs(mean=[0,]*n_neur, cov=noise_cov_sim, 
            size=(n_bs, 2, n_stim))
        sig = mn.rvs(mean=sig_mean, cov=sig_cov_sim, size=n_stim)     

        Y_r = sig[np.newaxis] + noise
        # Estimate true eigenmode tuning
        if cov_type == 'ind':
            true_eig_mode_tuning = sig @ shuffled_sig_v[:, :k]
        else:
            true_eig_mode_tuning = sig @ sig_v[:, :k]
        for bs_ind in range(n_bs):
            Y = Y_r[bs_ind]
            Y = Y - Y.mean(1, keepdims=True)
            hat_eig_modes_tuning_stim = stim_hat_eig(Y, k=k)
            hat_eig_modes_tuning_neur = neur_hat_eig(Y, k=k)
            eig_mode_tuning_ds.loc[bs_ind, cov_type, 'true', :, :] = true_eig_mode_tuning
            eig_mode_tuning_ds.loc[bs_ind, cov_type, 'stim', :, :] = hat_eig_modes_tuning_stim
            eig_mode_tuning_ds.loc[bs_ind, cov_type, 'neur', :, :] = hat_eig_modes_tuning_neur
            
            if os.path.exists(output_file):
                os.remove(output_file)
            eig_mode_tuning_ds.to_netcdf(output_file)


# %%
