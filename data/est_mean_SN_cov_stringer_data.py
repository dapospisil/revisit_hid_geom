#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Oct  5 09:52:24 2022

@author: dean
"""
#%%
import os
import sys
sys.path.append('../src/')
import eig_mom as em
import xarray as xr
import numpy as np
from tqdm import tqdm
#go to the data directory and read in data_dir
data_dir = './stringer_2019/'
resp_data_dir = data_dir + 'processed_data/neural_responses/' 
cov_data_dir = data_dir + 'processed_data/stringer_sn_covs/'
fns = [resp_data_dir + fn for fn in os.listdir(resp_data_dir) if '.nc' in fn and 'raw_' in fn and '0_M' in fn]

#%%
for fn in tqdm(fns):
    # skip if output exists
    base = os.path.basename(fn).split('.')[0]
    out_file = os.path.join(cov_data_dir, base + '.nc')
    if os.path.exists(out_file):
        print(f"Skipping {fn}: {out_file} already exists")
        continue
    resp = xr.open_dataset(fn)['resp']
    resp = resp - resp.mean('stim')
    X = resp.values
    r_repeat, n_stim, n_neur = X.shape

    #make the covariance matrices for the two methods
    sig_cov = em.calc_sig_cov(resp, force_psd=True)
    #SVD will be used to set the eigenspectrum of the signal eigenspectrum
    w, sig_v = np.linalg.eigh(sig_cov)
    noise_cov = em.calc_noise_cov(resp)
    mats = np.concatenate([a[np.newaxis] for a in [sig_cov, sig_v, noise_cov]], 0)
    da = xr.DataArray(mats, dims=['mat_type', 'neuron_r', 'neuron_c'],
                 coords=[['sig_cov', 'sig_v',  'noise_cov',],
                         range(n_neur), range(n_neur)], 
                         name='est_mean_SNR_cov_stringer')

    save_file_nm = os.path.join(cov_data_dir, base + '.nc')
    da.to_netcdf(save_file_nm)


# %%
