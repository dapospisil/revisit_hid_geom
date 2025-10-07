#%%
import os
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import datetime
import os
from itertools import product
from tqdm import tqdm
import datetime
import sys
sys.path.append('../../src/')
import eig_mom as em
data_dir = '../../data/stringer_2019/'
orig_data_dir = data_dir + 'orig_stringer2019_data/'
resp_data_dir = data_dir + 'processed_data/neural_responses/'
raw_data_dir =  data_dir + '/orig_stringer2019_data/'
np.random.seed(42)
#%%
fns = [fn for fn in os.listdir(resp_data_dir) if 'natimg2800_' in fn 
            and not 'npy' in fn and 'raw' in fn and '.nc' in fn and '0_M' in fn]
#%%
#first make data structures to hold results
n_neurs = []
sub_samp = 1
n_rec = len(fns)
# for holding onto eigenspectra raw results
fn_nms = [fns[rec].split('/')[-1].split('.')[0] for rec in range(n_rec)]
for rec in fn_nms:
    n_neurs.append(xr.open_dataset(resp_data_dir + rec + '.nc')['resp'][..., ::sub_samp].shape)
max_n_neurs = np.max(n_neurs)#the number of neurons in the largest recording
#this is the number of eigenvalues we will be able to estimate so xarray has to be this big
#eigenspectra will be estimated for each of the estimators below
pl_fit_types = ['cvpca', 'fit_cvpca_w', 'fit_cvpca_no_w',
                'pl_b0_raw', 'pl_b1_raw',]
#for holding onto parameters
nms = ['log_c1', 'alpha1', 'b1', 'alpha2', ]#names of parameters
pl_param_nms = []
for fit_type in pl_fit_types:#append fit type to parameter names
    if 'fit_cvpca' in fit_type:
        pl_param_nms += [fit_type + '_' + nm  for nm in ['log_c1', 'alpha1']]
    if 'pl' in fit_type:
        if 'b0' in fit_type:#if no breaks
            pl_param_nms += [fit_type + '_' + nm  for nm in nms[:2]]#only two params
        if 'b1' in fit_type:# if one break
            pl_param_nms += [fit_type + '_' + nm  for nm in nms[:4]]#four params

res_df = pd.DataFrame(np.zeros((n_rec, len(pl_param_nms))), columns=pl_param_nms)
#set index of res_df to be the recording names
res_df.index = fn_nms

# %% eigenmoment distribution estimation for weighting eigenmoments
#for holding onto eigenmoment mean and std
k_moms = 10
#to store estimated eigenmoments
mom_est = xr.DataArray(np.zeros((n_rec, k_moms)), 
                dims=['recording', 'mom'],
                coords=[fn_nms, range(1, 1 + k_moms),],)
#to store bootstrap samples of eigenmoment distributions
n_bs_samps = em.n_obs_needed_to_whiten_d_dims(k_moms)*2#this is the number of bootstrap samples
mom_dist = xr.DataArray(np.zeros((n_rec, n_bs_samps, k_moms, )),
                dims=['recording', 'bs_samp', 'mom', ],
                coords=[fn_nms, range(n_bs_samps), range(1, 1 + k_moms),],)

sub_sample = 1#this is just for debugging, to run without the full data set
# toggle to overwrite existing outputs
overwrite_data = False  # set True to recompute and overwrite existing files
# check if mom_dist and mom_est files already exist
if os.path.isfile('./mom_dist.nc') and os.path.isfile('./mom_est.nc') and not overwrite_data:
    print("Skipping eigenmoment distribution: './mom_dist.nc' and './mom_est.nc' exist")
    mom_dist = xr.open_dataarray('./mom_dist.nc')
    mom_est = xr.open_dataarray('./mom_est.nc')
else:
    for rec in tqdm(list(mom_dist.coords['recording'].values)):
        # print recording file name
        print(rec)
        #load data
        ds = xr.open_dataset(resp_data_dir + rec + '.nc')
        resp = ds['resp'][..., ::sub_sample]
        #estimate eigenmoments
        mom_est.loc[rec] = em.signal_er_eig_momk_centered(resp[0].values, resp[1].values, k_moms)
        #bootstrap eigenmoment distribution
        mom_dist.loc[rec] = em.bs_eig_mom(resp.values, k_moms, n_bs_samps)
    mom_dist.to_netcdf('./mom_dist.nc')
    mom_est.to_netcdf('./mom_est.nc')


# %% eigenspectra parameter estimation using cvPCA and MEME
# skip parameter estimation if CSV exists
if os.path.isfile('str_pt_estimates.csv') and not overwrite_data:
    print("Skipping power-law estimation: 'str_pt_estimates.csv' exists")
else:
    trans_type = 'raw'
    init_slope = 0.01
    n_breaks = 50
    k_moms_fit = 10
    for rec in tqdm(list(res_df.index.values)):

        #cvPCA estimated power law
        ds = xr.open_dataset(resp_data_dir + rec + '.nc')
        Y_r = ds['resp'][..., ::sub_samp]
        Y_r = Y_r
        # if do_cvPCA:
        #     Y_r = Y_r.values
        n_rep,  n_stim, n_neur = Y_r.shape


        #get the cvpca raw estimates
        cvpca = em.cvpca(Y_r.values, force_psd=False)
        pl_fit_ind = np.arange(11, 500).astype(int)#indices aliong which to fit power law

        for weight in [True, False]:
            #fit power law to cvpca estimates
            ypred, b = em.get_powerlaw(cvpca, pl_fit_ind, weight=weight)
            alpha_1, log_c1 = b
            if weight:
                res_df.loc[rec, ['fit_cvpca_w_log_c1', 'fit_cvpca_w_alpha1',]] = log_c1, alpha_1

            else:
                res_df.loc[rec, ['fit_cvpca_no_w_log_c1', 'fit_cvpca_no_w_alpha1',]] = log_c1, alpha_1

        #print finished cvpca
        print('finished cvpca')

        init_break_points = list(range(2, 50, 2))
        search_break_points = init_break_points + list(np.logspace(np.log10(50), np.log10(n_neur),
                                        n_breaks-len(init_break_points)).astype(int))
        ######### MEME
        ind = np.arange(1, n_neur + 1)
        # load  estimated eigenmoments and distribution
        est_eig_mom = mom_est.loc[rec][:k_moms_fit].values
        bs_est_eig = mom_dist.loc[rec][..., :k_moms_fit].values
        #weighting matrix according to eigenmoment covariance for MEME
        W = em.bs_eig_mom_cov_W(transform=trans_type, bs_est_eig=bs_est_eig, return_W=True)

        ######## one slope power-law
        slopes = [init_slope, ]# initial guess at slope
        break_points = []# no breaks
        init_log_c1 = np.log(1/n_neur)
        res = em.fit_broken_power_law_meme_W(Y_r, k_moms_fit, break_points,
                                                init_log_c1, slopes,
                                                return_full_res=True, W=W, 
                                                transform=trans_type,
                                                est_eig_mom=est_eig_mom)
        log_c1, alpha_1 = res.x
        res_df.loc[rec, ['pl_b0_' + trans_type + '_log_c1',
                            'pl_b0_' + trans_type + '_alpha1',]] = log_c1, alpha_1
        print('finished pl_b0')

        ######### two slope power-law
        slopes = [init_slope, ]*2# initial guess at slope
        search_break_points_list = [[break_point,] for break_point in search_break_points]
        params, b1 = em.break_point_search_fit_broken_power_law_meme(Y_r, k_moms_fit, 
                                        search_break_points_list, init_log_c1, slopes,
                                        return_full_res=False, W=W, transform='raw',
                                        bs_est_eig=bs_est_eig, est_eig_mom=est_eig_mom)

        log_c1, alpha_1, alpha_2 = params

        break_points = [b1,]
        res_df.loc[rec, ['pl_b1_' + trans_type + '_log_c1',
                            'pl_b1_' + trans_type + '_alpha1',
                            'pl_b1_' + trans_type + '_b1',
                            'pl_b1_' + trans_type + '_alpha2',]] = log_c1, alpha_1, b1[0], alpha_2
        # print finished two slope power-law
        print('finished pl_b1')


        res_df.to_csv('str_pt_estimates.csv')
    #reset the index and make the recording names a column in the dataframe as fn_nms
    res_df = res_df.reset_index()
    res_df = res_df.rename(columns={'index': 'recording'})
    #save the results
    res_df.to_csv('str_pt_estimates.csv')
