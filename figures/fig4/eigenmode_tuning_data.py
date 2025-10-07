#%% 
import os
import numpy as np
np.random.seed(42)
import xarray as xr
import scipy.io as sio
import matplotlib.pyplot as plt
import sys
sys.path.append('../../src/')
import eig_mom as em
from eig_mom import rf_coords
from scipy.sparse.linalg import svds
from tqdm import tqdm  

#da = xr.open_dataset('/Users/dean/Desktop/code/science/modules/meme_v1_bpl_edit/data/stringer_2019/processed_data/neural_responses/raw_natimg2800_M161025_MP030_2017-05-29.nc')
#%%
# User switch: set True to force recomputation even if files exist
overwrite_data = False

# Data directory definitions
data_dir = '../../data/stringer_2019/'
eig_tuning_dir = data_dir + 'processed_data/eig_tuning/'

def eigenmode_estimate(Y_r, k=10):
    """
    Estimate eigenmode tuning.

    Parameters:
    Y_r (array): Response matrix of shape (n_rep, n_stim, n_neur)
    k (int): Number of eigenmodes to compute.

    Returns:
    array: Eigenmodes for neuron covariance matrix of shape (n_neur, k)
    """
    sig_hat_neur = Y_r[0].T @ Y_r[1]
    sig_hat_neur = 0.5 * (sig_hat_neur + sig_hat_neur.T)
    U = svds(sig_hat_neur, k=k)[0][:, ::-1]
    return U

def eigenmode_tuning_estimate(Y_r, k=10, U=None):
    """
    Estimate eigenmode tuning.

    Parameters:
    Y_r (array): Response matrix of shape (n_rep, n_stim, n_neur)
    k (int): Number of eigenmodes to compute.
    U (array, optional): Precomputed eigenmodes matrix of shape (n_neur, k). If None, it will be computed.

    Returns:
    array: Eigenmodes for neuron covariance matrix of shape (n_rep, n_stim, k)
    """
    if U is None:
        U = eigenmode_estimate(Y_r, k=k)
    
    # Project trials onto PCs
    # hat_eig_modes_neur shape: (n_rep, k, n_stim)
    hat_eig_modes_neur = U.T @ Y_r.transpose(0, 2, 1)  # shape: (k, n_neur) @ (n_rep, n_stim, n_neur) -> (n_rep, k, n_stim)
    hat_eig_modes_neur = np.swapaxes(hat_eig_modes_neur, 1, 2)  # shape: (n_rep, k, n_stim) -> (n_rep, n_stim, k)
    
    return hat_eig_modes_neur

def compute_mode_snr(
    Y_r,
    n_splits=None,
    split_frac=0.5,
    k_eigenmodes=10,
    noise_corrected=True
):
    """
    Compute mean and std of per-mode SNR across multiple train/test splits.
    If n_splits is None, we set a default based on split_frac.

    Parameters
    ----------
    Y_r : np.ndarray
        Response array of shape (n_rep, n_stim, n_neur).
    n_splits : int or None
        How many random splits to perform. If None, we'll choose a default
        based on split_frac.
    split_frac : float
        Fraction of stimuli to be used for training. 
    k_eigenmodes : int
        Number of eigenmodes to estimate.
    noise_corrected : bool
        Whether to apply noise correction in hat_snr.

    Returns
    -------
    mean_snr : np.ndarray
        Mean SNR values across splits for each eigenmode (shape: (k_eigenmodes,)).
    std_snr : np.ndarray
        Standard deviation of SNR values across splits for each eigenmode (shape: (k_eigenmodes,)).
    snr_all_splits : np.ndarray
        Raw SNR values for all splits (shape: (n_splits, k_eigenmodes)).
    """

    # Choose a default for n_splits if not specified:
    # More splits if split_frac is small, fewer if large. This is just a heuristic.
    if n_splits is None:
        n_splits = max(3, min(10, int(round(2.0 / split_frac))))

    n_stim = Y_r.shape[1]
    snr_all_splits = []

    for _ in tqdm(range(n_splits)):
        # 1) Randomly assign training vs. test stimuli
        train_ix = np.random.choice(n_stim, size=int(split_frac * n_stim), replace=False)
        test_ix = np.setdiff1d(np.arange(n_stim), train_ix)

        Y_r_train = Y_r[:, train_ix, :]
        Y_r_test  = Y_r[:, test_ix, :]

        # 2) Compute eigenmodes on the train set
        U_train = eigenmode_estimate(Y_r_train, k=k_eigenmodes)

        # 3) Project the test set onto those modes
        hat_modes_test = eigenmode_tuning_estimate(Y_r_test, k=k_eigenmodes, U=U_train)
        # shape: (n_rep, #test_stim, k_eigenmodes)

        # 4) Compute SNR per mode in test set
        snr_vals = em.hat_snr(hat_modes_test, noise_corrected=noise_corrected)
        snr_all_splits.append(snr_vals)

    snr_all_splits = np.stack(snr_all_splits, axis=0)  # shape: (n_splits, k_eigenmodes)
    mean_snr = snr_all_splits.mean(axis=0)
    std_snr  = snr_all_splits.std(axis=0)

    return mean_snr, std_snr, snr_all_splits


orig_data_dir = data_dir + 'orig_stringer2019_data/'
resp_data_dir = data_dir + 'processed_data/neural_responses/'
eig_tuning_dir = data_dir + 'processed_data/eig_tuning/'
fns = [resp_data_dir + fn for fn in os.listdir(resp_data_dir) if 'natimg2800_M' in fn and not 'npy' in fn and 'raw' in fn]
sub_sample = 1
imgs = sio.loadmat(orig_data_dir + 'images_natimg2800_all.mat')['imgs']
k_eigenmodes = 25
#%%############
# eigenmode loading and tuning calculation
##############

for rec in tqdm(range(len(fns))):
    fn = fns[rec].split('/')[-1].split('.')[0]
    hat_eigmodes_tuning_nm = os.path.join(eig_tuning_dir, 'hat_eigmodes_tuning_' + fn + '.npy')
    hat_neural_loadings_nm   = os.path.join(eig_tuning_dir, 'hat_neural_loadings_'  + fn + '.npy')
    if os.path.exists(hat_eigmodes_tuning_nm) and os.path.exists(hat_neural_loadings_nm) and not overwrite_data:
        print(f"Skipping {fn}: tuning data and neural loadings already exist.")
        continue
    da = xr.open_dataset(fns[rec])
    r = da['resp']
    n_rep, n_stim, n_neur = r.shape
    r = r - r.mean('stim')
    hat_eigmodes_tuning = eigenmode_tuning_estimate(r.values, k=k_eigenmodes)
    hat_neural_loadings  = eigenmode_estimate(r.values, k=k_eigenmodes)
    np.save(hat_eigmodes_tuning_nm, hat_eigmodes_tuning)
    np.save(hat_neural_loadings_nm,  hat_neural_loadings)
    del hat_eigmodes_tuning, hat_neural_loadings, r
#%%############
# calculate neuron SNR
##############
# Determine the maximum number of neurons across all recordings
max_neurons = max([xr.open_dataset(fn_path)['resp'].shape[-1] for fn_path in fns])

# Initialize neuron_snr_da with NaNs for the maximum number of neurons
neuron_snr_da = xr.DataArray(
    data=np.full((len(fns), max_neurons), np.nan),
    dims=['recording', 'neuron_index'],
    coords={
        'recording': [fn.split('/')[-1].split('.')[0] for fn in fns],
        'neuron_index': np.arange(max_neurons)
    }
)

neuron_snr_nm = f"{eig_tuning_dir}neuron_snr_data.nc"
if os.path.exists(neuron_snr_nm):
    print(f"Skipping {neuron_snr_nm} already exist.")
else:
    for rec in tqdm(range(len(fns))):
        fn_path = fns[rec]
        fn = fn_path.split('/')[-1].split('.')[0]  # Extract label from file path

        r = xr.open_dataset(fn_path)['resp']
        n_neur = r.coords['unit'].size
        snr_vals_neurons = em.hat_snr(r.values, noise_corrected=True)  # shape: (n_neur,)
        neuron_snr_da.loc[dict(recording=fn, neuron_index=np.arange(n_neur))] = snr_vals_neurons
    neuron_snr_da.to_netcdf(f"{eig_tuning_dir}neuron_snr_data.nc")
    del r, neuron_snr_da
#%%############
# calculate eigenmode SNR
##############
k_eigenmodes_snr = k_eigenmodes
n_splits = 10
mode_snr_da = xr.DataArray(
    data=np.full((len(fns), k_eigenmodes_snr, 2), np.nan),  # Add an extra dimension for mean and sd
    dims=['recording', 'mode_index', 'statistic'],
    coords={
        'recording': [fn.split('/')[-1].split('.')[0] for fn in fns],
        'mode_index': np.arange(k_eigenmodes_snr),
        'statistic': ['mean', 'sd']
    }
)

# 1) Check before computing & writing mode_snr_data.nc
mode_snr_nm = f"{eig_tuning_dir}mode_snr_data.nc"
if os.path.exists(mode_snr_nm) and not overwrite_data:
    print(f"Skipping {mode_snr_nm} because it exists.")
else:
    for rec in tqdm(range(len(fns))):
        fn = fns[rec].split('/')[-1].split('.')[0]
        r = xr.open_dataset(fn_path)['resp']  # Load response data for the current recording
        r = r - r.mean('stim')  # Mean subtract r
        # Compute mean and standard deviation of SNR for modes

        mean_snr, std_snr, snr_all_splits = compute_mode_snr(r.values,
                                                            n_splits=n_splits,
                                                            split_frac=0.98,
                                                            k_eigenmodes=k_eigenmodes_snr,
                                                            noise_corrected=True )
        mode_snr_da.loc[dict(recording=fn, mode_index=np.arange(k_eigenmodes_snr), statistic='mean')] = mean_snr
        mode_snr_da.loc[dict(recording=fn, mode_index=np.arange(k_eigenmodes_snr), statistic='sd')] = std_snr

    # Save mode SNR data array
    mode_snr_da.to_netcdf(mode_snr_nm) 
    del mode_snr_da, r
#%% getting linear RFs for low dim filter basis b/c better vis and near equal performance for higher dim.
dim_filter_basis_reduced = 25 #number of image PCs to use in regression, later for model comparison we will match dims.
for rec in tqdm(range(len(fns))):
    fn = fns[rec].split('/')[-1].split('.')[0]
    rf_file = os.path.join(eig_tuning_dir, f"eig_tune_rf_est_{fn}.npy")
    if os.path.exists(rf_file) and not overwrite_data:
        print(f"Skipping {rf_file} because it exists.")
    else:
        hat_eigmodes_tuning = np.load(eig_tuning_dir + 'hat_eigmodes_tuning_' + fn + '.npy')  #load eigenmode tuning
        r = xr.open_dataset(fns[rec])['resp']
        (r1, r2), (c1, c2) = rf_coords[fn]
        imgs_exp = imgs[r1:r2, c1:c2, r.coords['stim'].values]  # order images, and select part on RF
        imgs_exp = imgs_exp.transpose((-1,0,1))#reshape for SVD
        n_imgs, n_rows, n_cols = imgs_exp.shape

        #linear model reduced basis for RF visualization
        S = imgs_exp.reshape((n_imgs, n_rows*n_cols))#this gives you number images X number pixels
        v_img = np.linalg.svd(S, full_matrices=True)[2]#PCA of images
        filter_pc = v_img[:dim_filter_basis_reduced].reshape((dim_filter_basis_reduced,) + (n_rows, n_cols))
        filter_resp = np.einsum('ijk,ljk->il', imgs_exp, filter_pc) # get response of pc filters to every img.
        beta = np.linalg.lstsq(filter_resp, hat_eigmodes_tuning.mean(0), rcond=None)[0]  #fit linear model to average eigenmode tuning
        eig_filters = np.array([np.sum(filter_pc * beta[:, i][:, np.newaxis, np.newaxis], 0) for i in range(k_eigenmodes)])
        np.save(rf_file, eig_filters) # for new estimation method
        del r, v_img, filter_pc, filter_resp, S, imgs_exp
#%%############
# load models for prediction
##############
n_feature_pcs = 889 # matching gabor features
for rec in tqdm(list(range(len(fns)))[:]):
    fn_path = fns[rec]
    fn = fn_path.split('/')[-1].split('.')[0]  # Extract label from file path
    model_resp_path = os.path.join(eig_tuning_dir, f'model_responses_{fn}.nc')
    if os.path.exists(model_resp_path) and not overwrite_data:
        print(f"Skipping {model_resp_path} because it exists.")
        continue
    print(fn)
    # --- Load neural responses
    r = xr.open_dataset(fn_path)['resp']
    print(f"Loaded neural responses for {fn}, shape: {r.shape}")

    # --- Crop images using ROI
    (r1, r2), (c1, c2) = rf_coords[fn]
    max_dist = np.max([r2-r1, c2-c1])
    cropped = imgs[r2 - max_dist:r2, c2 - max_dist:c2, r.coords['stim']]
    cropped = cropped.transpose(2, 0, 1)
    n_stim, nrow, ncol = cropped.shape

    # --- Extract raw image features
    img_flat = cropped.reshape((n_stim, nrow*ncol))
    u_img = np.linalg.svd(img_flat - img_flat.mean(axis=0), full_matrices=False)[0][:, :n_feature_pcs]
    print(f"Extracted raw image features for {fn}, shape: {u_img.shape}")

    # --- Gabor-based features
    filters_gabor, _ = em.make_gabor_filters(img_size=max_dist, overlap_factors=[1, 1.5, 2.])
    filters_gabor = np.concatenate([np.ones((1, max_dist, max_dist)), filters_gabor], axis=0)
    gabor_data = np.array([[np.sum(im * f) for f in filters_gabor] for im in cropped])
    gabor_data_sq = gabor_data[:, 1::2]**2 + gabor_data[:, ::2][:, 1:]**2  # Adding up two phases (quadrature pairs), skipping mean
    gabor_data_sq = np.concatenate([gabor_data, gabor_data_sq], axis=1)
    u_gabor = np.linalg.svd(gabor_data_sq - gabor_data_sq.mean(axis=0), full_matrices=False)[0][:, :n_feature_pcs]
    print(f"Extracted Gabor-based features for {fn}, shape: {u_gabor.shape}")

    # --- Extract DNN sensorium features
    sensorium_resp_path = f'/Users/dean/Desktop/code/science/modules/meme_v1_bpl/data/sensorium/{fn}_response.npy'
    responses = np.load(sensorium_resp_path)[r.coords['stim']]
    responses = responses.reshape(-1, np.product(responses.shape[-3:]))
    u_dnn = np.linalg.svd(responses - responses.mean(axis=0), full_matrices=False)[0][:, :n_feature_pcs]
    print(f"Extracted DNN sensorium features for {fn}, shape: {u_dnn.shape}")

    # Save the model feature PCs for this recording into an xarray Dataset
    stim_coords = r.coords['stim'].values
    pc_coords = np.arange(n_feature_pcs)

    ds = xr.Dataset(
        {
            'u_dnn': (('stim', 'pc'), u_dnn),
            'u_img': (('stim', 'pc'), u_img),
            'u_gabor': (('stim', 'pc'), u_gabor)
        },
        coords={
            'stim': stim_coords,
            'pc': pc_coords
        }
    )
    # write out to disk, naming by recording
    model_resp_path = os.path.join(eig_tuning_dir, f'model_responses_{fn}.nc')
    ds.to_netcdf(model_resp_path)
    n_feature_pcs = gabor_data_sq.shape[1]  # Number of feature principal components set by gabor
    r.close()  # Close the xarray Dataset to free memory
    del gabor_data_sq, img_flat, u_img, u_gabor, responses, u_dnn, cropped, filters_gabor, ds


#%%############
# get r2 of neurons and eigenmodes predicted by models above
##############
r2_eig_tuning_da = xr.DataArray(
    data=np.full((len(fns), len(['dnn', 'img', 'gabor']), k_eigenmodes), np.nan),  # Prefilled with NaN
    dims=['recording', 'feature_type', 'pc_index'],
    coords={ 
        'recording': [fn.split('/')[-1].split('.')[0] for fn in fns],  # Recording labels
        'feature_type': ['dnn', 'img', 'gabor'],  # Feature types
        'pc_index': np.arange(k_eigenmodes) + 1  # PC indices starting at 1
    }
)
max_neurons = max([xr.open_dataset(fn_path)['resp'].shape[-1] for fn_path in fns])  # Max neurons across recordings
r2_neuron_tuning_da = xr.DataArray(
    data=np.full((len(fns), len(['dnn', 'img', 'gabor']), max_neurons), np.nan),  # NaN-filled array
    dims=['recording', 'feature_type', 'neuron_index'],
    coords={
        'recording': [fn.split('/')[-1].split('.')[0] for fn in fns],  # Recording labels
        'feature_type': ['dnn', 'img', 'gabor'],  # Feature types
        'neuron_index': np.arange(max_neurons)  # Neuron indices
    }
)

# 3) Check before computing & writing r2_neuron_tuning_all.nc
r2_neuron_tuning_nm = eig_tuning_dir + 'r2_neuron_tuning_all.nc'
if os.path.exists(r2_neuron_tuning_nm) and not overwrite_data:
    print(f"Skipping {r2_neuron_tuning_nm} because it exists.")
else:
    for rec in tqdm(range(len(fns))[:]):  # Process each recording
        fn_path = fns[rec]
        fn = fn_path.split('/')[-1].split('.')[0]  # Recording label
        print(f"Processing {fn}...")
        r = xr.open_dataset(fn_path)['resp']  # Response data
        print(f"Loaded responses for {fn}, shape: {r.shape}")
        n_rep, n_stim, n_neur = r.shape  # Dimensions
        hat_eigmodes_tuning = np.load(eig_tuning_dir + 'hat_eigmodes_tuning_' + fn + '.npy')  # Load eigenmode tuning
        model_data = xr.open_dataset(eig_tuning_dir + f'model_responses_{fn}.nc')  # Load model responses
        r2_rec = []  # Store R2 values
        for feature in ['dnn', 'img', 'gabor']:  # Evaluate each feature type
            u_feat = model_data['u_' + feature]  # Feature representation
            r2_vals_eig_tuning = em.noise_corr_R2(u_feat[:, :n_feature_pcs].values, hat_eigmodes_tuning, noise_corrected=True)  # R2 for eigenmode tuning
            r2_eig_tuning_da.loc[dict(recording=fn, feature_type=feature)] = r2_vals_eig_tuning  
            
            r2_vals_neurons = em.noise_corr_R2(u_feat[:, :n_feature_pcs].values, r.values, noise_corrected=True)  # R2 for neurons
            r2_neuron_tuning_da.loc[dict(recording=fn, feature_type=feature, neuron_index=np.arange(n_neur))] = r2_vals_neurons

    r2_neuron_tuning_da.to_netcdf(r2_neuron_tuning_nm)  # Save neuron-specific R2
    r2_eig_tuning_da.to_netcdf(eig_tuning_dir + 'r2_eig_tuning_all.nc')  # Save eigenmode tuning R2

    del r2_eig_tuning_da, r2_neuron_tuning_da
#%%#############################
# Get model predictions for each eigenmode and store them in a DataArray
##############################

feature_list = ['dnn', 'img', 'gabor']

# 1) Figure out max # of stimuli across all recordings
max_stim = 0
for fn_path in fns:
    with xr.open_dataset(fn_path) as da_check:
        max_stim = max(max_stim, da_check['resp'].shape[1])  # shape is (n_rep, n_stim, n_neur)

# 2) Create a DataArray to hold predictions
#    Dimensions: (recording, feature_type, mode_index, stim_index)
pred_eigmodes_da = xr.DataArray(
    data=np.full((len(fns), len(feature_list), k_eigenmodes, max_stim), np.nan),
    dims=['recording', 'feature_type', 'mode_index', 'stim_index'],
    coords={
        'recording': [os.path.splitext(os.path.basename(fn))[0] for fn in fns],
        'feature_type': feature_list,
        'mode_index': np.arange(k_eigenmodes),
        'stim_index': np.arange(max_stim)
    }
)

# 5) Check before computing & writing predicted_eigenmode_tuning.nc
pred_eigmodes_nm = eig_tuning_dir + 'predicted_eigenmode_tuning.nc'
if os.path.exists(pred_eigmodes_nm) and not overwrite_data:
    print(f"Skipping {pred_eigmodes_nm} because it exists.")
else:
    for rec_idx, fn_path in enumerate(fns):
        fn = os.path.splitext(os.path.basename(fn_path))[0]
        # Load eigenmode tuning (n_rep, n_stim, k_eigenmodes)
        hat_eigmodes_tuning = np.load(eig_tuning_dir + f'hat_eigmodes_tuning_{fn}.npy')
        n_stim = hat_eigmodes_tuning.shape[1]
        # Average across repeats => shape: (n_stim, k_eigenmodes)
        mean_eig_tuning = hat_eigmodes_tuning.mean(axis=0)
        model_data = xr.open_dataset(eig_tuning_dir + f'model_responses_{fn}.nc')  # Load model responses
        for feat_idx, feature in enumerate(feature_list):
            # Grab the model's feature array, shape: (n_stim, n_feature_pcs)
            X_full = model_data['u_' + feature][:, :n_feature_pcs].values

            # mean_eig_tuning shape is (n_stim, k_eigenmodes)
            beta = np.linalg.lstsq(X_full, mean_eig_tuning, rcond=None)[0]  # shape (n_featPCs, k_eigenmodes)

            # Predictions on the entire set of stimuli => shape: (n_stim, k_eigenmodes)
            preds = X_full @ beta

            # Store in pred_eigmodes_da (filling up to n_stim)
            pred_eigmodes_da.loc[dict(
                recording=fn,
                feature_type=feature,
                mode_index=slice(None),
                stim_index=slice(0, n_stim-1)
            )] = np.swapaxes(preds, 0, 1)  # we want shape (k_eigenmodes, n_stim)

    # Finally, save to disk
    pred_eigmodes_da.to_netcdf(pred_eigmodes_nm)


