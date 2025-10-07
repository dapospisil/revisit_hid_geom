# %%
import os
import sys
import numpy as np
import xarray as xr
import scipy.io as sio
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
sys.path.append('../../src/')
import eig_mom as em
from eig_mom import rf_coords
import pandas as pd
import seaborn as sns

def grayscale_to_rgb(im_gray):
    """
    Convert (h, w) grayscale to (h, w, 3) RGB by stacking the same channel.
    """
    return np.stack([im_gray]*3, axis=-1)

# Data paths
data_dir = '../../data/stringer_2019/'
orig_data_dir  = data_dir + 'orig_stringer2019_data/'
resp_data_dir  = data_dir + 'processed_data/neural_responses/'
eig_tuning_dir = data_dir + 'processed_data/eig_tuning/'
sensorium_resp_path = '../../data/sensorium/'

#%% get responses from all models
# Load original images
imgs = sio.loadmat(orig_data_dir + 'images_natimg2800_all.mat')['imgs']

# All response files
resp_files = [
    fn for fn in os.listdir(resp_data_dir)
    if 'natimg2800_M' in fn and 'raw' in fn and '.nc' in fn
]
resp_paths = [os.path.join(resp_data_dir, fn) for fn in resp_files]
fn_labels = [fn.split('.')[0] for fn in resp_files]

# Prepare a structure to store all results
recordings_data = {}
feature_types = ['img', 'gabor', 'dnn_sens']

for rec_idx, (fn_path, fn_lbl) in tqdm(enumerate(zip(resp_paths, fn_labels))):
    # --- Load neural responses
    r = xr.open_dataset(fn_path)['resp']
    n_rep, n_stim, n_neur = r.shape
    r_np = r.values  # shape: (n_rep, n_stim, n_neur)

    # --- Crop images using ROI
    (r1, r2), (c1, c2) = rf_coords[fn_lbl]
    max_dist = np.max([r2-r1, c2-c1])
    cropped = imgs[r2 - max_dist:r2, c2 - max_dist:c2, r.coords['stim']]
    cropped = cropped.transpose(2, 0, 1)
    cropped_rgb = np.array([grayscale_to_rgb(im) for im in cropped])
    
    # --- Extract raw image features
    img_flat = cropped_rgb.reshape(n_stim, -1)
    u_img, _, _ = np.linalg.svd(img_flat - img_flat.mean(axis=0), full_matrices=False)

    # --- Gabor-based features
    filters_gabor, _ = em.make_gabor_filters(img_size=max_dist, overlap_factors=[1, 1.5, 2.])
    filters_gabor = np.concatenate([np.ones((1, max_dist, max_dist)), filters_gabor], axis=0)
    gabor_data = np.array([[np.sum(im * f) for f in filters_gabor] for im in cropped])
    gabor_data_sq = gabor_data[:, 1::2]**2 + gabor_data[:, ::2][:, 1:]**2 #adding up two phases (quadrature pairs), skipping mean
    gabor_data_sq = np.concatenate([gabor_data, gabor_data_sq], axis=1)
    u_gabor, _, _ = np.linalg.svd(gabor_data_sq - gabor_data_sq.mean(axis=0), full_matrices=False)

    # --- Extract DNN sensorium features
    responses = np.load(sensorium_resp_path + f"{fn_lbl}_response.npy")[r.coords['stim']]
    responses = responses.reshape(-1, np.product(responses.shape[-3:]))
    u_dnn_sens, _, _ = np.linalg.svd(responses - responses.mean(axis=0), full_matrices=False)

    # --- Neural eigenmodes
    n_eigen = 22
    eig_tuning = np.load(eig_tuning_dir + 'hat_eigmodes_tuning_' + fn_lbl + '.npy')

    recordings_data[fn_lbl] = {
        'u_img': u_img, 
        'u_gabor': u_gabor,
        'u_dnn_sens': u_dnn_sens, 
        'u_r_stim': eig_tuning, 
        'n_eigen': n_eigen,
        'neural_response': r_np  # raw neural responses (repeats x stimuli x neurons)
    }
    np.save(os.path.join(eig_tuning_dir, f'u_dnn_sens_{fn_lbl}.npy'), u_dnn_sens)
    np.save(os.path.join(eig_tuning_dir, f'u_img_{fn_lbl}.npy'), u_img)
    np.save(os.path.join(eig_tuning_dir, f'u_gabor_{fn_lbl}.npy'), u_gabor)

#%% 
feature_types = ['img', 'gabor', 'dnn_sens']
# --- Compute R² for Eigenmodes
n_feature_pcs_list = [u_gabor.shape[1],]#889 features
all_r2 = []
for rec_lbl, rec_data in recordings_data.items():
    r2_rec = []
    u_r_stim = rec_data['u_r_stim']
    for feature in feature_types:
        u_feat = rec_data['u_' + feature]
        r2_list = []
        for n_pcs in n_feature_pcs_list:
            r2_vals = em.noise_corr_R2(u_feat[:, :n_pcs], u_r_stim, noise_corrected=True)
            r2_list.append(r2_vals)  # shape: (n_eigen,)
        r2_rec.append(r2_list)  # shape: (len(n_feature_pcs_list), n_eigen)
    all_r2.append(r2_rec)

all_r2 = np.array(all_r2)
r2_da = xr.DataArray(
    data=all_r2,
    dims=['recording', 'feature_type', 'n_feature_pcs', 'pc_index'],
    coords={
        'recording': list(recordings_data.keys()),
        'feature_type': feature_types,
        'n_feature_pcs': n_feature_pcs_list,
        'pc_index': np.arange(u_r_stim.shape[-1]) + 1
    }
)

# --- Compute SNR for Individual Neurons
neurons_snr_data = {}
for rec_lbl, rec_data in recordings_data.items():
    r_neurons = rec_data['neural_response']  # shape: (n_rep, n_stim, n_neur)
    snr_vals_neurons = em.hat_snr(r_neurons, noise_corrected=True)  # shape: (n_neur,)
    neurons_snr_data[rec_lbl] = xr.DataArray(
        data=snr_vals_neurons,
        dims=['neuron_index'],
        coords={'neuron_index': np.arange(r_neurons.shape[-1])}
    )

# Save SNR estimates for Individual Neurons
for rec_lbl, snr_da in neurons_snr_data.items():
    snr_da.to_netcdf(f"{eig_tuning_dir}snr_neurons_{rec_lbl}.nc")

# --- Compute R² for Individual Neurons
neurons_r2_data = {}
for rec_lbl, rec_data in recordings_data.items():
    r_neurons = rec_data['neural_response']
    n_neur = r_neurons.shape[-1]
    r2_rec_neurons = []
    for feature in feature_types:
        u_feat = rec_data['u_' + feature]
        r2_list = []
        for n_pcs in n_feature_pcs_list:
            r2_vals_neurons = em.noise_corr_R2(u_feat[:, :n_pcs], r_neurons, noise_corrected=True)
            r2_list.append(r2_vals_neurons)
        r2_list = np.array(r2_list)  # shape: (len(n_feature_pcs_list), n_neur)
        r2_rec_neurons.append(r2_list)
    r2_rec_neurons = np.array(r2_rec_neurons)
    neurons_r2_data[rec_lbl] = xr.DataArray(
        data=r2_rec_neurons,
        dims=['feature_type', 'n_feature_pcs', 'neuron_index'],
        coords={
            'feature_type': feature_types,
            'n_feature_pcs': n_feature_pcs_list,
            'neuron_index': np.arange(n_neur)
        }
    )


# %% Fig S9 plot performance across recordings for different methods
# Define feature labels and colors in the new order
feature_types_order = ['img', 'gabor',  'dnn_sens']
feature_labels = ['Raw Image', 'Simple + Complex',  'SOTA DNN']
colors = ['blue', 'orange', 'green', 'm']  # Matching the new order
max_pcs = r2_da.n_feature_pcs.values[0]
snr_thresh = 0.1 # SNR threshold

# Adjusted layout: 7 rows, 1 column
n_rows, n_cols = 7, 1
fig, axes = plt.subplots(n_rows, n_cols, figsize=(6, 14), sharex=True, sharey=True)
if n_rows == 1:  # Handle single subplot case
    axes = [axes]

# Loop through each recording and plot
for rec_idx, rec_to_plot in enumerate(r2_da.recording.values):
    sel_da = r2_da.sel(recording=rec_to_plot, n_feature_pcs=max_pcs)
    ax = axes[rec_idx]

    # Get neuron-level R² and apply SNR threshold
    neurons_da = neurons_r2_data[rec_to_plot].sel(n_feature_pcs=max_pcs)
    snr_da = neurons_snr_data[rec_to_plot]
    valid_neurons_mask = snr_da.values > snr_thresh
    neurons_da_filtered = neurons_da.sel(neuron_index=valid_neurons_mask)

    # Plot for each feature type in the new order
    for f_idx, ftype in enumerate(feature_types_order):
        # Eigenmode R² (solid line)
        yvals = sel_da.sel(feature_type=ftype).values
        ax.plot(
            sel_da.pc_index,
            yvals,
            color=colors[f_idx],
            label=feature_labels[f_idx] if rec_idx == 0 else ""
        )

        # Neuron R² (filtered by SNR, dashed line)
        neuron_vals = neurons_da_filtered.sel(feature_type=ftype).values
        if neuron_vals.size > 0:
            mean_val = neuron_vals.mean()
            std_val = neuron_vals.std()
            ax.plot(sel_da.pc_index, [mean_val] * len(sel_da.pc_index), color=colors[f_idx], linestyle='--')
            
    ax.set_title(f"{rec_to_plot}", fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.set_xlim(1, 22)
    ax.set_xticks([5, 10, 15, 20, 25])  # Set xticks as integers

    # Set ylabel only for the last subplot
    if rec_idx == len(r2_da.recording.values) - 1:
        ax.set_ylabel(r'$R^2$', fontsize=14)

# Shared labels and improved legend
fig.text(0.5, 0.04, 'Neural Eigenmode Index', ha='center', fontsize=14)

# Updated legend
legend_lines = []
for i in range(len(feature_types_order)):
    legend_lines.append(plt.Line2D([0], [0], color=colors[i], linestyle='-', label=feature_labels[i] + " (Eigenmode)"))
    legend_lines.append(plt.Line2D([0], [0], color=colors[i], linestyle='--', label=feature_labels[i] + " (Neuron Avg.)"))

fig.legend(handles=legend_lines, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=True)

plt.tight_layout(rect=[0.05, 0.05, 1, 0.95])
plt.savefig('./fig_s9_performance_across_recordings.pdf', dpi=300, bbox_inches='tight')

# %%
