#%%
import xarray as xr
import numpy as np
import os
import matplotlib.pyplot as plt
# Load the precomputed eigenmode dataset
sim_dir = 'meme_vs_cvpca_pl_est_match_str_sim/'  # Update with actual path if needed
recording_name = 'raw_natimg2800_M170717_MP033_2017-08-20'  # Replace with actual recording name

fns = [fn for fn in os.listdir(sim_dir) if 'eig_mode_tuning_ds_raw_natimg2800' in fn]

# Set parameters for plotting
k = 50  # Number of modes
colors = {'orig': 'blue', 'aligned': 'green', 'ind': 'red'}

#%% Fig S6 C
fns = [fn for fn in os.listdir(sim_dir) if 'eig_mode_tuning_ds_raw_natimg2800' in fn]
fn = 'eig_mode_tuning_ds_raw_natimg2800_M170717_MP033_2017-08-20.nc' #chose this as example could use other files

# Create a 2x4 subplot
plt.figure(figsize=(6, 3), dpi=400)
eig_mode_tuning_ds = xr.open_dataarray(sim_dir + fn)
n_bs = eig_mode_tuning_ds.sizes['bootstrap']

for cov_type in ['orig', ]:
    row_wise_max_corr_stim = []
    row_wise_max_corr_neur = []
    for bs_ind in range(n_bs):
        true_eig_mode_tuning = eig_mode_tuning_ds.loc[bs_ind, cov_type, 'true', :, :].values
        hat_eig_modes_tuning_stim = eig_mode_tuning_ds.loc[bs_ind, cov_type, 'stim', :, :].values
        hat_eig_modes_tuning_neur = eig_mode_tuning_ds.loc[bs_ind, cov_type, 'neur', :, :].values

        corr_matrix_stim = np.abs(np.corrcoef(true_eig_mode_tuning.T, hat_eig_modes_tuning_stim.T))
        corr_matrix_neur = np.abs(np.corrcoef(true_eig_mode_tuning.T, hat_eig_modes_tuning_neur.T))

        block_off_diag_corr_stim = corr_matrix_stim[:k, k:]
        block_off_diag_corr_neur = corr_matrix_neur[:k, k:]

        row_wise_max_corr_stim.append(np.max(block_off_diag_corr_stim, axis=1))
        row_wise_max_corr_neur.append(np.max(block_off_diag_corr_neur, axis=1))

    row_wise_max_corr_stim = np.array(row_wise_max_corr_stim)
    row_wise_max_corr_neur = np.array(row_wise_max_corr_neur)

    mean_corr_stim = row_wise_max_corr_stim.mean(axis=0)
    se_corr_stim = row_wise_max_corr_stim.std(axis=0) / np.sqrt(n_bs)
    mean_corr_neur = row_wise_max_corr_neur.mean(axis=0)
    se_corr_neur = row_wise_max_corr_neur.std(axis=0) / np.sqrt(n_bs)

    plt.gca().errorbar(range(1, k+1), mean_corr_stim, yerr=se_corr_stim, label='Stimuli SVD', color='k', linestyle='--')
    plt.gca().errorbar(range(1, k+1), mean_corr_neur, yerr=se_corr_neur, label=f'Eigenmode proj.', color='k', linestyle='-')
plt.gca().set_title(fn.split('ds_')[-1].split('.')[0])
plt.gca().set_xlabel('Eigenmode rank')
plt.gca().set_ylabel('Eigenvector estimation accuracy \n (max abs corr.)')
plt.gca().legend()
plt.savefig('./fig_S6C_max_abs_corr_est_true_modes.pdf', bbox_inches='tight', transparent=True)


#%%
# Create a 1x2 subplot for each estimator with square images
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6, 3), dpi=400)

# Calculate block off diagonal correlation for 'stim' type
block_off_diag_corr_stim = corr_matrix_stim[:k, k:]
cax1 = ax1.imshow(block_off_diag_corr_stim, aspect='equal', cmap='Greys_r', vmin=0, vmax=1)
ax1.set_title('Stimuli signal\n covariance SVD\n ') 
ax1.set_xlabel('Estimated Mode')
ax1.set_ylabel('True Mode')
ax1.annotate(fn.split('ds_')[-1].split('.')[0], (-0., 1.02), xycoords='axes fraction', fontsize=6)

#cbar1 = fig.colorbar(cax1, ax=ax1, label='Correlation')
#cbar1.ax.set_aspect(20)

# Calculate block off diagonal correlation for 'neur' type
block_off_diag_corr_neur = corr_matrix_neur[:k, k:]
cax2 = ax2.imshow(block_off_diag_corr_neur, aspect='equal', cmap='Greys_r', vmin=0, vmax=1)
ax2.set_title('Neural response proj.\n onto neural eigenmodes \n')
#ax2.set_xlabel('Estimated Mode')
#ax2.set_ylabel('True Mode')
#cbar2 = fig.colorbar(cax2, ax=ax2, label='Correlation')
#cbar2.ax.set_aspect(20)
#annotate with recording name
plt.tight_layout()
plt.savefig('./fig_S6AB_cross_corr_est_true_modes.pdf', bbox_inches='tight', transparent=True)
