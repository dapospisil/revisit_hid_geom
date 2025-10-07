#%%
import numpy as np
import matplotlib.pyplot as plt
import os
import scipy.io as sio
import xarray as xr
import sys
sys.path.append('../../src/')
import eig_mom as em
from eig_mom import rf_coords
data_dir = '../../data/stringer_2019/'
orig_data_dir = data_dir + 'orig_stringer2019_data/'
resp_data_dir = data_dir + 'processed_data/neural_responses/'
eig_tuning_dir = data_dir + 'processed_data/eig_tuning/'
#%%
fns = [data_dir + 'xr_conv/' + fn for fn in os.listdir(resp_data_dir) if 'natimg2800_M' in fn and not 'npy' in fn and 'raw' in fn]
fn = 'raw_natimg2800_M170717_MP033_2017-08-20'
#%%
(r1, r2), (c1, c2) = rf_coords[fn]
imgs = sio.loadmat(orig_data_dir+ 'images_natimg2800_all.mat')['imgs']
img_order = xr.open_dataset(resp_data_dir + fn + '.nc')['resp'].coords['stim'].values
imgs = imgs[..., img_order]

#load signal eigendecomp.
v_r_neur = np.load(eig_tuning_dir + 'hat_neural_loadings_' + fn + '.npy', )# eig vecs neurons
v_r_stim = np.load(eig_tuning_dir + 'hat_eigmodes_tuning_' + fn + '.npy').mean(0)
v_r_neur[:, 0] = -v_r_neur[:, 0]#flip the first eigenvectors to be positive (arbitrary)
v_r_stim[:, 0] = -v_r_stim[:, 0]
#print('Fraction positive of neural loading 1 = ', np.sum(v_r_neur[:, 0]>0)/len(v_r_neur[:, 0]))

snr_neur = xr.open_dataarray(eig_tuning_dir + 'neuron_snr_data.nc').sel(recording=fn).dropna('neuron_index')
rf = np.load(eig_tuning_dir + 'eig_tune_rf_est_' + fn + '.npy')
rf[0] = -rf[0]#similarly flip the first rf

#loading the different model responses
pred_eigmodes_da = xr.open_dataarray(eig_tuning_dir + 'predicted_eigenmode_tuning.nc')
pred_eigmodes_da = pred_eigmodes_da.sel(recording=fn).dropna('stim_index')

#linear model
#l_r = np.load(eig_tuning_dir + 'eig_tune_lin_resp_' + fn + '.npy',)#this is now eig_lin_resp
linear_pred = pred_eigmodes_da.sel(feature_type='img').values.T
linear_pred[:, 0] = -linear_pred[:, 0]# flip the linear response

#simple+complex cell model
scp_pred = pred_eigmodes_da.sel(feature_type='gabor').values.T
scp_pred[:, 0] = -scp_pred[:, 0]# flip the first pred

#DNN-sensorium
dnn_pred = pred_eigmodes_da.sel(feature_type='dnn').values.T
dnn_pred[:, 0] = -dnn_pred[:, 0]# flip the first pred

#load r2 of different models
r2_eig_tuning_da = xr.open_dataarray(eig_tuning_dir + 'r2_eig_tuning_all.nc').sel(recording=fn)


#%% fig 4a-b
# Define a standard color palette for features
colors = {
    "img": "#1f77b4",  # Blue
    "gabor": "#ff7f0e",  # Orange
    "dnn": "#2ca02c",  # Green
}

n_ims = 40
#eigenvectors, eigenmode tuning and linear component (5a-b)
nrows = 1

sc = 1.5
fig = plt.figure(constrained_layout=False, figsize=(8*sc, 0.8*sc*nrows), dpi=500)
gs0 = fig.add_gridspec(nrows, 6, hspace=0.1)
lin_color = 'orange'

coef_gs = [gs0[i, :3].subgridspec(1, 2, wspace=0.03, hspace=0) for i in range(nrows)]  
coef_axs = [[fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 0])] for gs in coef_gs]
for row in range(nrows):
    coef_axs[row][1].plot(np.arange(0, len(snr_neur)), v_r_neur[:, row][np.argsort(snr_neur)[::-1]], 
                    color='k', lw=0.5)
                    
    coef_axs[row][0].plot(v_r_stim[:n_ims, row], c='k', label='Eigenmode tuning')
    coef_axs[row][0].plot(linear_pred[:n_ims, row], c=colors['img'], label='Linear model prediction ' + r'$R^2$=' + str(r2_eig_tuning_da.sel(feature_type='img')[row].values.round(2)), lw=0.5)
    coef_axs[row][0].plot(scp_pred[:n_ims, row], c=colors['gabor'], label='Simple + complex cell population prediction ' + r'$R^2$=' + str(r2_eig_tuning_da.sel(feature_type='gabor')[row].values.round(2)), lw=0.5)
    coef_axs[row][0].plot(dnn_pred[:n_ims, row], c=colors['dnn'], label='DNN prediction ' + r'$R^2$=' + str(r2_eig_tuning_da.sel(feature_type='dnn')[row].values.round(2)), lw=0.5)

    #coef_axs[row][0].annotate(r'$R^2$ = ' + str(np.round(r2_pcs[row], 2)), (0.95, 0.95), xycoords='axes fraction', fontsize=8, ha='right', va='top')
    for i in range(2):
        lim = np.max(np.abs(coef_axs[row][i].get_ylim()))
        coef_axs[row][i].set_ylim(-lim, lim)
        coef_axs[row][i].set_yticks([0,])
        coef_axs[row][i].grid(axis='y')
        coef_axs[row][0].set_yticklabels([])
        coef_axs[row][1].set_yticklabels(['0',])
    if row==0:
        coef_axs[row][0].legend(fontsize=8, loc=(1.05, -1), frameon=False, 
                        labelspacing=0.01)
        coef_axs[row][0].set_title('Eigenmode tuning')
        coef_axs[row][1].set_title('Eigenmode neural loading')
    
    if row==(nrows-1):
        coef_axs[row][1].set_xlabel('SNR of neuron ')
        coef_axs[row][1].set_xlabel('Neuron (SNR ranked)')
        coef_axs[row][0].set_xlabel('Stimulus')
    else:
        for i in range(2):
            coef_axs[row][i].set_xticklabels([])

#fig 4c - linear RF
rf_axs = [fig.add_subplot(gs0[i, 3]) for i in range(nrows)]
[ax.imshow(rf[i], cmap='Greys_r', 
           vmin=-np.max(np.abs(rf[i])), 
           vmax=np.max(np.abs(rf[i]))) 
           for i, ax in enumerate(rf_axs)]
[(ax.set_xticks([]), ax.set_yticks([]), ) for i, ax in enumerate(rf_axs)]
rf_axs[0].set_title('Linear RF')
for ax in rf_axs:
    for spine in ax.spines.values():
        spine.set_edgecolor(lin_color)
        spine.set_linewidth(3)

#fig 4d - response ranked images
img_gs = [ gs0[i, 4:].subgridspec(2, 6, wspace=0, hspace=0.05) for i in range(nrows)]
img_axs = np.zeros((nrows, 2, 6)).tolist()
for row, gs in enumerate(img_gs):
    for i in range(2):
        for j in range(6):
            ax = fig.add_subplot(gs[i, j])
            ax.set_xticks([])
            ax.set_yticks([])
            img_axs[row][i][j] = ax
    
    # Top responses in the first row, bottom responses in the second row
    top_indices = [0, 1, 2, 3, 4, 5]
    bottom_indices = [-6, -5, -4, -3, -2, -1]
    
    for q, idx in enumerate(top_indices):
        img_axs[row][0][q].imshow(imgs[r1:r2, c1:c2, v_r_stim[:, row].argsort()[::-1][idx]], cmap='gray')
        for spine in img_axs[row][0][q].spines.values():
            spine.set_visible(False)  # Remove orange border

    for q, idx in enumerate(bottom_indices):
        img_axs[row][1][q].imshow(imgs[r1:r2, c1:c2, v_r_stim[:, row].argsort()[::-1][idx]], cmap='gray')
        for spine in img_axs[row][1][q].spines.values():
            spine.set_visible(False)  # Remove orange border

    # Add labels only for the first eigenmode
    if row == 0:
        img_axs[row][0][0].set_ylabel('exc.', fontsize=8)
        img_axs[row][1][0].set_ylabel('inh.', fontsize=8)

plt.savefig('PCA_example'+fn+'.pdf', 
                                bbox_inches='tight', transparent=True, 
                                dpi=2000)

#%% fig 4F other example population linear receptive fields
fn_labs = [_.split('/')[-1].split('.')[0] for _ in fns]
n_eigs = 25
fig, axs = plt.subplots(7, n_eigs, figsize=(8,2))
for i, fn in enumerate(fn_labs):
    rf_nm = fn.split('/')[-1].split('.')[0]
    #rf = np.load(eig_tuning_dir + 'rf_est_' + rf_nm + '.npy', )
    rf = np.load(eig_tuning_dir + 'eig_tune_rf_est_' + fn + '.npy')
    (r1, r2), (c1, c2) = rf_coords[rf_nm]
    #rf = rf[r1:r2, c1:c2]
    for ind in range(n_eigs):
        #put a very small annotatio nof the rf_nm below each row
        if ind ==0:
            axs[i][ind].annotate(rf_nm, (0, -0.2), xycoords='axes fraction', fontsize=2.5)
        a_rf = rf[ind]
        mxmn = np.max([-a_rf.min(), a_rf.max()])
        axs[i][ind].imshow(a_rf, vmin=-mxmn, vmax=mxmn, cmap='gray')
        axs[i][ind].set_xticks([])
        axs[i][ind].set_yticks([])
        #remove borders
        for spine in axs[i][ind].spines.values():
            spine.set_visible(False)

        # # plt.title(r'$R^2=$' + str(r2s_pc[ind].round(2)))
plt.tight_layout(pad=0, w_pad=0, h_pad=0)
plt.savefig('./linear_rfs_all.pdf', bbox_inches='tight', transparent=True, dpi=1000)
#%% Fig 4F SNR plot comparing neurons and mode SNR
mode_snr_da = xr.open_dataarray(eig_tuning_dir + "mode_snr_data.nc").sel(recording=fn)
neur_snr_da = xr.open_dataarray(f"{eig_tuning_dir}neuron_snr_data.nc").sel(recording=fn).dropna('neuron_index')
mean_mode_snr_stat = mode_snr_da[..., 0].values
std_mode_snr_stat = mode_snr_da[..., 1].values
# plot the mean and standard deviation of mode SNR
mean_mode_snr = mean_mode_snr_stat  # mean SNR values
std_mode_snr = std_mode_snr_stat    # standard deviation of SNR values
x_values = np.arange(len(mean_mode_snr)) + 1  # start index from 1
plt.figure(figsize=(3,3))
plt.errorbar(x_values, mean_mode_snr, yerr=std_mode_snr / np.sqrt(len(mean_mode_snr)), fmt='o-', color='k', 
             label='Eigenmode ' r'$\pm$' 'SE', capsize=1, elinewidth=1, markeredgewidth=1)
# Remove spines on the top and right
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)
# calculate the average of neuron SNR
mean_neur_snr = neur_snr_da.mean().values
# plot the average neuron SNR as a horizontal line
plt.axhline(mean_neur_snr, color='k', linestyle='--', label='Neuron avg.')
plt.legend()
plt.xlabel('Eigenmode Index')
plt.ylabel('SNR')
plt.savefig('./mode_snr_plot.pdf', bbox_inches='tight', transparent=True, dpi=1000)

#%% the ratio of mode to neuron snr
mode_snr_da = xr.open_dataarray(eig_tuning_dir + "mode_snr_data.nc")
neur_snr_da = xr.open_dataarray(f"{eig_tuning_dir}neuron_snr_data.nc")
ratios = []
for fn in fns:
    fn = fn.split('/')[-1].split('.')[0]
    neur_snr = neur_snr_da.sel(recording=fn).dropna('neuron_index').mean('neuron_index').values
    mode_snr = mode_snr_da.sel(recording=fn).dropna('mode_index').sel(statistic='mean')[:10].mean().values
    ratios.append(mode_snr/neur_snr)
print(f"The mean ratio of mode SNR to neuron SNR across recordings is: {np.mean(ratios):.4f}")

# %% 
r2_eig_tuning_da = xr.open_dataarray(eig_tuning_dir + "r2_eig_tuning_all.nc")
r2_neuron_tuning_da = xr.open_dataarray(eig_tuning_dir + "r2_neuron_tuning_all.nc")
neuron_snr_da = xr.open_dataarray(eig_tuning_dir + "neuron_snr_data.nc")
feature_types_order = ["img", "gabor", "dnn"]  
feature_labels = ["Linear model", "Simple + complex population", "DNN"]  
snr_thresh = 0.1  #SNR threshold
recordings = r2_eig_tuning_da.recording.values


#%% Fig 4E
rec = recordings[0]
sel_eig_da = r2_eig_tuning_da.sel(recording=rec)
sel_neuron_da = r2_neuron_tuning_da.sel(recording=rec)

snr_sel = neuron_snr_da.sel(recording=rec)
valid_neurons_mask = snr_sel > snr_thresh # if SNR is too low estimates are unstable.
sel_neuron_da = sel_neuron_da.sel(neuron_index=valid_neurons_mask)
plt.figure(figsize=(4,2), dpi=300, tight_layout=True)

for f_idx, ftype in enumerate(feature_types_order):
    eig_vals = sel_eig_da.sel(feature_type=ftype)
    neur_vals = sel_neuron_da.sel(feature_type=ftype)
    neur_mean = neur_vals.mean(dim="neuron_index")
    plt.plot(
        np.arange(len(eig_vals)) + 1,
        eig_vals,
        color=colors[ftype],  
        linestyle="-",
        marker=".",
        label=f"{feature_labels[f_idx]} (Eigenmode)"   # show legend only for the first recording
    )
    plt.axhline(
        y=neur_mean,
        color=colors[ftype],  
        linestyle="--",
        label=f"{feature_labels[f_idx]} (Neuron Avg.)"  # show legend only for the first recording
    )
#plt.legend(ncol=3, loc='center', bbox_to_anchor=(0.5, -0.5))
plt.yticks(np.arange(0, 1.25, 0.25))  # Set x-ticks to 0, 0.25, 0.5, 0.75, 1
plt.ylim(0, 1.0)
plt.xlim(0, 25)
plt.xlim(eig_vals.pc_index.min(), eig_vals.pc_index.max())
plt.xlabel("Eigenmode rank", fontsize=11)
plt.ylabel("Fraction variance \n explained " + r"($R^2$)", fontsize=11)
plt.savefig(f"eig_and_neur_correlation_{rec}.pdf", dpi=300, bbox_inches='tight')


#%% just to give the difference between the neuron and mode performance in text
snr_thresh = 0.1
diffs = []
for i, rec in enumerate(recordings):

    sel_eig_da = r2_eig_tuning_da.sel(recording=rec)
    sel_neuron_da = r2_neuron_tuning_da.sel(recording=rec)
    snr_sel = neuron_snr_da.sel(recording=rec)
    valid_neurons_mask = snr_sel > snr_thresh
    # Keep only valid neurons (high enough SNR)
    sel_neuron_da = sel_neuron_da.sel(neuron_index=valid_neurons_mask)
    neur_mean = sel_neuron_da.mean(dim='neuron_index')
    mode_mean = r2_eig_tuning_da.sel(recording=rec)[..., :10].mean('pc_index')
    diff = mode_mean-neur_mean
    diffs.append(diff)

diff = np.array(diff)
print("Mode-neuron mean difference performance R^2:", 
    {feature: value for feature, value in zip(['img', 'gabor', 'dnn'], diff)})

# %%
