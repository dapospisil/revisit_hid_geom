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
# Data paths
data_dir = '../../data/stringer_2019/'
orig_data_dir  = data_dir + 'orig_stringer2019_data/'
resp_data_dir  = data_dir + 'processed_data/neural_responses/'
eig_tuning_dir = data_dir + 'processed_data/eig_tuning/'

resp_files = [
    fn for fn in os.listdir(resp_data_dir)
    if 'natimg2800_M' in fn and 'raw' in fn and '.nc' in fn
]

imgs = sio.loadmat(orig_data_dir + 'images_natimg2800_all.mat')['imgs']

#two examples from supplementary figure
fn_lbl = 'raw_natimg2800_M160825_MP027_2016-12-14'
#fn_lbl = 'raw_natimg2800_M170717_MP033_2017-08-20'
fn_lbls = [ 'raw_natimg2800_M170717_MP033_2017-08-20', 'raw_natimg2800_M160825_MP027_2016-12-14',]
modes = [0, 1]
for i, (fn_lbl, mode) in enumerate(zip(fn_lbls, modes)):

    r = xr.open_dataset(resp_data_dir + fn_lbl + '.nc')['resp']
    n_rep, n_stim, n_neur = r.shape

    # --- Crop images using ROI
    (r1, r2), (c1, c2) = rf_coords[fn_lbl]
    max_dist = np.max([r2-r1, c2-c1])
    cropped = imgs[r2 - max_dist:r2, c2 - max_dist:c2, r.coords['stim']]
    cropped = cropped.transpose(2, 0, 1)


    filters_gabor, gabor_params = em.make_gabor_filters(img_size=max_dist, overlap_factors=[1, 1., 1.])
    filters_gabor = np.concatenate([np.ones((1, max_dist, max_dist)), filters_gabor], axis=0)
    gabor_data = np.array([[np.sum(im * f) for f in filters_gabor] for im in cropped])
    gabor_data_sq = gabor_data[:, 1::2]**2 + gabor_data[:, ::2][:, 1:]**2 #adding up two phases (quadrature pairs), skipping mean
    #mean substract gabor_data_sq
    gabor_data_sq = gabor_data_sq - gabor_data_sq.mean(axis=0)
    gabor_data_sq = np.concatenate([gabor_data, gabor_data_sq], axis=1)
    # Normalize gabor_data_sq by the variance over stimuli
    gabor_data_sq_var = gabor_data_sq.var(axis=0)
    gabor_data_sq /= gabor_data_sq_var**0.5


    # Prepare Gabor parameter DataFrame
    gabor_params = np.concatenate([np.zeros((1, gabor_params.shape[1])), gabor_params], axis=0)
    gabor_params_1 = np.concatenate([gabor_params, np.zeros((gabor_params.shape[0], 1))], axis=1)
    gabor_params_2 = np.concatenate([gabor_params[1::2], np.ones((gabor_params[1::2].shape[0], 1))], axis=1)
    gabor_params_combined = np.concatenate([gabor_params_1, gabor_params_2], axis=0)
    gabor_df = pd.DataFrame(gabor_params_combined, columns=['scale', 'step_x', 'step_y', 'theta', 'phase', 'sq'])


    eig_tuning = np.load(eig_tuning_dir + 'hat_eigmodes_tuning_' + fn_lbl + '.npy').mean(0)
    if i==0:
        resp = eig_tuning[:, mode]#arbitrary, I prefer positive on large scale
    else:
        resp = -eig_tuning[:, mode]

    n_lin = int((gabor_params_combined[:, -1]==0).sum())
    beta_gab = np.linalg.lstsq(gabor_data_sq, resp, rcond=None)[0]
    lin_filt = np.sum(beta_gab[:n_lin, None, None] * filters_gabor[:n_lin], 0)
    plt.figure()
    plt.imshow(lin_filt, cmap='gray');plt.colorbar()

    gabor_weights_df = gabor_df.copy()
    gabor_weights_df['beta'] = beta_gab

    import matplotlib.gridspec as gridspec

    # ------------------------------------------------------------------
    # Formatting helpers
    # ------------------------------------------------------------------
    heat_scales   = [0.25, 0.5]          # rows 0‑1
    line_scale    = 1.0                  # row 2
    thetas = [0, 45, 90, 135]            # Orientation degrees
    cmap          = 'bwr'                # diverging
    label_kw      = dict(fontsize=12, rotation=0, labelpad=40, va='center')

    # ------------------------------------------------------------------
    # Prepare the figure grid (made tighter)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(5, 5), dpi=300)
    gs  = gridspec.GridSpec(
        nrows=3, ncols=len(thetas),
        height_ratios=[1, 1, 1],
        hspace=0., wspace=0.1
    )

    # ------------------------------------------------------------------
    # Heat‑maps for scale = 0.25 and 0.5
    # ------------------------------------------------------------------
    for row, scale in enumerate(heat_scales):

        sub = gabor_weights_df.loc[
            (gabor_weights_df['sq'] == 1) & (gabor_weights_df['scale'] == scale)
        ].drop(columns=['sq', 'phase'])
        da  = sub.set_index(['theta', 'step_y', 'step_x'])[['beta']].to_xarray()

        vlim = np.abs(da.beta.values).max()
        extent = [
            float(da.step_y.max()),
            float(da.step_y.min()),
            float(da.step_x.max()),
            float(da.step_x.min())
        ]

        for col, theta in enumerate(thetas):
            ax = fig.add_subplot(gs[row, col])
            im = ax.imshow(
                da.isel(theta=col)['beta'].values[::-1],
                cmap=cmap, vmin=-vlim, vmax=vlim,
                origin='lower',
                extent=extent
            )
            ax.set_xticks([]);  ax.set_yticks([])

            if col == 0:
                ax.set_ylabel(f'Scale={scale}', fontsize=12, rotation=90, labelpad=15, va='center')
            if col == len(thetas)-1:
                cax = fig.add_axes([
                    ax.get_position().x1 + 0.01,
                    ax.get_position().y0,
                    0.02,
                    ax.get_position().height
                ])
                cbar = plt.colorbar(im, cax=cax, orientation='vertical')
                if row == 0:
                    cbar.ax.set_ylabel(r'$\beta$', rotation=0, labelpad=15)

    # ------------------------------------------------------------------
    # ❷  Line plot for scale = 1
    # ------------------------------------------------------------------
    ax_line = fig.add_subplot(gs[2, :])
    beta_gab_mode = gabor_weights_df[
        (gabor_weights_df['sq'] == 1) &
        (gabor_weights_df['scale'] == line_scale)
    ].copy()

    beta_gab_mode = beta_gab_mode.drop(columns=['sq', 'phase'])
    beta_gab_da = beta_gab_mode.set_index(['theta', 'step_x', 'step_y'])[['beta']].to_xarray()

    abs_max = np.max(np.abs(beta_gab_da.beta.values))*1.1
    ax_line.plot(
        np.rad2deg(beta_gab_da['beta'].mean(dim=['step_x', 'step_y']).theta.values),
        beta_gab_da['beta'].mean(dim=['step_x', 'step_y']).values,
        marker='o', color='black'
    )
    ax_line.axhline(0, color='black', linestyle='--', linewidth=1)
    ax_line.set_xticks(thetas)
    ax_line.set_xticklabels([f'{theta}°' for theta in thetas])
    ax_line.set_xlabel('Orientation (degrees)')
    ax_line.set_ylabel('Scale=1 \n' r'$\beta$' , fontsize=12, rotation=90, labelpad=15, va='center')
    ax_line.set_ylim([-abs_max, abs_max])
    ax_line.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    plt.savefig(f'./gabor_wts_vis_{fn_lbl}_mode{mode}.png', dpi=300, bbox_inches='tight')

    top_n = 6    # Create a figure with subplots
    fig, axes = plt.subplots(2, top_n, figsize=(15, 6),dpi=300)

    # Rank the responses
    sorted_indices = np.argsort(resp)

    # Get indices of the top_n largest and smallest responses
    top_indices = sorted_indices[-top_n:][::-1]  # Reverse to have highest as 1
    bottom_indices = sorted_indices[:top_n]

    # Loop through top_n examples for top responses
    for j in range(top_n):
        # Top responses
        idx_top = top_indices[j]
        img_top = cropped[idx_top]  # Get the image
        ax_top = axes[0, j]  # Get the corresponding subplot axis
        ax_top.imshow(img_top, cmap='gray')  # Show the image in grayscale
        ax_top.axis('off')  # Hide the axis
        response_top = resp[idx_top]

        # Bottom responses
        idx_bottom = bottom_indices[j]
        img_bottom = cropped[idx_bottom]  # Get the image
        ax_bottom = axes[1, j]  # Get the corresponding subplot axis
        ax_bottom.imshow(img_bottom, cmap='gray')  # Show the image in grayscale
        ax_bottom.axis('off')  # Hide the axis
        response_bottom = resp[idx_bottom]

    # Add labels to the first image in each row
    axes[0, 0].set_ylabel('exc.', fontsize=12, rotation=0, labelpad=0, ha='center', va='center')
    axes[1, 0].set_ylabel('inh.', fontsize=12, rotation=0, labelpad=0, ha='center', va='center')

    # Adjust layout to make images closer together
    plt.subplots_adjust(wspace=0.05, hspace=0.1)

    # Set the overall title for the figure
    plt.savefig(f'./top_bot_imgs_{fn_lbl}_mode{mode}.png', dpi=300, bbox_inches='tight')
