# Code: Revisiting the high-dimensional geometry of population responses in visual cortex

## Overall organization of code
Top level directory is: ./revisit_hid_geom/. The three directories below it are:

- `src/` 
    - contains the main functions used to analyse and simulate, including the cvPCA estimator and MEME estimator. 

- `data/` 
    - contains large data files and the scripts for slower data processing steps. In `stringer_2019` is the original data from the paper in the folder `orig_stringer2019_data`. `processed_data` is the processed data from the original data using scripts in this folder. 

- `figures/` 
    - Has a folder for each figure in the paper and appendix and within each are scripts that either generate figures or data. The data scripts have '_data' appended to them and take a non-neglibible amount of time to run and then save processed data or simulation results directly into the figure folder.  The figure files have '_fig' appended to them and they read in this processed data to generate figures for the paper. The comments in these figure scripts indicate the panel being saved (e.g., Fig 2A). 

The 'run_all.py' files is a script that will reproduce all results from scratch given stringer data is downloaded `'./stringer_2019/orig_stringer_2019_data/'`. If you don't want to run all these processes please download https://uofi.box.com/s/pneqydwrbqdnhiqvwzbajrjcb84x14ov which is this same project folder but with all files already generated.


## Detailed description of how to reproduce results from paper
### Processing raw data
1. Download original data from:
[Recordings_of_ten_thousand_neurons_in_visual_cortex_in_response_to_2800_natural_images](https://figshare.com/articles/dataset/Recordings_of_ten_thousand_neurons_in_visual_cortex_in_response_to_2_800_natural_images/6845348)
to  folder: `'./stringer_2019/orig_stringer_2019_data/'`

2. Run
`'./data/convert_stringer_mat_to_xr.py'`
to convert from the .mat format to xarray dataset format.
    -  Files are saved to: `'./stringer_2019/processed_data/neural_responses/'` 

### Estimating signal and noise covariance matrices
For simulations we need estimates of signal and noise covariance from the original data, run: `'./data/est_mean_SN_cov_stringer.py'` saves to: `'./processed_data/stringer_sn_covs/'`. (~4 hour to run, 64 GB RAM 16 cores, Apple M3 Max)

### Figures

#### Figure 1: 
Conceptual figure describing issues involved in estimating eigenspectra. No data files needed.

#### Figure 3:
Estimates of power-laws from neural data (this has to be run before Figure 2 scripts because those simulations are based on estimates of the eigenspectra of the neural data). In `'figures/fig3/'`
1. `'est_sig_eig_spec_data.py'`
first calculates eigenmoments and bootstrap samples of eigenmoments
saved in folder respectively as 
`'./mom_est.nc'` and `'./mom_dist.nc'` (~1 hour to run).
then estimates power laws using cvPCA and power laws and broken powerlaws using MEME. Saves these in csv
`'str_pt_estimates_all.csv'`
2. Then for confidence intervals we use 
`'bpl_ci_data.py'`
that saves to:
`'bpl2_sims'` (a day or so to run)
then used in `'est_sig_eig_spec_figs.py'`
3. `'single_neuron_lin_rf_data.py'` estimates single neuron linear RFs. These are saved to: `'./stringer_2019/processed_data/eig_tuning/'` prepended with `'neur_rf_est_'`.


#### Figure 2:
Multivariate normal simulations from true power-laws.
1. `'small_power_law_sims_'` run small simulations (~100 neurons) to demonstrate differences between MEME and cvPCA saves to: `'small_power_law_sims_params.csv'` and `'small_power_law_sims.nc'`  respectively the parameters of the fits and the eigenspectra of ground truth and estimates.
2. `'match_stringer_cov_sims_data'` run simulations matching signal and noise covariance from original data saves files to `'meme_vs_cvpca_pl_est_match_str_sim'` (~24 hours to run).



#### Figure 4:

1. `'eigenmode_tuning_data.py'` generates the data that is the basis of all Figure 4. Because these files are large they are saved to: 
`'./stringer_2019/processed_data/eig_tuning/'`. These are analyses of the 7 natural image response recordings, they are prepended with the following strings:
    - `'sp_cov_stim_u_r_` and `'sp_cov_neur_u_r_` for singular vectors of the estimated stimulus and neural signal response covariance matrices respectively.
    - `'eig_rf_est_`, `'eig_lin_resp_'`, `'eig_pc_r2_est_'` for the top N eigenmodes these are the estimated linear RF weights, the responses of these filters, and R2 values of their predictions.
(~30 minutes to run)

2. `'eigenmode_tuning_figs.py'` generates all the figures in Figure 4. 

Note that getting responses from sensorium DNN is a bit of a pain. Pull [sensorium github code](https://github.com/sinzlab/sensorium) then include the file get_stringer_img_resp.ipynb in the figure 4 folder into the model_tutorial folder of the sensorium code.


