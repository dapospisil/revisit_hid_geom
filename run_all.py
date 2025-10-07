#%%
#!/usr/bin/env python3
"""
Driver script to reproduce all data and figures.
"""
import os
import subprocess
import time  # for timing each step

def run_script(script_path, description):
    """
    Run a Python script, print its purpose, and report elapsed time.
    """
    print(f"Running {description} ({script_path})")
    
    # Check if script exists before trying to run it
    script_abspath = os.path.abspath(script_path)
    if not os.path.exists(script_abspath):
        print(f"ERROR: Script not found: {script_abspath}")
        print(f"Skipping {description}")
        return False
    
    start = time.time()

    # run in the script's own directory so relative paths still work
    script_dir = os.path.dirname(script_abspath)
    try:
        subprocess.run(
            ["python", script_abspath],
            check=True,
            cwd=script_dir
        )
        print(f"→ done in {time.time()-start:.1f}s\n")
        return True
    except subprocess.CalledProcessError as e:
        print(f"ERROR: Script failed with return code {e.returncode}")
        print(f"Skipping {description}")
        return False
    except Exception as e:
        print(f"ERROR: Unexpected error running script: {e}")
        print(f"Skipping {description}")
        return False

def run_script(script_path, description):
    """
    Run a Python script, print its purpose, and report elapsed time.
    """
    print(f"Running {description} ({script_path})")
    start = time.time()

    # run in the script’s own directory so relative paths still work
    script_abspath = os.path.abspath(script_path)
    script_dir    = os.path.dirname(script_abspath)
    subprocess.run(
        ["python", script_abspath],
        check=True,
        cwd=script_dir
    )

    print(f"→ done in {time.time()-start:.1f}s\n")
    return True


def main():
    # Data conversion: creates processed xarray files in data/stringer_2019/processed_data/
    run_script("data/convert_stringer_mat_to_xr.py", "convert .mat to xarray")  # errors now caught

    # SN covariance estimation: saves to data/stringer_2019/processed_data/stringer_sn_covs/
    run_script("data/est_mean_SN_cov_stringer_data.py", "estimate mean signal and noise covariances")

    # Fig 3 data: generates mom_est.nc, mom_dist.nc, str_pt_estimates_all.csv
    run_script("figures/fig3/est_sig_eig_spec_data.py", "compute eigenmoments & power-law fits")

    # Fig 3 CIs: produces BPL sims in figures/fig3/bpl2_sims/
    run_script("figures/fig3/bpl_ci_data.py", "compute BPL confidence intervals")

    # Fig 2 data: matched cov sims, outputs to figures/fig2/meme_vs_cvpca_pl_est_match_str_sim/
    run_script("figures/fig2/match_stringer_cov_sims_data.py", "run matched covariance simulations")

    # Fig 2 small sims: outputs small_power_law_sims.nc and params.csv
    run_script("figures/fig2/small_power_law_sims_data.py", "small power-law simulations data")

    # Fig 4 data: generates eigenmode tuning data in processed_data/eig_tuning/
    run_script("figures/fig4/eigenmode_tuning_data.py", "compute eigenmode tuning data")

    # Supp Fig S1: spike eigenvalue comparison plots
    #run_script("figures/figS1/spike_eig_beyond_rank.py", "Supplement Fig S1 plots")

    # Supp Fig S2: chi-squared test plots, saves chi_squared_eig_mom_fits.pdf
    run_script("figures/figS2/chi2_test_eigmom.py", "Supplement Fig S2 plots")

    # Supp Fig S6 data: match_rec_cov sims data
    run_script("figures/figS6/match_rec_cov_sims_data.py", "Supplement Fig S6 data")

    # Supp Fig S7: SNR plots for all recordings
    run_script("figures/figS7/snr_plots_all_rec.py", "Supplement Fig S7 plots")

    # Supp Fig S9: mode tuning performance plots
    run_script("figures/figS9/pred_eigmode_tuning_performance.py", "Supplement Fig S9 plots")

    # Supp Figs S3–S5: alternative eigenspec fits & plots
    run_script("figures/figS345/fit_alternative_eigenspec.py", "Supplement Figs S3–S5 plots")

    # Fig 2 figures: matched sims and small sims plots
    run_script("figures/fig2/match_stringer_cov_sims_fig.py", "Figure 2 matched sim plots")
    run_script("figures/fig2/small_power_law_sims_fig.py", "Figure 2 small sims plots")

    # Fig 3 figures: eigen-spec panels
    run_script("figures/fig3/est_sig_eig_spec_figs.py", "Figure 3 panels")

    # Fig 4 figures: eigenmode tuning panels
    run_script("figures/fig4/eigenmode_tuning_fig.py", "Figure 4 panels")

    # Supp Fig S6 figures: cross-corr and other plots
    run_script("figures/figS6/match_rec_cov_sims_figs.py", "Supplement Fig S6 panels")

    print("All steps completed successfully.")

if __name__ == "__main__":
    main()

# %%
