#%%  Stringer-2019: eigen-mode SNR vs. single-neuron SNR  ----------------------
from pathlib import Path
import math
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr

#–– paths ---------------------------------------------------------------------
ROOT     = Path('../../data/stringer_2019')
RESP_DIR = ROOT/'processed_data/neural_responses'
EIG_DIR  = ROOT/'processed_data/eig_tuning'

#–– recordings ---------------------------------------------------------------
recordings = sorted(p.stem for p in RESP_DIR.glob('raw_natimg2800*.nc'))
if not recordings:
    raise RuntimeError(f'No raw_natimg2800*.nc files in {RESP_DIR}')

#–– SNR data ------------------------------------------------------------------
mode_snr  = xr.open_dataarray(EIG_DIR/'mode_snr_data.nc')
neur_snr  = xr.open_dataarray(EIG_DIR/'neuron_snr_data.nc')

#–– figure grid ---------------------------------------------------------------
n_cols = 4
n_rows = math.ceil(len(recordings) / n_cols)
fig, axs = plt.subplots(n_rows, n_cols, figsize=(3*n_cols, 2.7*n_rows),
                        sharex=True, sharey=True)

#–– per-recording panels ------------------------------------------------------
for i, rec in enumerate(recordings):
    ax = axs.flat[i]

    m  = mode_snr.sel(recording=rec, statistic='mean')
    se = mode_snr.sel(recording=rec, statistic='sd') / np.sqrt(len(m))
    x  = np.arange(1, len(m)+1)

    # give labels only once (i == 0) so the legend has two entries
    lbl_mode  = 'Mode SNR ± SE'   if i == 0 else None
    lbl_neur  = 'Neuron SNR mean' if i == 0 else None

    ax.errorbar(x, m, yerr=se, color='royalblue', marker='o',
                markersize=3, linewidth=1, elinewidth=.9, capsize=1.5,
                label=lbl_mode)
    ax.axhline(neur_snr.sel(recording=rec).dropna('neuron_index').mean(),
               color='firebrick', linewidth=1.1, label=lbl_neur)

    ax.set(title=rec.replace('raw_natimg2800_', ''),
           xlim=(.5, 25.5), ylim=(0, 2.6))
    ax.spines[['right', 'top']].set_visible(False)
    ax.grid(alpha=.8, linestyle='--', linewidth=.4)

#–– legend -------------------------------------------------------------------
handles, labels = axs.flat[0].get_legend_handles_labels()   # now has two items
fig.legend(handles, labels, loc='lower center',
           ncol=1, fontsize=8, frameon=False,
           bbox_to_anchor=(0.2, 0.8))


#–– clean empty panels ------------------------------------------------------
for ax in axs.flat[len(recordings):]:
    ax.remove()

#–– axis labels & legend ----------------------------------------------------
label_ax = axs[-1, 0] if isinstance(axs, np.ndarray) and axs.ndim == 2 else axs.flat[0]
label_ax.set(xlabel='Eigenmode index', ylabel='SNR')
label_ax.set_xticks(range(5, 26, 5))
label_ax.set_yticks(np.arange(0, 3, .5))

plt.tight_layout(rect=[0.05, 0.07, 0.98, 0.95])
plt.savefig('all_recordings_mode_vs_neuron_SNR.pdf',
            dpi=600, bbox_inches='tight', transparent=True)

# %%
