# Young Stars Detrending - YSD

This repository contains tools to download and detrend young star light-curves for exoplanetary searches, including LOWESS-detrending, peak-cutting and interpolation of stellar trends over potential transits. The newest version also includes improved cleaning of spacecraft systematics.

If you encounter any issues, please just raise an issue here or email me at m.battley@qmul.ac.uk

# Using the code

## Recommended

The most up to date and easiest way to use the code is using the **'ffi_lowess_detrending_streamlined_with_new_cleaning.py'** file. To make it work:

\- Download the full repository to your machine and unzip the angle_bad_times and bad_times_txt folders

\- Install the dependencies seen in the top of the file (most quite simple, e.g. astropy, scipy, pandas, numpy, + lightkurve)

\- Add your target(s) of interest into the target_ID_list in the INPUTS. You can also set which sectors you want to search here, or set multi_sector = True to get all available data (but this can take a while if lots of short-cadence data exists!)

\- Set it running!

\- Any issues, feel free to reach out to me at **m.battley@qmul.ac.uk**

This new version of the YSD code includes improved cleaning of scattered light and times of spacecraft systematics, and defaults to searching the lowest cadence data for all available sectors of TESS data, so is preferred to the original version.

## Archival versions

The are two additional ways to run the code if you want a simpler version, but these are now a little outdated:

1\. Using ffi\_lowess\_detrending\_single\_lc\_function.py: This is a python function, allowing simple adjustments to be made in the control line without having to take a deep-dive into the code. Once the script has been run, the function can be called as lowess\_detrend() from the command line. This does not include the new cleaning methods.

2\. Using ffi\_lowess\_detrending\_simplified.py: This is a simplified version of the Python script used in Battley, Pollacco & Armstrong (2020), which also allows for injection of planet signals. Note that this is now slightly outdated.

Running any of these codes without changing any inputs should give an example detrending of DS Tuc A, showing the automatic recovery of DS Tuc A b/ TOI 200.01, the first young exoplanet discovered by TESS.

# Inputs/outputs:

**Inputs to the main function:**

\- save\_path: String. Your local load/save folder. If not supplied will just work from your current directory

\- sector: Integer. TESS Sector number - only used if multi_sector == False

\- multi\_sector: True/False/\[List of sectors]. False for a single TESS sector; True gets all available sectors

\- target\_ID\_list: List of integers. TIC number(s) to search around e.g. \[410214986]

\- pipeline: String. Pipeline that lc is from. 'shortest_cadence'  is recommended, which gets the shortest cadence available for each TESS sector. Can also be '2min', 'SPOC-FFI', 'QLP', 'DIA', etc

\- detrending: String. Detrending method of choice - recommended is 'lowess-partial' for best performance. Full options are 'lowess\_full' or 'lowess-partial' 

\- use\_peak\_cut: True/False. If 'TRUE' automatically cuts the peaks and troughs in sharply evolving light-curves. May require tuning for prominence/expected length

\- binned: True/False. Only needed for additional pahse-folded plots. Off by default

\- transit\_mask: True/False. Allows for transit masking while detrending takes place. If True, also required the user to adjust the hard-coded values in the 'Apply transit mask' section

\- find\_freq: True/False. Enables the 'find\_freqs' function, which removes the typical 13.5day TESS periodicity and returns the first three strongest periods in the data using a Lomb-Scargle search

\- interpolate\_ove\r_transit: True/False. Allows for interpolation over a transit of interest to preserve better transit shape - adjust the hard-coded values in the 'Interpolate over transit' section. Can be a bit buggy in high-cadence data

\- injected\_planet: True/False. Leftover from a previous version, so untested in newest version. Off by default

\- n\_bins: Integer. Number of bins for lowess detrending. A default of 30 for a 15hr bin is recommended for most youn stars. Automatically shifted to 15-20 bins for very short rotation periods

\- find\_freq: True/False. Can be toggled on to save the three highest (non-alias) periods from a Lomb-Scargle search of the periodicity before detrending

\- remove\_flares: True/False. Can be toggled on to remove flares from the light-curves

\- remove\_scaterred\_light: True/False. Applies new scattered light cleaning - on by default

\- max_per: True/False. Can be replaced with a number to increase the maximum planet period searched for in the BLS, which otherwise defaults to half the length of the longest sector.

**Outputs:**

\- XXX\_lc\_data.csv: original, detrended and detrending light-curves saved to file

\- XXX\_periodogram_data.csv: periodogram data

\- XXX - Full eyeballing fig multi-sector run.png: Main eyeballing plot (also displayed as interactive plot if in interactive mode)

\- Period_info_table_general_targets.csv: Main BLS results for each star, including: TIC,	Sectors,	Max log likelihood,	Max log likelihood Period (P),	Epoch of Max (t0),	Depth of max (depth),	Duration of Max (t_dur),	2nd highest period,	epoch2,	3rd Highest Period,	epoch3,	Rotation Period

Assorted plots are also made during the running of this code, but are hopefully self-explanatory

# Citing YSD

If this code is useful to your work, please cite [Battley, Pollacco & Armstrong (2020)](https://scixplorer.org/abs/2020MNRAS.496.1197B/abstract)

Many thanks to Dr Cynthia Ho and Dr Ed Gillen for their contributions to the momentum dump cleaning and flare removal aspects.
