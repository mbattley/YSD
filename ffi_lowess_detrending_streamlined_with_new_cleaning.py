#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr 29 14:41:34 2019
Applies lowess-based detrending pipeline to lcs which can come from a variety of sources (TESS, K2 etc)
@author: phrhzn
"""

#import batman
import scipy
import time as time_track
import pickle
#import random
import scipy.fftpack
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import astropy.units as u
import statsmodels.api as sm
import lightkurve
from lightkurve import search_lightcurve
from scipy import stats, interpolate
from scipy.signal import find_peaks
from astropy.timeseries import LombScargle
from astropy.timeseries import BoxLeastSquares
from astropy.io import ascii
from astropy.table import Table
from remove_tess_systematics import clean_tess_lc
from utility_belt import find_freqs, estimate_tess_noise
from statsmodels.nonparametric.smoothers_lowess import lowess
from lc_download_methods import diff_image_lc_download, two_min_lc_download, eleanor_lc_download, raw_FFI_lc_download, get_lc_from_fits

######################## Set font sizes ####################
SMALL_SIZE = 8
MEDIUM_SIZE = 12
BIGGER_SIZE = 16

plt.rc('font', size=MEDIUM_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=BIGGER_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=BIGGER_SIZE)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
plt.rc('ytick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

############################################################

def medsig(a):
    '''Compute median and MAD-estimated scatter of array a'''
    med = np.nanmedian(a)
    sig = 1.48 * np.nanmedian(abs(a-med))
    return med, sig


def remove_flares_using_data(t,y,e,sectors,expts, mask_flares_flag, nsig=[5,0.1], smoothfac=30):

    """
    Remove flares from the data using sigma clipping and a median filter.
    """
    if len(nsig)==2:
        nsig.append(smoothfac)
    yf, mask_flares_flag = remove_flares_func(t, y, mask_flares_flag, nsig2clip=nsig[0], smoothfac=nsig[2], nsig_lower=nsig[1], do_plot=False)
    l = np.isfinite(yf)
    return t[l], yf[l], e[l], sectors[l], expts[l], mask_flares_flag


def remove_flares_func(t, f, mask_flares_flag, nsig2clip=5, smoothfac=3, nsig_lower=0.1, inspect_plot=False, figno=99):

    """
    Remove flares from the data using sigma clipping and a median filter.
    
    Parameters
    ----------
    t : array
        Time array
    f : array
        Flux array
    mask_flares_flag : array
        Array of flares times for later plotting
    nsig2clip : float
        Number of sigma above which to clip
    smoothfac : float
        Factor by which to smooth the light curve before clipping
    nsig_lower : float
        Number of sigma above 'smooth' to which we stop removng outliers
    do_plot : bool
        Plot the light curve
    inspect_plot : bool
        Pause to inspect plot
    figno : int
        Figure number
    
    Returns
    -------
    yf : array
        Flare-free flux array
    mask_flares_flag : array
        Array of flares times for later plotting
        """
        
    # # smooth the light curve
    # dw = np.nanmedian(t[1:]-t[:-1])
    # nmed = int(2.0 / (smoothfac*dw))
    # if nmed % 2 == 0:
    #     nmed += 1
    # tmp = f.flatten()
    # smooth = sp.signal.medfilt(tmp, nmed)
    
    # smooth the light curve
    dw = np.nanmedian(np.diff(t))
    nmed = int(2.0 / (smoothfac*dw))
    if nmed % 2 == 0:
        nmed += 1
    tmp = f.flatten()
    
    #Break the light curve at data gaps and filter each chunk individually
    break_indices = np.where(np.diff(t) > 1)[0] + 1
    tmp_split = np.split(tmp, break_indices)
    
    smooth = []
    for arr in tmp_split:
        smooth.append(scipy.ndimage.median_filter(arr, nmed, mode='nearest')) #Use this instead of sp.signal, as this will prevent zero padding
        # smooth.append(sp.ndimage.median_filter(arr, nmed, mode='constant', cval=1.))
    
    smooth = np.concatenate(smooth)
    
    # get residuals
    resid = tmp - smooth
    # get median and sigma of residuals
    mm, sig = medsig(resid[(resid!=0.0)])
    # select data points which lie more than 'nsig2clip' sigma from the smoothed version of the spectra (upwards only!)
    for i in range(len(tmp)):
        if tmp[i] > (smooth[i] + nsig2clip*sig):
            # Mask containing the indices of all points identified in flares to generate a flag that will be used to assess transits validity
            mask_flares_flag.append(t[i])
            # remove data from before and after outliers until back at 'nsig_lower' sigma above 'smooth'
            for j in range(i,min(i+500,len(tmp))):
                if tmp[j] < smooth[j] + nsig_lower*sig:
                    break
                tmp[j] = np.nan
            for j in range(i,max(0,i-500),-1):
                if tmp[j] < smooth[j] + nsig_lower*sig:
                    break
                tmp[j] = np.nan

    # remove any left over data more than e.g. 5 sig from median of remaining data
    mm, sig = medsig(tmp)
    tmp[tmp > mm+5*sig] = np.nan

    return np.reshape(tmp, f.shape), mask_flares_flag


def check_quality(qual_bin, indices):
    '''Check if specific bits equal to 1'''
    return any(qual_bin[-i] == '1' for i in np.array(indices))

def phase_fold_plot(t, lc, period, epoch, target_ID, save_path, title, binned = False, binsize=15):
    """
    Phase-folds the lc by the given period, and plots a phase-folded light-curve
    for the object of interest
    """
    phase = np.mod(t-epoch-period/2,period)/period 
    
    phase_fold_fig  = plt.figure()
    plt.scatter(phase, lc, c='k', s=2)
    plt.title(title)
    plt.xlabel('Phase')
    plt.ylabel('Normalized Flux')
    if binned == True:
        binned_phase, binned_lc = bin(phase, lc, binsize=binsize, method='mean')
        plt.scatter(binned_phase, binned_lc, c='r', s=4)
#    plt.savefig(save_path + '{} - Phase folded by {} days.png'.format(target_ID, period))
    plt.show()
#    plt.close(phase_fold_fig)
 
 
def bin(time, flux, binsize=15, method='mean'):
    """Bins a lightcurve in blocks of size `binsize`.
    n.b. based on the one from eleanor
    The value of the bins will contain the mean (`method='mean'`) or the
    median (`method='median'`) of the original data.  The default is mean.
    Parameters
    ----------
    binsize : int
        Number of cadences to include in every bin.
    method: str, one of 'mean' or 'median'
        The summary statistic to return for each bin. Default: 'mean'.
    Returns
    -------
    binned_lc : LightCurve object
        Binned lightcurve.
    Notes
    -----
    - If the ratio between the lightcurve length and the binsize is not
      a whole number, then the remainder of the data points will be
      ignored.
    """
    available_methods = ['mean', 'median']
    if method not in available_methods:
        raise ValueError("method must be one of: {}".format(available_methods))
    methodf = np.__dict__['nan' + method]

    n_bins = len(flux) // binsize
    indexes = np.array_split(np.arange(len(time)), n_bins)
    binned_time = np.array([methodf(time[a]) for a in indexes])
    binned_flux = np.array([methodf(flux[a]) for a in indexes])

    return binned_time, binned_flux

def find_first(item, vec):
    """return the index of the first occurence of item in vec"""
    for i, sector in enumerate(vec):
        if item == vec[i]:
            return i
    return -1

def clean_scattered_light_via_angle_bad_times(lc,sector,camera,moon=True,plot_lc=False):
    if moon == True:
        bad_times_df = pd.read_csv('./angle_bad_times/S{}_angle_bad_times_with_moon.csv'.format(int(sector)))
    else:
        bad_times_df = pd.read_csv('./angle_bad_times/S{}_angle_bad_times_no_moon.csv'.format(int(sector)))
    bad_times_for_target = bad_times_df[str(camera)]
    for_removal = np.any(np.abs(lc.time.value[:, None] - np.array(bad_times_for_target)) < 0.015, axis=1)
    lc_angle_clean = lc[~for_removal]
    
    if plot_lc == True:
        plt.figure()
        plt.scatter(lc.time.value,lc.flux.value,s=1,c='r',label='Original LC')
        plt.scatter(lc_angle_clean.time.value,lc_angle_clean.flux.value,s=1,c='k',label='LC after angle clenaing')
        plt.legend()
    
    return lc_angle_clean  


def mom_centr_cuts(lc_in, author, sliding_window=True, unflattened_sigmaclip=True, quadratic_sigmaclip=True, lowess_sigmaclip=True):
    '''Apply cuts to light curve data based on mom centrs
    Inputs:
        - lc_in: input light curve in the form of a lk.LightCurve object
        - author: str, one of ['QLP', 'SPOC', 'TESS-SPOC']
        - sliding_window: bool, whether to implement sliding window cleaning
        - unflattened_sigmaclip: bool, whether to sigma clip the unflattened mom centrs
        - quadratic_sigmaclip: bool, whether to sigma clip the quadratic-flattened mom centrs
        - lowess_sigmaclip: bool, whether to sigma clip the lowess-flattened mom centrs
    Output:
        - lc_out: resulting lk.LightCurve object after cleaning
    '''
    
    lc_out = lc_in.copy()
    
    #Remove data with no mom_centr values
    if author == 'SPOC' or author == 'TESS-SPOC':
        mom_centr_mask = (np.isnan(lc_out.mom_centr1.value)) | (np.isnan(lc_out.mom_centr2.value))
    else:
        mom_centr_mask = (np.isnan(lc_out.sap_x.value)) | (np.isnan(lc_out.sap_y.value))
    lc_out = lc_out[~mom_centr_mask]
    
    
    if len(lc_out) > 0:
        
        if author == 'QLP':
            mom_centr1 = np.array(lc_out.sap_x.value)
            mom_centr2 = np.array(lc_out.sap_y.value)
        else:
            mom_centr1 = np.array(lc_out.mom_centr1.value)
            mom_centr2 = np.array(lc_out.mom_centr2.value)
            
            
        removal_mask_sliding_window = np.ones_like(lc_out.time.value, dtype=bool) #Initialise mask
        
        if sliding_window:
            
            mom_centr1_sigma = np.nanstd(mom_centr1)
            mom_centr2_sigma = np.nanstd(mom_centr2)
            
            window_width = 2/24 #1 hour
            window_shift = 10/60/24 #10 minutes
            
            #Set start values
            t_start = lc_out.time.value.min()
            t_end = lc_out.time.value.min() + window_width
            t_start_shift = lc_out.time.value.min() + window_shift
            
            while t_end <= lc_out.time.value.max() + window_shift:
                window_mask = (lc_out.time.value >= t_start) & (lc_out.time.value <= t_end)
                
                lc_mom_centr1_running = mom_centr1[window_mask]
                lc_mom_centr2_running = mom_centr2[window_mask]
                
                
                if len(lc_mom_centr1_running) > 0 or len(lc_mom_centr2_running) > 0:
                    if (np.abs(np.nanstd(lc_mom_centr1_running)/mom_centr1_sigma) > 2
                        or np.abs(np.nanstd(lc_mom_centr2_running)/mom_centr2_sigma) > 2):
                    
                        removal_mask_sliding_window[window_mask] = False #Set removed data to False
                    
                t_start += window_shift
                t_end += window_shift
                t_start_shift += window_shift
        
            
        removal_mask_unflattened = np.ones_like(lc_out.time.value, dtype=bool) #Initialise mask
        
        if unflattened_sigmaclip:
            t = lc_out.time.value
                        
            mom_centr1_clipped, low1, upp1 = scipy.stats.sigmaclip(mom_centr1, low=3, high=3)
            mom_centr2_clipped, low2, upp2 = scipy.stats.sigmaclip(mom_centr2, low=3, high=3)
            
            clipmask1 = (mom_centr1 >= low1) & (mom_centr1 <= upp1)
            clipmask2 = (mom_centr2 >= low2) & (mom_centr2 <= upp2)
            
            removal_mask_unflattened = clipmask1 & clipmask2
            
                    
        removal_mask_quadratic = np.ones_like(lc_out.time.value, dtype=bool) #Initialise mask
        
        if quadratic_sigmaclip:
            t = lc_out.time.value - np.min(lc_out.time.value) #Shift t to avoid large values in t**2
            
            t_normalised = t / (np.max(t) - np.min(t))
            
            #Fit quadratic line through centroid
            # Quadratic fit using lstsq
            A = np.vstack([t_normalised**2, t_normalised, np.ones_like(t_normalised)]).T
            coeffs1, _, _, _ = np.linalg.lstsq(A, mom_centr1, rcond=None)
            coeffs2, _, _, _ = np.linalg.lstsq(A, mom_centr2, rcond=None)
            
            A1, B1, C1 = coeffs1
            A2, B2, C2 = coeffs2
                        
            #Flatten mom centroids
            mom_centr1_flat = mom_centr1 - (A1 * t_normalised**2 + B1 * t_normalised + C1)
            mom_centr2_flat = mom_centr2 - (A2 * t_normalised**2 + B2 * t_normalised + C2)
            
            
            
            #Sigma clip
            mom_centr1_flat_clipped, low3, upp3 = scipy.stats.sigmaclip(mom_centr1_flat, low=3, high=3)
            mom_centr2_flat_clipped, low4, upp4 = scipy.stats.sigmaclip(mom_centr2_flat, low=3, high=3)
            
            clipmask3 = (mom_centr1_flat >= low3) & (mom_centr1_flat <= upp3)
            clipmask4 = (mom_centr2_flat >= low4) & (mom_centr2_flat <= upp4)
            
            removal_mask_quadratic = clipmask3 & clipmask4
            
            
        removal_mask_lowess = np.ones_like(lc_out.time.value, dtype=bool) #Initialise mask
        
        if lowess_sigmaclip:
            t = lc_out.time.value
                
            #Get trend of mom centroids using lowess filter
            mom_centr1_lowess = lowess(mom_centr1, t, frac=0.25, missing='none')[:, 1] #lowess(mom_centr1, t, frac=0.25)[:, 1]
            mom_centr2_lowess = lowess(mom_centr1, t, frac=0.25, missing='none')[:, 1] #lowess(mom_centr2, t, frac=0.25)[:, 1]
            
            #Flatten with lowess fit
            mom_centr1_flat_low = mom_centr1 - mom_centr1_lowess
            mom_centr2_flat_low = mom_centr2 - mom_centr2_lowess
            
            #Sigma clip
            mom_centr1_flat_clipped, low5, upp5 = scipy.stats.sigmaclip(mom_centr1_flat_low, low=3, high=3)
            mom_centr2_flat_clipped, low6, upp6 = scipy.stats.sigmaclip(mom_centr2_flat_low, low=3, high=3)
            
            clipmask5 = (mom_centr1_flat_low >= low5) & (mom_centr1_flat_low <= upp5)
            clipmask6 = (mom_centr2_flat_low >= low6) & (mom_centr2_flat_low <= upp6)
            
            removal_mask_lowess = clipmask5 & clipmask6
            
        removal_mask = removal_mask_sliding_window & removal_mask_unflattened & removal_mask_quadratic & removal_mask_lowess
        
        lc_final = lc_out[removal_mask]
    
    else:
        print('No mom_centr available for this segment')
        lc_final = lc_out
        removal_mask = np.ones_like(lc_final.time.value, dtype=bool) #Updated on 2 Sep
    
    return lc_final, removal_mask, mom_centr_mask



def mom_centr_periodicity(lc_in, scatter_mask):
    '''Checks for any periodicity in the momentum centres of the light curves and restore these data
    Input:
        - lc_in: lk.Lightkurve object
        - scatter_mask: mask of scattered data, generated from mom_centr_cuts function
    Output:
        - lc_out: resulting light curve with the scatter mask applied
        - scatter_mask_copy2: new mask for the light curve
    '''
    
    lc_out = lc_in.copy()
    
    t_orig = lc_out.time.value
    
    #Keep in scatter_mask, only False with less than 0.25 days consecutive
    scatter_mask_updated = scatter_mask.copy()
    count = 0
    max_time_span = 0.25
    while count < len(scatter_mask):
        if not scatter_mask[count]:
            start = count
            # Walk forward to find the end of this zero run
            while count < len(scatter_mask) and not scatter_mask[count]:
                count += 1
            end = count  # one past the last True
            
            span = t_orig[end - 1] - t_orig[start]
            if span > max_time_span:
                # Replace this run of 0s with 1s
                for j in range(start, end):
                    scatter_mask_updated[j] = True
        else:
            count += 1
    
    #BLS search to find periodicity
    from astropy.timeseries import BoxLeastSquares
    import astropy.units as u
    
    #Get data to be BLS searched
    #First pad scatter_mask_updated
    scatter_mask_updated_flip = ~scatter_mask_updated
    scatter_mask_updated_pad = scatter_mask_updated_flip.copy()
    
    count = 0
    while count < len(scatter_mask_updated_flip):
        if scatter_mask_updated_flip[count]:
            # print(count, t_orig[count])
            start = count
            while count < len(scatter_mask_updated_flip) and scatter_mask_updated_flip[count]:
                count += 1
            end = count # one past the last True
            
            # Determine time bounds with padding
            start_time = t_orig[start] - 0.2
            end_time = t_orig[end - 1] + 0.2
            
            # Set any values in that padded time range to True
            for j in range(len(scatter_mask_updated_flip)):
                if start_time <= t_orig[j] <= end_time:
                    scatter_mask_updated_pad[j] = True
        else:
            count += 1
    
    if np.sum(scatter_mask_updated_pad) >= 2:
        model = BoxLeastSquares(t_orig[scatter_mask_updated_pad] * u.day, lc_out.flux.value[scatter_mask_updated_pad])
        periodogram_final = model.autopower(duration=0.1, oversample=10, minimum_period=0.5, maximum_period=13)
            
        period = periodogram_final.period[np.argmax(periodogram_final.power)].value
        t0 = periodogram_final.transit_time[np.argmax(periodogram_final.power)].value
        
        t0_range = np.arange(t0, t_orig.max(), period) #List of transit times
        
        scatter_mask_copy = scatter_mask.copy() #Initialise new mask
        
        for i in range(len(t0_range)):
            t0_this = t0_range[i]
            
            #Find the nearest scatter mask = False and set them back to True
            if np.min(np.abs(t_orig-t0_this)) < 0.5:
                nearest_idx = np.where(np.abs(t_orig-t0_this) == np.min(np.abs(t_orig-t0_this)))[0][0]
                
                #Find the chain of Falses from the nearest index
                #Left first
                nearest_idx_min = nearest_idx
                scatter_flag = False
                
                while not scatter_flag:
                    if nearest_idx_min > 0:
                        nearest_idx_min -= 1
                    scatter_flag = scatter_mask[nearest_idx_min]
                    
                    if nearest_idx_min == 0:
                        break
                    
                #Now go right
                nearest_idx_max = nearest_idx
                scatter_flag = False
                
                while not scatter_flag:
                    if nearest_idx_max < len(scatter_mask)-1:
                        nearest_idx_max += 1
                    scatter_flag = scatter_mask[nearest_idx_max]
                    
                    if nearest_idx_max == len(scatter_mask)-1:
                        break
                    
                # print(nearest_idx_min, nearest_idx_max)
                #If the chain is > 0.5 days, it is probably real bad data, and should be omitted
                if t_orig[nearest_idx_max-1] - t_orig[nearest_idx_min+1] < 0.5: #+/-1 to exclude gaps in data
                    scatter_mask_copy[nearest_idx_min:nearest_idx_max+1] = True
                    
        #Remove data around primary transit, and repeat search for secondary
        removal_mask = np.zeros_like(t_orig, dtype=bool)
        for i in range(len(t0_range)):
            t0_this = t0_range[i]
            
            #Remove 0.2 d on each side of t0_this
            removal_mask_this = (t_orig > t0_this - 0.2) & (t_orig < t0_this + 0.2)
            removal_mask = removal_mask | removal_mask_this
            
        lc_new = lc_out[~removal_mask]
        t_new = lc_new.time.value
        
        scatter_mask_updated_pad_new = scatter_mask_updated_pad[~removal_mask]
        
        #Periodogram again
        if np.sum(scatter_mask_updated_pad_new) >= 2:
            model_new = BoxLeastSquares(t_new[scatter_mask_updated_pad_new] * u.day, lc_new.flux.value[scatter_mask_updated_pad_new])
            periodogram_final_new = model_new.autopower(duration=0.1, oversample=10, minimum_period=0.5, maximum_period=13)
            
            period_new = periodogram_final_new.period[np.argmax(periodogram_final_new.power)].value
            t0_new = periodogram_final_new.transit_time[np.argmax(periodogram_final_new.power)].value
            
            
            t0_range_new = np.arange(t0_new, t_orig.max(), period_new) #List of transit times for secondary
            
            scatter_mask_copy2 = scatter_mask_copy.copy()
            
            for i in range(len(t0_range_new)):
                t0_this = t0_range_new[i]
                
                #Find the nearest scatter mask = False and set them back to True
                if np.min(np.abs(t_orig-t0_this)) < 0.5:
                    nearest_idx = np.where(np.abs(t_orig-t0_this) == np.min(np.abs(t_orig-t0_this)))[0][0]
                    # print(nearest_idx, scatter_mask[nearest_idx])
                    
                    #Find the chain of Falses from the nearest index
                    #Left first
                    nearest_idx_min = nearest_idx
                    scatter_flag = False
                    
                    while not scatter_flag:
                        if nearest_idx_min > 0:
                            nearest_idx_min -= 1
                        scatter_flag = scatter_mask[nearest_idx_min]
                        
                        if nearest_idx_min == 0:
                            break
                    
                        
                    #Now go right
                    nearest_idx_max = nearest_idx
                    scatter_flag = False
                    
                    while not scatter_flag:
                        if nearest_idx_max < len(scatter_mask)-1:
                            nearest_idx_max += 1
                        scatter_flag = scatter_mask[nearest_idx_max]
                        
                        if nearest_idx_max == len(scatter_mask)-1:
                            break
                    
                    # print(nearest_idx_min, nearest_idx_max)
                    #If the chain is > 0.5 days, it is probably real bad data, and should be omitted
                    if t_orig[nearest_idx_max-1] - t_orig[nearest_idx_min+1] < 0.5:
                        scatter_mask_copy2[nearest_idx_min:nearest_idx_max+1] = True
        else:
            scatter_mask_copy2 = scatter_mask_copy
                    
    else:
        scatter_mask_copy = scatter_mask
        scatter_mask_copy2 = scatter_mask_copy
        
    lc_out = lc_out[scatter_mask_copy2]
        
    return lc_out, scatter_mask_copy2


def trig_func(t,f,a,b,c):
    return a*np.sin(2*np.pi*f*t) + b*np.cos(2*np.pi*f*t) + c

def clean_scattered_light(time,flux,flux_err,window_len = 1): #window_len in time (days)
    low_bound = 0
    time_diff = np.diff(time)
    bad_times = np.array([False]*len(time))
    mad_sects = []
    
    for i in range(len(time)-1):
        if time_diff[i] > 30:
            high_bound = i+1
            
            time_sector = time[low_bound:high_bound]
            flux_sector = flux[low_bound:high_bound]
            mad_sector = stats.median_abs_deviation(flux_sector)
            print("mad_sector ={}".format(mad_sector))
            
            t_diff_sector = np.diff(time_sector)
            t_diff_median_sector = np.nanmedian(t_diff_sector)
            
            for j in range(len(time_sector)):
                f_window = flux_sector[j:j+int(window_len/t_diff_median_sector)]
                mad_window =  stats.median_abs_deviation(f_window)
                mad_sects = mad_sects + [mad_window]
                if mad_window > 3*mad_sector:
                    bad_times[low_bound+j:low_bound+j+int(window_len/t_diff_median_sector)] = True
            low_bound = high_bound


    # Do final one
    high_bound = len(time)
    time_sector = time[low_bound:high_bound]
    flux_sector = flux[low_bound:high_bound]
    mad_sector = stats.median_abs_deviation(flux_sector)
    print("mad_sector ={}".format(mad_sector))
    
    t_diff_sector = np.diff(time_sector)
    t_diff_median_sector = np.nanmedian(t_diff_sector)
    
    for j in range(len(time_sector)):
        f_window = flux_sector[j:j+int(window_len/t_diff_median_sector)]
        mad_window =  stats.median_abs_deviation(f_window)
        mad_sects = mad_sects + [mad_window]
        if mad_window > 3*mad_sector:
            bad_times[low_bound+j:low_bound+j+int(window_len/t_diff_median_sector)] = True
            
    cleaned_time = time[~bad_times]
    cleaned_flux = flux[~bad_times]
    cleaned_flux_err = flux_err[~bad_times]
    cut_times = time[bad_times]
    cut_flux = flux[bad_times]
    
    plt.figure()
    plt.scatter(cleaned_time,cleaned_flux,s=1,c='k')
    plt.scatter(cut_times,cut_flux,s=1,c='r')
    
    plt.figure()
    plt.plot(time,mad_sects)
    plt.xlabel('Time [BJD] - 2457000')
    plt.ylabel('MAD for section')
    
    return cleaned_time, cleaned_flux, cleaned_flux_err



def ffi_lowess_detrend(save_path = '', sector = 1, target_ID_list = [], pipeline = '2min', multi_sector = False, use_peak_cut = False, binned = False, transit_mask = False, interpolate_over_transit=False, injected_planet = 'user_defined', injected_rp = 0.1, injected_per = 8.0, detrending = 'lowess_partial', single_target_ID = ['HIP 1113'], n_bins = 30, extra_data=False, find_freq=True,info_data=False,remove_flares=False,remove_scattered_light=True,max_per=False):
    num_done = 1
    if find_freq == True:
        freq_table = np.ones([len(target_ID_list),3])
    for target_ID in target_ID_list:
        print(target_ID)
        # try:
        lc_30min = lightkurve.lightcurve.TessLightCurve(time = [],flux=[])
        if multi_sector != False:
            filename = 'MAST_download'
            print(filename)
            if pipeline == '2min':
                if multi_sector == True:
                    tic = 'TIC {}'.format(target_ID)
                    search_lc = search_lightcurve(tic,cadence=120,author='SPOC')
                    multi_sector = [int(search_lc.mission[i][-2:]) for i in range(len(search_lc.mission))]
                sap_lc, pdcsap_lc = two_min_lc_download(target_ID, sector = multi_sector[0], from_file = False)
                lc_30min = pdcsap_lc
                nancut = np.isnan(lc_30min.flux.value) | np.isnan(lc_30min.time.value)
                lc_30min = lc_30min[~nancut]
                #clean_time, clean_flux, clean_flux_err = clean_tess_lc(lc_30min.time, lc_30min.flux, lc_30min.flux_err, target_ID, multi_sector[0], save_path)
                #lc_30min.time = clean_time
                #lc_30min.flux = clean_flux
                #lc_30min.flux_err = clean_flux_err
                if len(multi_sector) > 1:
                    for sector_num in multi_sector[1:]:
                        sap_lc_new, pdcsap_lc_new = two_min_lc_download(target_ID, sector_num, from_file = False)
                        lc_30min_new = pdcsap_lc_new
                        nancut = np.isnan(lc_30min_new.flux.value) | np.isnan(lc_30min_new.time.value)
                        lc_30min_new = lc_30min_new[~nancut]
                        #clean_time, clean_flux, clean_flux_err = clean_tess_lc(lc_30min_new.time, lc_30min_new.flux, lc_30min_new.flux_err, target_ID, sector_num, save_path)
                        #lc_30min_new.time = clean_time
                        #lc_30min_new.flux = clean_flux
                        #lc_30min_new.flux_err = clean_flux_err
                        lc_30min = lc_30min.append(lc_30min_new)
                else:
                    print('Only one sector available')
                    sector = multi_sector[0]
                    multi_sector = False
            elif pipeline == 'shortest_cadence':
                author = ['SPOC','TESS-SPOC','QLP']
                exptime = 'all'
                download_dir = '.'
                
                # Perform search for lightcurves
                if multi_sector == True:
                    try:
                        search = search_lightcurve(f'TIC {target_ID}', mission='TESS', author=author, exptime=exptime)
                    except: #If timeout, try again
                        search = search_lightcurve(f'TIC {target_ID}', mission='TESS', author=author, exptime=exptime)
                else:
                    try:
                        search = search_lightcurve(f'TIC {target_ID}', mission='TESS', author=author, exptime=exptime,sector=multi_sector)
                    except: #If timeout, try again
                        search = search_lightcurve(f'TIC {target_ID}', mission='TESS', author=author, exptime=exptime,sector=multi_sector)
                search_df = search.table.to_pandas()
                search_df = search_df[search_df['target_name'] == str(target_ID)] #Select only relevant TIC
                search_df = search_df.sort_values(['sequence_number', 't_exptime', 'provenance_name'], ascending=[True, True, False]).drop_duplicates(subset='sequence_number') #Keep only shortest cadence
                search.table = Table.from_pandas(search_df)
                sectors = np.array([int(item[-3:]) for item in search.mission])
                search.table['sectors'] = sectors
                search.table.sort('sectors') #Arrange in correct order in time
                print(search_df.mission)
                multi_sector = list(sectors)
                print(multi_sector)
                
                #Read mom dump times
                mom_dump_table = pd.read_csv('Table_of_momentum_dumps.csv', sep=',', engine='python')
                mom_dump_times_all = np.array(mom_dump_table['TJD'])
                mom_dump_split_indices = np.where(np.diff(mom_dump_times_all) > 1)[0]+1
                mom_dump_time_split = np.split(mom_dump_times_all, mom_dump_split_indices)

                lc_split_times_all_old = np.array([np.median(x) for x in mom_dump_time_split])

                #If difference between mom dump times is large, add an extra split time in between
                lc_split_times_all = []
                for i in range(len(lc_split_times_all_old)-1):
                    lc_split_times_all.append(lc_split_times_all_old[i])
                    if lc_split_times_all_old[i+1] - lc_split_times_all_old[i] > 11:
                        lc_split_times_all.append((lc_split_times_all_old[i+1] + lc_split_times_all_old[i])/2)
                lc_split_times_all.append(lc_split_times_all_old[-1]) #Add last item

                lc_split_times_all = np.array(lc_split_times_all)
                
                
                # Set up overall lightcurves
                lc_orig = lightkurve.LightCurve()
                lc_nobad = lightkurve.LightCurve()
                lc_super = lightkurve.LightCurve()
                
                # Set up cleaning overview figure
                fig = plt.figure(figsize=(16,9))
                fig.suptitle(f'TIC {target_ID}')
                
                max_sec_len = 1
                for i in range(len(search)):
                    ########### Download light curve ##########
                    lc = search[i].download_all(flux_column='sap_flux', quality_bitmask='none',download_dir=download_dir).stitch() #.remove_nans()
                    author = search[i].table['author'].value #Check whether it's SPOC, TESS-SPOC or QLP
                    sector = sectors[i]
                    #sector = search[i].table['mission'].value[0][-2:]
                    cadence = int(search[i].table['exptime'].value[0])
                    camera = lc.meta['CAMERA']
                    sec_len = lc['time'][-1].value - lc['time'][-0].value
                    if sec_len > max_sec_len:
                        max_sec_len = sec_len
                    
                    print('Cleaning S{} - {} lc'.format(sector,author))
                    
                    ########## Remove masks and nans, and set up lcs ##########
                    if author[0] == 'SPOC' or author[0] == 'TESS-SPOC':
                        lc.sap_bkg = lc.sap_bkg.filled(np.nan).value
                        lc.sap_bkg_err = lc.sap_bkg_err.filled(np.nan).value
                        lc.sap_flux = lc.sap_flux.filled(np.nan).value
                    lc = lc.remove_nans() #Remove nans in light curve
                    try:
                        lc.sap_bkg = lc.sap_bkg-np.nanmedian(lc.sap_bkg)
                    except:
                        lc.sap_bkg = np.array([np.nan]*len(lc))
                    if len(lc) > 0:
                        lc_old = lc
                        lc_final = lightkurve.LightCurve()
                        
                        ########## Remove data with bad quality bits ##########
                        lc_qual = np.array([np.binary_repr(num, width=32) for num in lc.quality.value])
                        bits_of_lesser_quality = [1,2,3,4,5,6,8,10,15,31]
                        qualflag = np.array([check_quality(b, bits_of_lesser_quality) for b in lc_qual])
                        lc = lc[~qualflag]
                        
                        ########## Do quaternion cutting ########## 
                        clean_via_quaternions = True
                        if clean_via_quaternions == True:
                            bad_times = np.loadtxt('./bad_times_txt/complete_bad_times_S1-S88.txt')
                            for_removal = [False]*len(lc.time)
                            time_values = np.array(lc.time.value)
                            bad_times = np.array(bad_times)
                        
                            # Create a mask to identify elements to remove
                            for_removal = np.any(np.abs(time_values[:, None] - bad_times) < 0.015, axis=1)
                            lc = lc[~for_removal]
                            
                        ########## Perform cutting of bad angle times ##########
                        try:
                            lc = clean_scattered_light_via_angle_bad_times(lc,sector,camera,moon=True,plot_lc=False)
                        except: 
                            print("Angle bad time data not available for {} - {}".format(target_ID,int(sector)))
                        
                        
                        ############ Manual clean ###########
                        for_removal2 = [False]*len(lc.time.value)
                        time = lc.time.value
                        if sector == '35':
                            for k in range(len(time)):
                                if time[k] > 2268.0 and time[k] < 2272.02:
                                    for_removal2[k] = True
                                    
                        elif sector == '1':
                            for k in range(len(time)):
                                if time[k] > 1347.49 and time[k] < 1349.29:
                                    for_removal2[k] = True
                        elif sector == '3':
                            for k in range(len(time)):
                                if time[k] < 1385.8966:
                                    for_removal2[k] = True
                                elif time[k] > 1406.2925:
                                    for_removal2[k] = True
                                elif time[k] > 1395.4800 and time[k] < 1396.6050:
                                    for_removal2[k] = True
                        elif sector == '4':
                            for k in range(len(time)):
                                if time[k] > 1418.53691 and time[k] < 1421.21168:
                                    for_removal2[k] = True
                        elif sector == '5':
                            for k in range(len(time)):
                                if time[k] > 1464.05:
                                    for_removal2[k] = True
                        elif sector == '6':
                            for k in range(len(time)):
                                if time[k] < 1468.26998:
                                    for_removal2[k] = True
                        elif sector == '8':
                            for k in range(len(time)):
                                if time[k] < 1517.3415:
                                    for_removal2[k] = True
                                elif time[k] > 1530 and time[k] < 1530.44705:
                                    for_removal2[k] = True
                                elif time[k] > 1531.74288 and time[k] < 1535.00264:
                                    for_removal2[k] = True
                        elif sector == '9':
                            for k in range(len(time)):
                                if time[k] < 1543.75080:
                                    for_removal2[k] = True
                                elif time[k] > 1556.7 and time[k] < 1557.0008:
                                    for_removal2[k] = True
                        elif sector == '10':
                            for k in range(len(time)):
                                if time[k] < 1570.8762:
                                    for_removal2[k] = True
                                elif time[k] > 1582.75 and time[k] < 1584.72342:
                                    for_removal2[k] = True
                        elif sector == '11':
                            for k in range(len(time)):
                                if time[k] < 1599.94148:
                                    for_removal2[k] = True
                                elif time[k] > 1610.77620 and time[k] < 1614.19842:
                                    for_removal2[k] = True
                        elif sector == '15':
                    #        if time[i] < 1711.45:
                    #            for_removal[i] = True
                            for k in range(len(time)):
                                if time[k] > 1737.3:
                                    for_removal2[k] = True 
                        elif sector == '17':
                            for k in range(len(time)):
                                if time[k] > 1788:
                                    for_removal2[k] = True
                                elif time[k] > 1775 and time[k] < 1777.5:
                                    for_removal2[k] = True
                        elif sector == '18':
                            for k in range(len(time)):
                                if time[k] < 1791.36989:
                                    for_removal2[k] = True
                                if time[k] > 1815.03026:
                                    for_removal2[k] = True
                        for_removal2 = np.array(for_removal2)
                        lc = lc[~for_removal2]
                        
                        ########## Do main mom_centr cleaning ##########
                        
                        if len(lc.remove_nans()) > 0:
     
                            #List of split times within sector time range
                            lc_split_times = lc_split_times_all[(lc_split_times_all > lc.time.value.min()) & (lc_split_times_all < lc.time.value.max())]
                            #Add first and last values to bound the array
                            lc_split_times = np.insert(lc_split_times, 0, 0)
                            lc_split_times = np.insert(lc_split_times, len(lc_split_times), lc.time.value.max())
                            
                            #Check scattered light and remove
                            lc_sect_noscatter = lightkurve.LightCurve()
                            scatter_mask_sect = []
                            
                            for j in range(len(lc_split_times)-1):
                                lc_this = lc[(lc.time.value >= lc_split_times[j]) & (lc.time.value <= lc_split_times[j+1])]
                                
                                if len(lc_this.remove_nans()) > 0:
                                    if len(lc_this.remove_nans()) > 1: #If there is only 1 point, error will be thrown
                                        lc_this_mom_centr = np.array(lc_this.sap_x.value) if author == 'QLP' else np.array(lc_this.mom_centr1.value)
                                        
                                        if np.sum(~np.isnan(lc_this_mom_centr)) > 0: #If there are mom_centr values
                                            lc_this, scatter_mask_this, mom_centr_mask_this = mom_centr_cuts(lc_this, author, sliding_window=True, unflattened_sigmaclip=True,
                                                                              quadratic_sigmaclip=True, lowess_sigmaclip=True)
                                        else:
                                            scatter_mask_this = np.array([True] * len(lc_this))
                                            mom_centr_mask_this = np.array([False] * len(lc_this))
                                    
                                    else:
                                        scatter_mask_this = np.array([True]) if len(lc_this.remove_nans()) == 1 else np.array([])
                                        mom_centr_mask_this = np.array([False]) if len(lc_this.remove_nans()) == 1 else np.array([])
                                                
                                    
                                    if len(scatter_mask_sect) == 0:
                                        lc_sect_noscatter = lc_this#_copy
                                        scatter_mask_sect = scatter_mask_this
                                        mom_centr_mask_sect = mom_centr_mask_this
                                    else:
                                        lc_sect_noscatter = lc_sect_noscatter.append(lc_this)#_copy)
                                        scatter_mask_sect = np.concatenate((scatter_mask_sect, scatter_mask_this))
                                        mom_centr_mask_sect = np.concatenate((mom_centr_mask_sect, mom_centr_mask_this))
                                      ############################  
                            
                            #Check periodicity of mom_centrs and adjust scatter mask
                            lc_sect_mom_centr = np.array(lc_sect_noscatter.sap_x.value) if author == 'QLP' else np.array(lc_sect_noscatter.mom_centr1.value)
                            
                            if len(lc_sect_mom_centr[~np.isnan(lc_sect_mom_centr)]) > 0:
                                lc_sect_noscatter, scatter_mask_sect_new = mom_centr_periodicity(lc[~mom_centr_mask_sect], scatter_mask_sect) #Feed in the light curve of the whole sector here (lc_sect)
                                
                            #Append to single light curve object
                            if len(lc_final) == 0:
                                lc_final = lc_sect_noscatter
                            else:
                                lc_final = lc_final.append(lc_sect_noscatter)
                                
                        else:
                            print(f'No data in Sector {sector}')
                    
                        
                        ########## Plot final figure ##########
                        ax = fig.add_subplot(2, int(np.ceil(len(search)/2)), i+1)
                        ax.plot(lc_old.time.value, lc_old.flux.value, 'C0.', label='Original flux')
                        ax.plot(lc.time.value, lc.flux.value, 'C3.', label='Flux cleaned (except mom_centr)')
                        ax.plot(lc_final.time.value, lc_final.flux.value, 'C4.', label='Flux cleaned')
                        #ax.plot(lc_final_with_quat.time.value, lc_final_with_quat.flux.value, 'C5.', label='Flux cleaned with quaternions')
                        # for j in range(len(lc_split_times)):
                        #     ax.axvline(lc_split_times[j],color='k')
                        ax.legend()
                                
                        if i == 0:
                            lc_orig = lc_old
                            lc_nobad = lc
                            lc_super = lc_final
                            sector_list = [sector]*len(lc_final)
                            exptime_list = [cadence]*len(lc_final)
                        
                        elif len(lc_orig) == 0:
                            lc_orig = lc_old
                            lc_nobad = lc
                            lc_super = lc_final
                            sector_list = [sector]*len(lc_final)
                            exptime_list = [cadence]*len(lc_final)
                            
                        else:
                            lc_orig = lc_orig.append(lc_old)
                            lc_nobad = lc_nobad.append(lc)
                            lc_super = lc_super.append(lc_final)
                            sector_list_new = [sector]*len(lc_final)
                            sector_list = sector_list + sector_list_new
                            exptime_list_new = [cadence]*len(lc_final)
                            exptime_list = exptime_list + exptime_list_new
                
                lc_30min = lc_super
            else:
                print("Please enter correct pipeline for multi-sector, e.g. '2min', '30min' or 'shortest_cadence'")
        else:
            try:
                if pipeline == 'DIA':
                    lc_30min, filename = diff_image_lc_download(target_ID, sector, plot_lc = True, save_path = save_path, from_file = True)
                elif pipeline == '2min':
                    sap_lc, pdcsap_lc = two_min_lc_download(target_ID, sector = sector, from_file = False)
                    lc_30min = pdcsap_lc
                    nancut = np.isnan(lc_30min.flux) | np.isnan(lc_30min.time)
                    lc_30min = lc_30min[~nancut]
                    print('Removed nans')
                elif pipeline == 'eleanor':
                    raw_lc, corr_lc, pca_lc = eleanor_lc_download(target_ID, sector, from_file = False, save_path = save_path, plot_pca = False)
                    lc_30min = pca_lc
                elif pipeline == 'from_file':
                    filename = 'tess2019247000000-0000000146520535-111-cr_llc.fits'
                    lc_30min, kspsap_flux = get_lc_from_fits(filename)
                elif pipeline == 'from_pickle':
                    with open('Original_time.pkl','rb') as f:
                        original_time = pickle.load(f)
                    with open('Original_flux.pkl','rb') as f:
                        original_flux = pickle.load(f)
                    lc_30min = lightkurve.lightcurve.TessLightCurve(time = original_time,flux=original_flux)
                elif pipeline == 'raw':
                    lc_30min = raw_FFI_lc_download(target_ID, sector, plot_tpf = False, plot_lc = True, save_path = save_path, from_file = False)
                elif pipeline == 'CDIPS':
                    filename = 'hlsp_cdips_tess_ffi_gaiatwo0003127142396615051264-0006-cam1-ccd2_tess_v01_llc.fits'
                    lc_30min, target_ID, sector = get_lc_from_fits(filename, source = pipeline)
                    nancut = np.isnan(lc_30min.flux) | np.isnan(lc_30min.time)
                    lc_30min = lc_30min[~nancut]
                    print('Removed nans')
                    print(target_ID)
                elif pipeline == 'QLP':
                    target_ID_pad = str(target_ID).rjust(16,'0')
                    sector_pad = str(sector).rjust(2,'0')
                    filename = '/Users/matthewbattley/Documents/YS_lcs/QLP/S{}/hlsp_qlp_tess_ffi_s00{}-{}{}{}{}_tess_v01_llc.fits'.format(sector,sector_pad,target_ID_pad[0:4],target_ID_pad[4:8],target_ID_pad[8:12],target_ID_pad[12:16])
                    # filename = save_path + 'Full_CVZ_lcs/Combined_CVZ_lc_for_{}.fits'.format(target_ID)
                    lc_30min, sap_bkg = get_lc_from_fits(filename, source = pipeline,clean=True)
                    print('Got lc out')
                elif pipeline == 'tessFFIextract':
                    table_data = extra_data
                    i = list(table_data['TIC']).index(target_ID)
                    sector = table_data['Sector'][i]
                    camera = table_data['Camera'][i]
                    detect = table_data['Detector'][i]
#                        filename = 'S{}_{}-{}/TIC-{}.fits'.format(str(sector).rjust(2,'0'),camera,detect,target_ID) # Desktop
                    filename = '/tess/photometry/tessFFIextract/lightcurves/S{}_{}-{}/TIC-{}.fits'.format(str(sector).rjust(2,'0'),camera,detect,target_ID) # ngtshead
#                        print(filename)
                    lc_30min = get_lc_from_fits(filename,source='tessFFIextract',plot_lc = False)
#                        print('Finished lc import')
                else: 
                    print('Invalid pipeline')

            except:
            		print('Lightcurve for {} not available'.format(target_ID))
        
        
        ######################### Find rotation period(s) ################################
        #normalized_flux = np.array(lc_30min.flux)/np.median(lc_30min.flux)
        normalized_flux = lc_30min.flux
        
        # From Lomb-Scargle
        if find_freq == True:
            freq_list = find_freqs(lc_30min.time.value,lc_30min.flux,plot_ls_fig = False,target_ID=target_ID)
            p_rot = 1/freq_list[0]
            freq_table[num_done-1] = freq_list
        else:
            freq = np.arange(0.04,4.1,0.00001)
            power = LombScargle(lc_30min.time.value, normalized_flux).power(freq)
            ls_fig = plt.figure()
            plt.plot(freq, power, c='k', linewidth = 1)
            plt.xlabel('Frequency')
            plt.ylabel('Power')
            plt.title('{} LombScargle Periodogram for original lc'.format(target_ID))
            ls_fig.show()
    #        ls_fig.savefig(save_path + '{} - Lomb-Scargle Periodogram for original lc.png'.format(target_ID))
            plt.close(ls_fig)
            i = np.argmax(power)
            freq_rot = freq[i]
            p_rot = 1/freq_rot
        print('Rotation Period = {:.3f}d'.format(p_rot))
        
        # Resets the number of bins/the window length to shorter for smaller rotation periods
        if p_rot <3:
            n_bins = 15
        elif p_rot < 5 and np.max(normalized_flux)-np.min(normalized_flux) >0.02:
            n_bins = 20
        else:
            n_bins = n_bins#30
        print("Using bins of {} points".format(n_bins))
        
        
        ########################### Remove flares from data ##############################
        print(multi_sector)
        # if len(multi_sector) >17:
        #     remove_flares = False     
        if remove_flares == True:
            mask_flares_flag = []
            t = np.array(lc_30min.time.value)
            y = np.array(lc_30min.flux.value)
            e = np.array(lc_30min.flux_err.value)
            
            if cadence == 120 or cadence == 20:
                nsig_upp = 10 #3
            else:
                nsig_upp = 10#5

            star_period = p_rot
            smooth_factor = 20 if star_period < 4 else 10

            # plt.figure()
            # plt.scatter(t, y, s=1,c='k')
            # plt.title('lc before')

            #plt.figure()
            for i in range(1): # n.b. originally 10
                #t1,y1,e1, flares_t = remove_flares_using_data(t,y,e, mask_flares_flag, nsig=[nsig_upp,0], smoothfac=smooth_factor)
                t1,y1,e1,sectors1,expts1, flares_t = remove_flares_using_data(t,y,e,np.array(sector_list),np.array(exptime_list), mask_flares_flag, nsig=[nsig_upp,0], smoothfac=smooth_factor)
                if np.array_equal(y1,y):
                    break
                #plt.scatter(t1, y1, label=f'{i+1}',s=1)
                #t,y,e = t1,y1,e1
            #plt.legend()
            time_no_flares = t1
            flux_no_flares = y1
            flux_err_no_flares = e1
            sector_cut = sectors1
            expt_cut = expts1
            print('Removed Flares')
        else:
            time_no_flares = np.array(lc_30min.time.value)
            flux_no_flares = np.array(lc_30min.flux.value)
            flux_err_no_flares = np.array(lc_30min.flux_err.value)
            sector_cut = np.array(sector_list)
            expt_cut = np.array(exptime_list)
        
        ########################### batman stuff for injection/recovery ######################################
#            if injected_planet != False:
#        #        type_of_planet = 'Hot Jupiter'
#        #        stellar_type = 'F or G'
#                params = batman.TransitParams()       #object to store transit parameters
#                params.t0 = random.uniform(-14,14)#-10.0                      #time of inferior conjunction
##                params.t0 = -13.085
#                params.per = 8.0
#                params.rp = 0.1
#                table_data = Table.read("BANYAN_XI-III_members_with_TIC.csv" , format='ascii.csv')
#                i = list(table_data['main_id']).index(target_ID)
#                m_star = table_data['Stellar Mass'][i]*m_Sun
#                r_star = table_data['Stellar Radius'][i]*r_Sun*1000
#                params.a = (((G*m_star*(params.per*86400.)**2)/(4.*(np.pi**2)))**(1./3))/r_star
#                if np.isnan(params.a) == True:
#                    #For a: 25 for 10d; 17 for 8d; 10 for 4d; 4-8 (6) for 2 day; 2-5  for 1d; 1-3 (or 8?) for 0.5d
#                    params.a = 17. #semi-major axis (in units of stellar radii)
#                params.inc = 90.
#                params.ecc = 0.
#                params.w = 90.                        #longitude of periastron (in degrees)
#                params.limb_dark = "nonlinear"        #limb darkening model
#                params.u = [0.5, 0.1, 0.1, -0.1]      #limb darkening coefficients [u1, u2, u3, u4]
#                
#                if injected_planet == 'user_defined':
#                    # Build planet from user specified parameters
#                    params.per = injected_per                      #orbital period (days) - try 0.5, 1, 2, 4, 8 & 10d periods
#                    params.rp = injected_rp                       #planet radius (in units of stellar radii) - Try between 0.01 and 0.1 (F/G) or 0.025 to 0.18 (K/M)
#                    params.a = (((G*m_star*(params.per*86400.)**2)/(4.*(np.pi**2)))**(1./3))/r_star
#                    if np.isnan(params.a) == True:
#                        params.a =  17                            # Recalculates a if period has changed
#                    params.inc = 90.                      #orbital inclination (in degrees)
#                    params.ecc = 0.                       #eccentricity
#            
#                elif injected_planet == 'exo_archive':
#                    # Randomly inject planet from exoplanet archive
#                    exoplanet_data = Table.read("Exoplanet Archive Planets for injection.csv" , format='ascii.csv')
#                    pl_index = 760#random.randrange(1,1972,1)
#                    params.per = exoplanet_data['pl_orbper'][pl_index]
#                    params.rp = exoplanet_data['pl_radj'][pl_index]*r_Jup/(exoplanet_data['st_rad'][pl_index]*r_Sun)
#                    params.a = exoplanet_data['pl_orbsmax'][pl_index]*au/(exoplanet_data['st_rad'][pl_index]*r_Sun)
#                    if not np.isnan(exoplanet_data['pl_orbincl'][pl_index]):
#                        params.inc = exoplanet_data['pl_orbincl'][pl_index]
#                    if not np.isnan(exoplanet_data['pl_orbeccen'][pl_index]):
#                        params.ecc = exoplanet_data['pl_orbeccen'][pl_index]
#                
#                elif injected_planet == 'set_period':
#                    params.per = 8.0
#                    params.rp = random.uniform(0,0.2)
#                    params.a = 17.
#                    params.inc = 90.
#                    params.ecc = 0.
#                    
#                elif injected_planet == 'set_depth':
#                    params.per = random.uniform(0.15,13.5)
#                    params.rp = 0.05
#                    params.a = 17.
#                    params.inc = 90.
#                    params.ecc = 0.
#                else:
#                    raise NameError('Invalid inputfor injected planet')
#    
#                # Defines times at which to calculate lc and models batman lc
#                t = lc_30min.time
#                index = int(len(lc_30min.time)//2)
#                mid_point = lc_30min.time[index]
#                t = lc_30min.time - lc_30min.time[index]
#                m = batman.TransitModel(params, t)
#                t += lc_30min.time[index]
#        #        print("About to compute flux")
#                batman_flux = m.light_curve(params)
#        #        print("Computed flux")
#                batman_model_fig = plt.figure()
#                plt.scatter(lc_30min.time, batman_flux, s = 2, c = 'k')
#                plt.xlabel("Time - 2457000 (BTJD days)")
#                plt.ylabel("Relative flux")
#                plt.title("batman model transit for {}R ratio".format(params.rp))
#                batman_model_fig.savefig(save_path + "batman model transit for {}d {}R planet.png".format(params.per,params.rp))
#                plt.close(batman_model_fig)
##                plt.show()
#            
#            ################################# Combining ###################################
#            
#                combined_flux = np.array(lc_30min.flux)/np.median(lc_30min.flux) + batman_flux -1
#                
#                injected_transit_fig = plt.figure()
#                plt.scatter(lc_30min.time, combined_flux, s = 2, c = 'k')
#                plt.xlabel("Time - 2457000 (BTJD days)")
#                plt.ylabel("Relative flux")
#        #        plt.title("{} with injected transits for a {} around a {} Star.".format(target_ID, type_of_planet, stellar_type))
#                plt.title("{} with injected transits for a {}R {}d planet to star ratio.".format(target_ID, params.rp, params.per))
#                ax = plt.gca()
#                for n in range(int(-1*8/params.per),int(2*8/params.per+2)):
#                    ax.axvline(params.t0+n*params.per+mid_point, ymin = 0.1, ymax = 0.2, lw=1, c = 'r')
#                ax.axvline(params.t0+lc_30min.time[index], ymin = 0.1, ymax = 0.2, lw=1, c = 'r')
#                ax.axvline(params.t0+params.per+lc_30min.time[index], ymin = 0.1, ymax = 0.2, lw=1, c = 'r')
#                ax.axvline(params.t0+2*params.per+lc_30min.time[index], ymin = 0.1, ymax = 0.2, lw=1, c = 'r')
#                #ax.axvline(params.t0-params.per+lc_30min.time[index], ymin = 0.1, ymax = 0.2, lw=1, c = 'r')
#    #            injected_transit_fig.savefig(save_path + "{} - Injected transits fig - Period {} - {}R transit.png".format(target_ID, params.per, params.rp))
#                plt.close(injected_transit_fig)
##                plt.show()
#            if injected_planet == False:
#                print(lc_30min.flux)
#                combined_flux = np.array(lc_30min.flux)/np.median(lc_30min.flux)
    ############################## Removing peaks #################################
        
        combined_flux = lc_30min.flux.value
        if use_peak_cut == True:
            try:
                if pipeline == '2min':
                    peaks, peak_info = find_peaks(combined_flux, prominence = 0.001, width = 200)
                else:
                    peaks, peak_info = find_peaks(combined_flux, prominence = 0.001, width = 20)
                print(peaks)
                if len(peaks) == 0:
                    print('No peaks found')
                if pipeline == '2min':
                    troughs, trough_info = find_peaks(-combined_flux, prominence = -0.001, width = 200)
                else:
                    troughs, trough_info = find_peaks(-combined_flux, prominence = -0.001, width = 20)
                print(troughs)
                if len(troughs) == 0:
                    print('No troughs found')
                flux_peaks = combined_flux[peaks]
                flux_troughs = combined_flux[troughs]
                amplitude_peaks = ((flux_peaks[0]-1) + (1-flux_troughs[0]))/2
                print("Absolute amplitude of main variability = {}".format(amplitude_peaks))
                peak_location_fig = plt.figure()
                plt.scatter(lc_30min.time.value, combined_flux, s = 2, c = 'k')
                plt.plot(lc_30min.time.value[peaks], combined_flux[peaks], "x")
                plt.plot(lc_30min.time.value[troughs], combined_flux[troughs], "x", c = 'r')
                peak_location_fig.savefig(save_path + "{} - Peak location fig.png".format(target_ID))
                peak_location_fig.show()
#                plt.close(peak_location_fig)
                
                near_peak_or_trough = [False]*len(combined_flux)
                
                for i in peaks:
                    for j in range(len(lc_30min.time.value)):
                        if abs(lc_30min.time.value[j] - lc_30min.time.value[i]) < 0.1:
                            near_peak_or_trough[j] = True
                
                for i in troughs:
                    for j in range(len(lc_30min.time.value)):
                        if abs(lc_30min.time.value[j] - lc_30min.time.value[i]) < 0.1:
                            near_peak_or_trough[j] = True
                
                near_peak_or_trough = np.array(near_peak_or_trough)
                
                t_cut = lc_30min.time.value[~near_peak_or_trough]
                flux_cut = combined_flux[~near_peak_or_trough]
                flux_err_cut = lc_30min.flux_err[~near_peak_or_trough]
            #    
            #    phase = np.mod(t-t0_rot,p_rot)/p_rot
            #    plt.figure()
            #    plt.scatter(phase,flux, c = 'k', s = 2)
            #    near_trough = (phase<0.1/p_rot) | (phase>1-0.1/p_rot)
            #    t_cut_bottom = t[~near_trough]
            #    flux_cut_bottom = combined_flux[~near_trough]
            #    flux_err_cut_bottom = lc_30min.flux_err[~near_trough]
            #    
            #    phase = np.mod(t_cut_bottom-t0_rot,p_rot)/p_rot
            #    near_peak = (phase<0.5+0.1/p_rot) & (phase>0.5-0.1/p_rot)
            #    t_cut = t_cut_bottom[~near_peak]
            #    flux_cut = flux_cut_bottom[~near_peak]
            #    flux_err_cut = flux_err_cut_bottom[~near_peak]
            #    
            #    cut_phase = np.mod(t_cut-t0_rot,p_rot)/p_rot
            #    plt.figure()
            #    plt.scatter(cut_phase, flux_cut, c='k', s=2)
            #    
                # Plot new cut version
                peak_cut_fig = plt.figure()
                plt.scatter(t_cut,flux_cut, c = 'k', s = 2)
                plt.xlabel('Time - 2457000 [BTJD days]')
                plt.ylabel("Relative flux")
                plt.title('{} lc after removing peaks/troughs'.format(target_ID))
                ax = plt.gca()
                #ax.axvline(params.t0+lc_30min.time.value[index], ymin = 0.1, ymax = 0.2, lw=1, c = 'r')
                #ax.axvline(params.t0+params.per+lc_30min.time.value[index], ymin = 0.1, ymax = 0.2, lw=1, c = 'r')
                #ax.axvline(params.t0+2*params.per+lc_30min.time.value[index], ymin = 0.1, ymax = 0.2, lw=1, c = 'r')
                #ax.axvline(params.t0-params.per+lc_30min.time.value[index], ymin = 0.1, ymax = 0.2, lw=1, c = 'r')
                peak_cut_fig.savefig(save_path + "{} - Peak cut fig.png".format(target_ID))
#                    peak_cut_fig.show()
                plt.close(peak_cut_fig)
            except:
                t_cut = lc_30min.time.value
                flux_cut = combined_flux
                flux_err_cut = lc_30min.flux_err.value#/np.median(combined_flux)
                print('Flux cut failed')  
        else:
             t_cut = time_no_flares
             flux_cut = flux_no_flares
             flux_err_cut = flux_err_no_flares#/np.median(flux_err_no_flares)
             print('Flux cut skipped')
             
    ############################## Apply transit mask #########################

        if transit_mask == True:
            period =  8.1382230410723 ##### UPDATE THESE FOR YOUR PLANET!! #####
            epoch = 3903.986925       ##### UPDATE THESE FOR YOUR PLANET!! #####
            duration = (3.23/24)      ##### UPDATE THESE FOR YOUR PLANET!! #####
            phase = np.mod(t_cut-epoch-period/2,period)/period
            
            near_transit = [False]*len(flux_cut)
            
            for i in range(len(t_cut)):
                if abs(phase[i] - 0.5) < duration/period:
                    near_transit[i] = True
            
            near_transit = np.array(near_transit)
            
            t_masked = t_cut[~near_transit]
            flux_masked = flux_cut[~near_transit]
            flux_err_masked = flux_err_cut[~near_transit]
            t_new = t_cut[near_transit]
            
            flux_new = flux_cut[near_transit]
            flux_err_new = flux_err_cut[near_transit]
            
            plt.figure()
            plt.scatter(t_masked,flux_masked,s=8,c='k')
            #plt.plot(t_masked,lowess[:,1],c='blue')
            plt.scatter(t_new,flux_new, s=8, c = 'r')
            plt.xlabel('Time - 2457000 [BTJD days]')
            plt.ylabel('Relative flux')
            plt.title('Original light-curve with cut planet b transits in red')
            
            t_cut = t_masked
            flux_cut = flux_masked
            flux_err_cut = flux_err_masked
            print("Transit mask applied")
            
            ################################################
            # ### Can add in a second one if desired: ########
            # period =  10.156272 #6.95946697 #From Hritam's fit
            # epoch = 1447.0563#1604.02435912 #From Hritam's fit
            # duration = (5.1/24) #0.20271396/2 #From Hritam's fit
            # phase = np.mod(t_cut-epoch-period/2,period)/period
            
            # near_transit = [False]*len(flux_cut)
            
            # for i in range(len(t_cut)):
            #     if abs(phase[i] - 0.5) < duration/period:
            #         near_transit[i] = True
            
            # near_transit = np.array(near_transit)
            
            # t_masked = t_cut[~near_transit]
            # flux_masked = flux_cut[~near_transit]
            # flux_err_masked = flux_err_cut[~near_transit]
            # t_new = t_cut[near_transit]
            
            # flux_new = flux_cut[near_transit]
            # flux_err_new = flux_err_cut[near_transit]
            
            # plt.figure()
            # plt.scatter(t_masked,flux_masked,s=8,c='k')
            # #plt.plot(t_masked,lowess[:,1],c='blue')
            # plt.scatter(t_new,flux_new, s=8, c = 'r')
            # plt.xlabel('Time - 2457000 [BTJD days]')
            # plt.ylabel('Relative flux')
            # plt.title('Original light-curve with cut planet c transits in red')
            
            # t_cut = t_masked
            # flux_cut = flux_masked
            # flux_err_cut = flux_err_masked
            # print("Transit mask 2 applied")
            
    ############################## Interpolate over transit #########################
    
        if interpolate_over_transit == True:
            period = 3.5980715
            epoch = 2379.848245
            duration = (2.8/24)#0.17
            t_transit_interp = np.array([])
            flux_transit_interp = np.array([])
            
            # Remove pesky section of Sector 93
            for_removal3 = [False]*len(t_cut)
            for k in range(len(t_cut)):
                if t_cut[k] > 3828 and t_cut[k] < 3829.98786:
                    for_removal3[k] = True
            for_removal3 = np.array(for_removal3)
            t_cut = t_cut[~for_removal3]
            flux_cut = flux_cut[~for_removal3]
            flux_err_cut = flux_err_cut[~for_removal3]
            sector_array = np.array(sector_list)[~for_removal3]
            exptime_array = np.array(exptime_list)[~for_removal3]

            
            for item in sectors:
                sector_mask = np.where(sector_array==item)
                sector_time = t_cut[sector_mask]
                sector_flux = flux_cut[sector_mask]
                sector_flux_err = flux_err_cut[sector_mask]
                sector_phase = np.mod(sector_time-epoch-period/2,period)/period
                sector_expt = exptime_array[sector_mask][0]
                n_bins_interp = 15*1800/sector_expt
            
                near_transit = [False]*len(sector_time)
            
                for i in range(len(sector_time)):
                    if abs(sector_phase[i] - 0.5) < duration/period:
                        near_transit[i] = True
            
                near_transit = np.array(near_transit)
                sector_t_masked = sector_time[~near_transit]
                sector_flux_masked = sector_flux[~near_transit]
                sector_flux_err_masked = sector_flux_err[~near_transit]
                sector_t_new = sector_time[near_transit]
        
                # Perform smoothing to get better start and end fluxes for interpolation
                lowess = sm.nonparametric.lowess(sector_flux_masked, sector_t_masked, frac=n_bins_interp/len(sector_t_masked))
                sector_smooth_flux = lowess[:,1]
            
                # plt.figure()
                # plt.scatter(sector_t_masked,sector_smooth_flux,s=1,c='k')
                
                # Build interpolation function
                f = interpolate.interp1d(sector_t_masked,sector_smooth_flux, kind = 'linear')
        
                sector_flux_new = f(sector_t_new)
                interpolated_fig = plt.figure()
                plt.scatter(sector_time, sector_flux, s = 8, c = 'k')
                plt.scatter(sector_t_new,sector_flux_new, s=8, c = 'r')
                plt.xlabel('Time - 2457000 [BTJD days]')
                plt.ylabel('Relative flux')
        # #    interpolated_fig.savefig(save_path + "{} - Interpolated over transit mask fig.png".format(target_ID))
            
                sector_t_transit_interp = np.concatenate((sector_t_masked,sector_t_new), axis = None)
                sector_flux_transit_interp = np.concatenate((sector_flux_masked,sector_flux_new), axis = None)
                sorted_order = np.argsort(sector_t_transit_interp)
                sector_t_transit_interp = sector_t_transit_interp[sorted_order]
                sector_flux_transit_interp = sector_flux_transit_interp[sorted_order]
                
                t_transit_interp = np.concatenate((t_transit_interp,sector_t_transit_interp), axis = None)
                flux_transit_interp = np.concatenate((flux_transit_interp,sector_flux_transit_interp), axis = None)
                print(f"Done Sector {item}")
                
            plt.figure()
            plt.scatter(t_transit_interp,flux_transit_interp,s=1,c='k')
    
    
    ############################## LOWESS detrending ##############################
        
        # Full lc
        if detrending == 'lowess_full':
            ### n.b. only use this when all light-curves have the same cadence! ###
            n_bins_og = n_bins
            cadence = expt_cut[0]
            if pipeline == '2min':
                n_bins = n_bins*15
            elif cadence == 1800: #30min cadence - change to np.nanmedian()
                n_bins = n_bins_og
            elif cadence == 600: #10min cadence
                n_bins = n_bins_og*3
            elif cadence == 200: #3min20s cadence 
                n_bins = n_bins_og*3*3
            elif cadence == 120: #2min cadence
                n_bins = n_bins_og*15
            elif cadence == 20: #20s cadence
                n_bins = n_bins_og*15*6  
            print("n_bins = {}".format(n_bins))
            full_lowess_flux = np.array([])
            lowess = sm.nonparametric.lowess(flux_cut, t_cut, frac=n_bins/len(t_cut))
            
        #     number of points = 20 at lowest, or otherwise frac = 20/len(t_section) 
#                print(lowess)
#                overplotted_lowess_full_fig = plt.figure()
#                plt.scatter(t_cut,flux_cut, c = 'k', s = 2)
#                plt.plot(lowess[:, 0], lowess[:, 1])
#                plt.title('{} lc with overplotted lowess full lc detrending'.format(target_ID))
#                plt.xlabel('Time - 2457000 [BTJD days]')
#                plt.ylabel('Relative flux')
            #overplotted_lowess_full_fig.savefig(save_path + "{} lc with overplotted LOWESS full lc detrending.png".format(target_ID))
#                plt.show()
#                plt.close(overplotted_lowess_full_fig)
            
            residual_flux_lowess = flux_cut/lowess[:,1]
            full_lowess_flux = np.concatenate((full_lowess_flux,lowess[:,1]))
            time_from_lowess_detrend = t_cut
            
#                lowess_full_residuals_fig = plt.figure()
#                plt.scatter(t_cut,residual_flux_lowess, c = 'k', s = 2)
#                plt.title('{} lc after lowess full lc detrending'.format(target_ID))
#                plt.xlabel('Time - 2457000 [BTJD days]')
#                plt.ylabel('Relative flux')
#                ax = plt.gca()
            #ax.axvline(params.t0+lc_30min.time[index], ymin = 0.1, ymax = 0.2, lw=1, c = 'r')
            #ax.axvline(params.t0+params.per+lc_30min.time[index], ymin = 0.1, ymax = 0.2, lw=1, c = 'r')
            #ax.axvline(params.t0+2*params.per+lc_30min.time[index], ymin = 0.1, ymax = 0.2, lw=1, c = 'r')
            #ax.axvline(params.t0-params.per+lc_30min.time[index], ymin = 0.1, ymax = 0.2, lw=1, c = 'r')
#            lowess_full_residuals_fig.savefig(save_path + "{} lc after LOWESS full lc detrending.png".format(target_ID))
#                plt.show()
#                plt.close(lowess_full_residuals_fig)
            
            
        # Partial lc
        if detrending == 'lowess_partial':
            expand_final = False
            time_diff = np.diff(t_cut)
            residual_flux_lowess = np.array([])
            time_from_lowess_detrend = np.array([])
            full_lowess_flux = np.array([])
            n_bins_og = n_bins
            
            low_bound = 0
            for i in range(len(t_cut)-1):
                if time_diff[i] > 0.5:
                    high_bound = i+1
                    
                    t_section = t_cut[low_bound:high_bound]
                    flux_section = flux_cut[low_bound:high_bound]
                    expt_section = expt_cut[low_bound:high_bound]
                    cadence = expt_section[0]
#                        print(t_section)
                    if np.average(np.diff(t_section))*24*60 > 20.: #30min cadence - change to np.nanmedian()
                        n_bins = n_bins_og
                    elif 5. < np.average(np.diff(t_section))*24*60 <15.: #10min cadence
                        n_bins = n_bins_og*3
                    elif 3. < np.average(np.diff(t_section))*24*60 <5.: #3min20s cadence 
                        n_bins = n_bins_og*3*3
                    elif 1.5 < np.average(np.diff(t_section))*24*60 < 3.: #2min cadence
                        n_bins = n_bins_og*15
                    elif np.average(np.diff(t_section))*24*60 < 1.0: #20s cadence
                        n_bins = n_bins_og*15*6
                    if len(t_section)>=n_bins:    
                        print("n_bins = {}".format(n_bins))
                        print("Length of section = {}".format(len(t_section)))
                        if interpolate_over_transit == True:
                            lowess = sm.nonparametric.lowess(flux_transit_interp[low_bound:high_bound], t_transit_interp[low_bound:high_bound], frac=n_bins/len(t_section))
                        else:
                            lowess = sm.nonparametric.lowess(flux_section, t_section, frac=n_bins/len(t_section))
                        lowess_flux_section = lowess[:,1]
                        
                        residuals_section = flux_section/lowess_flux_section
                        residual_flux_lowess = np.concatenate((residual_flux_lowess,residuals_section))
                        time_from_lowess_detrend = np.concatenate((time_from_lowess_detrend,t_section))
                        full_lowess_flux = np.concatenate((full_lowess_flux,lowess_flux_section))
                        low_bound = high_bound
                    else:
                        print('Skipped one gap at {}'.format(high_bound))
            
            # Carries out same process for final line (up to end of data)        
            high_bound = len(t_cut)
            
            t_section = t_cut[low_bound:high_bound]
            flux_section = flux_cut[low_bound:high_bound]
            if np.average(np.diff(t_section))*24*60 > 20: #30min cadence
                n_bins = n_bins_og
            elif 5 < np.average(np.diff(t_section))*24*60 <15: #10min cadence
                n_bins = n_bins_og*3
            elif 3. < np.average(np.diff(t_section))*24*60 <5.: #3min20s cadence
                n_bins = n_bins_og*3*3
            elif 1.5 < np.average(np.diff(t_section))*24*60 < 3.: #2min cadence
                n_bins = n_bins_og*15
            elif np.average(np.diff(t_section))*24*60 < 1.0: #20s cadence
                n_bins = n_bins_og*15*6
            if high_bound - low_bound < n_bins:
                old_low_bound = low_bound
                low_bound = high_bound - n_bins
                expand_final = True
            t_section = t_cut[low_bound:high_bound]
            flux_section = flux_cut[low_bound:high_bound]
            if interpolate_over_transit == True:
                lowess = sm.nonparametric.lowess(flux_transit_interp[low_bound:high_bound], t_transit_interp[low_bound:high_bound], frac=n_bins/len(t_section))
            else:
                lowess = sm.nonparametric.lowess(flux_section, t_section, frac=n_bins/len(t_section))
            lowess_flux_section = lowess[:,1]
            
            residuals_section = flux_section/lowess_flux_section
            if expand_final == True:
                shorten_bound = n_bins - (high_bound-old_low_bound)
                residual_flux_lowess = np.concatenate((residual_flux_lowess,residuals_section[shorten_bound:]))
                time_from_lowess_detrend = np.concatenate((time_from_lowess_detrend,t_section[shorten_bound:]))
                full_lowess_flux = np.concatenate((full_lowess_flux,lowess_flux_section[shorten_bound:]))
            else:
                residual_flux_lowess = np.concatenate((residual_flux_lowess,residuals_section))
                time_from_lowess_detrend = np.concatenate((time_from_lowess_detrend,t_section))
                full_lowess_flux = np.concatenate((full_lowess_flux,lowess_flux_section))
        
    #    ########################## Periodic BLS Search ##################################
        print('Completed lowess detrending')
        # Create periodogram
        durations = np.linspace(0.025, 0.5, 100) * u.day

        if detrending == 'lowess_full' or detrending == 'lowess_partial':
            if multi_sector != False:
                # Make time cut so only latest sector is used for this step (time-saver)
                time_og = t_cut
                flux_og = residual_flux_lowess
                last_sector = np.where(t_cut > t_cut[-1]-60)
                make_time_cut = False
                if make_time_cut == True:
                    t_cut = t_cut[last_sector]
                    BLS_flux = residual_flux_lowess[last_sector]
                else:
                    BLS_flux = residual_flux_lowess
            else:
                BLS_flux = residual_flux_lowess
        else:
            BLS_flux = combined_flux
        
        model = BoxLeastSquares(t_cut*u.day, BLS_flux)
        #max_per = 30
        if max_per == False:
            max_per = max_sec_len/2 # Automatically searches to half the length of the longest sector if max_per isn't given
        print("Using max_per = {}".format(max_per))
        freq_factor = 0.1*((max(t_cut)-min(t_cut))/28)**2 
        results = model.autopower(durations, minimum_n_transit=3,frequency_factor=freq_factor,maximum_period=max_per)
        
        # Find the period and epoch of the peak
        index = np.argmax(results.power)
        period = results.period[index]
        t0 = results.transit_time[index]
        duration = results.duration[index]
        transit_info = model.compute_stats(period, duration, t0)
        
        epoch = transit_info['transit_times'][0]
        depth = transit_info['depth'][0]
        dur = results.duration[index].value
        
        
        override_per = False
        if override_per == True:
            period = 6.95946697*u.day 
            epoch = 1604.02435912 
            duration = 0.20271396/2 
            t0 = epoch*u.day
        
        if multi_sector != False:
            # Return flux and time arrays to original multisector length
            t_cut = time_og
            BLS_flux = flux_og 
        
    #    periodogram_fig, ax = plt.subplots(1, 1, figsize=(8, 4))
#            periodogram_fig, ax = plt.subplots(1, 1)
        
        # Highlight the harmonics of the peak period
#            ax.axvline(period.value, alpha=0.4, lw=3)
#            for n in range(2, 10):
#                ax.axvline(n*period.value, alpha=0.4, lw=1, linestyle="dashed")
#                ax.axvline(period.value / n, alpha=0.4, lw=1, linestyle="dashed")
#            
#            # Plot and save the periodogram
#            ax.plot(results.period, results.power, "k", lw=0.5)
#            ax.set_xlim(results.period.min().value, results.period.max().value)
#            ax.set_xlabel("period [days]")
#            ax.set_ylabel("log likelihood")
#            else:
##                ax.set_title('{} - BLS Periodogram after {} detrending - {}R {}d injected planet'.format(target_ID, detrending, params.rp, params.per))
##                ax.set_title('{} - BLS Periodogram after {} detrending'.format(target_ID, detrending))
##                periodogram_fig.savefig(save_path + '{} - BLS Periodogram after lowess partial detrending - {}R {}d injected planet.png'.format(target_ID, params.rp, params.per))
#                periodogram_fig.savefig(save_path + '{} - BLS Periodogram after lowess partial detrending.png'.format(target_ID))
##            plt.close(periodogram_fig)
#            periodogram_fig.show()
        
        periodogram_data = [results.period.value,results.power]
        
        with open(save_path+"{}_periodogram_data.csv".format(target_ID),"w+") as my_csv:
            csvWriter = csv.writer(my_csv,delimiter=',')
            csvWriter.writerows(periodogram_data)
        print('Periodogram stuff done')
        
    
    ##  ################################## Phase folding ##########################
        # Find indices of 2nd and 3rd peaks of periodogram
        all_peaks = scipy.signal.find_peaks(results.power, width = 5, distance = 10)[0]
        all_peak_powers = results.power[all_peaks]
        sorted_power_indices = np.argsort(all_peak_powers)
        sorted_peak_powers = all_peak_powers[sorted_power_indices]
        sorted_peak_periods = results.period[all_peaks][sorted_power_indices]
        
        # MASKS ALL HARMONICS OF MAXIMUM POWER PERIOD
        # n.b. Uses a similar technique to masking bad times is tess_systematics cleaner:
        # E.g. mask all those close to 1.5, 2, 2.5, 3, 3.5, 4, ..., 10 etc times the max period
        # and then search through rest as normal
        harmonic_mask = [False]*len(sorted_peak_powers)
        harmonics = period.value*np.array([0.5,0.75,1,1.25,1.5,1.75,2,2.5,3,3.5,4,4.5,5,5.5,6,
                                           6.5,7,7.5,8,8.5,9,9.5,10])
        simplified_harmonics = period.value*np.array([0.333,0.5,0.75,1,1,1.5,2,3,4,5,6,7,8,9,10])
#            print('Created Harmonics')
        
        for i in simplified_harmonics:
            for j in range(len(sorted_peak_periods)):
#                    print(sorted_peak_periods[j].value - i)
                if abs(sorted_peak_periods[j].value - i) < 0.1:
                    harmonic_mask[j] = True
        harmonic_mask = np.array(harmonic_mask)
        sorted_peak_powers = sorted_peak_powers[~harmonic_mask]
        sorted_peak_periods = sorted_peak_periods[~harmonic_mask]
        
        # Find info for 2nd largest peak in periodogram
        index_peak_2 = np.where(results.power==sorted_peak_powers[-1])[0]
        period_2 = results.period[index_peak_2[0]]
        t0_2 = results.transit_time[index_peak_2[0]]
        
        # Find info for 3rd largest peak in periodogram
        index_peak_3 = np.where(results.power==sorted_peak_powers[-2])[0]
        period_3 = results.period[index_peak_3[0]]
        t0_3 = results.transit_time[index_peak_3[0]]
        
        #print('Max BLS Period = {} days, t0 = {}'.format(period.value, t0.value))        
#            phase_fold_plot(t_cut, BLS_flux, period.value, t0.value, target_ID, save_path, '{} {} residuals folded by Periodogram Max ({:.3f} days)'.format(target_ID, detrending, period.value))
#            period_to_test = p_rot
#            t0_to_test = 1332
#            phase_fold_plot(t_cut, BLS_flux, p_rot, t0_to_test, target_ID, save_path, '{} folded by rotation period ({} days)'.format(target_ID,period_to_test))

        #print("Absolute amplitude of main variability = {}".format(amplitude_peaks))
        #print('Main Variability Period from Lomb-Scargle = {:.3f}d'.format(p_rot))
        #print("Main Variability Period from BLS of original = {}".format(rot_period))
        #variability_table.add_row([target_ID,p_rot,rot_period,amplitude_peaks])
        print("Phase folding complete")
        ############################# Eyeballing ##############################
        """
        Generate 2 x 2 eyeballing plot
        """

        
#             # Folded or zoomed plot setup
        epoch = t0.value
        period = period.value
        print('Main epoch is {}'.format(t0.value))#+lc_30min.time.value[0]))
        print('Main Period is {} days'.format(period))
        phase = np.mod(t_cut-epoch-period/2,period)/period 


        #2x2 eyeballing plot with shared time axes:
        eyeballing_fig2 = plt.figure(figsize = (16,10),dpi = 120)
        
        ax1 = plt.subplot(221)
        ax2 = plt.subplot(222, sharex=ax1)
        ax3 = plt.subplot(223)
        ax4 = plt.subplot(224)
        
        # Original DIA with injected transits setup
        ax1.scatter(lc_30min.time.value, combined_flux, s=1, c= 'k')
        ax1.set_ylabel('Normalized Flux')
        ax1.set_xlabel('Time- 2457000 [BTJD days]')
        ax1.plot(time_from_lowess_detrend,full_lowess_flux)
        ax1.text(0.8,0.95,'n_bins = {}'.format(n_bins),transform=ax1.transAxes)
        
        # Detrended figure setup
        ax2.scatter(t_cut, BLS_flux, c = 'k', s = 1, label = '{} residuals after {} detrending'.format(target_ID,detrending))
        ax2.set_ylabel('Normalized Flux')
        ax2.set_xlabel('Time - 2457000 [BTJD days]')
        
        # Periodogram setup
        ax3.plot(results.period, results.power, "k", lw=0.5)
        #ax3.set_xlim(results.period.min().value, 25)
        ax3.set_xlim(results.period.min().value, results.period.max().value)
        ax3.set_xlabel("period [days]")
        ax3.set_ylabel("log likelihood")
        ax3.axvline(period, alpha=0.4, lw=3)
        for n in range(2, 10):
            ax3.axvline(n*period, alpha=0.4, lw=1, linestyle="dashed")
            ax3.axvline(period/n, alpha=0.4, lw=1, linestyle="dashed")
        
        # Folded or zoomed plot setup
        if multi_sector == True:
            ax4.scatter(phase[:741], BLS_flux[:741], c='b', s=1,label='Sector 3')
            ax4.scatter(phase[741:], BLS_flux[741:], c='r', s=1,label='Sector 30')
            ax4.legend()
        else:
            ax4.scatter(phase,BLS_flux,c='k',s=1)
        ax4.text(0.8,0.95,'P = {:0.4} days'.format(period),transform=ax4.transAxes)
        ax4.set_xlabel('Phase')
        ax4.set_ylabel('Normalized Flux')
        ax4.set_xlim(0,1)
            
        
        eyeballing_fig2.tight_layout()
        if multi_sector != False:
            eyeballing_fig2.savefig(save_path + '{} - Full eyeballing fig multi-sector run.pdf'.format(target_ID))
        else:
            eyeballing_fig2.savefig(save_path + '{} - Full eyeballing fig S{}.pdf'.format(target_ID,sector))
        
        plt.show()
        
        ################## Saving lcs and period data to file  ###################

        d = {'time_og':lc_30min.time.value,'flux_og':lc_30min.flux.value,'err_og':lc_30min.flux_err.value,'flux_bkg':lc_30min.sap_bkg.value,'time_f':t_cut,'flux_detr':BLS_flux,'flux_err_f':flux_err_cut, 'lowess_time':time_from_lowess_detrend,'lowess_flux':full_lowess_flux}
        save_data = pd.DataFrame.from_dict(d, orient='index')
        save_data.to_csv(save_path+'{}_lc_data.csv'.format(target_ID), index=False)
        
        # detrended_lc = lightkurve.lightcurve.TessLightCurve(time=t_cut, flux=BLS_flux, flux_err =lc_30min.flux_err)
        # detrended_lc.to_csv(save_path + '{}_detrended_lc.csv'.format(target_ID),overwrite=True)
        
        # lowess_fit_lc = lightkurve.lightcurve.TessLightCurve(time=time_from_lowess_detrend,flux=full_lowess_flux)
        # lowess_fit_lc.to_csv(save_path + '{}_lowess_fit_lc.csv'.format(target_ID),overwrite=True)
        
        print('Made it to printing Period info table')
        with open(save_path+'Period_info_table_general_targets.csv','a') as f:
            data_row = [target_ID,multi_sector,np.max(results.power),period,transit_info['transit_times'][0].value,depth,dur,period_2.value,t0_2.value,period_3.value,t0_3.value, p_rot]
            writer = csv.writer(f, delimiter=',')
            # writer.writerow(["your", "header", "foo"])  # write header
            writer.writerow(data_row)
    
    ###################################################################
    
        print('Number analysed = {}'.format(num_done))
        num_done += 1
        current = time_track.time()
        print('Elapsed time = {}s'.format(current - start))
    if find_freq == True:
        np.savetxt(save_path+'young_star_freqs_S{}_test.txt'.format(sector),freq_table)
    return t_cut, BLS_flux, phase, epoch, period

# Set overall figsize
plt.rcParams["figure.figsize"] = (8.5,4)
plt.rcParams['savefig.dpi'] = 180

########################## Constants ##########################################

G = 6.6743*10**-11 #m^3.kg^-1.s^-2
m_Sun = 1.9891*10**30 #kg
r_Sun = 695510 #km
r_Jup = 69911  #km
r_Nep = 24622  #km
r_Earth = 6371 #km
au = 149597871 #km

########################## INPUTS #####################################################
save_path = './'                 # Defaults to working directory
multi_sector = [1,27]            # Either use: True to get all available sectors OR: a list of sectors, e.g. [1,27,28]
sector = 1                       # Only used if multi_sector == False
target_ID_list = [410214986]     # Input list of TIC numbers to detrend/search - can be any length, just create a list of integers
pipeline = 'shortest_cadence'    # Recommend 'shortest_cadence' - Can be '2min', '30min','10min' or 'shortest_cadence' 
detrending = 'lowess_partial'    # Recommend 'lowess_partial - Can be 'lowess_full' or 'lowess_partial'
n_bins = 30                      # Number of points in each bin. Based on 30min cadence, so n_bins = 30 corresponds to a 15hr window (recommended for most young stars)
max_per = False                  # Change to a number of days to set a user-defined maximum period to search for in the periodogram, otherwise defaults to half the length of the longest sector
use_peak_cut = False             # Recommend False unless variability very sharp
binned = False                   # Only used for aditional phase-fold plots
transit_mask = False             # 'True' masks a planet signal of choice to allow a search for additional planets - adjust the period, t0 and duration in the 'Apply transit mask' section
interpolate_over_transit = False # Can be toggled on when the planet is already known to reduce the 'M' shape of the transit
find_freq = False                # Can be turned on if interested in the three strongest (non-alias) frequencies from a Lomb-Scargle search
injected_planet = False          ### n.b. untested in newest pipeline ### # Can be 'exo_archive', 'set_period', 'set_depth', 'user_defined' or False
######################################################################################

### Set up table to collect all info on any periodic main stellar variability ###
#variability_table = Table({'Name':[],'LS_Period':[],'BLS_Period':[],'Var_Amplitude':[]},names=['Name','LS_Period','BLS_Period','Var_Amplitude'])
#variability_table['Name'] = variability_table['Name'].astype(str)

### Set up Period_info_table for collecting info - only need to run once for each new Period_info_table ###
#with open(save_path+'Period_info_table_general_targets.csv'.format(sector),'w') as f:
#    info_row = ['# {} bin {}'.format(n_bins,detrending),'Peak cut = {}'.format(use_peak_cut)]
#    header_row = ['TIC','Sector','Max log likelihood','Max Period','Epoch of Max','Depth of max','Duration of Max','2nd highest period','epoch2','3rd Highest Period','epoch3','Rotation Period']
#    writer = csv.writer(f, delimiter=',')
#    writer.writerow(info_row)
#    writer.writerow(header_row)

#with open(save_path+'Failed_lcs.csv','w') as f:
#    info_row = ['TIC', 'Sector']
#    writer = csv.writer(f, delimiter=',')
#    writer.writerow(info_row)

start = time_track.time()
#try:
t_cut_f, BLS_flux_f, phase_f, epoch_f, period_f = ffi_lowess_detrend(save_path = save_path, sector = sector, target_ID_list = target_ID_list, pipeline = pipeline, multi_sector = multi_sector, use_peak_cut = use_peak_cut, binned = binned, transit_mask = transit_mask,interpolate_over_transit=interpolate_over_transit, injected_planet = injected_planet, detrending = detrending, n_bins = n_bins,find_freq = find_freq,remove_flares=False,remove_scattered_light=True,max_per=max_per)
# except:
#     print('Failed for some reason')
end = time_track.time()
print('Total time = {}s'.format(end - start))
#ascii.write(variability_table, save_path + 'Variability_info_eleanor.csv', format='csv', overwrite = True)



