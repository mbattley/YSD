#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Sep 26 12:32:12 2019
utility_belt.py

This script collects a series of functions that are useful oevr many different
codes

@author: mbattley
"""

import batman
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from astroquery.mast import Catalogs
from scipy import optimize
from astropy.timeseries import LombScargle
from astropy import constants as const
from astropy.constants import M_sun, R_sun, M_jup, R_jup, au, G
from astropy import units as u

def convertRAback(ra):
    ra = float(ra)
    hr = ra / 360. * 24. // 1
    mins = (ra / 360. * 24. - hr) * 60 // 1
    sec = ((ra / 360. * 24. - hr) * 60 - mins) * 60
    return hr, mins, sec

def convertDecback(dec):
    dec = float(dec)
    deg = np.sign(dec) * (np.abs(dec) // 1)
    mins = (np.abs(dec) - np.abs(deg)) * 60 // 1
    sec = ((np.abs(dec) - np.abs(deg)) * 60 - mins) * 60
    return deg, mins, sec

def convert_RA_Dec_array_to_hms(RA_array,Dec_array):
    RA_hms = np.zeros(len(RA_array))
    Dec_dms = np.zeros(len(RA_array))
    for i in np.arange(len(RA_array)):
        RA_h, RA_m, RA_s = convertRAback(RA_array)
        Dec_d, Dec_m, Dec_s = convertDecback(Dec_array)
        if RA_s < 10:
            RA_hms[i] = '{:0>2d}:{:0>2d}:0{:.2f}'.format(int(RA_h),int(RA_m),RA_s)
        else:
            RA_hms[i] = '{:0>2d}:{:0>2d}:{:.2f}'.format(int(RA_h),int(RA_m),RA_s)
        if Dec_s<10:
            Dec_dms[i] = '{:0>2d}:{:0>2d}:0{:.2f}'.format(int(Dec_d),int(Dec_m),Dec_s)
        else:
            Dec_dms[i] = '{:0>2d}:{:0>2d}:{:.2f}'.format(int(Dec_d),int(Dec_m),Dec_s)
    return RA_hms, Dec_dms


def trig_func(t,f,a,b,c):
    return a*np.sin(2*np.pi*f*t) + b*np.cos(2*np.pi*f*t) + c

def next_highest_freq(time, flux, freq, f_remove, plot_ls_fig = False,target_ID = ''):
    popt_maxV, pcov_maxV = optimize.curve_fit(lambda t, a, b, c: trig_func(t,f_remove, a, b, c), time, flux, maxfev=1000)
    max_var = trig_func(time,f_remove,*popt_maxV)
    flux = flux/max_var
    power = LombScargle(time, flux).power(freq)
    if plot_ls_fig == True:
        ls_fig = plt.figure()
        plt.plot(freq, power, c='k', linewidth = 1)
        plt.xlabel('Frequency')
        plt.ylabel('Power')
        plt.title('{} LombScargle Periodogram'.format(target_ID))
        ls_fig.show()
    i = np.argmax(power)
    freq_2 = freq[i]
    return freq_2, flux

def find_freqs(time, flux, plot_ls_fig = True, target_ID = ''):
    
    # Remove frequencies associated with 14d data gap
    print('Made it in to find_freqs')
    f=1/14
    popt_sys, pcov_sys = optimize.curve_fit(lambda t, a, b, c: trig_func(t,f, a, b, c), time, flux, maxfev=1000)
    print('Got fitting parameters')
    sys_var = trig_func(time,f,*popt_sys)
    flux = flux/sys_var
    print('Got rid of 14d period')
    
     #From Lomb-Scargle
    freq = np.arange(0.05,4.1,0.00001)
    power = LombScargle(time, flux).power(freq)
    if plot_ls_fig == True:
        ls_fig = plt.figure()
        plt.plot(freq, power, c='k', linewidth = 1)
        plt.xlabel('Frequency')
        plt.ylabel('Power')
        plt.title('{} LombScargle Periodogram for original lc'.format(target_ID))
        ls_fig.show()
#        ls_fig.savefig(save_path + '{} - Lomb-Scargle Periodogram for original lc.png'.format(target_ID))
#        plt.close(ls_fig)
    i = np.argmax(power)
    freq_rot = freq[i]
    print('Found highest freq')
    
    # Remove highest frequency to get 2nd highest
    f_remove=freq_rot
    freq_2, flux = next_highest_freq(time, flux, freq, f_remove, plot_ls_fig = False)
        
    # Remove 2nd highest frequency to get 3rd highest
    f_remove=freq_2
    freq_3, flux = next_highest_freq(time, flux, freq, f_remove, plot_ls_fig = False)

    freq_list = [freq_rot,freq_2,freq_3]
    print('Compiled freq list')
    
    #final_fig = plt.figure()
    #plt.scatter(time,flux,s=1,c='k')
    #plt.show()
    
    return freq_list

def tic_stellar_info(target_ID, from_file = False, filename = 'BANYAN_XI-III_members_with_TIC.csv'):
    if from_file == True:
        table_data = Table.read(filename , format='ascii.csv')
        
        # Obtains ra and dec for object from target_ID
        i = list(table_data['main_id']).index(target_ID)
        #camera = table_data['S{}'.format(sector)][i]
        tic = table_data['MatchID'][i]
        r_star = table_data['Stellar Radius'][i]
        T_eff = table_data['T_eff'][i]
        
    else:
        TIC_table = Catalogs.query_object(target_ID, catalog = "TIC")
        tic = TIC_table['ID'][0]
#        print(TIC_table[0])
        r_star = TIC_table['rad'][0]
        T_eff = TIC_table['Teff'][0]
    
    return tic, r_star, T_eff

def planet_size_from_depth(target_ID, depth):
    tic, r_star, T_eff = tic_stellar_info(target_ID)
    
    r_Sun = 695510 #km
    r_Jup = 69911  #km
    r_Nep = 24622  #km
    r_Earth = 6371 #km
    
    r_p_solar = r_star*np.sqrt(depth) # Radius in Solar radii
    r_p_km = r_p_solar*r_Sun          # Radius in km
    r_p_Jup = r_p_km/r_Jup            # Radius in Jupiter radii
    r_p_Nep = r_p_km/r_Nep            # Radius in Neptune radii
    r_p_Earth = r_p_km/r_Earth        # Radius in Earth radii
    
    print('Planet size:')
    print('{} R_solar'.format(r_p_solar))
    print('{}km'.format(r_p_km))
    print('{} R_Jup'.format(r_p_Jup))
    print('{} R_Nep'.format(r_p_Nep))
    print('{} R_Earth'.format(r_p_Earth))
    
    return r_p_Jup

def fraction_of_breakup_rotation(r_star,m_star,per):
    """
    Determines omega ratio, the ratio of rotation rate to critical rotation rate
    """
    
    # n.b. Period in hours, r and m in stellar units
    
    omega_ratio = 2*np.pi*np.sqrt(r_star**3/m_star)/per
    
    return omega_ratio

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

def phase_fold_plot(t, lc, period, epoch, target_ID, save_path, title, binned = True, n_bins=15):
    """
    Phase-folds the lc by the given period, and plots a phase-folded light-curve
    for the object of interest
    """
    phase = np.mod(t-epoch-period/2,period)/period 
    
    phase_fold_fig  = plt.figure(figsize = (10,4))
    plt.scatter(phase, lc, c='k', s=1)
    if title == True:
        plt.title('{} light-curve folded by {:.4f} days'.format(target_ID,period))
    plt.xlabel('Phase')
    plt.ylabel('Normalized Flux')
    plt.xlim([0,1])
#    plt.ylim([1-1.1*(1-np.min(lc)),1.1*(np.max(lc)-1)+1])
    if binned == True:
        sort_array = np.argsort(phase)
        new_phase = phase[sort_array]
        new_lc = lc[sort_array]
        binned_phase, binned_lc = bin(new_phase, new_lc, binsize=n_bins, method='mean')
        plt.scatter(binned_phase, binned_lc, c='r', s=4)
    else:
        new_phase = phase
        new_lc = lc
    #plt.savefig(save_path + '{} - Phase folded by {} days.png'.format(target_ID, period))
    plt.show()
    #plt.close(phase_fold_fig)
    
    #return new_phase, new_lc

#def phase_fold_plot(t, lc, period, epoch, target_ID, save_path, title, binned = False):
#    """
#    Phase-folds the lc by the given period, and plots a phase-folded light-curve
#    for the object of interest
#    """
#    phase = np.mod(t-epoch-period/2,period)/period 
#    
#    phase_fold_fig  = plt.figure()
#    plt.scatter(phase, lc, c='k', s=2)
#    plt.title(title)
#    plt.xlabel('Phase')
#    plt.ylabel('Normalized Flux')
#    if binned == True:
#        binned_phase, binned_flux = bin(phase, lc, binsize=15, method='mean')
#        plt.scatter(binned_phase, binned_lc, c='r', s=4)
##    plt.savefig(save_path + '{} - Phase folded by {} days.pdf'.format(target_ID, period))
#    plt.show()
##    plt.close(phase_fold_fig)
#    
#    return binned_phase, binned_flux
 
 
def binned(time, flux, binsize=15, method='mean'):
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

def index_binning(x, size):
    if isinstance(size, float):
        bins = np.arange(np.min(x), np.max(x), size)
    else:
        x = np.arange(0, len(x))
        bins = np.arange(0.0, len(x), size)

    d = np.digitize(x, bins)
    n = np.max(d) + 2
    indexes = []

    for i in range(0, n):
        s = np.where(d == i)
        if len(s[0]) > 0:
            s = s[0]
            indexes.append(s)

    return indexes

def binn_time(time, flux, flux_err = False,bins=7 / 24 / 60):
    indexes = index_binning(time, bins)
    binned_time = np.array([np.mean(time[i]) for i in indexes])
    binned_flux = np.array([np.mean(flux[i]) for i in indexes])
    if type(flux_err) == bool:
        binned_error = np.array([np.std(flux[i]) / np.sqrt(len(i)) for i in indexes])
    else:
        binned_error = np.array([np.sqrt(np.sum(flux_err[i]**2))/len(flux_err[i]) for i in indexes])
    return binned_time, binned_flux, binned_error

def bin_err(time,err,binsize=15):
    """
    Bins errors in quadrature
    """
    n_bins = len(time) // binsize
    indexes = np.array_split(np.arange(len(time)), n_bins)
    binned_time = np.array([np.mean(time[a]) for a in indexes])
    binned_flux = np.array([np.sqrt(np.sum(err[a]**2))/len(err[a]) for a in indexes])
    
    return binned_time, binned_flux

def calculate_TSM(R_p,R_star,m_J,T_eq=0,M_p=0,T_star=0,a=0,target='planet'):
    """
    Calculates the Transmission Spectroscopy Metric (TSM) for a given planet

    Parameters
    ----------
    R_p : float
        Planet Radius (Earth radii)
    R_star : float
        Stellar radius (Solar radii)
    m_J : float
        J-band magnitude of host star
    T_eq : float, optional
        Planet Equilibrium temperature. The default is 0. If not supplied, then
        T_star and a are required
    M_p : float, optional (Earth masses)
        Planet mass. If not supplied, will be calculated from empirical 
        mass-radius relationship of Chen & Kipping (2017)
    T_star : float, Required if T_eq not supplied
        Stellar effective temperature. The default is 0.
    a : float, Required if T_eq not supplied
        Orbital semi-major axis (solar radii). The default is 0.

    Returns
    -------
    TSM for given planet

    """
    
    # Calculate M_p if not known
    if M_p == 0:
        if R_p < 1.23:
            M_p = 0.9718*R_p**3.58
        else:
            M_p = 1.436*R_p**1.70
    
    # Calculate T_eq if not known
    if T_eq == 0:
        T_eq = T_star*np.sqrt(R_star/a)*0.25**0.25
    
    
    # Calculate scale factor based on planetary radius
    if R_p < 1.5:
        scale_factor = 0.19
    elif R_p > 1.5 and R_p < 2.75:
        scale_factor = 1.26
    elif R_p > 2.75 and R_p < 4.0:
        scale_factor = 1.28
    elif R_p > 4.0 and R_p <= 10.0:
        scale_factor = 1.15
    elif R_p >10.0:
        scale_factor = 1
    
    tsm = scale_factor * ((R_p**3*T_eq)/(M_p*R_star**2)) * 10**(-m_J/5)
    
    print('TSM for {} = {:.4}'.format(target,tsm))
    
    return tsm

def calculate_atmospheric_scale_height(T_eq,M_p,R_p,target='planet'):
    """
    Calculates the Atmospheric Scale height for a given planet

    Parameters
    ----------
    T_eq : float
        Planet Equilibrium temperature (K)
    R_p : float
        Planet Radius (Jupiter radii)
    M_p : float
        Planet mass (Jupiter masses)

    Returns
    -------
    H: Scale height for given planet (km)

    """
    M_p = M_p*M_jup.value # Convert from Jupiter masses to kg
    R_p = R_p*R_jup.value # Conert from Jupiter radii to m
    
    
    k_b = 1.380649e-23 #Boltzmann constant (J/K)
    g_p = G.value*M_p/(R_p**2) # Planet surface gravity (m/s**2)
    mu = 2.3 * 1.66054e-27# mean molecular mass - first number in amu; for H/He atmosphere, as used by Wittenmyer et al. 2022
    
    H = k_b*T_eq/(mu*g_p)
    
    H_km = H/1000 
    print('Atmospheric Scale height for {} = {:.4} km'.format(target,H_km))
    
    return H_km



def quick_fit(target_ID,time,flux,t0, per,rp,R_star_sun):
    m_Sun = 1.9891*10**30 #kg
    R_star = R_star_sun*const.R_sun.value
    m_star = 0.96*m_Sun
    
    
    # Initial planet model
    params = batman.TransitParams()
    params.t0 = t0             
    params.per = per          
    params.rp = rp           
    params.a = (((const.G*m_star*(params.per*86400.)**2)/(4.*(np.pi**2)))**(1./3))/R_star #15.0  
    params.a = params.a.value            
    params.inc = 89.9               
    params.ecc = 0.                      
    params.w = 90.                       
    params.u = [0.1, 0.3]               
    params.limb_dark = "quadratic"
    m = batman.TransitModel(params,time)
    model_flux = m.light_curve(params)

    # lc plot
    plt.figure()
    plt.scatter(time,flux,s=1,c='gray')
    plt.plot(time,model_flux,c='r')
    plt.title('{}'.format(target_ID))
    plt.xlabel('Time (BJD - 2457000)')
    plt.ylabel('Normalised Flux')
    ax1 = plt.gca()
    ax1.text(0.7,0.95,'{:0.4} days'.format(per),transform=ax1.transAxes)
    
    # phase plot
    phase = np.mod(time-t0-per/2,per)/per
    sorted_phase = np.argsort(phase)
    phase_model = phase[sorted_phase]
    model_flux = model_flux[sorted_phase]
    plt.figure()
    plt.scatter(phase,flux,s=1,c='gray')
    plt.plot(phase_model,model_flux,c='orange')
    plt.title('{}'.format(target_ID))
    
def derive_planet_params(P,m_star,r_star,rp_ratio,b,e,a,omega,K,T_eff):
    """
    Derive planetary parameters from Juliet fit.
    
    N.b. all should also work with distributions/quanities for caluclating errors - see astropy.uncertainty 
    Parameters
    ----------
    P : Planetary Period [days]
    m_star : Stellar Mass [M_sun]
    r_star : Stellar Radius [R_Sun]
    rp_ratio : Rp/R* [-]
    b : Impact parameter [-]
    e : Eccentricity [-]
    a : Oribital separation [R*]
    omega : Argument of periastron [deg]
    K : RV_semi-amplitude [m/s]
    T_eff : Stellar effective temperature [K]

    Returns
    -------
    inc: inlcination [deg]
    rp: Planet radius [R_jup]
    rho_p: Planet density [g/cm^-3]
    mp: Planet mass [M_Jup]
    t_dur: Transit duration [hrs]
    a_au: Orbital separation in au [au]
    T_eq: Planet equilibrium temperature
    
    """
    inc = np.degrees(np.arccos((b/a)*(1+e*np.sin(np.deg2rad(omega)))/(1-e**2)))*u.deg #inclination in degrees. n.b. a is already in units of a/r_star
    rp = rp_ratio*r_star*(R_sun)/(R_jup/u.R_jup) #planet radius in jupiter radii
    mp = (4.919*10**(-3)*K*np.sqrt(1-e**2)*P**(1/3)*m_star**(2/3))/np.sin(np.deg2rad(inc)) #planet mass in Jupiter masses
    rho_p = mp*M_jup*1000*u.g/u.kg/(4/3*np.pi*(rp*R_jup/u.R_jup*100*u.cm/u.m)**3)
    t_dur = (P*24)/np.pi*(1/u.rad)*np.arcsin(np.sqrt((r_star*R_sun+rp_ratio*r_star*R_sun)**2-(b*r_star*R_sun)**2)/(a*r_star*R_sun)) # Transit duration in hours
    a_au = u.au*a*r_star*R_sun/au #Orbital separation in au
    T_eq = T_eff*u.K*(1)**(1/4)*np.sqrt(r_star*R_sun/(2*a*r_star*R_sun))
    L_star = (r_star**2)*(T_eff/5772)**4  # Stellar luminosity in L_sun
    S_p = L_star*a_au**-2  # Planetary insolation flux in Earth insolation
    
    return inc, rp, mp, rho_p, t_dur, a_au, T_eq, L_star, S_p 

def calculate_SDE(power):
    """
    Calculates and returns the Signal Detections Efficiency for a given power spectrum
    
    Parameters
    ----------
    power : Power specutrum of interest

    Returns
    -------
    sde: Signal Detection Efficiency

    """
    sde = (np.max(power)-np.average(power))/np.std(power)
    print('SDE = {}'.format(sde))
    
    return sde


def estimate_tess_noise(Tmag,perc=10):
    """

    Parameters
    ----------
    Tmag : TESS magnitude for star
    perc : Noise percentile, chosen from 10th or 50th The default is 10.

    Returns
    -------
    cdpp_1hr : Estimated base TESS noise

    """
    if perc == 10:
        a = 23.1
        b = 140.2
        c = 50.0
    elif perc == 50:
        a = 50.2
        b = 97.4
        c = 92.9
    else:
        print('Please choose desired percentile from 10th or 50th')
        
    cdpp_1hr = a + b*10**(0.2*(Tmag-10)) + c*10**(0.4*(Tmag-10))
    
    return cdpp_1hr

def gaia_G_to_Vmag(Gmag, Gbp, Grp):
    """
    Converts Gaia G to Johnsons V mag using Gmag, G_RP and G_BP
    """
    
    vmag = Gmag + 0.02704 - 0.01424*(Gbp-Grp) + 0.2156*(Gbp-Grp)**2 -0.01426*(Gbp-Grp)**3
    
    print("Vmag = {:.6g}".format(vmag))
    return vmag

def p_rot_from_vsini(vsini, R_star, i=np.pi/2): # n.b. vsini in km/s
    p_rot = (2*np.pi*R_star*696342*np.sin(i))/(vsini) # in s
    p_rot_days = p_rot/(24*60*60)
    print('P_rot ~ {} days'.format(p_rot_days))
    return p_rot_days #n.b. technically Prot/sin(i) returned when i not known, so multiply by sin(i)

def calculate_stellar_rho(R_star, M_star,error = False): # n.b. both in stellar units; error should be given as [R_err, M_err] if not false
    M_star_kg = M_star*1.988416*10**30
    R_star_m = R_star*6.95700*10**8
    rho = M_star_kg/((4/3)*np.pi*R_star_m**3)
    if error != False:
        rel_err_R = error[0]/R_star
        rel_err_M = error[1]/M_star
        rel_err_rho = np.sqrt(rel_err_M**2 + 3*(rel_err_R**2))
        err_rho = rho*rel_err_rho
        print('rho = {} +/- {} kg/m3'.format(rho,err_rho))
    return rho 

def estimate_juliet_dilution(tic_contam):
    '''Convert TICv8 contamination ratio to juliet dilution (Di)'''
    juliet_dilu = 1/(1+tic_contam)
    return juliet_dilu

def calculate_tidal_circularisation_timescale(m_p,R_p,M_star,a_AU):
    """
    Calculates the tidal circularisation timescale for a given planet

    Parameters
    ----------
    m_p : float
        Planet mass (Jupiter masses)
    R_p : float
        Planet Radius (Jupiter radii)
    M_star : float
        Stellar mass (Solar masses)
    a_AU : float
        Orbital separartion (AU)

    Returns
    -------
    t_circ: Tidal circularisation timescale for a given planet (Gyr)

    """
    Qp = 10e6
    t_circ = 1.6*(Qp/10e6)*m_p*(M_star**1.5)*(R_p**5)*(a_AU/0.05)**(13/2) # in Gyr
    
    print("The tidal circularisation timescale = {} Gyr".format(t_circ))
    
    return t_circ

def planet_size_from_depth_rad(depth,r_star):
    
    r_Sun = 695510 #km
    r_Jup = 69911  #km
    r_Nep = 24622  #km
    r_Earth = 6371 #km
    
    r_p_solar = r_star*np.sqrt(depth) # Radius in Solar radii
    r_p_km = r_p_solar*r_Sun          # Radius in km
    r_p_Jup = r_p_km/r_Jup            # Radius in Jupiter radii
    r_p_Nep = r_p_km/r_Nep            # Radius in Neptune radii
    r_p_Earth = r_p_km/r_Earth        # Radius in Earth radii
    
    print('Planet size:')
    print('{} R_solar'.format(r_p_solar))
    print('{}km'.format(r_p_km))
    print('{} R_Jup'.format(r_p_Jup))
    print('{} R_Nep'.format(r_p_Nep))
    print('{} R_Earth'.format(r_p_Earth))
    
    return r_p_Jup

def estimate_planet_mass_from_radius(rad_p):
    """
    Estimates the mass of a planet with known radius based on the new Müller et al. (2024) relations

    Parameters
    ----------
    rad_p : float
        Planet radius (Earth radii)

    Returns
    -------
    mass_p : float
        Estimated planet mass (Earth masses)

    """
    if rad_p < 1.5:
        mass_p = (rad_p/1.02)**(1/0.27)
    elif rad_p >= 1.5 and rad_p < 14:
        mass_p = (rad_p/0.56)**(1/0.67)
    else:
        mass_p = (rad_p/18.6)**(-1/0.06)
    
    print('Estimated planet mass, m_p = {} Earth Masses'.format(mass_p))
    
    return mass_p

def rv_semi_amplitude(P, M_p, M_star,i=90,e=0,M_p_type='Earth'):
    """
    Calculates expected RV semi-amplitude from input period and masses for planet/star
    
    Units:
    P [days]
    M_p [M_Jup]
    M_star [M_Solar]
    
    K [m/s]
    """
    if M_p_type == 'Earth':
        M_p = M_p/317.77 #Convert Earth masses to Jupiter masses
    
    K = 203*(P**(-1/3)) * ((M_p)*np.sin(i/180*np.pi))/((M_star + 9.548e-4*M_p)**(2/3)) * 1/np.sqrt(1-e**2)
    
    print('Expected RV semi-amplitude, K = {}m/s'.format(K))
    return K

def planet_mass_from_K(K, P, M_star, i=90, e=0, M_p_type='Earth', verbose=True):
    """
    Inverse of rv_semi_amplitude: planet mass from an RV semi-amplitude.

    Solves K = 203 P^(-1/3) * M_p sin(i) / (M_star + 9.548e-4 M_p)^(2/3) / sqrt(1-e^2)
    exactly (no M_p << M_star approximation) by solving the equivalent cubic in M_p.

    Units:
    K      [m/s]
    P      [days]
    M_star [M_Solar]
    i      [deg]

    Returns M_p in Earth masses (M_p_type='Earth') or Jupiter masses (M_p_type='Jupiter').
    Note: with i=90 this is the true mass only if the orbit is edge-on;
    otherwise interpret the i=90 result as M_p sin(i).
    """
    c = 9.548e-4  # M_Jup in M_Sun
    sin_i = np.sin(np.radians(i))

    A = K * np.sqrt(1 - e**2) * P**(1/3) / (203 * sin_i)
    A3 = A**3

    # M_p^3 - A^3 c^2 M_p^2 - 2 A^3 c M_star M_p - A^3 M_star^2 = 0   (M_p in M_Jup)
    coeffs = [1.0, -A3 * c**2, -2 * A3 * c * M_star, -A3 * M_star**2]
    roots = np.roots(coeffs)

    # Exactly one positive real root
    real_roots = roots[np.isclose(roots.imag, 0, atol=1e-10)].real
    M_p = real_roots[real_roots > 0].max()

    if M_p_type == 'Earth':
        M_p = M_p * 317.77  # Jupiter -> Earth masses

    if verbose:
        unit = 'M_Earth' if M_p_type == 'Earth' else 'M_Jup'
        print('Expected planet mass, M_p = {} {}'.format(M_p, unit))
    return M_p
        
def check_if_likely_young(prot_star,Teff_star,plot=False,mask='benchmark',make_new_iso=False):
    filename = 'Bouma_1Gyr_isochrone_data_cleaned.csv'
    iso_data = Table.read(filename , format='ascii.csv')
    prot = iso_data['Prot']
    teff = iso_data['Teff']
    quality = np.array(iso_data['Qaul'])
    quality_mask = quality == "TRUE"
    benchmark = np.array(iso_data['Bench'])
    benchmark_mask = benchmark == "TRUE"
    
    if mask == 'quality':
        prot = prot[quality_mask]
        teff = teff[quality_mask]
    elif mask == 'benchmark':
        prot = prot[benchmark_mask]
        teff = teff[benchmark_mask]
        
    #Mask any that are below 3500 because of large scatter
    m_star_mask = teff>3425
    prot = prot[m_star_mask]
    teff = teff[m_star_mask]
    m_star_mask2 = (teff < 3600) & (prot < 10)
    prot = prot[~m_star_mask2]
    teff = teff[~m_star_mask2]
    
    #Sort them
    sorted_arg = np.argsort(teff)
    teff = teff[sorted_arg]
    prot = prot[sorted_arg]
    
    if plot == True:
        fig = plt.figure()
        plt.scatter(teff,prot)
        plt.xlim([7000,3000])
        plt.xlabel('Teff [K]')
        plt.ylabel('Rotation period [days]')
        
    if make_new_iso == True:
        isochrone = np.polyfit(teff,prot,7)
    else:
        isochrone = [ 5.40945646e-22, -1.67627632e-17,  2.17395713e-13, -1.52223108e-09,
                6.16733135e-06, -1.42638474e-02,  1.69781215e+01, -7.51037964e+03]
    teff_test = np.arange(6500,3500,-10)
    #new_y = isochrone[0]*teff_test**4 + isochrone[1]*teff_test**3 + isochrone[2]*teff_test**2 + isochrone[3]*teff_test**1 + isochrone[4]*teff_test**0 #+ isochrone[5]
    new_y = np.polyval(isochrone,teff_test)
    # slow_seq_coeff4 = [-6.336301258949451715e-13,9.920248093787834058e-09,-5.324983628755715337e-05,1.049190219297136406e-01,-2.608575676617707018e+01]
    # slow_seq_coeff7 = [9.045560602192627160e-22,-3.017574067632882561e-17,4.279089251329856177e-13,-3.344616419169157203e-09,1.556629783831268765e-05,-4.314809949099746716e-02,6.596019512257115025e+01,-4.287741681303406949e+04]
    # slow_seq_coeff9 = [3.564142121679491677e-27,-1.659125196440588846e-22,3.420289307344441665e-18,-4.097895020458804557e-14,3.144339041540228896e-10,-1.602232221397470400e-06,5.421465818788666520e-03,-1.174577735745830687e+01,1.478430812049758788e+04,-8.236777576514828950e+06]
    # luke_y4 = np.polyval(slow_seq_coeff4,teff_test)
    # luke_y7 = np.polyval(slow_seq_coeff7,teff_test)
    # luke_y9 = np.polyval(slow_seq_coeff9,teff_test)
    if plot == True:
        plt.plot(teff_test,new_y*1.1,c='orange',label='My poly')
        #plt.plot(teff_test,luke_y9,c='green', label="Luke's slow sequence")
        plt.scatter(Teff_star,prot_star,marker='*',c='r')
        plt.plot([6500,5500],[12.3,12.3],ls='--',c='orange')
        plt.plot([3500,3000],[30,30],ls='--',c='orange')
        plt.title("Prot selection function - 1Gyr")
        #plt.legend()
    
    if Teff_star > 6500:
        print('Hot star; rotation not helpful')
        result = True
    elif 6500 >= Teff_star >= 5500:
        if prot_star <= 12.3:
            print('6500 > Teff > 5500; Prot <=12 days; likely young')
            result = True
        else:
            print('6500 > Teff > 5500; Prot > 12 days; likely NOT young')
            result = False
    elif Teff_star < 3500:
        if prot_star <= 40:
            print('Teff < 3500; Prot <= 40 days; likely young')
            result = True
        else:
            print('Teff < 3500; Prot > 40 days; likely NOT young')
    else:
        # Perform check for star between Teff = 5500 -> 3500:
        iso_prot = np.polyval(isochrone,Teff_star)
        if iso_prot > prot_star:
            print("Stellar_Prot = {}; 1 Gyr Prot = {}".format(prot_star,iso_prot))
            print("Stellar Prot < 1Gyr Prot -> star is likely young")
            result = True
        else:
            print("Stellar_Prot = {}; 1 Gyr Prot = {}".format(prot_star,iso_prot))
            print("Stellar Prot > 1Gyr Prot -> star is likely NOT young")
            result = False
    return result
    
def check_if_likely_young_simple(prot_star,Teff_star):
    isochrone = [ 5.40945646e-22, -1.67627632e-17,  2.17395713e-13, -1.52223108e-09,
            6.16733135e-06, -1.42638474e-02,  1.69781215e+01, -7.51037964e+03]
    
    if Teff_star > 6500:
        print('Hot star; rotation not helpful')
        result = True
    elif 6500 >= Teff_star >= 5500:
        if prot_star <= 12.3:
            print('6500 > Teff > 5500; Prot <=12 days; likely young')
            result = True
        else:
            print('6500 > Teff > 5500; Prot > 12 days; likely NOT young')
            result = False
    elif Teff_star < 3500:
        if prot_star <= 40:
            print('Teff < 3500; Prot <= 40 days; likely young')
            result = True
        else:
            print('Teff < 3500; Prot > 40 days; likely NOT young')
    else:
        # Perform check for star between Teff = 5500 -> 3500:
        iso_prot = np.polyval(isochrone,Teff_star)
        if iso_prot > prot_star:
            print("Stellar_Prot = {}; 1 Gyr Prot = {}".format(prot_star,iso_prot))
            print("Stellar Prot < 1Gyr Prot -> star is likely young")
            result = True
        else:
            print("Stellar_Prot = {}; 1 Gyr Prot = {}".format(prot_star,iso_prot))
            print("Stellar Prot > 1Gyr Prot -> star is likely NOT young")
            result = False
    return result

def semi_major_axis_from_Period(m_star,per):
    # n.b. m_star in M_sun and Period in years
    
    a_au = (m_star*per**2)**(1/3)
    print("Semi-major axis = {} au".format(a_au))
    
    return a_au
    

