#--------------------------------------------------------------------------------------------------------------#
#                        Script to store functions used in "test-retes.ipynb"                                  #
#                                                                                                              #
#                                    Črt Rozman, October 2024                                                  #
#--------------------------------------------------------------------------------------------------------------#

import os 
import re
import numpy as np
from dateutil import parser
from collections import defaultdict
import nibabel as nib
import matplotlib.pyplot as plt


#--------------------------------------------------------------------------------------------------------------#
#        Function to count how many different patients we have and how many scans each of them has.            #
#--------------------------------------------------------------------------------------------------------------#

def count_patients_scans_helper(folder_path, pattern):
    patient_scans = defaultdict(int)
    # Loop through all the files in the folder
    for filename in os.listdir(folder_path):
        # Search for the patient ID in the filename
        match = pattern.search(filename)
        if match:
            patient_id = match.group(1)  # Extract patient ID
            # Increment the count for this patient
            patient_scans[patient_id] += 1
    return patient_scans


def count_patients_scan(fspgr_folder_path, mprage_folder_path):
    # Regular expression to find the patient ID in filenames
    fspgr_pattern = re.compile(r'c1bet_crf_rsl_([A-Z0-9]{6})')  # FSPGR patient ID pattern
    mprage_pattern = re.compile(r'c1bet_crf_rsl_(S[0-9]{3})')   # MPRAGE patient ID pattern
    # Use the helper function to count scans in both folders
    fspgr_patient_scans = count_patients_scans_helper(fspgr_folder_path, fspgr_pattern)
    mprage_patient_scans = count_patients_scans_helper(mprage_folder_path, mprage_pattern)
    return fspgr_patient_scans, mprage_patient_scans




#--------------------------------------------------------------------------------------------------------------#
#         Function that creates a dictionary with patient ID as keys and their scan dates as values.           #
#--------------------------------------------------------------------------------------------------------------#

def date_of_scans_helper(folder_path, pattern, date_pattern, patient_scans):    
    # empty dictionary to store patient dates, dictionary with empty list as value
    patient_dates = defaultdict(list)
    # iterating throught all files in folder
    for filename in os.listdir(folder_path):
        # finding match with pattern
        match = pattern.search(filename)
        if match:
            # extracting patient ID
            patient_id = match.group(1)
            # only looking at those patient with 2 scans
            if patient_id in patient_scans:
                date_match = date_pattern.search(filename)
                if date_match:
                    patient_dates[patient_id].append(date_match.group(0))
    return patient_dates 


def date_of_scans(fspgr_folder_path, patient_scans):
    # regular expression for ID and date format
    fspgr_pattern = re.compile(r'c1bet_crf_rsl_([A-Z0-9]{6})')
    fspgr_date_pattern = re.compile(r'\d{4}-\d{2}-\d{2}')
    fspgr_dates = date_of_scans_helper(fspgr_folder_path, fspgr_pattern, fspgr_date_pattern, patient_scans)
    return fspgr_dates




#--------------------------------------------------------------------------------------------------------------#
#         Function that stores the paths of the .nii files for easier access later on                          #
#--------------------------------------------------------------------------------------------------------------#

def filepaths_helper(folder, pattern, patient_scans): 
    # storing the file paths in an empty array
    fp = []
    for filename in os.listdir(folder):
        filepath = os.path.join(folder, filename)
        match = pattern.search(filename)
        if match: 
            patient_id = match.group(1)
            if patient_id in patient_scans:
                fp.append(filepath)
    return fp


def filepaths(fspgr_folder, mprage_folder, patient_scans):
    fspgr_pattern = re.compile(r'wbet_crf_rsl_([A-Z0-9]{6})')
    mprage_pattern = re.compile(r'wbet_crf_rsl_(S[0-9]{3})')
    fspgr_files = filepaths_helper(fspgr_folder, fspgr_pattern, patient_scans)
    mprage_files = filepaths_helper(mprage_folder, mprage_pattern, patient_scans)
    return fspgr_files, mprage_files




#--------------------------------------------------------------------------------------------------------------#
#                     Function that separates first scans from the second scans                                #
#--------------------------------------------------------------------------------------------------------------#

def separate_scans(files):
    first_scans = []
    second_scans = []
    for i in range(len(files)): 
        if i % 2 == 0:                     # even index is first scan, odd is second scan
            first_scans.append(files[i])
        else: 
            second_scans.append(files[i])
    return first_scans, second_scans


#--------------------------------------------------------------------------------------------------------------#
#              Function to prepare patient data: flatten 3D array to 1D and normalize by intensity             #
#--------------------------------------------------------------------------------------------------------------#

def flatten_and_normalize(nii_files, mask=False):
    flat_nii_files = []                 # array to store flattened files
    for nii_file in nii_files:
        img = nib.load(nii_file) 
        img_data = img.get_fdata()       # extracting data
        img_1d = img_data.flatten()      # flattening array
        flat_nii_files.append(img_1d)
    # transform into numpy array, where each column is patients data
    flat_nii_files = np.column_stack(flat_nii_files)
    # normalize if we are dealing with patients data
    if not mask:
        normalized_flat_nii_files = flat_nii_files / np.sum(flat_nii_files, axis=0)
    # no need to normalize if we are dealing with mask
    return normalized_flat_nii_files


# the normalizing in flatten_and_normalize function might be wrong, so I will do it again without normalization
def flatten(nii_files):
    flat_nii_files = []                 # array to store flattened files
    for nii_file in nii_files:
        img = nib.load(nii_file) 
        img_data = img.get_fdata()       # extracting data
        img_1d = img_data.flatten()      # flattening array
        flat_nii_files.append(img_1d)
    # transform into numpy array, where each column is patients data
    flat_nii_files_stacked = np.column_stack(flat_nii_files)
    # no need to normalize if we are dealing with mask
    return flat_nii_files_stacked



#--------------------------------------------------------------------------------------------------------------#
#              Function to extract mask region names and function to get whole hemispheres as ROI              #
#--------------------------------------------------------------------------------------------------------------#

def mask_roi_titles(mask_txt_file):
    masks_title = []
    with open(mask_txt_file, 'r') as f:
        for line in f:
            parts = line.split()
            if len(parts) > 1:
                masks_title.append(parts[1])
    masks_title_all = masks_title[:-1]               # all roi names
    masks_title_L = masks_title[:-1:2]               # left side roi names
    masks_title_R = masks_title[1::2]                # right side roi names
    return masks_title_all, masks_title_L, masks_title_R


def mask_hemispheres(mask_path, mask_txt_file, flatten=True):
    mask = nib.load(mask_path)                       # loading mask
    mask = mask.get_fdata()                          # extracting data
    # initializing empty arrays
    left_hemisphere_mask = np.zeros_like(mask, dtype=bool)         
    right_hemisphere_mask = np.zeros_like(mask, dtype=bool)       
    # iteration range is the lenght of masks_title_all (we iterate throught all rois)
    it_range = len(mask_roi_titles(mask_txt_file)[0]) + 1
    for i in range(1, it_range):
        # odd regions correspond to left hemisphere
        if i % 2 == 1:                         
            left_hemisphere_mask |= (mask == i)      # summing together all left regions
        # even regions correspond to right hemisphere
        else:
            right_hemisphere_mask |= (mask == i)     # summing together all right regions
    # flattening the arrays
    if flatten:
        left_hemisphere_mask = left_hemisphere_mask.flatten()   
        right_hemisphere_mask = right_hemisphere_mask.flatten()
    return left_hemisphere_mask, right_hemisphere_mask



#--------------------------------------------------------------------------------------------------------------#
#         Function to extracts different ROIs of mask (temporal, frontal lobe and hippocampus for now)         #
#--------------------------------------------------------------------------------------------------------------#

def mask_regions(maskPath, flatten=True):
    # left/right masks for frontal, temporal, hippocampus, amygdala,
    # parahippocampal, precuneus and thalamus
    mask = nib.load(maskPath + 'AAL3pons.nii').get_fdata()

    # label value -> roi name
    labels = {}
    with open(maskPath + 'AAL3pons.txt', 'r') as f:
        for line in f:
            parts = line.split()
            if len(parts) > 1:
                labels[int(parts[0])] = parts[1]

    # ROI name prefixes for each region
    prefixes = {
        'frontal_lobe':    'Frontal',
        'temporal_lobe':   'Temporal',
        'hippocampus':     'Hippocampus',
        'amygdala':        'Amygdala',
        'parahippocampal': 'ParaHippocampal',
        'precuneus':       'Precuneus',
        'thalamus':        'Thal',
    }

    out = {}
    for region, prefix in prefixes.items():
        for side in ('L', 'R'):
            # side from the _L / _R suffix
            vals = [v for v, name in labels.items()
                    if name.startswith(prefix) and name.endswith('_' + side)]
            m = np.zeros_like(mask, dtype=bool)
            for v in vals:
                m |= (mask == v)
            out[(region, side)] = m.flatten() if flatten else m

    return (out[('frontal_lobe', 'L')],    out[('frontal_lobe', 'R')],
            out[('temporal_lobe', 'L')],   out[('temporal_lobe', 'R')],
            out[('hippocampus', 'L')],     out[('hippocampus', 'R')],
            out[('amygdala', 'L')],        out[('amygdala', 'R')],
            out[('parahippocampal', 'L')], out[('parahippocampal', 'R')],
            out[('precuneus', 'L')],       out[('precuneus', 'R')],
            out[('thalamus', 'L')],        out[('thalamus', 'R')])


#--------------------------------------------------------------------------------------------------------------#
#                      Function to calculate the AI of the whole brain ROI or separate ROI                     #
#--------------------------------------------------------------------------------------------------------------#

# takes already prepared flattened, normalized array of .nii data and flattened left/right masks
def calculate_AI(flat_data, left_mask, right_mask):
    # array with lenght of number of scans/patients 
    AI_array = []
    # number of scans/patients
    num_patients = flat_data.shape[1]
    for i in range(num_patients):
        # Extract the intensity values for the left and right hemispheres using the flattened masks
        left_hemisphere_intensity = flat_data[:, i][left_mask == 1]
        right_hemisphere_intensity = flat_data[:, i][right_mask == 1]
        # Calculate the mean of intensity for the left and right hemispheres
        mean_left = np.mean(left_hemisphere_intensity)
        mean_right = np.mean(right_hemisphere_intensity)
        # Calculate the asymmetry index (AI) for this patient
        if mean_left + mean_right != 0:       # Avoid division by zero
            AI = 100 * (mean_left - mean_right) / (mean_left + mean_right)
        else:
            AI = 0    
        AI_array.append(float(AI))
    return AI_array


#--------------------------------------------------------------------------------------------------------------#
#                     Function to normalize AI values by value of AI at baseline (first scan)                  #
#--------------------------------------------------------------------------------------------------------------#

# takes in 2 arrays of AI values, first array values at first scan, second at second
def normalize_AI(AI_first_scan, AI_second_scan):
    AI_first_scan_normalized = []
    AI_second_scan_normalized = []
    for i in range(len(AI_first_scan)):
        # avoid division by 0
        if AI_first_scan[i] != 0: 
            # all the values at first scan will be 1
            AI_first_scan_normalized.append(AI_first_scan[i] / AI_first_scan[i])
            # the values at second scan are divided by corresponding value at first scan
            AI_second_scan_normalized.append(AI_second_scan[i] / AI_first_scan[i])
        else:
            AI_first_scan_normalized.append(1)
            # the values at second scan are divided by corresponding value at first scan
            AI_second_scan_normalized.append(1)
    return AI_first_scan_normalized, AI_second_scan_normalized


#--------------------------------------------------------------------------------------------------------------#
#                                     TEST-RETEST FUNCTIONS                                    #
#--------------------------------------------------------------------------------------------------------------#

# relative difference
def f_RD(m1, m2):
    if (m1 + m2) != 0:
        return 100 * (m2 - m1) / ((m1 + m2)/2)
    else:
        return 0
    
# relative difference not in percentages
def f_RD_no(m1, m2):
    if (m1 + m2) != 0:
        return (m2 - m1) / ((m1 + m2)/2)
    else:
        return 0

# coefficient of variation
def f_CV(sigma, mu):
    return 100 * sigma / mu 

# average of two measurments
def f_mu(m1, m2):
    return (m1 + m2) / 2

# between subject variation
def sigma_between(m1_array, m2_array):
    averages = []
    for i in range(len(m1_array)):
        avg = np.mean([m1_array[i], m2_array[i]])
        averages.append(avg)
    between_subject_std = np.std(averages)
    return between_subject_std

# difference
def f_diff(m1, m2):
    return m2 - m1

#--------------------------------------------------------------------------------------------------------------#
#                        Using the test-retest repeatability function on my datasets                           #
#--------------------------------------------------------------------------------------------------------------#

def calculate_RD(AI_first, AI_second):
    RD_array = []
    for i in range(len(AI_first)):
        RD = f_RD(AI_first[i], AI_second[i])
        RD_array.append(float(RD))
    return RD_array

# LOA_percentage
def calculate_LOA_p(AI_first, AI_second):
    RD_array = []
    for i in range(len(AI_first)):
        RD = f_RD_no(AI_first[i], AI_second[i])
        RD_array.append(float(RD))
    mean_RD = np.mean(RD_array)
    std_RD = np.std(RD_array)
    LOA_p = [(mean_RD + 1.96*std_RD), (mean_RD - 1.96*std_RD)]
    return LOA_p

# means
def calculate_means(AI_first, AI_second):
    means_array = []
    for i in range(len(AI_first)):
        mean = f_mu(AI_first[i], AI_second[i])
        means_array.append(mean)
    return means_array


# differences array
def calculate_diffs(m1_array, m2_array):
    diffs_array = []
    for i in range(len(m1_array)):
        diff = f_diff(m1_array[i], m2_array[i])
        diffs_array.append(diff)             
    return diffs_array      


# Coefficient of variation
# def calculate_CV(AI_first, AI_second):
#     AI_all = AI_first + AI_second
#     mu = np.mean(AI_all)
#     vars = []
#     for i in range(len(AI_first)):
#         avg = (AI_first[i] + AI_second[i]) / 2
#         var = (AI_first[i] - avg) ** 2 + (AI_second[i] - avg) ** 2
#         vars.append(var)
#     sigma_within = np.sqrt(np.mean(vars))
#     CV = 100 * sigma_within / mu
#     return CV

def calculate_CV(AI_first, AI_second):
    AI_all = AI_first + AI_second
    mu = np.mean(AI_all)
    diffs = calculate_diffs(AI_first, AI_second)
    sigma_within = np.std(diffs)
    CV = 100 * sigma_within / mu
    return CV


# Interclass correlation coefficient
# def calculate_ICC(AI_first, AI_second):
#     AI_all = AI_first + AI_second
#     mu = np.mean(AI_all)
#     subs = []
#     vars = []
#     for i in range(len(AI_first)):
#         avg = (AI_first[i] + AI_second[i]) / 2
#         sub = (avg - mu) ** 2
#         subs.append(sub)
#         var = (AI_first[i] - avg) ** 2 + (AI_second[i] - avg) ** 2
#         vars.append(var)
#     sigma_w = np.sqrt(np.mean(vars))
#     sigma_b = np.sqrt(np.sum(subs) / (len(AI_first) - 1))
#     ICC = sigma_b ** 2 / (sigma_b ** 2 + sigma_w ** 2)
#     return ICC

def calculate_ICC(AI_first, AI_second):
    diffs = calculate_diffs(AI_first, AI_second)
    sigma_w = np.std(diffs)
    sigma_b = sigma_between(AI_first, AI_second)
    ICC = sigma_b ** 2 / (sigma_b ** 2 + sigma_w ** 2)
    return ICC
    


# repeatability coefficient (1.96*std), will be used to plot repeatability coefficient 
def calculate_RC(m1_array, m2_array):
    diffs = calculate_diffs(m1_array, m2_array)
    return 1.96*np.std(diffs)


# mean difference will be plotted as solid horizontal line on Bland-Altman plots
def calculate_mean(m1_array, m2_array):
    diffs_array = calculate_diffs(m1_array, m2_array)
    mu = np.mean(diffs_array)
    return mu
                                                                    

# limits of agreement
def calculate_LOA(m1_array, m2_array):
    mean = calculate_mean(m1_array, m2_array)
    rc = calculate_RC(m1_array, m2_array)
    loa = [mean + rc, mean -rc]
    return loa


# response to repeatability ratio (R/R): the percentege of scan-pairs whose change between two timepoints fall outside of LOA.
def calculate_RR(m1_array, m2_array):
    diffs = calculate_diffs(m1_array, m2_array)
    LOA = calculate_LOA(m1_array, m2_array)
    N = len(diffs)
    outsiders = [(diff > LOA[0]) or (diff < LOA[1]) for diff in diffs]
    count_outsiders = np.sum(outsiders) 
    RR = 100 * count_outsiders / N        # in percentages
    return RR