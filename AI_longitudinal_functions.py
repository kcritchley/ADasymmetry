#--------------------------------------------------------------------------------------------------------------#
#                       Script to store functions used in "AI_longitudinal.ipynb"                              #
#                                                                                                              #
#                                      Črt Rozman, October 2024                                                #
#--------------------------------------------------------------------------------------------------------------#

import os 
import re
import pandas as pd
import numpy as np
from dateutil import parser
from collections import defaultdict
import nibabel as nib
import matplotlib.pyplot as plt



#--------------------------------------------------------------------------------------------------------------#
#             Function to separate FSPGR and MPRAGE sequencings and store their folders' paths                 #
#--------------------------------------------------------------------------------------------------------------#

def separate_sequencing_dictionary(cohort_path, csv_path):
    # empty dictionaries to store NACCID as key and NACCMRFI as values
    fspgr_folders = defaultdict(list)
    mprage_folders = defaultdict(list)
    # reading the .csv file
    df = pd.read_csv(csv_path)
    # separating based on sequencing
    df_fspgr = df[df['FSPGR'] == 1]
    df_mprage = df[df['MPRAGE'] == 1]
    # iterating throught each patient
    for naccid in df_fspgr['NACCID'].unique():
        # extracting the patients data
        patient_data = df_fspgr[df_fspgr['NACCID'] == naccid]
        # getting all the file names under that patient
        folder_names = [os.path.join(cohort_path, row['NACCMRFI']) for idx, row in patient_data.iterrows()]
        # appending the file names to value of NACCID as key
        fspgr_folders[naccid] = folder_names
    # same for mprage
    for naccid in df_mprage['NACCID'].unique():
        patient_data = df_mprage[df_mprage['NACCID'] == naccid]
        folder_names = [os.path.join(cohort_path, row['NACCMRFI']) for idx, row in patient_data.iterrows()]
        mprage_folders[naccid] = folder_names
    # returning the dictionaries
    return fspgr_folders, mprage_folders



#--------------------------------------------------------------------------------------------------------------#
#                      Function to store .nii files, fspgr and mprage separately                               #
#--------------------------------------------------------------------------------------------------------------#

# storing NACCID as key and filepaths to .nii files as values
def filepaths_dictionary(cohort_path, csv_path, pattern='wbet'):
    # empty dictionaries to store .nii filepaths
    wbet_fspgr_files = defaultdict(list)
    wbet_mprage_files = defaultdict(list)
    # pattern: 'wbet' = whole brain, 'c1'/'c2'/'c3' = grey/white/csf maps
    # loading dictionaries storing paths to parent folders
    fspgr_folders = separate_sequencing_dictionary(cohort_path, csv_path)[0]
    mprage_folders = separate_sequencing_dictionary(cohort_path, csv_path)[1]
    # iterating and accesing the files inside the folders
    for naccid, folder_paths in fspgr_folders.items():
        for folder in folder_paths:
            # skip missing folders
            if not os.path.isdir(folder):
                continue
            files = os.listdir(folder)
            for file in files:
                file_path = os.path.join(folder, file)
                if pattern in file:
                    wbet_fspgr_files[naccid].append(file_path)
    # same for mprage
    for naccid, folder_paths in mprage_folders.items():
        for folder in folder_paths:
            if not os.path.isdir(folder):
                continue
            files = os.listdir(folder)
            for file in files:
                file_path = os.path.join(folder, file)
                if pattern in file:
                    wbet_mprage_files[naccid].append(file_path)
    return wbet_fspgr_files, wbet_mprage_files



#--------------------------------------------------------------------------------------------------------------#
#                   Function to store NACCID as keys and time from first scan as values                        #
#--------------------------------------------------------------------------------------------------------------#

def time_from_baseline(csv_path):
    # empty dictionary
    patient_scan_dates = defaultdict(list)
    # reading .csv file
    df = pd.read_csv(csv_path)
    for naccid in df['NACCID'].unique():
        # extracting the patients data
        patient_data = df[df['NACCID'] == naccid]
        # extracting days, months and years of scan
        months = [row['MRIMO'] for idx, row in patient_data.iterrows()]
        days = [row['MRIDY'] for idx, row in patient_data.iterrows()]
        years = [row['MRIYR'] for idx, row in patient_data.iterrows()]
        # array to store differences 
        diffs = []
        # array to store dates
        dates = np.zeros(len(months), dtype=object)
        for i in range(len(months)):
            dates[i] = ('{}-{}-{}'.format(years[i], months[i], days[i]))
            dates[i] = parser.parse(dates[i])
        for i in range(len(dates)):
            # substracting and dividing by average days in a year
            diffs.append((dates[i] - dates[0]).days / 365.25)
        # adding to array
        patient_scan_dates[naccid] = diffs
    return patient_scan_dates



#--------------------------------------------------------------------------------------------------------------#
#              Function to prepare patient data: load .nii files and flatten from 3D to 1D                     #
#--------------------------------------------------------------------------------------------------------------#

# takes in dictionary prepared by function "filepaths"
def flatten_and_normalize_across_all(nii_dictionary):
    # flatten all images and calculate the global sum
    flat_nii_files = defaultdict(list)
    total_sum = 0
    # flatten images and calculate the total sum
    for naccid, file_paths in nii_dictionary.items():
        for nii_file in file_paths:
            img = nib.load(nii_file)
            img_data = img.get_fdata()
            img_1d = img_data.flatten()
            flat_nii_files[naccid].append(img_1d)
            total_sum += np.sum(img_1d)
    # stack and normalize each NACCID’s images using the global sum
    normalized_flat_nii_files = {}
    for naccid, images_array in flat_nii_files.items():
        # stacking in columns
        stacked_images = np.column_stack(images_array)
        # normalizing
        normalized_images = stacked_images / total_sum
        normalized_flat_nii_files[naccid] = normalized_images
    return normalized_flat_nii_files


# the normalization part might be wrong, so again without normalization
def flatten(nii_dictionary):
    # flatten all images and calculate the global sum
    flat_nii_files = defaultdict(list)
    # flatten images and calculate the total sum
    for naccid, file_paths in nii_dictionary.items():
        for nii_file in file_paths:
            img = nib.load(nii_file)
            img_data = img.get_fdata()
            img_1d = img_data.flatten()
            flat_nii_files[naccid].append(img_1d)
    # stack and normalize each NACCID’s images using the global sum
    flat_nii_files_stacked = {}
    for naccid, images_array in flat_nii_files.items():
        # stacking in columns
        stacked_images = np.column_stack(images_array)
        # normalizing
        flat_nii_files_stacked[naccid] = stacked_images
    return flat_nii_files_stacked
#produces the same results...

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

# takes the output of flatten and normalize across all and left and right masks of whatever region we want
def calculate_AI(normalized_flat_data_dictionary, left_mask, right_mask):
    # dictionary to store AI as values of naccid keys
    AI_dict = defaultdict(list)
    # iterating throught whole input dictionary
    for naccid, data_array in normalized_flat_data_dictionary.items():
        # number of scans of the patient is the second dimension of this data array
        num_scans = data_array.shape[1]
        for i in range(num_scans):
            # extracting intensity values for the left and right ROI using masks
            left_hemisphere_intensity = data_array[:, i][left_mask == 1]
            right_hemisphere_intensity = data_array[:, i][right_mask == 1]
            # mean intensities
            mean_left = np.mean(left_hemisphere_intensity)
            mean_right = np.mean(right_hemisphere_intensity)
            # calculating AI for all scans
            if mean_left + mean_right != 0:
                AI = 100 * (mean_left - mean_right) / (mean_left + mean_right)
            else:
                AI = 0
            AI_dict[naccid].append(float(AI))
    return AI_dict



#--------------------------------------------------------------------------------------------------------------#
#                                  Functions for APOE e4 status                                                #
#--------------------------------------------------------------------------------------------------------------#

# NACCNE4S = number of e4 alleles (0, 1, 2), 9 = missing
# adds apoe_n (0/1/2), apoe_carrier (Yes/No) and apoe_group (e4-/e4+/e4++)
def add_apoe_column(df, investigator_csv_path):
    apo = pd.read_csv(investigator_csv_path, usecols=['NACCID', 'NACCNE4S'], low_memory=False)
    apo = apo[apo['NACCNE4S'].isin([0, 1, 2])]
    # one value per subject
    n = apo.groupby('NACCID')['NACCNE4S'].max()
    out = df.copy()
    out['apoe_n'] = out['subject'].map(n)
    out['apoe_carrier'] = out['apoe_n'].map(lambda v: np.nan if pd.isna(v)
                                            else ('Yes' if v >= 1 else 'No'))
    out['apoe_group'] = out['apoe_n'].map({0: 'e4-', 1: 'e4+', 2: 'e4++'})
    return out


# APOE counts per cohort
def apoe_counts(df):
    rows = []
    for cohort, d in df.groupby('cohort'):
        g = d.drop_duplicates('subject')
        rows.append({'cohort': cohort,
                     'e4- (0)': int((g['apoe_n'] == 0).sum()),
                     'e4+ (1)': int((g['apoe_n'] == 1).sum()),
                     'e4++ (2)': int((g['apoe_n'] == 2).sum()),
                     'missing': int(g['apoe_n'].isna().sum())})
    return pd.DataFrame(rows).set_index('cohort')


# one model per region: AI ~ time * apoe + age_centered
# mode='carrier' uses Yes/No, mode='dose' uses number of alleles
def fit_apoe_models(df, cohort, regions, region_labels, mode='carrier',
                    with_age=True, min_per_group=5):
    import statsmodels.formula.api as smf
    label_map = dict(zip(regions, region_labels))
    d0 = df[(df['cohort'] == cohort) & (df['apoe_n'].notna())]
    if mode == 'carrier':
        term, formula_var = 'apoe_carrier[T.Yes]', 'apoe_carrier'
        counts = d0.drop_duplicates('subject')['apoe_carrier'].value_counts()
        if len(counts) < 2 or counts.min() < min_per_group:
            raise ValueError('{}: need >={} subjects per APOE group, have {}'.format(
                cohort, min_per_group, counts.to_dict()))
    else:
        term, formula_var = 'apoe_n', 'apoe_n'
    formula = 'AI ~ time * {}'.format(formula_var) + (' + age_centered' if with_age else '')
    rows = []
    for region in regions:
        d = d0[d0['region'] == region]
        try:
            m = smf.mixedlm(formula, d, groups=d['subject']).fit(reml=True, method='lbfgs')
            ci = m.conf_int()
            for name, key in [('apoe ({})'.format(mode), term),
                              ('apoe x time', 'time:' + term)]:
                if key in m.params.index:
                    rows.append({'region': label_map[region], 'effect': name,
                                 'estimate': m.params[key], 'ci_low': ci.loc[key, 0],
                                 'ci_high': ci.loc[key, 1], 'p': m.pvalues[key]})
        except Exception:
            for name in ('apoe ({})'.format(mode), 'apoe x time'):
                rows.append({'region': label_map[region], 'effect': name,
                             'estimate': np.nan, 'ci_low': np.nan,
                             'ci_high': np.nan, 'p': np.nan})
    return pd.DataFrame(rows)


#--------------------------------------------------------------------------------------------------------------#
#                        Functions for grey matter AI and total, from c1 maps                                  #
#--------------------------------------------------------------------------------------------------------------#

# same inputs and outputs as calculate_AI, used with c1 maps:
#     data = flatten(filepaths_dictionary(cohort_path, csv_path, pattern='c1')[0])
# c1 maps are unmodulated, so this is grey matter density, not true volume

def calculate_GM_AI(tissue_flat_data_dictionary, left_mask, right_mask):
    # AI of mean grey matter density
    # mean instead of sum because left and right atlas regions differ in size
    AI_dict = defaultdict(list)
    for naccid, data_array in tissue_flat_data_dictionary.items():
        for i in range(data_array.shape[1]):
            scan = data_array[:, i]
            left = scan[left_mask == 1].mean()
            right = scan[right_mask == 1].mean()
            if left + right != 0:
                AI = 100 * (left - right) / (left + right)
            else:
                AI = 0
            AI_dict[naccid].append(float(AI))
    return AI_dict


def calculate_GM_total(tissue_flat_data_dictionary, left_mask, right_mask, voxel_mm3=8.0):
    # left + right grey matter, in mL
    vol_dict = defaultdict(list)
    for naccid, data_array in tissue_flat_data_dictionary.items():
        for i in range(data_array.shape[1]):
            scan = data_array[:, i]
            total = scan[left_mask == 1].sum() + scan[right_mask == 1].sum()
            vol_dict[naccid].append(float(total * voxel_mm3 / 1000.0))
    return vol_dict


#--------------------------------------------------------------------------------------------------------------#
#          Function to get NACCIDs by handedness (HANDED: 1 = left, 2 = right) from investigator file          #
#--------------------------------------------------------------------------------------------------------------#

def handedness_ids(investigator_csv_path, left_code=1, right_code=2):
    # reading only the needed columns
    df = pd.read_csv(investigator_csv_path, usecols=['NACCID', 'HANDED'])
    # one handedness per subject (most common value)
    per_subject = df.groupby('NACCID')['HANDED'].agg(
        lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
    # sets of NACCIDs for left- and right-handed subjects
    left_ids = set(per_subject[per_subject == left_code].index)
    right_ids = set(per_subject[per_subject == right_code].index)
    return left_ids, right_ids



#--------------------------------------------------------------------------------------------------------------#
#                      Function to plot whole brain AI for left and right handed subjects                      #
#--------------------------------------------------------------------------------------------------------------#

# left-handed subjects on the left axis, right-handed on the right axis
def plot_whole_brain_handedness(ai_whole_dict, scan_times, left_ids, right_ids,
                                cohort_name='', scanner_name='', color='crimson',
                                ylim=None, axes=None, savepath=None):
    # own figure if no axes are given
    own_fig = axes is None
    if own_fig:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        fig.suptitle('{} whole brain AI by handedness ({})'.format(cohort_name, scanner_name), fontsize=16)
    ax_left, ax_right = axes[0], axes[1]
    # subject counts
    n_left = 0
    n_right = 0
    for naccid, ai_values in ai_whole_dict.items():
        if naccid not in scan_times:
            continue
        t = scan_times[naccid]
        # skip if times and AI don't match
        if len(t) != len(ai_values):
            continue
        if naccid in left_ids:
            ax_left.plot(t, ai_values, color=color, marker='o')
            n_left += 1
        elif naccid in right_ids:
            ax_right.plot(t, ai_values, color=color, marker='o')
            n_right += 1
    # left-handed panel
    ax_left.set_title('{} left-handed (n={})'.format(cohort_name, n_left))
    ax_left.set_xlabel('Time since first scan [years]')
    ax_left.set_ylabel('Asymmetry Index (AI)')
    # right-handed panel
    ax_right.set_title('{} right-handed (n={})'.format(cohort_name, n_right))
    ax_right.set_xlabel('Time since first scan [years]')
    ax_right.set_ylabel('Asymmetry Index (AI)')
    # same y limits for both panels
    if ylim is not None:
        ax_left.set_ylim(ylim)
        ax_right.set_ylim(ylim)
    if own_fig:
        plt.tight_layout()
        if savepath:
            plt.savefig(savepath, dpi=100, bbox_inches='tight')
        plt.show()
    return n_left, n_right


# one row per cohort
def plot_whole_brain_handedness_cohorts(cohort_ai_dicts, scan_times_list, cohort_names,
                                        left_ids, right_ids, scanner_name='FSPGR',
                                        color='crimson', ylim=None, savepath=None):
    n = len(cohort_ai_dicts)
    fig, axes = plt.subplots(n, 2, figsize=(15, 5 * n))
    fig.suptitle('Whole brain AI by handedness ({})'.format(scanner_name), fontsize=16)
    # keep axes 2D for one cohort
    if n == 1:
        axes = axes.reshape(1, 2)
    for row, (ai_dict, st, name) in enumerate(zip(cohort_ai_dicts, scan_times_list, cohort_names)):
        plot_whole_brain_handedness(ai_dict, st, left_ids, right_ids,
                                    cohort_name=name, scanner_name=scanner_name,
                                    color=color, ylim=ylim, axes=axes[row])
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=100, bbox_inches='tight')
    plt.show()



#--------------------------------------------------------------------------------------------------------------#
#                  Function to plot AI per region, left vs right handed subjects                               #
#--------------------------------------------------------------------------------------------------------------#

# ai_region_list: one AI dict per region
def plot_handedness_by_region(ai_region_list, scan_times, left_ids, right_ids, region_labels,
                              cohort_name='', scanner_name='FSPGR', loa=None,
                              left_color='navy', right_color='crimson', savepath=None):
    fig, axes = plt.subplots(4, 2, figsize=(14, 20))
    fig.suptitle('{} - {} AI by handedness, per region'.format(cohort_name, scanner_name), fontsize=16)
    axes = axes.flatten()
    for i, (ai_dict, label) in enumerate(zip(ai_region_list, region_labels)):
        ax = axes[i]
        n_left = 0
        n_right = 0
        for naccid, ai_values in ai_dict.items():
            if naccid not in scan_times:
                continue
            t = scan_times[naccid]
            if len(t) != len(ai_values):
                continue
            if naccid in left_ids:
                ax.plot(t, ai_values, color=left_color, marker='o', alpha=0.7)
                n_left += 1
            elif naccid in right_ids:
                ax.plot(t, ai_values, color=right_color, marker='o', alpha=0.45)
                n_right += 1
        # limits of agreement (optional)
        if loa is not None:
            ax.axhline(loa[i][0], color='gray', linestyle='--', linewidth=0.8)
            ax.axhline(loa[i][1], color='gray', linestyle='--', linewidth=0.8)
        ax.set_title('{}  (L={}, R={})'.format(label, n_left, n_right))
        ax.set_xlabel('Time since first scan [years]')
        ax.set_ylabel('Asymmetry Index (AI)')
    # legend
    axes[0].plot([], [], color=left_color, label='Left-handed')
    axes[0].plot([], [], color=right_color, label='Right-handed')
    axes[0].legend(fontsize=9, loc='upper right')
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=100, bbox_inches='tight')
    plt.show()



#--------------------------------------------------------------------------------------------------------------#
#          Function to compute mean AI (with SEM and subject counts) by handedness, per region                 #
#--------------------------------------------------------------------------------------------------------------#

def handedness_region_means(ai_region_list, left_ids, right_ids):
    means_L = []
    sems_L = []
    means_R = []
    sems_R = []
    n_L = []
    n_R = []
    for ai_dict in ai_region_list:
        left_vals = []
        right_vals = []
        subs_L = set()
        subs_R = set()
        for naccid, ai_values in ai_dict.items():
            if naccid in left_ids:
                left_vals.extend(list(ai_values))
                subs_L.add(naccid)
            elif naccid in right_ids:
                right_vals.extend(list(ai_values))
                subs_R.add(naccid)
        means_L.append(np.mean(left_vals) if left_vals else np.nan)
        means_R.append(np.mean(right_vals) if right_vals else np.nan)
        sems_L.append(np.std(left_vals) / np.sqrt(len(left_vals)) if len(left_vals) > 1 else 0.0)
        sems_R.append(np.std(right_vals) / np.sqrt(len(right_vals)) if len(right_vals) > 1 else 0.0)
        n_L.append(len(subs_L))
        n_R.append(len(subs_R))
    return means_L, sems_L, means_R, sems_R, n_L, n_R


# bar plot of mean AI per region, one panel per cohort
def plot_handedness_region_summary(cohort_region_lists, cohort_names, left_ids, right_ids,
                                   region_labels, left_color='navy', right_color='crimson', savepath=None):
    n = len(cohort_region_lists)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6), sharey=True)
    if n == 1:
        axes = [axes]
    fig.suptitle('Mean AI by handedness, per region', fontsize=15)
    x = np.arange(len(region_labels))
    width = 0.38
    for ax, ai_list, name in zip(axes, cohort_region_lists, cohort_names):
        mL, sL, mR, sR, nL, nR = handedness_region_means(ai_list, left_ids, right_ids)
        ax.bar(x - width / 2, mL, width, yerr=sL, label='Left-handed', color=left_color, alpha=0.8, capsize=3)
        ax.bar(x + width / 2, mR, width, yerr=sR, label='Right-handed', color=right_color, alpha=0.8, capsize=3)
        ax.axhline(0, color='black', linewidth=0.6)
        # n per group
        ax.set_title('{}  (left n={}, right n={})'.format(name, max(nL) if nL else 0, max(nR) if nR else 0))
        ax.set_xticks(x)
        ax.set_xticklabels(region_labels, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('Mean Asymmetry Index (AI)')
        ax.legend(fontsize=9)
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=100, bbox_inches='tight')
    plt.show()


#--------------------------------------------------------------------------------------------------------------#
#                        Linear mixed models of AI over time by cohort, one per region                         #
#--------------------------------------------------------------------------------------------------------------#

# long dataframe (one row per scan) from the saved AI .npz files
# cohort_csvs: {cohort_name: csv_path}
def build_ai_long_df(cohort_csvs, data_path, regions, region_labels=None, scanner='fspgr'):
    if region_labels is None:
        region_labels = regions
    label_map = dict(zip(regions, region_labels))
    rows = []
    for cohort, csv_path in cohort_csvs.items():
        scan_times = time_from_baseline(csv_path)
        for region in regions:
            # some regions are saved in retry/
            f = os.path.join(data_path, 'retry', 'AI_{}_{}_{}.npz'.format(cohort.lower(), scanner, region))
            if not os.path.exists(f):
                f = os.path.join(data_path, 'AI_{}_{}_{}.npz'.format(cohort.lower(), scanner, region))
            with np.load(f) as data:
                ai = {k: data[k] for k in data}
            for naccid, ai_values in ai.items():
                t = scan_times.get(naccid)
                # skip if times and AI don't match
                if t is None or len(t) != len(ai_values):
                    continue
                for k in range(len(ai_values)):
                    # scan_index is used to match per-scan covariates
                    rows.append({'subject': naccid, 'cohort': cohort, 'region': region,
                                 'region_label': label_map[region], 'scan_index': k,
                                 'time': float(t[k]), 'AI': float(ai_values[k])})
    return pd.DataFrame(rows)


# AI ~ time * cohort, random intercept + slope (intercept only if it fails)
def fit_region_mixedlm(df_region, reference='NC', cohort_order=('NC', 'MCI', 'ALZD')):
    import statsmodels.formula.api as smf
    d = df_region.copy()
    d['cohort'] = pd.Categorical(d['cohort'], categories=list(cohort_order))
    formula = "AI ~ time * C(cohort, Treatment('{}'))".format(reference)
    try:
        m = smf.mixedlm(formula, d, groups=d['subject'], re_formula='~time').fit(reml=True, method='lbfgs')
        if not m.converged:
            raise RuntimeError('did not converge')
        return m, 'random intercept + slope'
    except Exception:
        m = smf.mixedlm(formula, d, groups=d['subject']).fit(reml=True, method='lbfgs')
        return m, 'random intercept'


# one model per region, returns a table of the contrasts
def mixedlm_results_table(df, regions, region_labels, reference='NC', cohort_order=('NC', 'MCI', 'ALZD')):
    label_map = dict(zip(regions, region_labels))
    others = [c for c in cohort_order if c != reference]
    terms = {}
    terms['{} baseline'.format(reference)] = 'Intercept'
    terms['{} slope/yr'.format(reference)] = 'time'
    for c in others:
        terms['{} vs {} (baseline)'.format(c, reference)] = "C(cohort, Treatment('{}'))[T.{}]".format(reference, c)
        terms['{} vs {} (slope)'.format(c, reference)] = "time:C(cohort, Treatment('{}'))[T.{}]".format(reference, c)
    rows = []
    for region in regions:
        m, re_struct = fit_region_mixedlm(df[df['region'] == region], reference, cohort_order)
        ci = m.conf_int()
        for name, key in terms.items():
            if key in m.params.index:
                rows.append({'region': label_map[region], 'effect': name,
                             'estimate': m.params[key], 'ci_low': ci.loc[key, 0],
                             'ci_high': ci.loc[key, 1], 'p': m.pvalues[key],
                             'random_effects': re_struct})
    return pd.DataFrame(rows)


# forest plot of baseline and slope contrasts per region
def plot_mixedlm_forest(results_table, region_labels, reference='NC', savepath=None, contrast_label='cohort'):
    others = []
    for e in results_table['effect']:
        if ' vs ' in e:
            c = e.split(' vs ')[0]
            if c not in others:
                others.append(c)
    palette = ['teal', 'darkorange', 'purple', 'crimson']
    colors = {c: palette[i % len(palette)] for i, c in enumerate(others)}
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharey=True)
    fig.suptitle('Mixed model: {} contrasts vs {} (95% CI)'.format(contrast_label, reference), fontsize=14)
    y = np.arange(len(region_labels))
    for ax, kind in zip(axes, ['baseline', 'slope']):
        for j, c in enumerate(others):
            eff = '{} vs {} ({})'.format(c, reference, kind)
            sub = results_table[results_table['effect'] == eff].set_index('region').reindex(region_labels)
            offset = (j - (len(others) - 1) / 2) * 0.18
            for k, reg in enumerate(region_labels):
                r = sub.loc[reg]
                ax.plot([r['ci_low'], r['ci_high']], [y[k] + offset] * 2, color=colors[c], linewidth=1.5)
                # filled = p < 0.05
                marker = 'D' if r['p'] < 0.05 else 'o'
                fill = colors[c] if r['p'] < 0.05 else 'white'
                ax.plot(r['estimate'], y[k] + offset, marker=marker, color=colors[c],
                        markerfacecolor=fill, label=c if k == 0 else None, markersize=7)
        ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
        ax.set_yticks(y)
        ax.set_yticklabels(region_labels)
        ax.set_title('Baseline AI difference' if kind == 'baseline' else 'Slope difference (AI / year)')
        ax.set_xlabel('Effect vs {}  (filled = p<0.05)'.format(reference))
        ax.invert_yaxis()
        ax.legend(fontsize=9)
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=100, bbox_inches='tight')
    plt.show()



#--------------------------------------------------------------------------------------------------------------#
#                                       Functions for other mixed models                                       #
#--------------------------------------------------------------------------------------------------------------#

# adds baseline age, |AI| and severity (NC=0, MCI=1, ALZD=2)
def augment_lmm_df(df, cohort_csvs, severity_map=None):
    if severity_map is None:
        severity_map = {'NC': 0, 'MCI': 1, 'ALZD': 2}
    baseline_age = {}
    for cohort, csv_path in cohort_csvs.items():
        d = pd.read_csv(csv_path)
        for naccid, g in d.groupby('NACCID'):
            baseline_age[naccid] = g.iloc[0]['NACCMRIA']   # age at first scan
    out = df.copy()
    out['base_age'] = out['subject'].map(baseline_age)
    out['age_c'] = out['base_age'] - out['base_age'].mean()   # centered
    out['absAI'] = out['AI'].abs()
    out['severity'] = out['cohort'].map(severity_map)
    return out


# fits any formula for one region, same random effects as above
def fit_region_formula(df_region, formula, random_slope=True):
    import statsmodels.formula.api as smf
    d = df_region.copy().reset_index(drop=True)
    if 'cohort' in d.columns:
        # standard cohorts first, then any others
        preferred = [c for c in ['NC', 'MCI', 'ALZD', 'TRANS'] if c in set(d['cohort'])]
        extra = [c for c in sorted(set(d['cohort'])) if c not in preferred]
        d['cohort'] = pd.Categorical(d['cohort'], categories=preferred + extra)
    # random slope can be turned off
    if random_slope:
        try:
            m = smf.mixedlm(formula, d, groups=d['subject'], re_formula='~time').fit(reml=True, method='lbfgs')
            if not m.converged:
                raise RuntimeError('did not converge')
            return m, 'random intercept + slope'
        except Exception:
            pass
    return smf.mixedlm(formula, d, groups=d['subject']).fit(reml=True, method='lbfgs'), 'random intercept'


# runs one formula for all regions, returns estimate/CI/p table
# term_labels: name -> statsmodels parameter
def mixedlm_formula_table(df, regions, region_labels, formula, term_labels, random_slope=True):
    label_map = dict(zip(regions, region_labels))
    rows = []
    for region in regions:
        m, re_struct = fit_region_formula(df[df['region'] == region], formula, random_slope=random_slope)
        ci = m.conf_int()
        for name, key in term_labels.items():
            if key in m.params.index:
                rows.append({'region': label_map[region], 'effect': name,
                             'estimate': m.params[key], 'ci_low': ci.loc[key, 0],
                             'ci_high': ci.loc[key, 1], 'p': m.pvalues[key],
                             'random_effects': re_struct})
    return pd.DataFrame(rows)



#--------------------------------------------------------------------------------------------------------------#
#                        Function to add handedness to the long dataframe                                      #
#--------------------------------------------------------------------------------------------------------------#

# 'Left' / 'Right' from HANDED, everyone else is dropped
def add_handedness_column(df, investigator_csv, left_code=1, right_code=2):
    left_ids, right_ids = handedness_ids(investigator_csv, left_code, right_code)
    out = df.copy()
    def label(naccid):
        if naccid in left_ids:
            return 'Left'
        if naccid in right_ids:
            return 'Right'
        return np.nan
    out['handedness'] = out['subject'].map(label)
    return out.dropna(subset=['handedness']).reset_index(drop=True)



#--------------------------------------------------------------------------------------------------------------#
#                         Function to add scan protocol and sex to the long dataframe                          #
#--------------------------------------------------------------------------------------------------------------#

# protocol (PTCLNAME) is matched per scan with scan_index
# NACCSEX: 1 = Male, 2 = Female
def add_scan_covariates(df, cohort_csvs, investigator_csv=None):
    out = df.copy()
    # protocol per scan
    proto = {}
    for cohort, csv_path in cohort_csvs.items():
        d = pd.read_csv(csv_path)
        for naccid, g in d.groupby('NACCID', sort=False):
            names = list(g['PTCLNAME'])
            for k, name in enumerate(names):
                proto[(naccid, k)] = name
    keys = list(zip(out['subject'], out['scan_index']))
    out['protocol'] = [proto.get(k, np.nan) for k in keys]
    # protocol of each subject's baseline scan
    base_proto = {nid: proto.get((nid, 0), np.nan) for nid in out['subject'].unique()}
    out['baseline_protocol'] = out['subject'].map(base_proto)
    # 1 if protocol differs from baseline
    out['protocol_switch'] = (out['protocol'] != out['baseline_protocol']).astype(int)
    # subjects whose protocol ever changed
    changed = out.groupby('subject')['protocol_switch'].max()
    out['protocol_ever_changed'] = out['subject'].map(changed)
    # sex from the investigator file
    if investigator_csv is not None:
        inv = pd.read_csv(investigator_csv, usecols=['NACCID', 'NACCSEX'])
        sex_map = inv.drop_duplicates('NACCID').set_index('NACCID')['NACCSEX'].to_dict()
        out['sex'] = out['subject'].map(lambda n: {1: 'Male', 2: 'Female'}.get(sex_map.get(n), np.nan))
    return out



#--------------------------------------------------------------------------------------------------------------#
#                          Joint model of all regions, with Wald tests                                         #
#--------------------------------------------------------------------------------------------------------------#

# one model for all regions: AI ~ time * cohort * region
# random intercept per subject + region within subject
def fit_joint_region_model(df, reference='NC', cohort_order=('NC', 'MCI', 'ALZD')):
    import statsmodels.formula.api as smf
    d = df.copy()
    d['cohort'] = pd.Categorical(d['cohort'], categories=list(cohort_order))
    formula = "AI ~ time * C(cohort, Treatment('{}')) * C(region)".format(reference)
    m = smf.mixedlm(formula, d, groups=d['subject'],
                    re_formula='1', vc_formula={'region': '0 + C(region)'}).fit(reml=True, method='lbfgs')
    return m


# Wald tests on groups of fixed effects
def joint_model_wald_tests(model):
    names = list(model.params.index)
    tests = {
        'Any cohort effect on baseline AI': lambda n: 'cohort' in n and 'time' not in n,
        'Any cohort effect on slope': lambda n: 'cohort' in n and 'time' in n,
        'Cohort effect differs by region (baseline)': lambda n: 'cohort' in n and 'C(region)' in n and 'time' not in n,
        'Cohort effect differs by region (slope)': lambda n: 'cohort' in n and 'C(region)' in n and 'time' in n,
    }
    rows = []
    for label, selector in tests.items():
        idx = [i for i, n in enumerate(names) if selector(n)]
        if not idx:
            continue
        R = np.zeros((len(idx), len(names)))
        for r, i in enumerate(idx):
            R[r, i] = 1
        w = model.wald_test(R, scalar=True)
        rows.append({'test': label, 'df': len(idx),
                     'chi2': float(w.statistic), 'p': float(w.pvalue)})
    return pd.DataFrame(rows)


# variance components of the joint model
def joint_model_variance(model):
    return pd.DataFrame([
        {'component': 'subject (intercept)', 'variance': float(np.asarray(model.cov_re).ravel()[0])},
        {'component': 'region within subject', 'variance': float(np.atleast_1d(model.vcomp)[0])},
        {'component': 'residual (scan-to-scan)', 'variance': float(model.scale)},
    ])



#--------------------------------------------------------------------------------------------------------------#
#                     Functions to classify TRANS subjects by NACCUDSD trajectory                              #
#--------------------------------------------------------------------------------------------------------------#

# TRANS has everyone who is not consistently NC, MCI or ALZD,
# so this splits it into declining, reverting, fluctuating or no change
# NACCUDSD: 1 = normal, 2 = impaired-not-MCI, 3 = MCI, 4 = dementia
def classify_udsd_trajectory(csv_path):
    df = pd.read_csv(csv_path).sort_values(['NACCID', 'MRIYR', 'MRIMO', 'MRIDY'])
    rows = []
    for naccid, g in df.groupby('NACCID', sort=False):
        udsd = list(g['NACCUDSD'])
        alzd = list(g['NACCALZD'])
        if len(set(udsd)) == 1:
            # only the ALZD flag changed
            category = 'no diagnosis change'
        elif all(b >= a for a, b in zip(udsd, udsd[1:])):
            category = 'declining'
        elif all(b <= a for a, b in zip(udsd, udsd[1:])):
            category = 'reverting'
        else:
            category = 'fluctuating'
        rows.append({'subject': naccid, 'udsd_trajectory': udsd, 'alzd_flags': alzd,
                     'n_visits': len(udsd), 'category': category,
                     'net_change': udsd[-1] - udsd[0]})
    return pd.DataFrame(rows)


# subjects in one trajectory category
def trajectory_subjects(csv_path, category='declining'):
    t = classify_udsd_trajectory(csv_path)
    return set(t.loc[t['category'] == category, 'subject'])


# keep only subjects in the chosen categories
def filter_by_trajectory(df, csv_path, categories=('declining',), cohort_name='TRANS'):
    keep = set()
    t = classify_udsd_trajectory(csv_path)
    for c in categories:
        keep |= set(t.loc[t['category'] == c, 'subject'])
    # other cohorts are left as is
    mask = (df['cohort'] != cohort_name) | (df['subject'].isin(keep))
    return df[mask].reset_index(drop=True)



#--------------------------------------------------------------------------------------------------------------#
#                                 Function to add age at each scan (NACCMRIA)                                  #
#--------------------------------------------------------------------------------------------------------------#

# NACCMRIA = age at each scan
# also adds base_age (age at first scan) and age_centered
def add_age_at_scan(df, cohort_csvs):
    age = {}
    for cohort, csv_path in cohort_csvs.items():
        d = pd.read_csv(csv_path)
        for naccid, g in d.groupby('NACCID', sort=False):
            for k, a in enumerate(list(g['NACCMRIA'])):
                age[(naccid, k)] = a
    out = df.copy()
    out['age_at_scan'] = [age.get(k, np.nan) for k in zip(out['subject'], out['scan_index'])]
    base = out.sort_values('scan_index').groupby('subject')['age_at_scan'].first()
    out['base_age'] = out['subject'].map(base)
    out['age_centered'] = out['age_at_scan'] - out['age_at_scan'].mean()
    return out


#--------------------------------------------------------------------------------------------------------------#
#                        Function to fit AI ~ age within a cohort, one model per region                        #
#--------------------------------------------------------------------------------------------------------------#

# AI ~ age_centered per region, random intercept per subject
def fit_age_models(df, cohort, regions, region_labels, random_slope=False):
    d = df[df['cohort'] == cohort]
    return mixedlm_formula_table(d, regions, region_labels, "AI ~ age_centered",
                                 {'age (per year)': 'age_centered'}, random_slope=random_slope)


# age effect per region, one panel per cohort
def plot_age_effects(tables, cohort_names, region_labels, savepath=None,
                     suptitle='Effect of age on asymmetry index, per region (95% CI)',
                     xlabel='AI change per year of age  (filled = p<0.05)'):
    palette = ['teal', 'darkorange', 'purple', 'crimson']
    fig, axes = plt.subplots(1, len(tables), figsize=(7 * len(tables), 6), sharey=True)
    if len(tables) == 1:
        axes = [axes]
    fig.suptitle(suptitle, fontsize=14)
    y = np.arange(len(region_labels))
    for ax, tab, name, col in zip(axes, tables, cohort_names, palette):
        s = tab.set_index('region').reindex(region_labels)
        for k, reg in enumerate(region_labels):
            r = s.loc[reg]
            ax.plot([r['ci_low'], r['ci_high']], [k, k], color=col, linewidth=1.5)
            ax.plot(r['estimate'], k, marker='D' if r['p'] < 0.05 else 'o', color=col,
                    markerfacecolor=col if r['p'] < 0.05 else 'white', markersize=7)
        ax.axvline(0, color='black', linestyle='--', linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(region_labels)
        n = tab['n_subjects'].iloc[0] if 'n_subjects' in tab.columns else ''
        ax.set_title(f'{name}{f"  (n={n})" if n != "" else ""}')
        ax.set_xlabel(xlabel)
        ax.invert_yaxis()
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=100, bbox_inches='tight')
    plt.show()



#--------------------------------------------------------------------------------------------------------------#
#                    Mixed model plots: subject lines and group average line                                   #
#--------------------------------------------------------------------------------------------------------------#

# fits AI ~ xvar for plotting
def _fit_for_plot(d, xvar, random_slope):
    import statsmodels.formula.api as smf
    kw = {'re_formula': '~' + xvar} if random_slope else {}
    return smf.mixedlm("AI ~ " + xvar, d, groups=d['subject'], **kw).fit(reml=True, method='lbfgs')


# subject points and fitted lines, plus the group average line
def plot_subject_fits(d, xvar='age_centered', random_slope=True, ax=None, title='',
                      xlabel=None, ylabel='Asymmetry Index (AI)', cmap='tab20', show_points=True,
                      x_offset=0.0):
    # x_offset only shifts the x axis (e.g. back to real age)
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(8, 6))
    m = _fit_for_plot(d, xvar, random_slope)
    fe = m.fe_params
    re = m.random_effects
    subjects = list(d['subject'].unique())
    colours = plt.get_cmap(cmap)(np.linspace(0, 1, max(len(subjects), 2)))
    xs_all = np.array([d[xvar].min(), d[xvar].max()])
    for j, s in enumerate(subjects):
        ds = d[d['subject'] == s]
        c = colours[j % len(colours)]
        if show_points:
            ax.scatter(ds[xvar] + x_offset, ds['AI'], color=c, s=18, alpha=0.75, zorder=2)
        r = re.get(s)
        if r is None:
            continue
        icept = fe['Intercept'] + r.get('Group', 0.0)
        slope = fe[xvar] + (r.get(xvar, 0.0) if random_slope else 0.0)
        # line over the subject's own range
        xs = np.array([ds[xvar].min(), ds[xvar].max()])
        if xs[0] == xs[1]:
            xs = xs_all
        ax.plot(xs + x_offset, icept + slope * xs, color=c, linewidth=1.0, alpha=0.8, zorder=1)
    # group-average line
    ax.plot(xs_all + x_offset, fe['Intercept'] + fe[xvar] * xs_all, color='black', linestyle='--',
            linewidth=2.8, zorder=3, label='group average (fixed effect)')
    ax.set_title(title if title else '')
    ax.set_xlabel(xlabel if xlabel else xvar)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8, loc='best')
    if own_fig:
        plt.tight_layout()
        plt.show()
    return m


# one panel per region for one cohort
def plot_subject_fits_by_region(df, cohort, regions, region_labels, xvar='age_centered',
                                random_slope=True, xlabel='Age (centred, years)', savepath=None,
                                x_offset=0.0, suptitle=None, loa=None,
                                ylabel='Asymmetry Index (AI)'):
    # loa: [upper, lower] per region, drawn as a grey band
    n = len(regions)
    ncols = 2 if n <= 8 else 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.5 * ncols, 5 * nrows))
    fig.suptitle(suptitle if suptitle else '{} age'.format(cohort), fontsize=15, y=0.997)
    axes = np.atleast_1d(axes).flatten()
    for extra in axes[n:]:
        extra.axis('off')
    for ax, region, label in zip(axes, regions, region_labels):
        d = df[(df['cohort'] == cohort) & (df['region'] == region)]
        plot_subject_fits(d, xvar=xvar, random_slope=random_slope, ax=ax, ylabel=ylabel,
                          title='{}  (n={})'.format(label, d['subject'].nunique()), xlabel=xlabel,
                          x_offset=x_offset)
        if loa is not None:
            i = list(region_labels).index(label)
            hi, lo = max(loa[i]), min(loa[i])
            ax.axhspan(lo, hi, color='grey', alpha=0.13, zorder=0)
            for y in (hi, lo):
                ax.axhline(y, color='grey', linestyle='--', linewidth=0.9, zorder=0)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    if savepath:
        plt.savefig(savepath, dpi=100, bbox_inches='tight')
    plt.show()


# compares 4 models on the same data: OLS, random intercept,
# random slope, random intercept + slope
def plot_random_effects_comparison(df, cohort, region, region_label='', xvar='age_centered',
                                   xlabel='Age (centred, years)', savepath=None, x_offset=0.0):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    d = df[(df['cohort'] == cohort) & (df['region'] == region)]
    subjects = list(d['subject'].unique())
    colours = plt.get_cmap('tab20')(np.linspace(0, 1, max(len(subjects), 2)))
    xs_all = np.array([d[xvar].min(), d[xvar].max()])
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle('{} {} - what each random-effects structure looks like'.format(cohort, region_label), fontsize=15)

    def scatter(ax):
        for j, s in enumerate(subjects):
            ds = d[d['subject'] == s]
            ax.scatter(ds[xvar] + x_offset, ds['AI'], color=colours[j % len(colours)], s=16, alpha=0.7, zorder=2)

    # 1. plain OLS
    ax = axes[0, 0]; scatter(ax)
    ols = smf.ols("AI ~ " + xvar, d).fit()
    ax.plot(xs_all + x_offset, ols.params['Intercept'] + ols.params[xvar] * xs_all, 'k--', linewidth=2.8, zorder=3)
    ax.set_title('1. Simple linear regression\n(no random effects - one line for everyone)')

    # 2. random intercept, fixed slope
    ax = axes[0, 1]; scatter(ax)
    m2 = smf.mixedlm("AI ~ " + xvar, d, groups=d['subject']).fit(reml=True, method='lbfgs')
    for j, s in enumerate(subjects):
        r = m2.random_effects.get(s)
        if r is None: continue
        ax.plot(xs_all + x_offset, (m2.fe_params['Intercept'] + r.get('Group', 0.0)) + m2.fe_params[xvar] * xs_all,
                color=colours[j % len(colours)], linewidth=1.0, alpha=0.8, zorder=1)
    ax.plot(xs_all + x_offset, m2.fe_params['Intercept'] + m2.fe_params[xvar] * xs_all, 'k--', linewidth=2.8, zorder=3)
    ax.set_title('2. Random intercept, fixed slope\n(lines are PARALLEL - same rate, different levels)')

    # 3. fixed intercept, random slope
    ax = axes[1, 0]; scatter(ax)
    m3 = smf.mixedlm("AI ~ " + xvar, d, groups=d['subject'], re_formula='~' + xvar + ' - 1').fit(reml=True, method='lbfgs')
    for j, s in enumerate(subjects):
        r = m3.random_effects.get(s)
        if r is None: continue
        ax.plot(xs_all + x_offset, m3.fe_params['Intercept'] + (m3.fe_params[xvar] + r.get(xvar, 0.0)) * xs_all,
                color=colours[j % len(colours)], linewidth=1.0, alpha=0.8, zorder=1)
    ax.plot(xs_all + x_offset, m3.fe_params['Intercept'] + m3.fe_params[xvar] * xs_all, 'k--', linewidth=2.8, zorder=3)
    ax.set_title('3. Fixed intercept, random slope\n(lines should FAN OUT from one point)')
    # slope variance can collapse to 0 here
    slope_var = float(np.asarray(m3.cov_re).ravel()[0])
    if slope_var < 1e-8:
        ax.text(0.5, 0.5, 'structure does not fit this data\n'
                          'slope variance collapsed to ~0\n'
                          '(subjects differ in LEVEL, not rate)',
                transform=ax.transAxes, ha='center', va='center', fontsize=11, color='darkred',
                bbox=dict(facecolor='mistyrose', edgecolor='darkred', boxstyle='round,pad=0.6'))

    # 4. random intercept + random slope
    ax = axes[1, 1]; scatter(ax)
    m4 = smf.mixedlm("AI ~ " + xvar, d, groups=d['subject'], re_formula='~' + xvar).fit(reml=True, method='lbfgs')
    for j, s in enumerate(subjects):
        r = m4.random_effects.get(s)
        if r is None: continue
        ax.plot(xs_all + x_offset, (m4.fe_params['Intercept'] + r.get('Group', 0.0))
                + (m4.fe_params[xvar] + r.get(xvar, 0.0)) * xs_all,
                color=colours[j % len(colours)], linewidth=1.0, alpha=0.8, zorder=1)
    ax.plot(xs_all + x_offset, m4.fe_params['Intercept'] + m4.fe_params[xvar] * xs_all, 'k--', linewidth=2.8, zorder=3)
    ax.set_title('4. Random intercept + random slope\n(lines fully FREE - different levels AND rates)')

    for ax in axes.flatten():
        ax.set_xlabel(xlabel); ax.set_ylabel('Asymmetry Index (AI)')
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=100, bbox_inches='tight')
    plt.show()



#--------------------------------------------------------------------------------------------------------------#
#                                     Age models with sex                                                      #
#--------------------------------------------------------------------------------------------------------------#

# AI ~ age + sex, or AI ~ age * sex if interaction=True (female is reference)
def fit_age_sex_models(df, cohort, regions, region_labels, interaction=False, random_slope=False):
    d = df[df['cohort'] == cohort]
    ref = "C(sex, Treatment('Female'))"
    if interaction:
        formula = "AI ~ age_centered * {}".format(ref)
        terms = {'age (per year)': 'age_centered',
                 'sex (M vs F)': "{}[T.Male]".format(ref),
                 'age x sex': "age_centered:{}[T.Male]".format(ref)}
    else:
        formula = "AI ~ age_centered + {}".format(ref)
        terms = {'age (per year)': 'age_centered',
                 'sex (M vs F)': "{}[T.Male]".format(ref)}
    return mixedlm_formula_table(d, regions, region_labels, formula, terms, random_slope=random_slope)


# age effect with and without sex
def compare_age_sex_adjustment(df, cohort, regions, region_labels):
    plain = fit_age_models(df, cohort, regions, region_labels)
    adj = fit_age_sex_models(df, cohort, regions, region_labels)
    a = plain[plain['effect'] == 'age (per year)'][['region', 'estimate', 'p']]
    b = adj[adj['effect'] == 'age (per year)'][['region', 'estimate', 'p']]
    s = adj[adj['effect'] == 'sex (M vs F)'][['region', 'estimate', 'p']]
    out = a.merge(b, on='region', suffixes=(' age only', ' age+sex')).merge(
        s.rename(columns={'estimate': 'sex effect', 'p': 'sex p'}), on='region')
    return out.set_index('region').reindex(region_labels)



#--------------------------------------------------------------------------------------------------------------#
#                         Subject fit plots colored by group (e.g. sex)                                        #
#--------------------------------------------------------------------------------------------------------------#

# like plot_subject_fits, colored by group with an average line per group
def plot_subject_fits_by_group(d, group_var='sex', xvar='age_centered', ax=None, title='',
                               xlabel=None, ylabel='Asymmetry Index (AI)', x_offset=0.0,
                               group_colors=None, random_slope=False, show_points=True):
    import statsmodels.formula.api as smf
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(8, 6))
    groups = [g for g in sorted(d[group_var].dropna().unique())]
    if group_colors is None:
        palette = ['crimson', 'navy', 'darkorange', 'teal']
        group_colors = {g: palette[i % len(palette)] for i, g in enumerate(groups)}
    # one model per group
    for g in groups:
        dg = d[d[group_var] == g]
        if dg['subject'].nunique() < 3:
            continue
        kw = {'re_formula': '~' + xvar} if random_slope else {}
        m = smf.mixedlm("AI ~ " + xvar, dg, groups=dg['subject'], **kw).fit(reml=True, method='lbfgs')
        fe, re = m.fe_params, m.random_effects
        c = group_colors[g]
        for s in dg['subject'].unique():
            ds = dg[dg['subject'] == s]
            if show_points:
                ax.scatter(ds[xvar] + x_offset, ds['AI'], color=c, s=14, alpha=0.55, zorder=2)
            r = re.get(s)
            if r is None:
                continue
            icept = fe['Intercept'] + r.get('Group', 0.0)
            slope = fe[xvar] + (r.get(xvar, 0.0) if random_slope else 0.0)
            xs = np.array([ds[xvar].min(), ds[xvar].max()])
            if xs[0] == xs[1]:
                xs = np.array([dg[xvar].min(), dg[xvar].max()])
            ax.plot(xs + x_offset, icept + slope * xs, color=c, linewidth=0.8, alpha=0.55, zorder=1)
        xs_all = np.array([d[xvar].min(), d[xvar].max()])
        ax.plot(xs_all + x_offset, fe['Intercept'] + fe[xvar] * xs_all, color=c, linestyle='--',
                linewidth=2.8, zorder=3, label='{} (n={})'.format(g, dg['subject'].nunique()))
    ax.set_title(title)
    ax.set_xlabel(xlabel if xlabel else xvar)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8, loc='best')
    if own_fig:
        plt.tight_layout(); plt.show()


# one panel per region, subjects colored by group
def plot_subject_fits_by_group_region(df, cohort, regions, region_labels, group_var='sex',
                                      xvar='age_centered', xlabel='Age at scan (years)',
                                      x_offset=0.0, savepath=None, suptitle=None, loa=None,
                                      ylabel='Asymmetry Index (AI)'):
    n = len(regions)
    ncols = 2 if n <= 8 else 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.5 * ncols, 5 * nrows))
    fig.suptitle(suptitle if suptitle else '{} age and {}'.format(cohort, group_var),
                 fontsize=15, y=0.997)
    axes = np.atleast_1d(axes).flatten()
    for extra in axes[n:]:
        extra.axis('off')
    for ax, region, label in zip(axes, regions, region_labels):
        d = df[(df['cohort'] == cohort) & (df['region'] == region)]
        plot_subject_fits_by_group(d, group_var=group_var, xvar=xvar, ax=ax, ylabel=ylabel,
                                   title='{}  (n={})'.format(label, d['subject'].nunique()),
                                   xlabel=xlabel, x_offset=x_offset)
        if loa is not None:
            i = list(region_labels).index(label)
            hi, lo = max(loa[i]), min(loa[i])
            ax.axhspan(lo, hi, color='grey', alpha=0.13, zorder=0)
            for y in (hi, lo):
                ax.axhline(y, color='grey', linestyle='--', linewidth=0.9, zorder=0)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    if savepath:
        plt.savefig(savepath, dpi=100, bbox_inches='tight')
    plt.show()



#--------------------------------------------------------------------------------------------------------------#
#                                   Handedness mixed models                                                    #
#--------------------------------------------------------------------------------------------------------------#

# few left-handed subjects, so the pooled model is the main one
# cohort=None -> pooled, adjusted for cohort
# with_sex -> also adjust for sex (female is reference)
def fit_handedness_models(df, regions, region_labels, cohort=None, with_sex=False, random_slope=False,
                          min_per_group=3):
    d = df if cohort is None else df[df['cohort'] == cohort]
    # need enough subjects in each group
    n_left = d[d['handedness'] == 'Left']['subject'].nunique()
    n_right = d[d['handedness'] == 'Right']['subject'].nunique()
    if min(n_left, n_right) < min_per_group:
        raise ValueError(
            "{}: only {} left-handed and {} right-handed subjects - too few to fit "
            "(need >= {} per group). Use the pooled model (cohort=None) instead.".format(
                cohort or 'pooled', n_left, n_right, min_per_group))
    href = "C(handedness, Treatment('Right'))"
    terms = {'left vs right handed': "{}[T.Left]".format(href)}
    parts = [href]
    if cohort is None:
        parts.append("C(cohort, Treatment('NC'))")
    if with_sex:
        sref = "C(sex, Treatment('Female'))"
        parts.append(sref)
        terms['sex (M vs F)'] = "{}[T.Male]".format(sref)
    formula = "AI ~ " + " + ".join(parts)
    return mixedlm_formula_table(d, regions, region_labels, formula, terms, random_slope=random_slope)


# left/right handed counts
def handedness_counts(df, by=('cohort',)):
    s = df.drop_duplicates('subject')
    return s.groupby(list(by))['handedness'].value_counts().unstack(fill_value=0)



#--------------------------------------------------------------------------------------------------------------#
#                          Significance tests: asymmetry, age and sex                                          #
#--------------------------------------------------------------------------------------------------------------#

# tests if mean AI differs from 0 (AI ~ 1, random intercept per subject)
# with loa, also checks if mean AI is outside the limits of agreement
def test_asymmetry(df, cohort, regions, region_labels, loa=None):
    import statsmodels.formula.api as smf
    rows = []
    for i, (region, label) in enumerate(zip(regions, region_labels)):
        d = df[(df['cohort'] == cohort) & (df['region'] == region)]
        m = smf.mixedlm("AI ~ 1", d, groups=d['subject']).fit(reml=True, method='lbfgs')
        ci = m.conf_int()
        est = m.params['Intercept']
        row = {'region': label, 'mean_AI': est,
               'ci_low': ci.loc['Intercept', 0], 'ci_high': ci.loc['Intercept', 1],
               'p': m.pvalues['Intercept'],
               'side': 'left-dominant' if est > 0 else 'right-dominant',
               'n_subjects': d['subject'].nunique()}
        if loa is not None:
            hi, lo = max(loa[i]), min(loa[i])
            row['LOA'] = '[{:+.2f}, {:+.2f}]'.format(lo, hi)
            row['exceeds_LOA'] = bool(est > hi or est < lo)
        rows.append(row)
    return pd.DataFrame(rows)


# age and sex effects per region
def test_age_sex(df, cohort, regions, region_labels):
    t = fit_age_sex_models(df, cohort, regions, region_labels)
    out = {}
    for eff, name in [('age (per year)', 'age'), ('sex (M vs F)', 'sex')]:
        out[name] = t[t['effect'] == eff].set_index('region').reindex(region_labels).reset_index()
    return out


# summary table of asymmetry, age and sex per region, * = p < alpha
def significance_summary(df, cohort, regions, region_labels, loa=None, alpha=0.05):
    a = test_asymmetry(df, cohort, regions, region_labels, loa=loa)
    ags = test_age_sex(df, cohort, regions, region_labels)
    star = lambda p: '*' if p < alpha else ''
    rows = []
    for i, lab in enumerate(region_labels):
        ar = a[a['region'] == lab].iloc[0]
        ag = ags['age'][ags['age']['region'] == lab].iloc[0]
        sx = ags['sex'][ags['sex']['region'] == lab].iloc[0]
        row = {'region': lab,
               'mean AI': '{:+.2f}{}'.format(ar['mean_AI'], star(ar['p'])),
               'asym p': round(ar['p'], 4),
               'age/yr': '{:+.3f}{}'.format(ag['estimate'], star(ag['p'])),
               'age p': round(ag['p'], 4),
               'sex M-F': '{:+.2f}{}'.format(sx['estimate'], star(sx['p'])),
               'sex p': round(sx['p'], 4)}
        if loa is not None:
            row['> LOA'] = 'yes' if ar['exceeds_LOA'] else 'no'
        rows.append(row)
    return pd.DataFrame(rows).set_index('region')



#--------------------------------------------------------------------------------------------------------------#
#             Function to add health covariates (family history, hypertension, diabetes, TBI)                  #
#--------------------------------------------------------------------------------------------------------------#

# NACCFAM, NACCTBI: 0 = no, 1 = yes
# HYPERTEN, DIABETES: 0 = absent, 1 = active, 2 = remote
# -4 and 9 are missing, 'Yes' if any visit has 1 or 2
def add_health_covariates(df, investigator_csv):
    cols = ['NACCID', 'NACCFAM', 'HYPERTEN', 'DIABETES', 'NACCTBI']
    inv = pd.read_csv(investigator_csv, usecols=cols, low_memory=False)
    out = df.copy()
    rename = {'NACCFAM': 'family_history', 'HYPERTEN': 'hypertension',
              'DIABETES': 'diabetes', 'NACCTBI': 'tbi'}
    for raw, nice in rename.items():
        v = pd.to_numeric(inv[raw], errors='coerce')
        tmp = inv.assign(_v=v)

        def ever(x):
            present = (x == 1) | (x == 2)      # active or remote
            absent = (x == 0)
            if present.any():
                return 'Yes'
            if absent.any():
                return 'No'
            return np.nan                      # missing

        per_subject = tmp.groupby('NACCID')['_v'].apply(ever)
        out[nice] = out['subject'].map(per_subject)
    return out


# AI ~ age + sex + health variable per region ('No' is reference)
def fit_health_models(df, cohort, regions, region_labels, health_var='family_history',
                      with_age_sex=True, random_slope=False, min_per_group=5):
    d = df[(df['cohort'] == cohort) & (df[health_var].notna())]
    n_yes = d[d[health_var] == 'Yes']['subject'].nunique()
    n_no = d[d[health_var] == 'No']['subject'].nunique()
    if min(n_yes, n_no) < min_per_group:
        raise ValueError("{} / {}: only {} Yes and {} No subjects - too few to fit (need >= {})".format(
            cohort, health_var, n_yes, n_no, min_per_group))
    ref = "C({}, Treatment('No'))".format(health_var)
    parts = [ref]
    terms = {'{} (Yes vs No)'.format(health_var): "{}[T.Yes]".format(ref)}
    if with_age_sex:
        parts += ['age_centered', "C(sex, Treatment('Female'))"]
        terms['age (per year)'] = 'age_centered'
        terms['sex (M vs F)'] = "C(sex, Treatment('Female'))[T.Male]"
    return mixedlm_formula_table(d, regions, region_labels, "AI ~ " + " + ".join(parts),
                                 terms, random_slope=random_slope)


# Yes/No counts per cohort
def health_counts(df, health_vars=('family_history', 'hypertension', 'diabetes', 'tbi')):
    s = df.drop_duplicates('subject')
    rows = []
    for v in health_vars:
        if v not in s.columns:
            continue
        g = s.groupby('cohort')[v].value_counts().unstack(fill_value=0)
        g.columns = pd.MultiIndex.from_product([[v], g.columns])
        rows.append(g)
    return pd.concat(rows, axis=1)



#--------------------------------------------------------------------------------------------------------------#
#                       Functions to get region masks by name from the atlas                                   #
#--------------------------------------------------------------------------------------------------------------#

# roi name -> label value
def region_label_map(mask_txt_file):
    labels = {}
    for line in open(mask_txt_file, 'r'):
        parts = line.split()
        if len(parts) > 1:
            labels[parts[1]] = int(parts[0])
    return labels


# left and right masks for one region, e.g. 'Hippocampus'
def masks_for_region(mask_path, mask_txt_file, region_name, flatten=True):
    labels = region_label_map(mask_txt_file)
    lname, rname = region_name + '_L', region_name + '_R'
    if lname not in labels or rname not in labels:
        raise KeyError("{} not found in atlas (need both {} and {})".format(region_name, lname, rname))
    mask = nib.load(mask_path).get_fdata()
    left = (mask == labels[lname])
    right = (mask == labels[rname])
    if flatten:
        left, right = left.flatten(), right.flatten()
    return left, right


# masks for a list of regions
def build_region_masks(mask_path, mask_txt_file, region_names, flatten=True):
    labels = region_label_map(mask_txt_file)
    mask = nib.load(mask_path).get_fdata()
    out = {}
    for name in region_names:
        lname, rname = name + '_L', name + '_R'
        if lname not in labels or rname not in labels:
            raise KeyError("{} not found in atlas".format(name))
        left = (mask == labels[lname])
        right = (mask == labels[rname])
        out[name] = (left.flatten(), right.flatten()) if flatten else (left, right)
    return out


# AI for each region, optionally saved as .npz
def compute_region_AI(flat_data, mask_path, mask_txt_file, region_names,
                      save_dir=None, cohort=None, scanner='fspgr'):
    masks = build_region_masks(mask_path, mask_txt_file, region_names, flatten=True)
    results = {}
    for name, (L, R) in masks.items():
        ai = calculate_AI(flat_data, L, R)
        results[name] = ai
        if save_dir and cohort:
            np.savez_compressed(
                os.path.join(save_dir, 'AI_{}_{}_{}.npz'.format(cohort.lower(), scanner, name.lower())),
                **ai)
    return results


# combined mask from several sub-regions (e.g. thalamus nuclei Thal_*)
def masks_for_group(mask_path, mask_txt_file, prefix=None, members=None, flatten=True):
    labels = region_label_map(mask_txt_file)
    mask = nib.load(mask_path).get_fdata()
    if members is None:
        if prefix is None:
            raise ValueError('give either prefix or members')
        members = sorted({n[:-2] for n in labels if n.startswith(prefix) and n[-2:] in ('_L', '_R')})
    left = np.zeros_like(mask, dtype=bool)
    right = np.zeros_like(mask, dtype=bool)
    used = []
    for m in members:
        lname, rname = m + '_L', m + '_R'
        if lname in labels and rname in labels:
            l = (mask == labels[lname]); r = (mask == labels[rname])
            if l.any() or r.any():          # skip empty labels
                left |= l; right |= r; used.append(m)
    if flatten:
        left, right = left.flatten(), right.flatten()
    return left, right, used
