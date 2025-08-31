# Copyright (c) [2025] [Ruimin Wang, Shouyang Ren and Changbin Yu]
# Trend-Aligner is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import os
import numpy as np
import pandas as pd


class DeepRTAlignResultConverter:
    """
    DeepRTAlignResultConverter: Converts DeepRTAlign alignment results into a format suitable for the evaluation code eval.py
                            (m/z_median, rt_median, intensity_median, #, sample1_m/z, sample1_rt, sample1_intensity ...)

    :param path: The path to the DeepRTAlign alignment results information_target.csv file
    :param dataset_name: The name of the dataset, used to generate the output file name
    :param sample_names: A list of sample names; the order of all datasets and ground truth samples in the evaluation follows ASCII order
    :param save_folder: The folder for saving the output file; if empty, the output file will be saved in the same folder as the alignment results, default is empty
    :param skip_line: The number of lines to skip, default is 1
    :param separator: The separator for the file, default is ','
    """

    def __init__(self, path, dataset_name, sample_names, save_folder=None, skip_line=1, separator=','):
        self.path = path
        self.dataset_name = dataset_name
        self.save_folder = save_folder
        self.sample_names = sample_names
        self.skip_line = skip_line
        self.separator = separator

    def convert(self):
        try:
            with open(self.path, 'r') as result_file:
                for i in range(self.skip_line):
                    header = result_file.readline().strip().split(self.separator)
                aligned_matrix_deeprtalign = np.array([line.strip().split(self.separator) for line in result_file])

            mz_index = header.index("mz")
            rt_index = header.index("time")
            intensity_index = header.index("intensity")
            sample_index = header.index("sample")
            group_index = header.index("group")

            mzs_data = aligned_matrix_deeprtalign[:, mz_index].astype(np.float32)
            rts_data = aligned_matrix_deeprtalign[:, rt_index].astype(np.float32)
            intensity_data = aligned_matrix_deeprtalign[:, intensity_index].astype(np.float32)
            sample_data = aligned_matrix_deeprtalign[:, sample_index]
            group_data = aligned_matrix_deeprtalign[:, group_index]

            group_dict = {}
            for group, intensity, sample, mz, rt in zip(group_data, intensity_data, sample_data, mzs_data, rts_data):
                if group not in group_dict:
                    group_dict[group] = {'mzs': [], 'rts': [], 'intensities': [], 'samples': []}
                group_dict[group]['mzs'].append(mz)
                group_dict[group]['rts'].append(rt)
                group_dict[group]['intensities'].append(intensity)
                group_dict[group]['samples'].append(sample)

            all_rows = []
            for group, data in group_dict.items():
                row = []
                samples = data['samples']
                mzs = data['mzs']
                rts = data['rts']
                intensities = data['intensities']
                mzs_data_median = np.median(data['mzs'])
                rts_data_median = np.median(data['rts'])
                intensities_data_median = np.median(data['intensities'])
                row.append(mzs_data_median)
                row.append(rts_data_median)
                row.append(intensities_data_median)
                row.append(0)
                for sample in self.sample_names:
                    if sample in samples:
                        index = samples.index(sample)
                        row.extend([mzs[index], rts[index], intensities[index]])
                    else:
                        row.extend([0, 0, 0])
                all_rows.append(row)

            result_array = np.array(all_rows)
            result_array = result_array[np.argsort(result_array[:, 0])]

            base_columns = ["mz", "rt", "area", "#"]
            additional_columns = []
            for name in sample_names:
                additional_columns.extend([f"{name}_mz", f"{name}_rt", f"{name}_area"])

            all_columns = base_columns + additional_columns
            result_df = pd.DataFrame(result_array, columns=all_columns)

            if self.save_folder:
                out_path = os.path.join(self.save_folder, f"{self.dataset_name}_aligned_deeprtalign.csv")
            else:
                out_path = os.path.join(os.path.dirname(os.path.dirname(self.path)), f"{self.dataset_name}_aligned_deeprtalign.csv")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            result_df.to_csv(out_path, index=False)
            print(f"{self.path} convert finished")
        except FileNotFoundError:
            print(f"Error: The file {self.path} was not found.")
        except Exception as e:
            print(f"An error occurred: {e}")


if __name__ == '__main__':
    MTBLS733_QE_HF_samples = ['SA1', 'SA2', 'SA3', 'SA4', 'SA5', 'SB1', 'SB2', 'SB3', 'SB4', 'SB5']

    MTBLS736_TripleTOF_6600_samples = ['SampleA_1', 'SampleA_2', 'SampleA_3', 'SampleA_4', 'SampleB_1', 'SampleB_2', 'SampleB_3', 'SampleB_4']

    MTBLS3038_NEG_samples = ["12-1G", "12-1M", "12-2G", "12-2M", "12-3G", "12-3M", "12-4G", "12-4M",
                             "17-1G", "17-1M", "17-2G", "17-2M", "17-3G", "17-3M", "17-4G", "17-4M",
                             "2-1G", "2-1M", "2-2G", "2-2M", "2-3G", "2-3M", "2-4G", "2-4M",
                             "21-1G", "21-1M", "21-2G", "21-2M", "21-3G", "21-3M", "21-4G", "21-4M",
                             "7-1G", "7-1M", "7-2G", "7-2M", "7-3G", "7-3M", "7-4G", "7-4M",
                             "QC01", "QC02", "QC03", "QC04", "QC05"]

    MTBLS3038_POS_samples = ["12-1G", "12-1M", "12-2G", "12-2M", "12-3G", "12-3M", "12-4G", "12-4M",
                             "17-1G", "17-1M", "17-2G", "17-2M", "17-3G", "17-3M", "17-4G", "17-4M",
                             "2-1G", "2-1M", "2-2G", "2-2M", "2-3G", "2-3M", "2-4G", "2-4M",
                             "21-1G", "21-1M", "21-2G", "21-2M", "21-3G", "21-3M", "21-4G", "21-4M",
                             "7-1G", "7-1M", "7-2G", "7-2M", "7-3G", "7-3M", "7-4G", "7-4M",
                             "QC01", "QC02", "QC03", "QC04", "QC05"]


    AT_samples = ['0_1', '0_2', '0_3', '24_1', '24_2', '24_3', '36_1', '36_2', '36_3', '48_1', '48_2', '48_3', '60_1',
                  '60_2', '60_3', '72_1', '72_2', '72_3']

    EC_H_samples = ['02', '03', '04', '05', '06', '07', '08', '09', '10', '11', '12', '13', '14', '15', '16', '17',
                    '18', '19', '20', '21']

    UPS_M_samples = ['A1', 'A2', 'A3', 'B1', 'B2', 'B3', 'C1', 'C2', 'C3', 'D1', 'D2', 'D3']

    UPS_Y_samples = ['A1', 'A2', 'A3', 'B1', 'B2', 'B3', 'C1', 'C2', 'C3', 'D1', 'D2', 'D3']

    Benchmark_FC_samples = ['10_R1', '10_R2', '10_R3', '15_R1', '15_R2', '15_R3', '20_R1', '20_R2', '20_R3', '25_R1',
                            '25_R2', '25_R3']

    # M2S
    # dataset_names = ["MTBLS736_TripleTOF_6600", "MTBLS3038_NEG", "MTBLS3038_POS", "AT", "EC_H", "Benchmark_FC","UPS_M", "UPS_Y"] #"MTBLS733_QE_HF", "MTBLS736_TripleTOF_6600", "MTBLS3038_NEG", "MTBLS3038_POS", "AT", "EC_H", "Benchmark_FC", "UPS_M", "UPS_Y"
    dataset_names = ["AT", "EC_H", "Benchmark_FC","UPS_M", "UPS_Y"]
    feature_sources = ["metapro", "mzmine2", "openms", "xcms", "dinosaur", "maxquant"]  # "metapro", "mzmine2", "openms", "xcms", "AntDAS", "dinosaur", "maxquant"
    for dataset_name in dataset_names:
        for feature_source in feature_sources:
            sample_names = locals()[dataset_name + "_samples"]
            path = os.path.join("E:\original data", dataset_name, 'filter_feature', feature_source + '_results', 'deeprtalign\mass_align_all_information\information_target.csv')
            converter = DeepRTAlignResultConverter(path, dataset_name, sample_names)
            converter.convert()