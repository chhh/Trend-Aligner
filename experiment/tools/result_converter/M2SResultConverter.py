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
import pandas as pd


class M2SResultConverter:
    """
    M2SResultConverter: Converts M2S alignment results into a format suitable for the evaluation code eval.py
                    (m/z_median, rt_median, intensity_median, #, sample1_m/z, sample1_rt, sample1_intensity ...)

    :param path: The path to the M2S alignment results M2S_datasetsMatched.xlsx file
    :param dataset_name: The name of the dataset, used to generate the output file name
    :param sample_names: A list of sample names; the order of all datasets and ground truth samples in the evaluation follows ASCII order
    :param save_folder: The folder for saving the output file; if empty, the output file will be saved in the same folder as the alignment results, default is empty
    """

    def __init__(self, path, dataset_name, sample_names, save_folder=None):
        self.path = path
        self.dataset_name = dataset_name
        self.save_folder = save_folder
        self.sample_names = sample_names

    def convert(self):
        try:
            xlsx_file = pd.ExcelFile(self.path)
            pairs_counts = int(len(xlsx_file.sheet_names) / 2)
            ref_1 = xlsx_file.parse('Ref_1')
            Target_1 = xlsx_file.parse('Target_1')
            # result = pd.merge(ref_1, Target_1, on=[['mzmed', 'rtmed', 'fimed']], suffixes=('_ref_1', '_Target_1'))
            result = ref_1[['mzmed', 'rtmed', 'fimed']]
            result = result.rename(columns={'mzmed': 'mzmed_ref_1', 'rtmed': 'rtmed_ref_1', 'fimed': 'fimed_ref_1'})
            for i in range(pairs_counts):
                ref_sample = xlsx_file.parse('Ref_' + str(i + 1))
                Target_sample = xlsx_file.parse('Target_' + str(i + 1))
                ref_sample = pd.DataFrame(ref_sample)
                Target_sample = pd.DataFrame(Target_sample)
                if len(Target_sample) == 0:
                    result['mzmed' + '_Target_' + str(i + 1)] = 0
                    result['rtmed' + '_Target_' + str(i + 1)] = 0
                    result['fimed' + '_Target_' + str(i + 1)] = 0
                    continue
                for j, row in ref_sample.iterrows():
                    result = pd.DataFrame(result)
                    indice = result[
                        (result['mzmed_ref_1'] == row['mzmed']) & (result['rtmed_ref_1'] == row['rtmed']) & (
                                    result['fimed_ref_1'] == row['fimed'])].index
                    if not indice.empty:
                        print(i, j)
                        indice = indice.astype(int).values[0]
                        result.at[indice, 'mzmed' + '_Target_' + str(i + 1)] = Target_sample.at[j, 'mzmed']
                        result.at[indice, 'rtmed' + '_Target_' + str(i + 1)] = Target_sample.at[j, 'rtmed']
                        result.at[indice, 'fimed' + '_Target_' + str(i + 1)] = Target_sample.at[j, 'fimed']
                    else:
                        new_data = pd.Series(
                            {'mzmed_ref_1': row['mzmed'], 'rtmed_ref_1': row['rtmed'], 'fimed_ref_1': row['fimed'],
                             'mzmed' + '_Target_' + str(i + 1): Target_sample.at[j, 'mzmed'],
                             'rtmed' + '_Target_' + str(i + 1): Target_sample.at[j, 'rtmed'],
                             'fimed' + '_Target_' + str(i + 1): Target_sample.at[j, 'fimed']})
                        new_data = new_data.to_frame().T
                        new_row_to_add = pd.DataFrame(index=[0], columns=result.columns)
                        for col in ['mzmed_ref_1', 'rtmed_ref_1', 'fimed_ref_1'] + \
                                   [f'mzmed_Target_{i + 1}', f'rtmed_Target_{i + 1}', f'fimed_Target_{i + 1}']:
                            if col in new_data:
                                new_row_to_add[col] = new_data[col] if not isinstance(new_data[col], pd.Series) else \
                                    new_data[col].values[0]
                        result = pd.concat([result, new_row_to_add], ignore_index=True)
            colnames = [f"{sample}_{metric}" for sample in self.sample_names for metric in ['mz', 'rt', 'area']]
            result.columns = colnames

            result['mz_med'] = result.iloc[:, [0 + 3 * m for m in range(0, pairs_counts + 1)]].median(axis=1)
            result['rt_med'] = result.iloc[:, [1 + 3 * m for m in range(0, pairs_counts + 1)]].median(axis=1)
            result['area_med'] = result.iloc[:, [2 + 3 * m for m in range(0, pairs_counts + 1)]].median(axis=1)
            result['#'] = 0
            result.fillna(0, inplace=True)

            new_column_order = ['mz_med', 'rt_med', 'area_med', '#']
            result = result.reindex(columns=new_column_order + colnames)
            result.fillna(0, inplace=True)
            if self.save_folder == None:
                out_path = os.path.join(os.path.abspath(os.path.join(self.path, os.pardir)),
                                    self.dataset_name + '_aligned_M2S.csv')
            else:
                out_path = os.path.join(self.save_folder, self.dataset_name + '_aligned_M2S.csv')
            result.to_csv(out_path, sep=',', index=False, header=True)
            print(f"{self.path} convert finished")
        except FileNotFoundError:
            print(f"Error: The file {self.path} was not found.")
            pass
        except Exception as e:
            print(f"An error occurred: {e}")
            pass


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
    dataset_names = ["MTBLS733_QE_HF", "MTBLS736_TripleTOF_6600", "MTBLS3038_NEG", "MTBLS3038_POS", "AT", "EC_H", "Benchmark_FC","UPS_M", "UPS_Y"] #"MTBLS733_QE_HF", "MTBLS736_TripleTOF_6600", "MTBLS3038_NEG", "MTBLS3038_POS", "AT", "EC_H", "Benchmark_FC", "UPS_M", "UPS_Y"
    # dataset_names = ["MTBLS3038_NEG"]
    feature_sources = ["metapro", "mzmine2", "openms", "xcms", "AntDAS", "dinosaur", "maxquant"]  # "metapro", "mzmine2", "openms", "xcms", "AntDAS", "dinosaur", "maxquant"
    for dataset_name in dataset_names:
        for feature_source in feature_sources:
            sample_names = locals()[dataset_name + "_samples"]
            path = os.path.join("E:\original data", dataset_name, 'filter_feature', feature_source + '_results', 'M2S\M2S_datasetsMatched.xlsx')
            # path = os.path.join("E:\workspace", dataset_name + '_results_' + feature_source, 'M2S\M2S_datasetsMatched.xlsx')
            converter = M2SResultConverter(path, dataset_name, sample_names)
            converter.convert()
