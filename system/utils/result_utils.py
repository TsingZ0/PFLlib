import h5py
import numpy as np
import os
from pathlib import Path


def average_data(algorithm="", dataset="", goal="", times=10, results_dir=None):
    test_acc = get_all_results_for_one_algo(algorithm, dataset, goal, times, results_dir)

    max_accuracy = []
    for i in range(times):
        max_accuracy.append(test_acc[i].max())

    print("std for best accuracy:", np.std(max_accuracy))
    print("mean for best accuracy:", np.mean(max_accuracy))


def get_all_results_for_one_algo(algorithm="", dataset="", goal="", times=10, results_dir=None):
    test_acc = []
    algorithms_list = [algorithm] * times
    for i in range(times):
        file_name = dataset + "_" + algorithms_list[i] + "_" + goal + "_" + str(i)
        test_acc.append(np.array(read_data_then_delete(file_name, delete=False, results_dir=results_dir)))

    return test_acc


def read_data_then_delete(file_name, delete=False, results_dir=None):
    directory = Path(results_dir) if results_dir is not None else Path('../results')
    file_path = directory / (file_name + ".h5")

    with h5py.File(file_path, 'r') as hf:
        rs_test_acc = np.array(hf.get('rs_test_acc'))

    if delete:
        os.remove(file_path)
    print("Length: ", len(rs_test_acc))

    return rs_test_acc
