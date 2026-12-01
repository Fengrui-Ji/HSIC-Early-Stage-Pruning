import math

def cal_rel_diff(data, K):
    block_sums = []

    for start in range(0, len(data), K):
        block_total = 0
        for i in range(start, min(start + K, len(data))):
            for key in data[i]:
                block_total += data[i][key][2]
        block_sums.append(block_total)

    total_relative_diffs = []
    eps = 1e-8  # 防止除 0

    for i in range(1, len(block_sums)):
        diff = abs(block_sums[i] - block_sums[i - 1]) / (abs(block_sums[i - 1]) + eps)
        total_relative_diffs.append(diff)
    return total_relative_diffs