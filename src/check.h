#pragma once
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// 把整個檔案當成一串 float 讀進來（參考檔案沒有 header）
inline std::vector<float> read_floats(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path);

    file.seekg(0, std::ios::end);                                  // 跳到檔案結尾
    size_t n = static_cast<size_t>(file.tellg()) / sizeof(float);  // 檔案大小 ÷ 4 = float 的數量
    file.seekg(0);                                                 // 跳回開頭

    std::vector<float> data(n);
    file.read(reinterpret_cast<char*>(data.data()), n * sizeof(float));
    return data;
}

// 逐一比較兩個陣列，回傳最大的誤差
inline float max_abs_diff(const float* a, const float* b, size_t n) {
    float max_diff = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        max_diff = std::max(max_diff, std::abs(a[i] - b[i]));
    }
    return max_diff;
}

inline std::vector<int32_t> read_ints(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path);
    file.seekg(0, std::ios::end);
    size_t n = static_cast<size_t>(file.tellg()) / sizeof(int32_t);
    file.seekg(0);
    std::vector<int32_t> data(n);
    file.read(reinterpret_cast<char*>(data.data()), n * sizeof(int32_t));
    return data;
}