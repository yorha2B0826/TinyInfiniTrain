#include "example/common/tiny_shakespeare_dataset.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/tensor.h"

namespace {
using DataType = infini_train::DataType;
using TinyShakespeareType = TinyShakespeareDataset::TinyShakespeareType;
using TinyShakespeareFile = TinyShakespeareDataset::TinyShakespeareFile;

const std::unordered_map<int, TinyShakespeareType> kTypeMap = {
    {20240520, TinyShakespeareType::kUINT16}, // GPT-2
    {20240801, TinyShakespeareType::kUINT32}, // LLaMA 3
};

const std::unordered_map<TinyShakespeareType, size_t> kTypeToSize = {
    {TinyShakespeareType::kUINT16, 2},
    {TinyShakespeareType::kUINT32, 4},
};

const std::unordered_map<TinyShakespeareType, DataType> kTypeToDataType = {
    {TinyShakespeareType::kUINT16, DataType::kUINT16},
    {TinyShakespeareType::kUINT32, DataType::kINT32},
};

std::vector<uint8_t> ReadSeveralBytesFromIfstream(size_t num_bytes, std::ifstream *ifs) {
    std::vector<uint8_t> result(num_bytes);
    ifs->read(reinterpret_cast<char *>(result.data()), num_bytes);
    return result;
}

template <typename T> T BytesToType(const std::vector<uint8_t> &bytes, size_t offset) {
    static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable.");
    T value;
    std::memcpy(&value, &bytes[offset], sizeof(T));
    return value;
}

TinyShakespeareFile ReadTinyShakespeareFile(const std::string &path, size_t sequence_length) {
    /* =================================== 作业 ===================================
       TODO：实现二进制数据集文件解析
       文件格式说明：
    ----------------------------------------------------------------------------------
    | HEADER (1024 bytes)                     | DATA (tokens)                        |
    | magic(4B) | version(4B) | num_toks(4B) | reserved(1012B) | token数据           |
    ----------------------------------------------------------------------------------
       =================================== 作业 =================================== */
    CHECK_GT(sequence_length, 0);
    CHECK(std::filesystem::exists(path)) << "File not found: " << path;

    std::ifstream ifs(path, std::ios::binary);
    CHECK(ifs.is_open()) << "Failed to open file: " << path;

    const auto header = ReadSeveralBytesFromIfstream(1024, &ifs);
    CHECK(static_cast<bool>(ifs)) << "Failed to read dataset header: " << path;

    const auto magic = BytesToType<uint32_t>(header, 0);
    const auto version = BytesToType<uint32_t>(header, 4);
    const auto num_toks = BytesToType<uint32_t>(header, 8);

    CHECK(kTypeMap.contains(static_cast<int>(magic))) << "Unsupported dataset magic: " << magic;
    CHECK_EQ(version, 1);
    const auto type = kTypeMap.at(static_cast<int>(magic));
    const size_t token_size = kTypeToSize.at(type);

    const auto raw_data = ReadSeveralBytesFromIfstream(static_cast<size_t>(num_toks) * token_size, &ifs);
    CHECK(static_cast<bool>(ifs)) << "Failed to read dataset tokens: " << path;

    // Embedding 及 operator[] 的 target 偏移都要求 token 以 int64 存储。
    std::vector<int64_t> tokens(num_toks);
    if (type == TinyShakespeareType::kUINT16) {
        for (uint32_t i = 0; i < num_toks; ++i) {
            tokens[i] = static_cast<int64_t>(BytesToType<uint16_t>(raw_data, static_cast<size_t>(i) * token_size));
        }
    } else {
        for (uint32_t i = 0; i < num_toks; ++i) {
            tokens[i] = static_cast<int64_t>(BytesToType<uint32_t>(raw_data, static_cast<size_t>(i) * token_size));
        }
    }

    const std::vector<int64_t> tensor_dims = {static_cast<int64_t>(num_toks)};
    infini_train::Tensor tensor(tensor_dims, DataType::kINT64);
    std::memcpy(tensor.DataPtr(), tokens.data(), tokens.size() * sizeof(int64_t));

    std::vector<int64_t> dims = {static_cast<int64_t>(num_toks / sequence_length),
                                 static_cast<int64_t>(sequence_length)};
    return {type, dims, tensor};
}
} // namespace

TinyShakespeareDataset::TinyShakespeareDataset(const std::string &filepath, size_t sequence_length)
    : text_file_(ReadTinyShakespeareFile(filepath, sequence_length)), sequence_length_(sequence_length),
      sequence_size_in_bytes_(sequence_length * sizeof(int64_t)), num_samples_(text_file_.dims[0] - 1) {
    // =================================== 作业 ===================================
    // TODO：初始化数据集实例
    // HINT: 调用ReadTinyShakespeareFile加载数据文件
    // =================================== 作业 ===================================
    CHECK_GT(num_samples_, 0);
}

std::pair<std::shared_ptr<infini_train::Tensor>, std::shared_ptr<infini_train::Tensor>>
TinyShakespeareDataset::operator[](size_t idx) const {
    CHECK_LT(idx, text_file_.dims[0] - 1);
    std::vector<int64_t> dims = std::vector<int64_t>(text_file_.dims.begin() + 1, text_file_.dims.end());
    // x: (seq_len), y: (seq_len) -> stack -> (bs, seq_len) (bs, seq_len)
    return {std::make_shared<infini_train::Tensor>(text_file_.tensor, idx * sequence_size_in_bytes_, dims),
            std::make_shared<infini_train::Tensor>(text_file_.tensor, idx * sequence_size_in_bytes_ + sizeof(int64_t),
                                                   dims)};
}

size_t TinyShakespeareDataset::Size() const { return num_samples_; }
