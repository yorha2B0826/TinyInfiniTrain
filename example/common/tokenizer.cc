#include "example/common/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unordered_set>
#include <vector>

#include "glog/logging.h"

namespace infini_train {

constexpr uint32_t kGpt2Eot = 50256;
constexpr uint32_t kLLaMA3Eot = 128001;
constexpr uint64_t kRandomU32Multiplier = 0x2545F4914F6CDD1Dull;
constexpr float kF32Divisor = 16777216.0f; // 2^24
constexpr uint64_t kRngState = 1337;

using Version = Tokenizer::Version;

const std::unordered_map<uint32_t, uint32_t> kEotMap = {
    {20240328, kGpt2Eot},   // GPT-2
    {20240801, kLLaMA3Eot}, // LLaMA-3
};

const std::unordered_map<uint32_t, std::vector<uint32_t>> kPromptMap = {
    // e.g. "The meaning of life is"
    // ref: https://tiktokenizer.vercel.app/
    {20240328, std::vector<uint32_t>{464, 3616, 286, 1204, 318}}, // GPT-2
    {20240801, std::vector<uint32_t>{791, 7438, 315, 2324, 374}}, // LLaMA-3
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

unsigned int RandomU32(uint64_t &state) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return (state * kRandomU32Multiplier) >> 32;
}

float RandomF32(uint64_t &state) { // random float32 in [0,1)
    return (RandomU32(state) >> 8) / kF32Divisor;
}

int SampleMult(float *probabilities, int n, float coin) {
    // sample index from probabilities (they must sum to 1!)
    // coin is a random number in [0, 1), usually from RandomF32()
    float cdf = 0.0f;
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (coin < cdf) {
            return i;
        }
    }
    return n - 1; // in case of rounding errors
}

Tokenizer::Tokenizer(const std::string &filepath) {
    /* ===================================== 作业 =====================================
    TODO：实现Tokenizer二进制文件加载

    文件格式说明：
    ----------------------------------------------------------------------------------
    | HEADER (1024 bytes)                     | VOCAB TABLE                           |
    | magic(4B) | version(4B) | vocab_size(4B) | reserved(1012B) | token词表数据       |
    ----------------------------------------------------------------------------------
    ===================================== 作业 ===================================== */
    CHECK(std::filesystem::exists(filepath)) << "File not found: " << filepath;

    std::ifstream ifs(filepath, std::ios::binary);
    CHECK(ifs.is_open()) << "Failed to open file: " << filepath;

    const auto header = ReadSeveralBytesFromIfstream(1024, &ifs);
    CHECK(static_cast<bool>(ifs)) << "Failed to read tokenizer header: " << filepath;

    magic_number_ = BytesToType<uint32_t>(header, 0);
    const auto version = BytesToType<uint32_t>(header, 4);
    vocab_size_ = BytesToType<uint32_t>(header, 8);

    CHECK(kEotMap.contains(magic_number_)) << "Unsupported tokenizer magic: " << magic_number_;
    CHECK(version == static_cast<uint32_t>(Version::kV2)) << "Unsupported tokenizer version: " << version;

    eot_token_ = kEotMap.at(magic_number_);
    token_table_.clear();
    token_table_.reserve(vocab_size_);

    for (uint32_t token_id = 0; token_id < vocab_size_; ++token_id) {
        const auto length_bytes = ReadSeveralBytesFromIfstream(1, &ifs);
        CHECK(static_cast<bool>(ifs)) << "Failed to read token length at token_id " << token_id;
        const uint8_t token_length = length_bytes[0];

        const auto token_bytes = ReadSeveralBytesFromIfstream(token_length, &ifs);
        CHECK(static_cast<bool>(ifs)) << "Failed to read token bytes at token_id " << token_id;
        token_table_.emplace_back(reinterpret_cast<const char *>(token_bytes.data()), token_length);
    }
}

std::string Tokenizer::Decode(uint32_t token_id) const {
    /* ===================================== 作业 =====================================
    TODO：实现token_id到文本的转换
    功能描述：根据token_id返回对应的文本片段
    ===================================== 作业 ===================================== */
    CHECK_LT(token_id, token_table_.size()) << "Invalid token_id: " << token_id;
    return token_table_[token_id];
}

void Tokenizer::GenerateText(infini_train::nn::Module &model, uint32_t batch_size, uint32_t sequence_length,
                             uint32_t text_length, Device device) const {
    std::vector<int64_t> dims;
    dims.assign({batch_size, sequence_length});
    // x_tensor (FLAGS_batch_size, FLAGS_sequence_length) eq:(4, 64)
    infini_train::Tensor x_tensor = infini_train::Tensor(dims, DataType::kINT64);
    int64_t *x_buff = static_cast<int64_t *>(x_tensor.DataPtr());
    for (int i = 0; i < batch_size * sequence_length; ++i) { x_buff[i] = eot_token_; }

    // Give some contexts: "The meaning of life is "
    auto prompt = kPromptMap.at(magic_number_);
    auto prompt_len = prompt.size();
    for (int i = 0; i < prompt_len; ++i) { x_buff[i] = prompt[i]; }
    std::cout << "The meaning of life is";

    auto x = std::make_shared<infini_train::Tensor>(x_tensor.To(device));
    uint64_t kRngState = ::infini_train::kRngState;

    // 推理阶段不构建 autograd 图，避免 Softmax 等节点保存 output 形成引用环并持续占用显存。
    auto parameters = model.Parameters();
    std::vector<std::shared_ptr<Tensor>> unique_parameters;
    std::vector<bool> requires_grad_flags;
    std::unordered_set<const Tensor *> seen;
    for (const auto &param : parameters) {
        if (seen.insert(param.get()).second) {
            unique_parameters.push_back(param);
            requires_grad_flags.push_back(param->requires_grad());
            param->set_requires_grad(false);
        }
    }

    LOG(INFO) << "start generate text:";
    for (int t = prompt_len; t < text_length; t++) {
        /* ===================================== 作业 =====================================
        TODO：实现单步文本生成逻辑
        HINT：调用model.Forward推理获取logits，根据推理结果进行随机采样，调用Decode获取文本结果
        ===================================== 作业 ===================================== */
        auto logits = model.Forward({x})[0];
        const int64_t vocab_size = logits->Dims().back();
        CHECK_EQ(vocab_size, static_cast<int64_t>(vocab_size_));

        auto logits_cpu = logits->To(Device(DeviceType::kCPU, 0));
        const float *logits_ptr = static_cast<const float *>(logits_cpu.DataPtr());
        const int64_t position = t - 1;

        std::vector<float> probabilities(vocab_size);
        for (uint32_t b = 0; b < batch_size; ++b) {
            const float *logits_row
                = logits_ptr + (static_cast<int64_t>(b) * sequence_length + position) * vocab_size;

            float max_logit = logits_row[0];
            for (int64_t i = 1; i < vocab_size; ++i) { max_logit = std::max(max_logit, logits_row[i]); }

            float sum_exp = 0.0f;
            for (int64_t i = 0; i < vocab_size; ++i) {
                probabilities[i] = std::exp(logits_row[i] - max_logit);
                sum_exp += probabilities[i];
            }
            for (int64_t i = 0; i < vocab_size; ++i) { probabilities[i] /= sum_exp; }

            const int token_id = SampleMult(probabilities.data(), static_cast<int>(vocab_size), RandomF32(kRngState));
            x_buff[static_cast<int64_t>(b) * sequence_length + t] = token_id;
            if (b == 0) {
                std::cout << Decode(static_cast<uint32_t>(token_id));
                std::cout.flush();
            }
        }

        // x_buff 指向 CPU 上的原始 tensor，更新后需要同步到 inference 设备。
        x = std::make_shared<infini_train::Tensor>(x_tensor.To(device));
    }

    for (size_t i = 0; i < unique_parameters.size(); ++i) {
        unique_parameters[i]->set_requires_grad(requires_grad_flags[i]);
    }
    std::cout << std::endl;
}
} // namespace infini_train
