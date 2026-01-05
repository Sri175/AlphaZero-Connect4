#pragma once
#include <vector>
#include <string>
#include <utility>
#include <onnxruntime_cxx_api.h>

class NeuralNetwork {
private:
    Ort::Env env;
    Ort::Session session;
    const char* input_name = "input";
    const char* output_names[2] = {"policy", "value"};

public:
    NeuralNetwork(const std::wstring& model_path);
    std::pair<std::vector<float>, float> predict(const std::vector<float>& board_input);
};