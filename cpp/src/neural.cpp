#include "neural.h"
#include <iostream>

NeuralNetwork::NeuralNetwork(const std::wstring& model_path) 
    : env(ORT_LOGGING_LEVEL_WARNING, "AlphaZero"), 
      session(env, model_path.c_str(), Ort::SessionOptions(nullptr)) {
}

std::pair<std::vector<float>, float> NeuralNetwork::predict(const std::vector<float>& board_input) {
    // 1. Create Input Tensor (Batch=1, Channels=3, Rows=6, Cols=7)
    std::vector<int64_t> input_shape = {1, 3, 6, 7};
    
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, 
        const_cast<float*>(board_input.data()), 
        board_input.size(), 
        input_shape.data(), 
        input_shape.size()
    );

    // 2. Run Inference
    auto output_tensors = session.Run(
        Ort::RunOptions{nullptr}, 
        &input_name, 
        &input_tensor, 
        1, 
        output_names, 
        2
    );

    // 3. Extract Output
    float* policy_arr = output_tensors[0].GetTensorMutableData<float>();
    std::vector<float> policy(policy_arr, policy_arr + 7);

    float* value_arr = output_tensors[1].GetTensorMutableData<float>();
    float value = value_arr[0];

    return {policy, value};
}