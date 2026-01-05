#pragma once
#include "game.h"
#include "neural.h"
#include "node.h"  // <--- Crucial: Imports the Node class from node.h
#include <vector>

class MCTS {
public:
    NeuralNetwork* nn; 

    MCTS(NeuralNetwork* nn);
    
    // Main search function
    std::vector<float> search(Connect4& game, int num_simulations);
};