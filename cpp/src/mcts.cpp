#include "mcts.h"
#include <cmath>
#include <iostream>
#include <algorithm>
#include <random>

// --- HELPER: CHECK FOR INSTANT WINS ---
int find_winning_move(Connect4& game) {
    for (int col = 0; col < 7; col++) {
        if (game.is_valid_move(col)) {
            Connect4 temp = game; 
            temp.make_move(col); 
            // Check if the move we just made created a win
            if (temp.check_win_move(col)) { 
                return col;
            }
        }
    }
    return -1;
}

MCTS::MCTS(NeuralNetwork* nn) : nn(nn) {}

std::vector<float> MCTS::search(Connect4& game, int num_simulations) {
    // ---------------------------------------------------------
    // 1. HYBRID TACTICS (Instant Win / Block)
    // ---------------------------------------------------------
    
    // A. Win Instantly?
    int win_move = find_winning_move(game);
    if (win_move != -1) {
        std::cout << "[Tactics] Spotted winning move at " << win_move << "!" << std::endl;
        std::vector<float> policy(7, 0.0f);
        policy[win_move] = 1.0f;
        return policy;
    }

    // B. Block Loss?
    Connect4 opp_game = game;
    opp_game.current_player = -game.current_player; // Switch perspective
    
    int block_move = find_winning_move(opp_game);
    if (block_move != -1) {
        std::cout << "[Tactics] Blocking threat at " << block_move << "!" << std::endl;
        std::vector<float> policy(7, 0.0f);
        policy[block_move] = 1.0f;
        return policy;
    }

    // ---------------------------------------------------------
    // 2. MCTS SEARCH
    // ---------------------------------------------------------
    
    Node* root = new Node(game, nullptr, -1, 0.0f);

    for (int i = 0; i < num_simulations; i++) {
        Node* node = root;

        // 1. SELECT
        while (node->is_fully_expanded() && !node->is_leaf()) {
            node = node->select();
        }

        // 2. EVALUATE
        bool is_terminal = false;
        float value = node->game_state.get_value_and_terminated(is_terminal);

        if (!is_terminal) {
            // Neural Net Inference
            auto result = nn->predict(node->game_state.get_encoded_state());
            std::vector<float> policy = result.first;
            value = result.second;

            // Mask invalid moves
            std::vector<int> valid_moves = node->game_state.get_valid_moves();
            float sum = 0.0f;
            for (int j = 0; j < 7; j++) {
                if (!valid_moves[j]) policy[j] = 0.0f;
                sum += policy[j];
            }
            
            // Normalize
            if (sum > 0) {
                for (int j = 0; j < 7; j++) policy[j] /= sum;
            } else {
                for (int j = 0; j < 7; j++) if (valid_moves[j]) policy[j] = 1.0f;
            }

            node->expand(policy);
        } else {
            // Terminal node value is from parent's perspective, flip it for backprop
            value = -value; 
        }

        // 3. BACKPROPAGATE
        node->backpropagate(value);
    }

    // Final Policy
    std::vector<float> action_probs(7, 0.0f);
    float sum_visits = 0.0f;
    for (auto* child : root->children) {
        action_probs[child->action_taken] = (float)child->visit_count;
        sum_visits += child->visit_count;
    }

    if (sum_visits > 0) {
        for (int i = 0; i < 7; i++) action_probs[i] /= sum_visits;
    }

    delete root; 
    return action_probs;
}