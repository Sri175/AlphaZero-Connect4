#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include "neural.h"
#include "game.h"
#include "mcts.h"

// Helper to count pieces
void log_board_stats(Connect4& game) {
    int x = 0, o = 0;
    for(int r=0; r<6; r++) {
        for(int c=0; c<7; c++) {
            if(game.board[r][c] == 1) x++;
            if(game.board[r][c] == -1) o++;
        }
    }
    std::cerr << "[Bot] Internal State - Human(1): " << x << " | Bot(-1): " << o << std::endl;
    std::cerr << "[Bot] Current Turn: " << (game.current_player == 1 ? "Human" : "Bot") << std::endl;
}

void load_board_from_string(Connect4& game, std::string board_str) {
    std::stringstream ss(board_str);
    std::string segment;
    int r = 0, c = 0;
    
    while (std::getline(ss, segment, ',')) {
        try {
            int val = std::stoi(segment);
            game.board[r][c] = val;
        } catch (...) {
            game.board[r][c] = 0; 
        }
        
        c++;
        if (c >= 7) {
            c = 0;
            r++;
        }
    }
    
    // Auto-detect turn
    int x_count = 0, o_count = 0;
    for(int i=0; i<6; i++) {
        for(int j=0; j<7; j++) {
            if(game.board[i][j] == 1) x_count++;
            if(game.board[i][j] == -1) o_count++;
        }
    }
    game.current_player = (x_count > o_count) ? -1 : 1;
}

int main(int argc, char* argv[]) {
    try {
        if (argc < 2) {
            std::cerr << "Usage: bot.exe <board_csv>" << std::endl;
            return -1;
        }

        std::string board_input = argv[1];
        Connect4 game;
        load_board_from_string(game, board_input);
        
        log_board_stats(game);

        // --- SAFE INITIALIZATION ---
        NeuralNetwork* nn = nullptr;
        MCTS* mcts = nullptr;

        try {
            // Try to load model
            nn = new NeuralNetwork(L"best_model.onnx");
            mcts = new MCTS(nn);
            std::cerr << "[Bot] Model loaded successfully." << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "[Bot WARNING] Failed to load model: " << e.what() << std::endl;
            std::cerr << "[Bot] Switching to FALLBACK RANDOM MODE." << std::endl;
            // If model fails, we just play a random valid move to prevent crash
            std::vector<int> valid = game.get_valid_moves();
            for(int i=0; i<7; i++) {
                if(valid[i]) {
                    std::cout << i << std::endl;
                    return 0;
                }
            }
            return -1;
        }

        // --- CHECK FOR IMMEDIATE BLOCKS (THE "DUMB" CHECK) ---
        // Verify if opponent (1) is about to win
        Connect4 test_game = game;
        test_game.current_player = 1; // Force perspective to Human
        for(int c=0; c<7; c++) {
            if(test_game.is_valid_move(c)) {
                Connect4 temp = test_game;
                temp.make_move(c);
                if(temp.check_win_move(c)) {
                    std::cerr << "[Bot TACTIC] FOUND BLOCKING MOVE AT COL: " << c << std::endl;
                    std::cout << c << std::endl; // Play it immediately!
                    return 0;
                }
            }
        }

        // --- NORMAL THINKING ---
        std::cerr << "[Bot] Thinking (MCTS)..." << std::endl;
        std::vector<float> probs = mcts->search(game, 400); // 400 sims for speed
        
        int best_move = -1;
        float max_prob = -1.0f;
        for (int i = 0; i < 7; i++) {
            if (probs[i] > max_prob) {
                max_prob = probs[i];
                best_move = i;
            }
        }
        
        std::cout << best_move << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "[CRITICAL CRASH]: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}