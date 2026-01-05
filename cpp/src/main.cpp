#include <iostream>
#include <vector>
#include <algorithm>
#include <string>
#include "neural.h"
#include "game.h"
#include "mcts.h"

void print_header() {
    std::cout << "=======================================" << std::endl;
    std::cout << "       ALPHAZERO CONNECT 4 (C++)       " << std::endl;
    std::cout << "=======================================" << std::endl;
}

int main() {
    try {
        print_header();
        
        // 1. Initialize
        std::cout << "Loading Brain..." << std::endl;
        NeuralNetwork nn(L"models/best_model.onnx"); 
        MCTS mcts(&nn);
        Connect4 game;

        // 2. Select Sides
        int human_side = 0;
        while (true) {
            std::cout << "\nWho should start?\n";
            std::cout << "1. Me (Human)\n";
            std::cout << "2. Bot (AlphaZero)\n";
            std::cout << "Enter Choice (1 or 2): ";
            int choice;
            if (std::cin >> choice && (choice == 1 || choice == 2)) {
                if (choice == 1) human_side = 1;  // Human is Player 1 (X)
                else human_side = -1;             // Human is Player 2 (O)
                break;
            }
            std::cin.clear();
            std::cin.ignore(10000, '\n');
            std::cout << "Invalid choice. Please enter 1 or 2." << std::endl;
        }

        std::cout << "\nGame Started! You are " << (human_side == 1 ? "Player 1 (X)" : "Player 2 (O)") << std::endl;
        
        // 3. Game Loop
        while (true) {
            std::cout << "\n-----------------------------\n";
            game.print_board();
            
            // Check Win/Draw
            bool is_terminal = false;
            float val = game.get_value_and_terminated(is_terminal);
            if (is_terminal) {
                if (val == 0.0f) std::cout << "Draw Game!" << std::endl;
                else {
                    // val is 1 if Player 1 won, -1 if Player 2 won
                    int winner = (val > 0) ? 1 : -1;
                    if (winner == human_side) std::cout << "You Won! (Good job)" << std::endl;
                    else std::cout << "Bot Won! (Better luck next time)" << std::endl;
                }
                break;
            }

            // --- Human Turn ---
            if (game.current_player == human_side) {
                int move = -1;
                std::vector<int> valid = game.get_valid_moves();
                
                while (true) {
                    std::cout << "Your Move (0-6): ";
                    if (!(std::cin >> move)) {
                        std::cin.clear();
                        std::cin.ignore(10000, '\n');
                        continue;
                    }
                    if (move >= 0 && move < 7 && valid[move]) break;
                    std::cout << "Invalid move (Column full or out of bounds)." << std::endl;
                }
                game.make_move(move);
            } 
            // --- Bot Turn ---
            else {
                std::cout << "Bot is thinking..." << std::endl;
                
                // 800 simulations = Strong
                std::vector<float> probs = mcts.search(game, 800); 
                
                int best_move = -1;
                float max_prob = -1.0f;
                for (int i = 0; i < 7; i++) {
                    if (probs[i] > max_prob) {
                        max_prob = probs[i];
                        best_move = i;
                    }
                }
                
                std::cout << "Bot plays Column " << best_move << " (Confidence: " << (int)(max_prob * 100) << "%)" << std::endl;
                game.make_move(best_move);
            }
        }

    } catch (const std::exception& e) {
        std::cerr << "CRITICAL ERROR: " << e.what() << std::endl;
        return -1;
    }
    
    std::cout << "Game Over." << std::endl;
    // Keep window open
    int x; std::cin >> x; 
    
    return 0;
}