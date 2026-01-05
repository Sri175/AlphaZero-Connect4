#pragma once
#include <vector>

class Connect4 {
public:
    static const int ROWS = 6;
    static const int COLS = 7;
    int board[ROWS][COLS];
    int current_player; // 1 or -1

    Connect4();
    
    // Core Game Logic
    void make_move(int col);
    bool is_valid_move(int col);
    std::vector<int> get_valid_moves();
    std::vector<float> get_encoded_state();
    
    // Win Checks
    float get_value_and_terminated(bool& is_terminal);
    bool check_win(int player);      // Scans whole board for specific player
    bool check_win_move(int col);    // Checks if the move at 'col' just won
    
    // Debug
    void print_board();
};