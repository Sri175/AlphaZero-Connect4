#include "game.h"
#include <iostream>
#include <cstring>
#include <vector>

Connect4::Connect4() {
    std::memset(board, 0, sizeof(board));
    current_player = 1;
}

void Connect4::make_move(int col) {
    if (col < 0 || col >= COLS) return;
    
    // Find the first empty row from bottom
    for (int r = ROWS - 1; r >= 0; r--) {
        if (board[r][col] == 0) {
            board[r][col] = current_player;
            current_player = -current_player; // Switch Turn
            return;
        }
    }
}

bool Connect4::is_valid_move(int col) {
    if (col < 0 || col >= COLS) return false;
    return board[0][col] == 0;
}

std::vector<int> Connect4::get_valid_moves() {
    std::vector<int> valids(COLS, 0);
    for (int c = 0; c < COLS; c++) {
        if (board[0][c] == 0) valids[c] = 1;
    }
    return valids;
}

// --- CANONICAL ENCODING (FIXED) ---
std::vector<float> Connect4::get_encoded_state() {
    std::vector<float> encoded;
    encoded.reserve(3 * ROWS * COLS);

    int my_piece = current_player;
    int opp_piece = -current_player;

    // Channel 0: MY pieces (Always "1")
    for (int r = 0; r < ROWS; r++) {
        for (int c = 0; c < COLS; c++) {
            encoded.push_back(board[r][c] == my_piece ? 1.0f : 0.0f);
        }
    }

    // Channel 1: OPPONENT pieces
    for (int r = 0; r < ROWS; r++) {
        for (int c = 0; c < COLS; c++) {
            encoded.push_back(board[r][c] == opp_piece ? 1.0f : 0.0f);
        }
    }

    // Channel 2: Empty/Turn (Filled with 0)
    for (int i = 0; i < ROWS * COLS; i++) encoded.push_back(0.0f);

    return encoded;
}

float Connect4::get_value_and_terminated(bool& is_terminal) {
    if (check_win(1)) {
        is_terminal = true;
        return 1.0f;
    }
    if (check_win(-1)) {
        is_terminal = true;
        return -1.0f;
    }
    
    // Check Draw
    bool full = true;
    for (int c = 0; c < COLS; c++) {
        if (board[0][c] == 0) {
            full = false;
            break;
        }
    }
    
    if (full) {
        is_terminal = true;
        return 0.0f; // Draw
    }

    is_terminal = false;
    return 0.0f;
}

// Helper to count consecutive pieces
bool check_direction(const int board[6][7], int r, int c, int dr, int dc, int player) {
    int count = 0;
    for (int i = 0; i < 4; i++) {
        int nr = r + dr * i;
        int nc = c + dc * i;
        if (nr < 0 || nr >= 6 || nc < 0 || nc >= 7 || board[nr][nc] != player) return false;
    }
    return true;
}

// Full Board Scan
bool Connect4::check_win(int player) {
    for (int r = 0; r < ROWS; r++) {
        for (int c = 0; c < COLS; c++) {
            if (board[r][c] == player) {
                if (check_direction(board, r, c, 0, 1, player)) return true; // Horizontal
                if (check_direction(board, r, c, 1, 0, player)) return true; // Vertical
                if (check_direction(board, r, c, 1, 1, player)) return true; // Diag \ (down-right)
                if (check_direction(board, r, c, 1, -1, player)) return true;// Diag / (down-left)
            }
        }
    }
    return false;
}

// Optimized check for specific move (Used by MCTS Hybrid logic)
bool Connect4::check_win_move(int col) {
    // We check if the LAST player (who just moved) won.
    // Since make_move flips current_player, we look for -current_player
    int player = -current_player; 
    return check_win(player);
}

void Connect4::print_board() {
    std::cout << "\n 0 1 2 3 4 5 6" << std::endl;
    for (int r = 0; r < ROWS; r++) {
        std::cout << "|";
        for (int c = 0; c < COLS; c++) {
            if (board[r][c] == 1) std::cout << "X|";
            else if (board[r][c] == -1) std::cout << "O|";
            else std::cout << " |";
        }
        std::cout << std::endl;
    }
    std::cout << "---------------" << std::endl;
}