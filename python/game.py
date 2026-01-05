import numpy as np


class Connect4Game:
    def __init__(self):
        self.rows = 6
        self.cols = 7
        self.win_length = 4

    def get_initial_state(self):
        return np.zeros((self.rows, self.cols), dtype=np.int8)

    def get_next_state(self, state, action, player):
        row = np.max(np.where(state[:, action] == 0))
        state[row][action] = player
        return state

    def get_valid_moves(self, state):
        return (state[0] == 0).astype(np.uint8)

    def get_value_and_terminated(self, state, action):
        if self.check_win(state, action):
            return 1, True
        if np.sum(self.get_valid_moves(state)) == 0:
            return 0, True
        return 0, False

    def get_opponent(self, player):
        return -player

    def get_opponent_value(self, value):
        return -value

    def get_encoded_state(self, state):
        # 3 Channels: [Me, Opponent, Turn]
        # Crucial: This expects state to be in Canonical Form (1=Me)
        encoded = np.stack(
            (state == 1, state == -1, np.zeros_like(state)), axis=0
        ).astype(np.float32)
        return encoded

    # --- NEW: The Magic Fix ---
    def get_canonical_form(self, state, player):
        # Flips the board so that 'player' is always represented as '1'
        return state * player

    def check_win(self, state, action):
        if action is None:
            return False

        row = np.min(np.where(state[:, action] != 0))
        player = state[row][action]

        def count(r_step, c_step):
            c, r = action, row
            cnt = 0
            for _ in range(self.win_length - 1):
                c += c_step
                r += r_step
                if 0 <= r < self.rows and 0 <= c < self.cols and state[r][c] == player:
                    cnt += 1
                else:
                    break
            return cnt

        return (
            count(1, 0) + count(-1, 0) >= 3  # Vertical
            or count(0, 1) + count(0, -1) >= 3  # Horizontal
            or count(1, 1) + count(-1, -1) >= 3  # Diagonal /
            or count(1, -1) + count(-1, 1) >= 3
        )  # Diagonal \
