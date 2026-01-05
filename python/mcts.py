import numpy as np
import math
import torch


class Node:
    def __init__(
        self, game, args, state, parent=None, action_taken=None, prior=0, visit_count=0
    ):
        self.game = game
        self.args = args
        self.state = state
        self.parent = parent
        self.action_taken = action_taken
        self.prior = prior

        self.children = []
        self.visit_count = visit_count
        self.value_sum = 0

    def is_fully_expanded(self):
        return len(self.children) > 0

    def select(self):
        best_child = None
        best_ucb = -float("inf")

        for child in self.children:
            ucb = self.get_ucb(child)
            if ucb > best_ucb:
                best_child = child
                best_ucb = ucb
        return best_child

    def get_ucb(self, child):
        if child.visit_count == 0:
            q_value = 0
        else:
            q_value = 1 - ((child.value_sum / child.visit_count) + 1) / 2

        return (
            q_value
            + self.args["C"]
            * (math.sqrt(self.visit_count) / (child.visit_count + 1))
            * child.prior
        )

    def expand(self, policy):
        for action, prob in enumerate(policy):
            if prob > 0:
                # Note: State in Node is always raw (1 and -1)
                # We handle canonical flipping only during Neural Net inference
                child_state = self.game.get_next_state(self.state.copy(), action, 1)

                # Turn flips inside the game logic, but for MCTS tree, we treat next node as player 1 again
                # Wait! Standard MCTS alternates.
                # Actually, simplest implementation keeps state raw.
                # But when we go down a level, we flip perspective.

                # Simplified: We store the state as if the current player is '1'
                state_next = self.game.get_next_state(self.state.copy(), action, 1)
                state_next = self.game.get_canonical_form(
                    state_next, -1
                )  # Flip for next player

                child = Node(self.game, self.args, state_next, self, action, prob)
                self.children.append(child)

    def backpropagate(self, value):
        self.value_sum += value
        self.visit_count += 1
        value = -value  # Flip value for parent
        if self.parent is not None:
            self.parent.backpropagate(value)


class MCTS:
    def __init__(self, game, args, model):
        self.game = game
        self.args = args
        self.model = model

    @torch.no_grad()
    def search(self, state):
        # Root is always from perspective of current player (Canonical Form)
        root = Node(self.game, self.args, state, visit_count=0)

        for _ in range(self.args["num_simulations"]):
            node = root

            # 1. Selection
            while node.is_fully_expanded():
                node = node.select()

            # 2. Evaluation
            # Check terminal on the *canonical* board (player is 1)
            value, is_terminal = self.game.get_value_and_terminated(
                node.state, node.action_taken
            )
            value = self.game.get_opponent_value(value)

            if not is_terminal:
                # Encode: The state is already canonical (1=Me), so encode directly
                encoded_state = self.game.get_encoded_state(node.state)
                tensor_state = torch.tensor(
                    encoded_state, dtype=torch.float32, device=self.args["device"]
                ).unsqueeze(0)

                policy, value = self.model(tensor_state)
                policy = torch.softmax(policy, axis=1).squeeze(0).cpu().numpy()
                value = value.item()

                valid_moves = self.game.get_valid_moves(node.state)
                policy *= valid_moves

                sum_policy = np.sum(policy)
                if sum_policy > 0:
                    policy /= sum_policy
                else:
                    policy = valid_moves / np.sum(valid_moves)

                node.expand(policy)

            # 3. Backprop
            node.backpropagate(value)

        action_probs = np.zeros(self.game.cols)
        for child in root.children:
            action_probs[child.action_taken] = child.visit_count

        sum_probs = np.sum(action_probs)
        if sum_probs > 0:
            action_probs /= sum_probs
        return action_probs
