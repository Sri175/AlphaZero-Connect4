import os
import random
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

# Import our modular components
from game import Connect4Game
from model import ResNet
from mcts import MCTS

# ==========================================
# ALPHAZERO TRAINER
# ==========================================
class AlphaZeroTrainer:
    def __init__(self, game, model, args):
        self.game = game
        self.model = model
        self.args = args
        self.optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    def self_play(self):
        memory = []
        player = 1
        state = self.game.get_initial_state()

        while True:
            canonical_state = self.game.get_canonical_form(state, player)
            
            # Create MCTS args with device for compatibility
            mcts_args = {**self.args, "device": self.model.device}
            mcts = MCTS(self.game, mcts_args, self.model)
            mcts_probs = mcts.search(canonical_state)

            memory.append(
                [self.game.get_encoded_state(canonical_state), mcts_probs, player]
            )

            # Temperature (Exploration)
            # Use temperature=1 for first 10 moves, then 0 (deterministic)
            # But for simple training, we can just sample weighted by probs
            action = np.random.choice(self.game.cols, p=mcts_probs)

            state = self.game.get_next_state(state, action, player)
            value, is_terminal = self.game.get_value_and_terminated(state, action)

            if is_terminal:
                return_memory = []
                for hist_enc, hist_probs, hist_pl in memory:
                    reward = value if hist_pl == player else -value
                    return_memory.append((hist_enc, hist_probs, reward))
                return return_memory

            player = self.game.get_opponent(player)

    def train(self, memory):
        random.shuffle(memory)
        for i in range(0, len(memory), self.args["batch_size"]):
            batch = memory[i : i + self.args["batch_size"]]
            states, probs, rewards = zip(*batch)

            states = torch.tensor(
                np.array(states), dtype=torch.float32, device=self.model.device
            )
            probs = torch.tensor(
                np.array(probs), dtype=torch.float32, device=self.model.device
            )
            rewards = torch.tensor(
                np.array(rewards), dtype=torch.float32, device=self.model.device
            ).unsqueeze(1)

            out_policy, out_value = self.model(states)

            loss_policy = -torch.sum(probs * torch.log(out_policy + 1e-8)) / probs.size(
                0
            )
            loss_value = F.mse_loss(out_value, rewards)
            total_loss = loss_policy + loss_value

            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

    def learn(self):
        for iteration in range(self.args["num_iterations"]):
            print(f"\n--- Iteration {iteration + 1}/{self.args['num_iterations']} ---")
            memory = []

            self.model.eval()
            for _ in tqdm(range(self.args["num_self_play_games"]), desc="Self-Play"):
                memory += self.self_play()

            self.model.train()
            for _ in tqdm(range(self.args["num_epochs"]), desc="Training"):
                self.train(memory)

            torch.save(self.model.state_dict(), "final_model.pt")
            print(f"✅ Saved Checkpoint: Iteration {iteration + 1}")


# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":

    # --- CONFIGURATION (TUNED FOR LAPTOP) ---
    args = {
        "C": 2.0,  # Exploration constant
        "num_simulations": 200,  # MCTS Sims (200 is good for laptop speed)
        "num_iterations": 1,  # Total training loops
        "num_self_play_games": 50,  # Games per loop
        "num_epochs": 4,  # Training epochs per loop
        "batch_size": 128,  # Batch size for neural net
    }

    # Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Running on: {device}")

    # Init Game & Model
    game = Connect4Game()
    model = ResNet(game).to(device)
    model.device = device  # Hack to store device reference

    # Load previous weights if they exist
    if os.path.exists("final_model.pt"):
        print("📥 Loading existing model weights...")
        try:
            model.load_state_dict(torch.load("final_model.pt", map_location=device))
        except:
            print("⚠️ Load failed (Architecture mismatch?), starting fresh.")

    # Start Training
    trainer = AlphaZeroTrainer(game, model, args)
    try:
        trainer.learn()
    except KeyboardInterrupt:
        print("\n🛑 Training Interrupted. Model saved safely.")
