# Connect4 AI - Technical Documentation

This document provides detailed information about each component of the Connect4 AI project, including file descriptions, architecture overview, and implementation details.

## Project Architecture

The project is split into two main components:
1. **Python Training Environment**: For training neural networks using self-play
2. **C++ Inference Engine**: For fast gameplay and deployment

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Python        │    │   Model Export   │    │   C++ Engine    │
│   Training      │───▶│   (PyTorch→ONNX) │───▶│   Gameplay      │
│   (Self-Play)   │    │                  │    │   (Fast)        │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

## File Structure and Descriptions

### Root Directory Files

#### `README.md`
Main documentation file with setup and usage instructions.

#### `requirements.txt`
Python dependencies for the training environment:
- `torch`: PyTorch for neural network training
- `numpy`: Numerical computations
- `onnx`: Model format conversion
- Other ML and utility libraries

#### `CMakeLists.txt`
CMake build configuration for the C++ project. Defines:
- Compiler settings (C++17 standard)
- Include directories
- Library linking (ONNX Runtime)
- Build targets

#### Model Files
- `final_model.pt`: Final trained PyTorch model
- `grandmaster_model.pt`: High-performance trained model
- `model_checkpoint.pt`: Training checkpoint for resuming

### Python Directory (`python/`)

#### Core Training Files

**`trainer.py`**
Main training script implementing AlphaZero-style reinforcement learning:
- **Self-Play Generation**: Creates training data by playing games
- **Neural Network Training**: Updates model weights using generated data
- **Model Evaluation**: Tests new models against previous versions
- **Checkpoint Management**: Saves and loads training progress

Key Components:
```python
class AlphaZeroTrainer:
    def __init__(self):
        self.model = ConnectFourNet()
        self.mcts = MCTS(self.model)
    
    def self_play(self):
        # Generate training games
    
    def train_network(self):
        # Update neural network weights
    
    def evaluate_model(self):
        # Test against previous version
```

**`model.py`**
Neural network architecture definition:
- **ConnectFourNet**: Main neural network class
- **Architecture**: Convolutional layers for board pattern recognition
- **Outputs**: Policy (move probabilities) and Value (position evaluation)
- **Loss Functions**: Combined policy and value loss

Network Structure:
```
Input: 6x7x3 (board state, current player, valid moves)
    ↓
Conv2D Layers (pattern recognition)
    ↓
Residual Blocks (deep feature extraction)
    ↓
Policy Head → Move probabilities (7 outputs)
Value Head → Position evaluation (1 output)
```

**`game.py`**
Connect4 game logic and rules:
- **ConnectFourGame**: Main game class
- **Board Representation**: 6x7 numpy array
- **Move Validation**: Check legal moves
- **Win Detection**: Horizontal, vertical, diagonal checks
- **Game State**: Current player, board state, game over status

**`mcts.py`**
Monte Carlo Tree Search implementation:
- **MCTSNode**: Tree node representing game states
- **Selection**: UCB1 formula for node selection
- **Expansion**: Add new nodes to the tree
- **Simulation**: Neural network evaluation
- **Backpropagation**: Update node statistics

MCTS Algorithm:
```
1. Selection: Navigate tree using UCB1
2. Expansion: Add new child nodes
3. Evaluation: Use neural network for position assessment
4. Backpropagation: Update all nodes in path
```

**`export.py`**
Model conversion utility:
- **PyTorch to ONNX**: Converts trained models for C++ use
- **Model Optimization**: Applies optimizations for inference
- **Validation**: Ensures converted model works correctly

### C++ Directory (`cpp/`)

#### Header Files (`include/`)

**`game.h`**
C++ game logic interface:
```cpp
class ConnectFourGame {
    static const int ROWS = 6;
    static const int COLS = 7;
    
    std::vector<std::vector<int>> board;
    int current_player;
    
    bool make_move(int col);
    bool check_winner();
    std::vector<int> get_valid_moves();
    bool is_game_over();
};
```

**`neural.h`**
Neural network inference interface:
```cpp
class NeuralNetwork {
    Ort::Session* session;
    Ort::Env env;
    
    std::pair<std::vector<float>, float> predict(
        const std::vector<std::vector<std::vector<float>>>& input
    );
    void load_model(const std::string& model_path);
};
```

**`mcts.h`**
MCTS implementation interface:
```cpp
class MCTSNode {
    ConnectFourGame game_state;
    std::vector<std::unique_ptr<MCTSNode>> children;
    int visits;
    float total_value;
    
    float ucb_score(float c_puct);
    void expand(const std::vector<float>& policy);
    float simulate(NeuralNetwork& nn);
};

class MCTS {
    std::unique_ptr<MCTSNode> root;
    NeuralNetwork& neural_net;
    
    int search(int num_simulations);
    std::vector<float> get_action_probabilities();
};
```

**`node.h`**
MCTS node structure and utilities.

#### Source Files (`src/`)

**`main.cpp`**
Main entry point for the C++ application:
- **Game Loop**: Manages human vs AI gameplay
- **Input Handling**: Processes user moves
- **Display**: Shows board state and game status
- **AI Integration**: Calls MCTS for AI moves

**`game.cpp`**
Implementation of Connect4 game rules:
- **Board Management**: Initialize, display, update board
- **Move Validation**: Ensure moves are legal
- **Win Detection**: Check for four-in-a-row patterns
- **Game State**: Track current player and game status

**`mcts.cpp`**
MCTS algorithm implementation:
- **Tree Search**: Navigate and expand game tree
- **UCB1 Selection**: Balance exploration vs exploitation
- **Neural Network Integration**: Use NN for position evaluation
- **Move Selection**: Choose best move based on search results

**`neural.cpp`**
Neural network inference using ONNX Runtime:
- **Model Loading**: Load ONNX model files
- **Input Preprocessing**: Convert game state to network input
- **Inference**: Run neural network forward pass
- **Output Processing**: Extract policy and value predictions

**`bridge.cpp`**
Python-C++ interface (if needed for hybrid approaches).

### Models Directory (`models/`)

**`best_model.onnx`** & **`best_model.onnx.data`**
Exported ONNX model files for C++ inference:
- `.onnx`: Model architecture and metadata
- `.onnx.data`: Model weights and parameters

### Library Directory (`lib/`)

**`onnxruntime/`**
ONNX Runtime C++ library (downloaded separately):
- `include/`: Header files for ONNX Runtime API
- `lib/`: Compiled libraries (.dll/.so files)
- Platform-specific runtime for neural network inference

## Algorithm Details

### AlphaZero Training Process

1. **Self-Play Data Generation**:
   - Model plays against itself
   - MCTS guides move selection
   - Games generate (state, policy, value) training examples

2. **Neural Network Training**:
   - Batch training on self-play data
   - Combined loss: policy loss + value loss + regularization
   - Adam optimizer with learning rate scheduling

3. **Model Evaluation**:
   - New model plays against previous best
   - Win rate determines if new model becomes current best
   - Prevents regression in model quality

### MCTS Integration

The MCTS algorithm uses the neural network to:
- **Policy**: Guide which moves to explore first
- **Value**: Evaluate leaf positions without full simulation
- **Efficiency**: Reduce search depth needed for strong play

### Performance Optimizations

**Python Training**:
- Vectorized operations using NumPy
- GPU acceleration with PyTorch CUDA
- Parallel self-play game generation
- Efficient data structures for game trees

**C++ Inference**:
- Optimized ONNX Runtime for fast inference
- Memory-efficient tree structures
- Minimal memory allocations during search
- Platform-specific optimizations

## Configuration Parameters

### Training Parameters (`trainer.py`)
```python
NUM_ITERATIONS = 1000      # Training iterations
NUM_EPISODES = 100         # Self-play games per iteration
NUM_MCTS_SIMS = 800       # MCTS simulations per move
LEARNING_RATE = 0.001     # Neural network learning rate
BATCH_SIZE = 32           # Training batch size
```

### MCTS Parameters
```python
C_PUCT = 1.0              # Exploration constant
TEMPERATURE = 1.0         # Move selection randomness
NUM_SIMULATIONS = 800     # Search depth
```

### Neural Network Architecture
```python
INPUT_CHANNELS = 3        # Board state representation
HIDDEN_CHANNELS = 256     # Convolutional layer width
NUM_RESIDUAL_BLOCKS = 19  # Network depth
POLICY_OUTPUT = 7         # Number of possible moves
VALUE_OUTPUT = 1          # Position evaluation
```

## Troubleshooting Common Issues

### Training Issues
- **Slow Training**: Reduce `NUM_MCTS_SIMS` or use GPU
- **Memory Issues**: Reduce `BATCH_SIZE` or `NUM_EPISODES`
- **Poor Convergence**: Adjust `LEARNING_RATE` or network architecture

### C++ Build Issues
- **ONNX Runtime Not Found**: Check library path and version
- **Compilation Errors**: Ensure C++17 support and correct includes
- **Runtime Errors**: Verify model file paths and ONNX compatibility

### Performance Issues
- **Slow Inference**: Use optimized ONNX Runtime build
- **High Memory Usage**: Reduce MCTS simulation count
- **Poor AI Strength**: Increase training iterations or MCTS simulations

## Extending the Project

### Adding New Features
1. **Different Board Sizes**: Modify game constants and retrain
2. **New Neural Architectures**: Experiment with different network designs
3. **Advanced MCTS**: Implement progressive widening or other enhancements
4. **Multi-Threading**: Parallelize MCTS search for faster play

### Integration Options
1. **Web Interface**: Add HTTP API for web-based gameplay
2. **Tournament System**: Implement model vs model competitions
3. **Opening Books**: Add pre-computed opening move databases
4. **Endgame Tables**: Perfect play for positions with few pieces

This technical documentation provides the foundation for understanding, modifying, and extending the Connect4 AI project.