# Connect4 AI Bot

A high-performance Connect4 AI bot built with C++ and neural networks, using Monte Carlo Tree Search (MCTS) for intelligent gameplay. This project includes both training capabilities in Python and a fast C++ inference engine.

## Features

- **Neural Network Integration**: Uses ONNX Runtime for fast neural network inference
- **Monte Carlo Tree Search**: Advanced AI algorithm for strategic gameplay
- **Self-Training**: Train your own models using reinforcement learning
- **Cross-Platform**: Works on Windows and Linux
- **High Performance**: Optimized C++ implementation for fast decision making
- **Model Export**: Convert PyTorch models to ONNX for C++ deployment

## Prerequisites

- **Python**: Version 3.11 (recommended for training)
- **C++ Compiler**: 
  - Windows: Visual Studio 2019/2022 or MinGW-w64
  - Linux: GCC 7+ or Clang 6+
- **CMake**: Version 3.15 or higher
- **Git**: For cloning the repository

## Quick Start Guide

### Option 1: Use Pre-trained Model (Play Immediately)
If you just want to play against the AI, skip to [Step 2: Setting up ONNX Runtime](#step-2-setting-up-onnx-runtime-crucial) and [Step 3: Building the Project](#step-3-building-the-project).

### Option 2: Train Your Own Model
Follow the complete guide below to train a custom model.

## Step 1: Python Environment Setup (For Training)

### Remove Old Environment and Create New One
```bash
# Remove the old environment if it exists inside the project
rmdir /s venv  # Windows
rm -rf venv    # Linux/Mac

# Create new environment using specific Python version
py -3.11 -m venv venv     # Windows
python3.11 -m venv venv   # Linux/Mac

# Activate the environment
.\venv\Scripts\activate   # Windows
source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Training Your Own Model

1. **Start Training**:
   ```bash
   cd python
   python trainer.py
   ```

2. **Training Process**:
   - The model will play games against itself
   - Training progress is displayed in the console
   - Models are saved periodically as checkpoints
   - Training can take several hours depending on your hardware

3. **Monitor Training**:
   - Watch the loss values decrease over time
   - The model improves through self-play reinforcement learning
   - You can stop training at any time with Ctrl+C

4. **Training Parameters** (modify in `trainer.py`):
   - `num_iterations`: Number of training iterations
   - `num_episodes`: Games per iteration
   - `num_mcts_sims`: MCTS simulations per move
   - `learning_rate`: Neural network learning rate

### Export Trained Model

After training, convert your PyTorch model to ONNX format for C++ use:

```bash
cd python
python export.py
```

This creates `models/best_model.onnx` which the C++ engine can use.

## Step 2: Setting up ONNX Runtime (Crucial)

The C++ engine requires the ONNX Runtime C++ library to load the neural network. You must download the pre-compiled binaries and place them in the lib folder.

### 1. Download

Go to the official [ONNX Runtime GitHub Releases](https://github.com/microsoft/onnxruntime/releases).

- **For Windows**: Download `onnxruntime-win-x64-1.x.x.zip`
- **For Linux**: Download `onnxruntime-linux-x64-1.x.x.tgz`

> **Note**: Ensure you download the version compatible with your compiler. Version 1.16.3 or newer is recommended based on the project files.

### 2. Extract and Rename

1. Navigate to the `lib/` directory in this project
2. Extract the downloaded zip/tar file there
3. Rename the extracted folder (e.g., `onnxruntime-win-x64-1.16.3`) to simply `onnxruntime`

Your directory structure should look like this:
```
lib/
└── onnxruntime/
    ├── include/
    ├── lib/
    ├── LICENSE
    └── README.md
```

## Step 3: Building the Project

### Using CMake (Recommended)

1. **Create a build directory**:
   ```bash
   mkdir build
   cd build
   ```

2. **Configure the project**:
   ```bash
   # For Windows (Visual Studio)
   cmake .. -G "Visual Studio 16 2019" -A x64
   
   # For Windows (MinGW)
   cmake .. -G "MinGW Makefiles"
   
   # For Linux
   cmake ..
   ```

3. **Build the project**:
   ```bash
   # For Windows (Visual Studio)
   cmake --build . --config Release
   
   # For Linux/MinGW
   make
   ```

### Manual Compilation (Alternative)

If you prefer to compile manually:

**Windows (MinGW)**:
```bash
g++ -std=c++17 -O3 -I./cpp/include -I./lib/onnxruntime/include \
    cpp/src/*.cpp cpp/bridge.cpp \
    -L./lib/onnxruntime/lib -lonnxruntime \
    -o connect4_bot.exe
```

**Linux**:
```bash
g++ -std=c++17 -O3 -I./cpp/include -I./lib/onnxruntime/include \
    cpp/src/*.cpp cpp/bridge.cpp \
    -L./lib/onnxruntime/lib -lonnxruntime \
    -o connect4_bot
```

## Step 4: Running the Game

### Windows
```bash
# From the project root directory
./cpp/connect4_bot.exe

# Or if built with CMake
./build/Release/connect4_bot.exe
```

### Linux
```bash
# From the project root directory
./connect4_bot

# Or if built with CMake
./build/connect4_bot
```

## How to Play

1. **Start the Game**: Run the executable as shown above
2. **Game Board**: The Connect4 board is displayed with columns numbered 0-6
3. **Making Moves**: 
   - Enter the column number (0-6) where you want to drop your piece
   - Your pieces are typically represented as 'X' or '1'
   - The AI's pieces are represented as 'O' or '2'
4. **Winning**: Get four of your pieces in a row (horizontally, vertically, or diagonally)
5. **Game Flow**:
   - You make your move first
   - The AI calculates its move using MCTS and neural network evaluation
   - The game continues until someone wins or the board is full (draw)

### Example Gameplay
```
Connect4 Board:
. . . . . . .
. . . . . . .
. . . . . . .
. . . . . . .
. . . . . . .
. . . . . . .
0 1 2 3 4 5 6

Your turn! Enter column (0-6): 3
```

## Troubleshooting

### Common Issues

1. **"onnxruntime.dll not found" (Windows)**:
   - Ensure the ONNX Runtime DLL files are in the same directory as your executable
   - Or add the `lib/onnxruntime/lib` directory to your PATH

2. **"libonnxruntime.so not found" (Linux)**:
   ```bash
   export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:./lib/onnxruntime/lib
   ```

3. **CMake can't find ONNX Runtime**:
   - Verify the `lib/onnxruntime` directory structure is correct
   - Check that the include and lib folders exist within onnxruntime

4. **Compilation Errors**:
   - Ensure you're using C++17 or later
   - Check that all header files are accessible
   - Verify ONNX Runtime version compatibility

### Performance Tips

- The AI strength can be adjusted by modifying MCTS parameters in the code
- For faster gameplay, reduce the number of MCTS simulations
- For stronger play, increase simulation count (at the cost of longer thinking time)

## Complete Workflow: Train → Export → Play

### 1. Training Phase
```bash
# Set up Python environment
py -3.11 -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

# Train your model
cd python
python trainer.py
```

### 2. Export Phase
```bash
# Convert PyTorch model to ONNX
python export.py
```

### 3. Build Phase
```bash
# Build C++ engine
cd ..
mkdir build
cd build
cmake .. -G "Visual Studio 16 2019" -A x64  # Windows
cmake ..  # Linux
cmake --build . --config Release
```

### 4. Play Phase
```bash
# Run the game
./build/Release/connect4_bot.exe  # Windows
./build/connect4_bot              # Linux
```

## Project Structure

```
├── cpp/                    # C++ source code
│   ├── include/           # Header files
│   ├── src/              # Implementation files
│   └── bridge.cpp        # Python-C++ bridge (if needed)
├── python/               # Python training code
├── models/               # Trained neural network models
├── lib/                  # External libraries
│   └── onnxruntime/     # ONNX Runtime (you need to download this)
└── README.md            # This file
```

## Contributing

Feel free to contribute improvements, bug fixes, or new features. Please ensure your code follows the existing style and includes appropriate tests.

## License

This project is open source. Please check individual component licenses, especially for ONNX Runtime dependencies.