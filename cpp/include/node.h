#pragma once
#include "game.h"
#include <vector>
#include <cmath>
#include <algorithm>

class Node {
public:
    Connect4 game_state;
    Node* parent;
    std::vector<Node*> children;
    
    int action_taken;
    int visit_count;
    float value_sum;
    float prior; 

    Node(Connect4 state, Node* parent, int action, float prior)
        : game_state(state), parent(parent), action_taken(action), prior(prior) {
        visit_count = 0;
        value_sum = 0.0f;
    }

    ~Node() {
        for (auto* child : children) {
            delete child;
        }
    }

    bool is_leaf() {
        return children.empty();
    }

    bool is_fully_expanded() {
        return !children.empty();
    }

    float get_ucb(float c_puct = 2.0f) {
        if (visit_count == 0) return 10000.0f;
        
        float q_value = -value_sum / visit_count; 
        
        float u = c_puct * prior * std::sqrt((float)parent->visit_count) / (1.0f + visit_count);
        return q_value + u;
    }

    Node* select() {
        Node* best_child = nullptr;
        float best_ucb = -9999999.0f;

        for (auto* child : children) {
            float ucb = child->get_ucb();
            if (ucb > best_ucb) {
                best_ucb = ucb;
                best_child = child;
            }
        }
        return best_child;
    }

    void expand(const std::vector<float>& policy) {
        for (int i = 0; i < 7; i++) {
            if (policy[i] > 0.0f) {
                Connect4 next_state = game_state;
                next_state.make_move(i);
                Node* child = new Node(next_state, this, i, policy[i]);
                children.push_back(child);
            }
        }
    }

    void backpropagate(float value) {
        value_sum += value;
        visit_count++;
        if (parent) {
            parent->backpropagate(-value);
        }
    }
};