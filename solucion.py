import numpy as np
from numba import njit

# 0=up, 1=down, 2=left, 3=right
@njit
def merge_line(line):
    nonzero = np.zeros(4, dtype=np.int64)
    idx = 0
    for v in line:
        if v != 0:
            nonzero[idx] = v
            idx += 1
            
    merged = np.zeros(4, dtype=np.int64)
    reward = 0
    
    i = 0
    out_idx = 0
    while i < idx:
        if i + 1 < idx and nonzero[i] == nonzero[i + 1]:
            val = nonzero[i] * 2
            merged[out_idx] = val
            reward += val
            out_idx += 1
            i += 2
        else:
            merged[out_idx] = nonzero[i]
            out_idx += 1
            i += 1
            
    return merged, reward

@njit
def apply_move_fast(board, action):
    new_board = np.zeros((4,4), dtype=np.int64)
    reward_total = 0
    moved = False
    
    if action == 2: # left
        for i in range(4):
            line = board[i, :]
            merged, r = merge_line(line)
            new_board[i, :] = merged
            reward_total += r
            for c in range(4):
                if board[i, c] != merged[c]:
                    moved = True
                    
    elif action == 3: # right
        for i in range(4):
            line = board[i, ::-1]
            merged, r = merge_line(line)
            new_board[i, ::-1] = merged
            reward_total += r
            for c in range(4):
                if board[i, 3-c] != merged[c]:
                    moved = True
                    
    elif action == 0: # up
        for j in range(4):
            line = board[:, j]
            merged, r = merge_line(line)
            new_board[:, j] = merged
            reward_total += r
            for r_idx in range(4):
                if board[r_idx, j] != merged[r_idx]:
                    moved = True
                    
    elif action == 1: # down
        for j in range(4):
            line = board[::-1, j]
            merged, r = merge_line(line)
            new_board[::-1, j] = merged
            reward_total += r
            for r_idx in range(4):
                if board[3-r_idx, j] != merged[r_idx]:
                    moved = True
                    
    return new_board, moved, reward_total

@njit
def get_legal_actions_fast(board):
    actions = []
    for a in range(4):
        _, moved, _ = apply_move_fast(board, a)
        if moved:
            actions.append(a)
    return actions

# Fast heuristics
@njit
def evaluate_board_cpu_fast(board, empty_w, mono_w, smooth_w, corner_w, max_w):
    logb = np.zeros((4,4), dtype=np.float32)
    empty_cells = 0
    max_val = 0
    
    for r in range(4):
        for c in range(4):
            v = board[r,c]
            if v == 0:
                empty_cells += 1
            else:
                l = np.log2(v)
                logb[r,c] = l
                if l > max_val:
                    max_val = l
                    
    score = empty_w * empty_cells
    
    mono_rows = 0.0
    for r in range(4):
        for c in range(3):
            mono_rows += abs(logb[r, c+1] - logb[r, c])
            
    mono_cols = 0.0
    for c in range(4):
        for r in range(3):
            mono_cols += abs(logb[r+1, c] - logb[r, c])
            
    score -= mono_w * (mono_rows + mono_cols)
    
    score -= smooth_w * (mono_rows + mono_cols)
    
    corners = np.array([logb[0,0], logb[0,3], logb[3,0], logb[3,3]])
    c_max = np.max(corners)
    if c_max == max_val and max_val > 0:
        score += corner_w * c_max
        
    score += max_w * max_val
    
    return score
    
    
class Agent:

    def __init__(self, depth=3, device="cpu"):
        self.depth = depth
        # weights: empty, monotonicity, smoothness, corner, max tile
        self.weights = (300.0, 50.0, 5.0, 1000.0, 20.0)
        self.cache = {}
        self.action_map = {"up": 0, "down": 1, "left": 2, "right": 3}
        self.rev_map = {0: "up", 1: "down", 2: "left", 3: "right"}

    def act(self, board, legal_actions_str):
        self.cache.clear()
        
        legal_actions = [self.action_map[a] for a in legal_actions_str]
        
        best_score = -1e18
        best_action = legal_actions[0]

        for action in legal_actions:
            value = self._expectimax_root(board, action, self.depth)
            if value > best_score:
                best_score = value
                best_action = action

        return self.rev_map[best_action]

    def _expectimax_root(self, board, action, depth):
        new_board, moved, reward = apply_move_fast(board, action)

        if not moved:
            return -1e18

        return reward + self._chance_node(new_board, depth - 1)

    def _chance_node(self, board, depth):
        board_key = tuple(board.ravel())
        if board_key in self.cache:
            if self.cache[board_key][0] >= depth:
                return self.cache[board_key][1]

        empties = []
        for r in range(4):
            for c in range(4):
                if board[r,c] == 0:
                    empties.append((r,c))

        if not empties or depth < 0:
            val = evaluate_board_cpu_fast(board, *self.weights)
            self.cache[board_key] = (depth, val)
            return val

        p_cell = 1.0 / len(empties)
        expected_value = 0.0

        for r, c in empties:
            b2 = board.copy()
            b2[r, c] = 2
            v2 = self._max_node(b2, depth)
            expected_value += 0.9 * p_cell * v2

            b4 = board.copy()
            b4[r, c] = 4
            v4 = self._max_node(b4, depth)
            expected_value += 0.1 * p_cell * v4

        self.cache[board_key] = (depth, expected_value)
        return expected_value

    def _max_node(self, board, depth):
        if depth == 0:
            return evaluate_board_cpu_fast(board, *self.weights)

        legal = get_legal_actions_fast(board)
        
        if not legal:
            return evaluate_board_cpu_fast(board, *self.weights)

        best = -1e18
        for action in legal:
            val = self._expectimax_root(board, action, depth)
            if val > best:
                best = val

        return best

