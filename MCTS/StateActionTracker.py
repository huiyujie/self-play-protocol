from typing import List, Optional, Any, Dict, Set

from utils import hash_observation

StateType = str  # Caller ensures list states are converted to strings
ActionType = Any  # Define specific types if needed


class StateActionStack:
    def __init__(self):
        self.stack: List[StateType] = []  # Maintain states in LIFO order (DFS)
        self.explored: Dict[StateType, Set[ActionType]] = {}  # Explored actions per state
        self.unexplored: Dict[StateType, Set[ActionType]] = {}  # Unexplored actions per state
        self.fixing: Dict[StateType, Optional[ActionType]] = {}  # Fixing action per state

    def push_state(self, state, actions: Set[ActionType]):
        """Push a new state onto the stack with its unexplored actions."""
        if isinstance(state, list):
            state = hash_observation(state)  # Convert list states to strings

        if state in self.stack:
            raise ValueError(f"State {state} already exists in the stack.")
        if state not in self.explored:
            self.explored[state] = set()  # Initialize explored actions
        if state not in self.unexplored:
            self.unexplored[state] = set(actions)  # Store unexplored actions in a set
        if state not in self.fixing:
            self.fixing[state] = None  # No fixing action initially

        self.stack.append(state)  # Push state onto the DFS stack
        print(f"[PUSH] Added state {state} with actions: {actions}")

    def pop_state(self) -> Optional[StateType]:
        """Pop the most recent state from the stack (LIFO order for DFS)."""
        if self.stack:
            state = self.stack.pop()  # Removes last added state (DFS behavior)
            # Cleanup associated data
            self._clear_state_data(state)
            print(f"[POP] Removed state {state}.")
            return state
        print("[POP] No states left to pop.")
        return None

    def pop_specific_key(self, state) -> Optional[StateType]:
        if isinstance(state, list):
            state = hash_observation(state)

        if state in self.stack:
            self.stack.remove(state)
            self._clear_state_data(state)
            print(f"[POP SPECIFIC] Removed state {state}. Cleared all related data.")
            return state
        print(f"[POP SPECIFIC] State {state} not found in the stack.")
        return None

    def _clear_state_data(self, state):
        """Helper function to clear all associated data for a state."""
        self.explored.pop(state, None)
        self.unexplored.pop(state, None)
        self.fixing.pop(state, None)

    def peek_state(self) -> Optional[StateType]:
        """Peek at the most recent state without popping."""
        if self.stack:
            return self.stack[-1]  # Peek at last added state
        return None

    def pop_next_unexplored_action(self, state) -> Optional[ActionType]:
        """Remove and return an unexplored action from the set (arbitrary order)."""
        if isinstance(state, list):
            state = hash_observation(state)

        if state in self.unexplored and self.unexplored[state]:
            action = self.unexplored[state].pop()
            print(f"[POP ACTION] Popped unexplored action {action} from state {state}.")
            return action  # Remove a random action
        print(f"[POP ACTION] No unexplored actions left for state {state}.")
        return None

    def mark_explored(self, state, action: ActionType):
        """Mark an action as explored for a state."""
        if isinstance(state, list):
            state = hash_observation(state)

        if state not in self.explored:
            self.explored[state] = set()
        self.explored[state].add(action)

        # Remove from unexplored if present
        if state in self.unexplored and action in self.unexplored[state]:
            self.unexplored[state].remove(action)

        print(f"[MARK] Marked action {action} as explored in state {state}.")

    def is_explored(self, state, action: ActionType) -> bool:
        """Check if an action has been explored for a given state."""
        if isinstance(state, list):
            state = hash_observation(state)

        return action in self.explored.get(state, set())

    def has_unexplored_actions(self, state) -> bool:
        """Check if there are unexplored actions left for a state."""
        if isinstance(state, list):
            state = hash_observation

        return bool(self.unexplored.get(state, set()))

    def get_unexplored_actions(self, state) -> Set[ActionType]:
        """Return the set of unexplored actions for a state."""
        if isinstance(state, list):
            state = hash_observation(state)

        return self.unexplored.get(state, set())

    def set_fixing_action(self, state, action: ActionType):
        """Set a fixing action for a state."""
        if isinstance(state, list):
            state = hash_observation(state)

        self.fixing[state] = action
        print(f"[FIX] Set fixing action {action} for state {state}.")

    def get_fixing_action(self, state) -> Optional[ActionType]:
        """Get the currently fixing action for a state."""
        if isinstance(state, list):
            state = hash_observation(state)

        return self.fixing.get(state, None)

    def reset_fixing_action(self, state):
        """Reset the fixing action for a state."""
        if isinstance(state, list):
            state = hash_observation(state)

        if state in self.fixing:
            print(f"[RESET] Reset fixing action for state {state}.")
            self.fixing[state] = None

    def is_fixed(self, state) -> bool:
        """Check if a state has a fixing action."""
        if isinstance(state, list):
            state = hash_observation(state)

        fixed = self.fixing.get(state, None) is not None
        if fixed:
            print(f"[FIXED] State {state} is fixed to {fixed}")
        return fixed

    def find_latest_key(self, keys) -> Optional[StateType]:
        """Find the most recently added key from the given set of keys."""
        if isinstance(keys[0], list):
            keys = [hash_observation(key) for key in keys]

        for state in reversed(self.stack):  # Iterate stack in LIFO order (latest first)
            if state in keys:
                print(f"[FIND] Found latest key {state}.")
                return state
        return None  # No matching key found

    def print_stack_info(self):
        """Print the current stack and all associated state information."""
        print("\n[STACK INFO] Current State Stack (Top -> Bottom):")
        if not self.stack:
            print("  [EMPTY STACK]")
            return

        for state in reversed(self.stack):  # Print in LIFO order
            unexplored = self.unexplored.get(state, set())
            explored = self.explored.get(state, set())
            fixing = self.fixing.get(state, None)

            print(f"  - State: {state}")
            print(f"    - Unexplored Actions: {unexplored if unexplored else 'None'}")
            print(f"    - Explored Actions: {explored if explored else 'None'}")
            print(f"    - Fixing Action: {fixing if fixing else 'None'}")
        print("[END OF STACK INFO]\n")
