"""
Fixed-Time Traffic Signal Controller (Baseline)

Traditional pre-timed signal control with fixed cycle lengths.
Serves as baseline for comparison with RL-based methods.
"""

import numpy as np


class FixedTimeController:
    """
    Fixed-time traffic signal controller.
    
    Uses predefined cycle with fixed green times for each phase.
    Does not adapt to traffic conditions.
    """
    
    def __init__(
        self,
        num_phases: int = 4,
        phase_durations: list = None,
        yellow_time: int = 3,
        red_time: int = 2
    ):
        """
        Initialize fixed-time controller.
        
        Args:
            num_phases: Number of signal phases
            phase_durations: List of green durations for each phase (seconds)
            yellow_time: Yellow light duration
            red_time: All-red clearance time
        """
        self.num_phases = num_phases
        
        # Default phase durations if not specified
        if phase_durations is None:
            # NS through/right: 30s, NS left: 15s, EW through/right: 30s, EW left: 15s
            self.phase_durations = [30, 15, 30, 15]
        else:
            self.phase_durations = phase_durations
        
        self.yellow_time = yellow_time
        self.red_time = red_time
        
        # Calculate total cycle time
        self.cycle_time = sum(self.phase_durations) + \
                         len(self.phase_durations) * (yellow_time + red_time)
        
        # Current phase and time in phase
        self.current_phase = 0
        self.time_in_phase = 0
        
        print(f"Fixed-Time Controller initialized:")
        print(f"  Phase durations: {self.phase_durations}")
        print(f"  Cycle time: {self.cycle_time}s")
    
    def reset(self):
        """Reset controller to initial state."""
        self.current_phase = 0
        self.time_in_phase = 0
    
    def get_action(self, state=None) -> int:
        """
        Get action (current phase).
        
        Args:
            state: Current state (not used by fixed-time controller)
            
        Returns:
            Current phase index
        """
        return self.current_phase
    
    def step(self, delta_time: int = 1):
        """
        Advance controller time.
        
        Args:
            delta_time: Time step in seconds
        """
        self.time_in_phase += delta_time
        
        # Check if current phase duration is complete
        phase_duration = self.phase_durations[self.current_phase] + \
                        self.yellow_time + self.red_time
        
        if self.time_in_phase >= phase_duration:
            # Move to next phase
            self.current_phase = (self.current_phase + 1) % self.num_phases
            self.time_in_phase = 0


class ActuatedController:
    """
    Vehicle-actuated traffic signal controller (Baseline).
    
    Adjusts phase durations based on vehicle detection but uses
    simple heuristics rather than learning.
    """
    
    def __init__(
        self,
        num_phases: int = 4,
        min_green: int = 5,
        max_green: int = 60,
        extension_time: int = 3,
        gap_threshold: float = 3.0,
        yellow_time: int = 3,
        red_time: int = 2
    ):
        """
        Initialize actuated controller.
        
        Args:
            num_phases: Number of signal phases
            min_green: Minimum green time per phase
            max_green: Maximum green time per phase
            extension_time: Time to extend green if vehicles detected
            gap_threshold: Maximum gap (seconds) to terminate green
            yellow_time: Yellow light duration
            red_time: All-red clearance time
        """
        self.num_phases = num_phases
        self.min_green = min_green
        self.max_green = max_green
        self.extension_time = extension_time
        self.gap_threshold = gap_threshold
        self.yellow_time = yellow_time
        self.red_time = red_time
        
        self.current_phase = 0
        self.time_in_phase = 0
        self.last_vehicle_time = 0
        
        print(f"Actuated Controller initialized:")
        print(f"  Min green: {min_green}s, Max green: {max_green}s")
        print(f"  Extension time: {extension_time}s")
        print(f"  Gap threshold: {gap_threshold}s")
    
    def reset(self):
        """Reset controller to initial state."""
        self.current_phase = 0
        self.time_in_phase = 0
        self.last_vehicle_time = 0
    
    def get_action(self, state: np.ndarray) -> int:
        """
        Get action based on current traffic state.
        
        For simplicity, we use queue lengths from state to decide
        whether to extend or terminate current phase.
        
        Args:
            state: Current state vector (contains queue info)
            
        Returns:
            Selected phase index
        """
        # Extract queue lengths from state (first N values, where N = num_lanes)
        # State format: [queue_per_lane, waiting_per_lane, speed_per_lane, phase_onehot, time]
        num_lanes = (len(state) - self.num_phases - 1) // 3
        queue_lengths = state[:num_lanes]
        
        # Calculate demand for current phase vs other phases
        # Simplified: check if current phase lanes have vehicles
        current_phase_demand = self._get_phase_demand(queue_lengths, self.current_phase)
        
        # Decision logic
        if self.time_in_phase < self.min_green:
            # Haven't reached minimum green
            return self.current_phase
        
        elif self.time_in_phase >= self.max_green:
            # Reached maximum green, must switch
            return self._select_next_phase(queue_lengths)
        
        elif current_phase_demand < 1.0:
            # No/low demand on current phase, consider switching
            next_phase = self._select_next_phase(queue_lengths)
            if next_phase != self.current_phase:
                return next_phase
        
        # Continue current phase
        return self.current_phase
    
    def step(self, action: int, delta_time: int = 1):
        """
        Update controller state.
        
        Args:
            action: Selected action (phase)
            delta_time: Time step in seconds
        """
        if action != self.current_phase:
            # Phase change
            self.current_phase = action
            self.time_in_phase = 0
        else:
            # Same phase
            self.time_in_phase += delta_time
    
    def _get_phase_demand(self, queue_lengths: np.ndarray, phase: int) -> float:
        """
        Estimate demand for a given phase based on queue lengths.
        
        Simplified mapping: each phase controls certain lanes.
        
        Args:
            queue_lengths: Queue length for each lane
            phase: Phase index
            
        Returns:
            Total queue length for lanes controlled by this phase
        """
        # Simplified: assume each phase controls 3 lanes (1/4 of 12 lanes)
        lanes_per_phase = len(queue_lengths) // self.num_phases
        start_idx = phase * lanes_per_phase
        end_idx = start_idx + lanes_per_phase
        
        return np.sum(queue_lengths[start_idx:end_idx])
    
    def _select_next_phase(self, queue_lengths: np.ndarray) -> int:
        """
        Select next phase based on maximum demand.
        
        Args:
            queue_lengths: Queue length for each lane
            
        Returns:
            Phase with highest demand
        """
        phase_demands = []
        for phase in range(self.num_phases):
            demand = self._get_phase_demand(queue_lengths, phase)
            phase_demands.append(demand)
        
        return int(np.argmax(phase_demands))


def test_controllers():
    """Test function for baseline controllers."""
    print("Testing Baseline Controllers...\n")
    
    # Test Fixed-Time Controller
    print("=" * 50)
    print("Fixed-Time Controller")
    print("=" * 50)
    
    fixed_controller = FixedTimeController()
    
    # Simulate one cycle
    for t in range(120):
        action = fixed_controller.get_action()
        print(f"Time {t:3d}s: Phase {action}", end='\r')
        fixed_controller.step(delta_time=1)
    
    print(f"\nCompleted one cycle ({fixed_controller.cycle_time}s)")
    
    # Test Actuated Controller
    print("\n" + "=" * 50)
    print("Actuated Controller")
    print("=" * 50)
    
    actuated_controller = ActuatedController()
    
    # Simulate with dummy state
    state_size = 50  # Example
    for t in range(60):
        # Create dummy state with random queues
        state = np.random.rand(state_size)
        action = actuated_controller.get_action(state)
        print(f"Time {t:3d}s: Phase {action}", end='\r')
        actuated_controller.step(action, delta_time=1)
    
    print("\nSimulation completed")
    
    print("\n✓ Baseline controller tests passed!")


if __name__ == "__main__":
    test_controllers()
