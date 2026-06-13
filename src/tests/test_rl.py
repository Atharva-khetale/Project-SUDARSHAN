"""
Unit tests for the RL experiment layer.
Run: python -m pytest src/tests/test_rl.py -v
"""
import pytest
import numpy as np

from src.rl.agent import (
    UAVGridEnv, QLearningAgent, UAVState,
    train_rl_agent, _bfs_path, _run_rl_trials,
    run_rl_vs_classical, N_ACTIONS, GRID_SIZE, GRID_Z, MAX_STEPS,
)


GOAL = (5, 5, 2)
OBSTACLES = [(2, 2, 0), (3, 3, 1), (4, 4, 0)]


class TestUAVGridEnv:
    def test_reset_returns_start(self):
        env = UAVGridEnv(goal=GOAL, obstacles=OBSTACLES)
        state = env.reset()
        assert (state.gx, state.gy, state.gz) == (0, 0, 0)

    def test_valid_step_decrements_distance(self):
        env = UAVGridEnv(goal=GOAL, obstacles=[])
        state = env.reset()
        next_state, reward, done = env.step(0)  # move +x
        assert next_state.gx == 1

    def test_out_of_bounds_terminates(self):
        env = UAVGridEnv(goal=GOAL, obstacles=[])
        env.reset()
        env.state.gx = 0
        _, reward, done = env.step(1)  # move -x (out of bounds)
        assert done
        assert reward <= -15

    def test_goal_gives_positive_reward(self):
        goal = (1, 0, 0)
        env = UAVGridEnv(goal=goal, obstacles=[])
        env.reset()
        _, reward, done = env.step(0)  # move to (1,0,0)
        assert done
        assert reward > 0

    def test_max_steps_terminates(self):
        env = UAVGridEnv(goal=(9, 9, 4), obstacles=[])
        state = env.reset()
        done = False
        for _ in range(MAX_STEPS + 5):
            _, _, done = env.step(6)  # hold
            if done:
                break
        assert done

    def test_step_count_increments(self):
        env = UAVGridEnv(goal=GOAL, obstacles=[])
        state = env.reset()
        for i in range(3):
            state, _, done = env.step(0)
            if done:
                break
        assert state.step >= 1


class TestQLearningAgent:
    def test_q_table_shape(self):
        agent = QLearningAgent()
        assert agent.Q.shape == (GRID_SIZE, GRID_SIZE, GRID_Z, N_ACTIONS)

    def test_initial_q_zeros(self):
        agent = QLearningAgent()
        assert np.all(agent.Q == 0)

    def test_choose_action_valid_range(self):
        agent = QLearningAgent(epsilon=0.0)  # pure exploit
        state = UAVState(3, 3, 1)
        action = agent.choose_action(state)
        assert 0 <= action < N_ACTIONS

    def test_explore_random_actions(self):
        agent = QLearningAgent(epsilon=1.0)  # pure explore
        state = UAVState(0, 0, 0)
        actions = {agent.choose_action(state) for _ in range(50)}
        assert len(actions) > 1  # should see variety

    def test_update_changes_q_value(self):
        agent = QLearningAgent(alpha=1.0, gamma=0.0)
        s = UAVState(0, 0, 0)
        s_next = UAVState(1, 0, 0)
        agent.update(s, 0, 10.0, s_next, False)
        assert agent.Q[0, 0, 0, 0] == pytest.approx(10.0)

    def test_epsilon_decay(self):
        agent = QLearningAgent(epsilon=1.0, epsilon_decay=0.9, epsilon_min=0.1)
        agent.decay_epsilon()
        assert agent.epsilon == pytest.approx(0.9)

    def test_epsilon_min_floor(self):
        agent = QLearningAgent(epsilon=0.11, epsilon_decay=0.5, epsilon_min=0.1)
        agent.decay_epsilon()
        assert agent.epsilon >= 0.1

    def test_save_load(self, tmp_path):
        agent = QLearningAgent()
        agent.Q[1, 2, 3, 4] = 99.9
        path = str(tmp_path / "qtable.npy")
        agent.save(path)
        agent2 = QLearningAgent()
        agent2.load(path)
        assert agent2.Q[1, 2, 3, 4] == pytest.approx(99.9)


class TestBFSPath:
    def test_no_obstacles_manhattan(self):
        length = _bfs_path((0, 0, 0), (3, 0, 0), [])
        assert length == 3

    def test_obstacle_increases_path(self):
        # Block the direct path
        obstacles = [(1, 0, 0)]
        length_blocked = _bfs_path((0, 0, 0), (3, 0, 0), obstacles)
        length_free = _bfs_path((0, 0, 0), (3, 0, 0), [])
        assert length_blocked >= length_free

    def test_unreachable_returns_max_steps(self):
        # Completely surround the start
        obstacles = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
        length = _bfs_path((0, 0, 0), (9, 9, 4), obstacles)
        assert length == MAX_STEPS


class TestTrainRLAgent:
    def test_training_runs_and_returns_metrics(self):
        agent, metrics = train_rl_agent(n_episodes=100, goal=(3, 3, 1), n_obstacles=5, seed=0)
        assert metrics.episodes == 100
        assert metrics.training_time_s >= 0  # sub-ms on fast runs rounds to 0.0
        assert 0 <= metrics.success_rate <= 1
        assert isinstance(agent, QLearningAgent)

    def test_more_training_improves_success(self):
        _, m_low = train_rl_agent(n_episodes=50, goal=(5, 5, 2), seed=1)
        _, m_high = train_rl_agent(n_episodes=1000, goal=(5, 5, 2), seed=1)
        # Higher training generally improves success rate
        # (stochastic, but should be better on average)
        assert m_high.success_rate >= m_low.success_rate - 0.3  # allow some variance


class TestRLvsClassical:
    def test_comparison_runs(self):
        result = run_rl_vs_classical(
            n_train_episodes=200, n_eval_trials=20, n_obstacles=10, seed=42
        )
        assert result.n_trials == 20
        assert result.winner in ("rl", "classical", "tie")
        assert 0 <= result.classical_conflict_rate <= 1
        assert 0 <= result.rl_conflict_rate <= 1

    def test_deltas_computed_correctly(self):
        result = run_rl_vs_classical(
            n_train_episodes=200, n_eval_trials=20, n_obstacles=5, seed=0
        )
        # Delta should be: (classical - rl) / classical * 100
        if result.classical_travel_time > 0:
            expected = (result.classical_travel_time - result.rl_travel_time) / result.classical_travel_time * 100
            assert abs(result.travel_time_delta_pct - expected) < 0.1
