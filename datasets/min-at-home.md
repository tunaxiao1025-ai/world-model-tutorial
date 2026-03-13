# MinAtar Dataset

[MinAtar](https://github.com/kenjiabove/MinAtar) is a simplified version of Atari games, designed for efficient research.

## Why MinAtar?

- 10x smaller than full Atari (10x10 or 10x10x4)
- Fast to train on
- Still has interesting dynamics
- Perfect for world model benchmarks

## Available games

- Breakout
- Space Invaders
- Seaquest
- Freeway
- Asterix

## Format

- State: (height, width, channels) e.g., (10, 10, 4)
- Actions: discrete (typically 4-6 actions)
- Rewards: float

## Example

```python
import minatar

env = minatar.Environment('breakout')
state, reward, done = env.act(env.random_action())
# state shape: (10, 10, 4)
```

## World model usage

MinAtar is perfect for learning world models:
- Small state space → can use full observation
- Fast dynamics → many rollouts
- Interesting behaviors to learn

## Resources

- [GitHub](https://github.com/kenjiabove/MinAtar)
- Paper: "MinAtar: A Simplified Environment for Researchers"
