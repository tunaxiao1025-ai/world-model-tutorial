# CARLA Dataset

[CARLA](http://carla.org/) is a simulator for autonomous driving research.

## Why CARLA?

- Photo-realistic 3D environments
- Multiple weather/lighting conditions
- Rich sensor suite (cameras, LiDAR, GPS, etc.)
- Perfect for world model research

## Dataset format

Typical output:
- RGB front camera (C(H,W,3))
- Segmentation mask
- Depth
- Control commands (steering, throttle, brake)
- Position/GPS

## Getting started

```python
import carla

# Connect to server
client = carla.Client('localhost', 2000)
world = client.get_world()

# Spawn vehicle
blueprint = world.get_blueprint_library().find('vehicle.tesla.model3')
actor = world.spawn_actor(blueprint, transform)

# Run episode
for frame in range(1000):
    world.tick()
    data = world.get_sensor()
```

## World model usage

- Compress camera → latent
- Predict next latent given control
- Plan paths in latent space

## Resources

- [CARLA Docs](https://carla.readthedocs.io/)
- [Leaderboard](https://carlaleaderboard.org/)
