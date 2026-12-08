# TestRobotPPO

Reinforcement learning for my robot dog, in simulation. PPO from [ZygoCore](https://github.com/ValkaVales/ZygoCore) trains a residual policy on top of the hand-written gait generator of [RoboDog_Sim](https://github.com/ValkaVales/RoboDog_Sim), with a 3D view in [ZygoGL](https://github.com/ValkaVales/ZygoGL).

On screen at once: what the robot is doing on the terrain, and a bar for every term of the shaped reward — when a policy learns something stupid, it is almost always one reward term quietly dominating, and a bar shows that faster than a log.

## Video

[![PPO training of the robot dog](https://img.youtube.com/vi/YWU7nsmcQC0/hqdefault.jpg)](https://www.youtube.com/watch?v=YWU7nsmcQC0)

## Modes

- **TRAIN** — PPO runs on N robots at once, one thread each. The robot on screen is one of them, and it wobbles on purpose: the policy is sampling.
- **WATCH** — a separate environment driven by the deterministic policy, or by the bare gait with the residual switched off: the honest comparison, and what would run on hardware.

## Keys

| Key | Action |
|---|---|
| Space / S / Esc | pause, single step, exit |
| + / − | simulation steps per frame |
| E | TRAIN ↔ WATCH |
| B | in WATCH: the learned residual on / off |
| G | next gait |
| D / Shift+D | difficulty down / up (on the slope terrains, the incline) |
| R | restart the episode |
| N | in TRAIN: show the next robot |
| F | fast-forward 5 PPO updates without drawing |
| V / L | save / load the policy (`dog_policy.bin`) |
| C | follow camera on / off |
| W | terrain wireframe on / off |

`dog_policy.bin` in the repository is a saved policy; L loads it.

`src/cartpole_env.h` and `src/cartpole_rl_env.h` are the cart-pole environment the RL code was first tested on.

## Building

Visual Studio 2022 (toolset v143), C++20, x64. Clone the four repositories side by side:

```
git clone https://github.com/ValkaVales/ZygoCore.git
git clone https://github.com/ValkaVales/ZygoGL.git
git clone https://github.com/ValkaVales/RoboDog_Sim.git
git clone https://github.com/ValkaVales/TestRobotPPO.git
```

Open `TestRobotPPO.sln`, choose `Release|x64` (training is slow in Debug) and run. ZygoCore and ZygoGL are built from source as part of the solution; the robot's code is compiled straight from `..\RoboDog_Sim\src\robots`.

## License

Apache License, Version 2.0 — see `LICENSE`. Copyright 2026 Oleksii Kharkov.
