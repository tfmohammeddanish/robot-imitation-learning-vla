# Robot imitation learning — language-conditioned tabletop control

A self-contained, AI-assisted **simulation-only portfolio demonstration** of behavioral cloning (supervised imitation learning) on language-conditioned pick-and-place tasks. It learns discrete manipulation commands from scripted expert demonstrations and evaluates the learned policy in closed-loop simulation.

This is a new, standalone portfolio prototype, not an industrial robot implementation, and contains no employer code, private datasets or trained VLA weights. The model is a small NumPy MLP with deterministic image-feature extraction and four fixed language instructions. It is **not OpenVLA, SmolVLA, a pretrained foundation model, a GPU training run, or a full LeRobot integration**.

![Example learned policy rollout](results/rollout.gif)

## Architecture

```mermaid
flowchart LR
    A[Seeded tabletop simulator] --> B[Scripted expert]
    A --> C[RGB camera + task instruction + gripper state + embodiment token]
    B --> D[Expert action labels]
    C --> E[Deterministic visual and language feature extraction]
    E --> F[Demonstration dataset]
    D --> F
    F --> G[Behavior cloning: two-layer MLP]
    G --> H[Policy checkpoint]
    H --> I[Closed-loop evaluation on held-out episodes]
    A --> I
    I --> J[Success metrics + rollout GIF + training plot]
```

## Tasks and observation/action space

- **Four instructions:** move the red or blue object to the green or yellow target.
- **Two simulated embodiments:** identical tabletop dynamics but different local movement-axis conventions, selected by an embodiment token. Both are present in training and evaluation. This tests conditioning across known command conventions, not zero-shot transfer to a new robot.
- **Observation:** 60×60 RGB semantic-marker camera, fixed instruction, gripper holding state, and embodiment index.
- **Features:** 14 float values extracted from observation. Color-specific marker localization, relative object/goal displacement, active motion displacement, grasp state, instruction one-hot and embodiment one-hot.
- **Actions:** four local planar movements, close gripper, open gripper.
- **Expert:** horizontal-first deterministic path to the instructed object, then to instructed target, grasping and releasing at the appropriate cell.
- **Policy:** 14 → 64 ReLU → 6 logits. Adam optimization and cross-entropy, no reinforcement learning.
- **Evaluation:** an episode succeeds only when the requested block is released at the requested destination within 50 actions.

## Reproduce

Python 3.10+ and a CPU are sufficient.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m robot_learning.run --out results
```

The command generates train and validation NPZ datasets, trains the policy, saves the checkpoint and writes held-out rollout results. The default experiment uses 800 training episodes, 160 validation episodes and 240 closed-loop test episodes; each split has a distinct random seed. The samples within an episode stay within the same split. Training and validation NPZ files are generated locally and excluded from Git by default.

## Measured results

The included results are from an executed CPU run of the supplied code, not projected scores.

| Metric | Value |
|---|---:|
| Training demonstrations | 800 episodes / 12,385 state-action pairs |
| Validation demonstrations | 160 episodes / 2,345 state-action pairs |
| Held-out validation action accuracy | 100% |
| Closed-loop test success | 240/240 (100%) |
| Embodiment 0 / 1 | 120/120 each |
| Mean successful rollout length | 15.52 actions |

![Training and validation action accuracy](results/training_curve.png)

See [metrics.json](results/metrics.json), [test_rollouts.json](results/test_rollouts.json), and [training_history.json](results/training_history.json) for raw results. Perfect accuracy in this simple task is **not** evidence of real-world manipulation performance: visual markers are clean, the path strategy and feature extractor are intentionally structured, there are no obstacles or physics, and the test distributions share the same task rules as training.

## Dataset schema

The generated NPZ contains `features` (N×14 float32), `actions` (N int64), and `episode_id`, `embodiment`, `task` metadata arrays. This compact format is useful for reviewing the behavior-cloning experiment. It is **not** a LeRobot-format dataset. A future integration would store camera frames, timestamps and robot proprioception in a compatible dataset schema and replace the action adapter with a robot-specific safety-validated controller.

## Repository layout

```text
robot_learning/env.py       # simulator, camera and scripted expert
robot_learning/policy.py    # learned behavior-cloning policy and checkpoint IO
robot_learning/run.py       # data collection, training, evaluation
tests/                     # unit tests
results/                   # measured metrics, checkpoint, example GIF, plots
```

## Relation to industrial grippers and VLA policies

The simulator separates local command conventions from world movement. In a real deployment, the action abstraction could be mapped to a robot controller and gripper interface with appropriate interlocks and calibration. This repository does not send any commands to real equipment.

For a real Robotiq Hand-E interface, see [MohabAnwar921/robotiq-grippers-python-interface](https://github.com/MohabAnwar921/robotiq-grippers-python-interface) (MIT-licensed upstream project). No upstream source is copied or executed here. It is a reference for a possible future hardware adapter, not a component of the tested demonstration.

Potential extensions: actual LeRobot dataset export, PyTorch model training, Isaac Sim / MuJoCo benchmarking, learned visual encoders, OpenVLA or SmolVLA integration, and evaluation on genuinely unseen embodiments. These are future work, not claimed implementations.
