# lerobot

## What it adds to LeRobot

LeRobot itself is unchanged. This template ships it as something you can operate from a browser:

| added | what it gives you |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| AI agent | hermes with the `robot_sft` skill preloaded: plan an SFT run, inspect a dataset, evaluate a checkpoint. Safe commands run on their own; risky ones ask first. |
| Remote teleop | A self-hosted LiveKit SFU drives a robot on a home Mac from the cloud. Both ends dial out, so NAT on either side is fine. |
| Faster training | The image carries LeRobot training-path fixes, so training runs faster than on a stock image. |

## Install

On the cluster where LeRobot is installed, open **配置管理 → 密钥** and create an **Opaque** Secret
in the **same namespace as the release**:

| field | value |
| ---------- | ----------------------------------------- |
| name | `lerobot-auth` |
| `username` | the login you want, e.g. `lerobot-admin` |
| `password` | a strong password from a password manager |

Then set **auth.existingSecret** to `lerobot-auth` under **参数配置** and deploy. Confirm GPU and
storage availability first.
