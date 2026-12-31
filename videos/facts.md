# Facts for writing the post

Not a draft. Everything here is measured in this repo or linked.

## Links
- Code: https://github.com/Angdupsilon/still-an-artist
- Notebook: https://github.com/Angdupsilon/robot-learning-notebook

## What happens
- A simulated SO-100 arm draws a picture it is shown. Its shoulder is then locked at -1.4 rad.
- It moves at random for 64 seconds. Only the part of the world model that reads its own actions is updated:
  2,688 of 7.4 million weights.
- It practices inside the world model, without moving the arm, then draws again with the shoulder still stuck.

## How far the pen is from where it should be (3 runs × 4 pictures)
| Healthy | Shoulder stuck | After dreaming | Same dreaming, old body model |
| ---: | ---: | ---: | ---: |
| 0.4 cm | 3.9 cm | 0.9 cm | 2.8 cm |

The videos show the middle run, not the best one. In the New Year video, 2026 is 2.9 cm off and 2027 is 0.8 cm off.
Fifteen real emoji and logos after dreaming, outlines only: 0.9 cm.

## JEPA
- **Fair to say:** "a small JEPA-style world model, built for practice". It takes the features of what the
  camera sees, plus an action, and predicts the next features. It never predicts pixels.
- **The difference to own up to:** the original JEPAs learn their encoder too. Here the encoder is Meta's DINOv2,
  already trained and kept frozen, and only the predictor is mine.
- **That is a known recipe:** V-JEPA 2-AC trains an action predictor on a frozen encoder
  (https://arxiv.org/abs/2506.09985), and DINO-WM predicts DINOv2 features (https://arxiv.org/abs/2411.04983).
  A later paper calls this family JEPA world models (https://arxiv.org/abs/2512.24497).

## Why the lines wobble
- **Mostly because it has to find its own pen by eye.** Its guess is about 0.3 cm off when healthy and 0.4 cm
  when stuck, and changes from frame to frame, so it keeps correcting mistakes it didn't make.
- **Tested:** the same trained arm, told exactly where its pen is, wobbles 69% less when healthy and 52% less
  with the stuck shoulder.
- **The ViT is the eye, not the part that predicts the next state.** The ViT (DINOv2) turns each camera frame into
  features. A small network reads the pen's position from them. A separate transformer predicts the next features.
- **Not shown:** that a ViT is worse at this than another kind of network. One low-resolution camera is part of it.
- **It does not explain everything.** After the jam, most of the remaining 0.9 cm is still there (0.7 cm) when the
  arm is told where its pen is. That part comes from the relearning.

## Say these
- It is a simulation.
- The lines come from ordinary image processing. Only the movement is learned.
- It is not the first of its kind: Full-Body Visual Self-Modeling (2021), and Reward-Free Continual Adaptation for
  Resilient Space Robots (2026, https://arxiv.org/abs/2608.23452).

## What to ask people for
Emoji and simple logos. Best with a few big shapes: animals, faces, a car. Busy ones (party popper, Christmas tree)
are messy, and a photo of a parrot came out as an unrecognizable scribble.
