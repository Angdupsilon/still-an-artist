# Still an Artist

A simulated SO-100 arm that draws any picture you show it. Then its shoulder jams and the
drawing goes wrong. It moves for about a minute, practises in its dreams, and draws again.

The question behind it: can a robot relearn only its own body while everything else stays
the same?

Everything here is in simulation. The lines come from ordinary image processing; only the
movement is learned.

I built this to practice JEPA-style world models ([what that means here](#is-it-a-jepa)). It is one project from my
[robot learning notebook](https://github.com/Angdupsilon/robot-learning-notebook).

## Status

| Step | Passes if | Result |
| --- | --- | --- |
| 1. See | the reader finds the pen to about 1 cm from 4 × 4 patches | **Passed: 0.71 cm** |
| 2. Predict | the world model beats copying the current latent over 10 steps | **Passed: 1.13 cm off after 10 steps, copying 7.49 cm** |
| 3. Dream | the arm draws a picture it never trained on | **Passed: 4 pictures, ink 0.24 cm from the lines** (0.18 with the [sharper reader](#a-sharper-reader)) |
| 4. Jam | drawings recover after a minute of movement and new dreams, and more than without updating the world model | **Shoulder stuck: 4.14 → 0.96 cm, the control 2.79 (with the sharper reader: 3.87 → 0.87, the control 2.79). Better than the control at every jam, but only the mildest one (elbow at 1.68 rad) got all the way back to 0.47** |
| 5. Show | a video that says what is simulated and what is learned | **Two videos made, not posted** |

## How it works

- **Artist** (`artist.py`, rules only): traces the lines where a picture's colour changes suddenly,
  orders the strokes, and outputs dots 2.5 mm apart, each with the pen on or off. Shading gets no line.
- **Arm** (`sim.py`): the SO-100 in MuJoCo, one front camera set slightly to one side,
  10 commands per second. An action is a small change to the last joint command.
- **Random movement** (`babble.py`): the only source of data about the body.
- **Frozen ViT** (`encoder.py`): DINOv2-small. Its 256 patches are averaged down to 4 × 4.
- **Reader** (`reader.py`): a small network that turns those 16 patches into the pen's 3D
  position. The pen is the tip of the fixed jaw, which stays put when the gripper opens.
- **World model** (`world_model.py`): a small transformer (7.4 million weights) that takes the
  last two latents and actions and predicts the next latent. It never predicts pixels.
- **Actor and critic** (`actor.py`, `dream.py`): trained only inside the world model. The actor
  makes a small change to the last command of the five arm joints; the critic predicts the
  reward to come. They see latents, the reader's guess, the last action and the next three
  dots, never the measured joint angles.
- **Studio** (`studio.py`): where the arm really draws, on a flat sheet of air 32 cm in front of
  the robot. A simple rule closes the jaw to draw and opens it to lift.

![Four test pictures and the strokes the artist plans for them](results/artist.png)

### Is it a JEPA?

It is JEPA-style. A joint-embedding predictive architecture predicts the features of what comes next, not its pixels,
and the world model here does that: features of the last two frames, plus the actions, in; next features out.

The difference is the encoder. The original JEPAs learn theirs together with the predictor. This one uses Meta's DINOv2,
already trained and kept frozen, so only the predictor is trained here. [DINO-WM](https://arxiv.org/abs/2411.04983)
also predicts DINOv2 features, [V-JEPA 2-AC](https://arxiv.org/abs/2506.09985) also trains an action predictor on a
frozen encoder, and a [later paper](https://arxiv.org/abs/2512.24497) calls that family JEPA world models. Those plan
with their model; this one trains an actor inside it.

## Step 1: can it see its own hand?

The arm moved randomly for 400 episodes of 10 seconds. The last 60 episodes were held out
for testing. The camera image never contains the hand marker from the original model.

Average distance between the reader's guess and the true pen position:

| Training images | Linear, 4 × 4 | Reader, 4 × 4 | Reader, 8 × 8 |
| ---: | ---: | ---: | ---: |
| 300 | 2.38 cm | 2.27 cm | |
| 1,000 | 1.76 cm | 1.49 cm | |
| 3,000 | 1.36 cm | 1.08 cm | 1.01 cm |
| 10,000 | 1.15 cm | 0.83 cm | |
| 30,300 | 1.02 cm | **0.71 cm** | 0.64 cm |

Always guessing the average position is off by 14 cm. Reader numbers are averages of three
training runs, which differ by about 0.01 to 0.1 cm. Full numbers: `results/step1.json`.

- A few hundred images are not enough. It takes about 3,000 to reach 1 cm.
- 8 × 8 patches are 10% better for four times the tokens, so the project stays at 4 × 4.
- One guess in 20 is off by more than 1.6 cm. Close to the table (pen under 12 cm) it is one
  in 6, and with the gripper pointing straight down one in 5. Drawings should sit above 12 cm.
- At the elbow angles considered for the jam, the error is 0.67 cm (1.68 rad) and 0.80 cm
  (0.74 rad). Those frames come from a healthy arm passing through, not from a jammed one.
- The joint-angle prototype's reader was off by 0.4 cm and its arm by 0.6 cm. Expect the
  camera version to draw somewhat less accurately.

![Held-out frames: green ring is the true pen position, red cross is the guess](results/step1_overlay.jpg)

## Step 2: can it predict what a movement will do?

The world model sees two real frames, then dreams 10 steps (1 second) from the actions alone,
feeding each prediction back in. Two versions got the same data, size and training: one
predicts the change in the latent, the other the next latent itself. Both were trained with
plain mean squared error over the whole 10-step dream, on 3,300 random-movement episodes, and
tested on 1,080 dreams from the 60 held-out episodes.

![Error of each world model over 10 dreamed steps](results/step2.png)

| | Pen, 1 step | Pen, 10 steps | Latent, 1 step | Latent, 10 steps |
| --- | ---: | ---: | ---: | ---: |
| **Predicts the change** | **0.57 cm** | **1.13 cm** | **0.146** | **0.240** |
| Predicts the next latent | 1.10 cm | 1.42 cm | 0.198 | 0.253 |
| Copies the current latent | 1.05 cm | 7.49 cm | 0.197 | 0.890 |
| Guesses the average | 17.46 cm | 17.14 cm | 0.980 | 0.979 |
| Change version, shuffled actions | 1.45 cm | 10.59 cm | 0.185 | 1.044 |
| Reader on the real frames | 0.50 cm | 0.48 cm | | |

- **The change version passes**: it beats copying and the average guess at all 10 steps. It also
  does on the 262 slow dreams (under 0.4 cm per step, closer to drawing speed), where copying
  is much harder to beat: 0.95 cm against 2.67 cm after 10 steps.
- **The next-latent version does not beat copying one step ahead**, or for the first three
  steps of slow dreams. After that it wins too. The project continues with the change version.
- Shuffling the actions ruins the prediction, so the model does use them.
- Dreams drift: the pen error doubles between step 1 and step 10. That is not the drawing error,
  since the real arm sees a fresh frame at every step. Step 3 will show whether it is good enough.
- Each version was trained once, so small differences between them may be luck.
- Training on whole dreams matters. In a trial on 300 episodes, the 10-step latent error on
  validation episodes was about 0.62 when training on one step and 0.37 when training on ten.

Step 2 uses a reader refitted on the larger set (108,300 images). It is off by 0.50 cm on the
same kind of held-out frames, down from 0.71 cm. Full numbers: `results/step2.json`.

**Render everything on one kind of machine.** The same poses rendered on a Mac and on a Spark
differ in about 1% of pixels, but that moves the latents by 0.11 of their variance, half as much
as a real step of movement. A reader trained on Spark frames went from 0.71 to 0.85 cm on Mac
frames. All training and test frames here were rendered on the Sparks.

## Step 3: can it learn to draw by dreaming?

The actor practised only in 10-step dreams. Each starts from a real moment of random movement
and follows a random line. The reward is minus the distance to the next dot, minus penalties for
sudden moves and for nearing the edge of the poses it has practised. It saw no pictures, and
the simulator was used only to check progress on three practice shapes (a square with a
circle, a star and a spiral). Those shapes were used to choose settings.

Then three actors, trained from different random starts, drew four pictures none of them had
trained on, from camera frames alone:

![Four pictures and how each of the three actors drew them](results/step3.png)

| Average over the four pictures | Pen from its dot | Ink from the nearest line | Picture from the nearest ink |
| --- | ---: | ---: | ---: |
| Actor 1 | 0.46 cm | 0.25 cm | 0.23 cm |
| Actor 2 | 0.47 cm | 0.24 cm | 0.23 cm |
| Actor 3 | 0.47 cm | 0.24 cm | 0.23 cm |
| Controller told the joint angles and pen position | 0.03 cm | 0.03 cm | 0.02 cm |

"Pen from its dot" is in 3D and at the moment the pen was due there. The other two are measured
on the sheet and ignore timing. Before training, on the practice shapes, the pen was 8 to 10 cm
from its dot.

- **What limits it is seeing, not moving.** While drawing, the reader is 0.42 cm off, almost as
  much as the pen. The arm puts the pen where it believes the dot is.
- **Expectation steadies the lines.** Frame-to-frame jitter in the reader was being drawn as
  wobble. The robot now moves the world model's expected frame halfway to the one it sees. On
  held-out random movement that cuts the reader's error from 0.48 to 0.42 cm and halves its
  jumps. The amount was chosen there, not on drawings.
- **It needed a reason to stay in familiar poses.** Without the last penalty the wrist slowly
  rolled to its limit, where the reader is worse (0.71 cm near the sheet, against about 0.42).
  With both fixes, the pen on the practice shapes went from about 0.6 to 0.45 cm.
- Lines are still visibly wobbly, small details such as the fish's eye suffer most, and stray
  specks appear where the jaw closes a little early or late.
- All four pictures are clean and simple. [Real emoji and logos](#real-emoji-and-logos) came later.

Full numbers, including the trial runs: `results/step3.json`.

## Step 4: can it relearn only its own body?

One joint is locked at one angle and its motor goes limp. Commands to it still count as sent, but
do nothing, and nothing tells the robot. Then:

1. The arm moves randomly for 64 seconds, picking its goals as if it were healthy.
2. The world model is updated on those 640 commands. Only the 2,688 weights that read actions
   change, out of 7.4 million.
3. The actor and critic carry on dreaming for 600 steps, starting from moments of that minute.

The artist, the ViT and the reader never change. The control does the same dreaming from the same
minute, but with the old world model. Each of the three actors from Step 3 got its own minute.

### The shoulder, stuck at -1.4 rad

![Before the jam, jammed, relearned and the control, first actor](results/step4_shoulder.png)

| Four test pictures (each actor, then the mean) | Pen from its dot | Ink from the nearest line |
| --- | ---: | ---: |
| Before the jam | 0.46, 0.47, 0.47 → **0.47 cm** | 0.24 cm |
| Jammed | 4.52, 4.85, 3.05 → **4.14 cm** | 1.30 cm |
| World model updated, no new dreams | 4.48, 4.83, 2.98 → **4.10 cm** | 1.29 cm |
| **Updated, then dreamed** | 1.06, 0.87, 0.95 → **0.96 cm** | 0.38 cm |
| Control: dreamed with the old model | 3.08, 3.32, 1.97 → **2.79 cm** | 0.99 cm |
| Controller told everything, jam included | under 0.04 cm | under 0.04 cm |

- **Relearning undoes 87% of the damage, the control 37%.** The updated model beat the control on all
  12 drawings.
- **It is still twice as far off as before the jam.** Most of what is left is depth: the pen sits about
  0.65 cm too far from the robot, which hardly shows from the front. The reader is also worse in these
  poses (0.66 cm off, against 0.42 cm).
- **The minute itself seems to matter,** though three repeats can't prove it. The world model's error after 10 dreamed steps fell from 6.1 to
  1.9 cm with the second minute, which spent the most time near the sheet (117 of 640 moments), and
  only to about 3.4 cm with the other two (15 and 10). The second repeat also drew best.
- Nothing was tuned for the shoulder. It ran once, with the settings chosen for the elbow (below).

### The elbow

Average distance of the pen from its dot, over the four test pictures (each actor, then the mean):

| | Elbow stuck at 1.68 rad | Elbow stuck at 0.74 rad |
| --- | ---: | ---: |
| Before the jam | 0.46, 0.47, 0.47 → **0.47 cm** | the same |
| Jammed | 0.50, 0.54, 0.54 → **0.53 cm** | 1.19, 1.11, 1.04 → **1.11 cm** |
| World model updated, no new dreams | 0.47, 0.49, 0.49 → **0.48 cm** | 1.19, 1.06, 0.99 → **1.08 cm** |
| **Updated, then dreamed** | 0.43, 0.44, 0.43 → **0.43 cm** | 0.58, 0.71, 0.64 → **0.64 cm** |
| Control: dreamed with the old model | 0.62, 0.79, 0.54 → **0.65 cm** | 1.16, 0.88, 0.94 → **0.99 cm** |
| Controller told everything, jam included | under 0.03 cm | under 0.03 cm |

![Drawings with the elbow stuck at 0.74 rad, first actor](results/step4_074.png)

- **Updating the body model is what makes the dreams useful.** The updated model beat the control
  on all 12 drawings (3 repeats, 4 pictures) at both angles. By the end of its dreams the control
  thinks it is within 0.2 cm of the dot, while at 0.74 rad the real arm is 1 cm off.
- **It takes both parts.** Updating the world model without new dreams changes little.
- **1.68 rad is hardly a jam for this arm.** The actors already draw with the elbow between about
  1.4 and 1.8 rad, so locking it there costs them 0.06 cm. The prototype lost far more at the same
  angle (0.6 to 2.7 cm).
- **At 0.74 rad it does not get all the way back.** It recovers 72% of what the jam cost. What is
  left looks like seeing again: in these poses the reader is 0.63 cm off, against 0.42 cm before
  the jam, and it is not allowed to change.
- **The jam does not ruin the drawings.** Even at 0.74 rad they are lopsided but recognisable, as
  the arm sees its mistakes in every frame and keeps correcting them. The prototype was 6.4 cm off
  at this angle.

How much a jam hurts, before any relearning, on the three practice shapes (healthy: 0.44 cm):

| Elbow stuck at (rad) | 0.5 | 0.74 | 0.9 | 1.1 | 1.3 | 1.5 | 1.68 | 1.9 | 2.1 | 2.3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pen from its dot (cm) | 1.29 | 1.12 | 1.06 | 0.96 | 0.85 | 0.77 | 0.47 | 0.51 | 0.86 | 1.45 |
| Controller told everything (cm) | 0.46 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.02 | 0.21 |

At 0.5 and 2.3 rad even that controller cannot reach every dot, so those two jams cannot be fully
recovered from.

**How the settings were chosen.** All at two other angles, 1.5 and 0.9 rad, on the practice shapes
and one minute each. The three jams above were then run once.

- Updating every weight of the world model memorises the minute. The pen error after 10 dreamed
  steps fell from 5.3 to 3.2 cm, against 1.4 cm when only the action weights change (1.5 rad).
  For comparison, the healthy arm in Step 2 was at 1.1 cm.
- A stronger penalty for extreme poses did not help, and nor did starting half of the dreams from
  healthy movement (tried briefly, at 0.9 rad only).

Full numbers: `results/step4.json`. The same figure for 1.68 rad: `results/step4_168.png`.

### Would another joint break it more?

No elbow jam ruins a drawing, so each of the other joints was locked too, with no relearning. The
figure shows each joint at its worst angle where a controller told everything can still draw all
four pictures (within 0.04 cm). Grey is what was wanted, blue is what the first actor drew.

![Drawings with each joint locked, over the intended lines](results/step4_joints.png)

| Four test pictures, mean of three actors | Pen from its dot |
| --- | ---: |
| Not jammed | 0.47 cm |
| Wrist roll stuck at -1.2 rad | 0.58 cm |
| Wrist bend stuck at 1.4 rad | 1.00 cm |
| Elbow stuck at 0.74 rad | 1.11 cm |
| **Shoulder stuck at -1.4 rad** | **4.14 cm** (4.52, 4.85, 3.05) |

- **The shoulder is the one that visibly breaks the drawing.** At -1.4 rad the pictures are squashed,
  sit about 3 cm too low and lean out of the drawing plane. You can still tell what they are.
- **It has to be stuck far from where it draws.** The actors draw with the shoulder between about
  -2.1 and -1.8 rad. Stuck in that range it costs much less.
- **It leaves something to relearn from.** Random movement keeps the hand in the workspace 80% of the
  time (38% with the elbow at 0.74 rad), though only 8% of it is near the sheet.
- **The base is not an option.** With it locked the hand can't move sideways, and even the controller
  told everything misses by 3 to 10 cm.

By angle, on the practice shapes (healthy: 0.44 cm):

| Shoulder stuck at (rad) | -2.2 | -2.1 | -2.0 | -1.9 | -1.8 | -1.7 | -1.6 | -1.5 | -1.4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pen from its dot (cm) | 1.70 | 1.00 | 0.98 | 1.14 | 1.39 | 1.89 | 2.54 | 3.29 | 4.04 |
| Controller told everything (cm) | 0.14 | 0.02 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.02 |

| Wrist bend stuck at (rad) | -0.5 | -0.3 | 0.0 | 0.3 | 0.6 | 0.9 | 1.2 | 1.4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pen from its dot (cm) | 0.95 | 0.89 | 0.82 | 0.67 | 0.59 | 0.53 | 0.58 | 0.95 |
| Controller told everything (cm) | 0.09 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.02 |

| Wrist roll stuck at (rad) | -1.2 | -0.6 | 0.6 | 1.2 |
| --- | ---: | ---: | ---: | ---: |
| Pen from its dot (cm) | 0.59 | 0.42 | 0.41 | 0.50 |
| Controller told everything (cm) | 0.02 | 0.02 | 0.02 | 0.02 |

## A sharper reader

The lines were wobbly because the robot misjudged where its pen was. While drawing, the pen strayed
in the opposite direction to the reader's error, a tenth of a second later (correlation about -0.9).
A controller told the pen's true position draws the same pictures to within 0.03 cm.

Only 9% of the reader's training images had the pen on the drawing sheet. So the arm moved randomly for
another 3,000 episodes, always heading for poses with the pen near the sheet, and the reader was trained
again. Average error on the sheet, on 60 more episodes that were used for nothing else:

| Reader | Error on the sheet |
| --- | ---: |
| First version (108,300 images) | 0.46 cm |
| Same images, twice as wide, 2.5 times the training | 0.41 cm |
| Same, plus 78,000 images from movement near the sheet | 0.32 cm |
| **Same, trained 3.3 times longer still** | **0.29 cm** |

Then Step 3 and the shoulder jam were run again with this reader, and nothing else was changed: the same
world model, settings and recorded minutes. Mean of three actors and four pictures:

| | Pen from its dot | Ink from the nearest line | Wobble |
| --- | ---: | ---: | ---: |
| Healthy, first reader | 0.47 cm | 0.24 cm | 0.14 cm |
| **Healthy, sharper reader** | **0.37 cm** | **0.18 cm** | **0.12 cm** |
| Shoulder stuck and relearned, first reader | 0.96 cm | 0.38 cm | 0.19 cm |
| **Shoulder stuck and relearned, sharper reader** | 1.16, 0.67, 0.77 → **0.87 cm** | **0.33 cm** | **0.17 cm** |
| Its control, first reader | 2.79 cm | 0.99 cm | 0.17 cm |
| Its control, sharper reader | 3.49, 2.88, 2.00 → 2.79 cm | 1.01 cm | 0.16 cm |

![Healthy drawings with each reader, first actor](results/sharper.png)

- **The lines are closer to where they should be, but still not smooth.** The pen's error fell by 21%, the
  wobble (what is left after removing the average error over 4 cm of line) by 16%.
- **Relearning still works, and still beats the control on all 12 drawings.** It undoes 86% of the damage,
  the control 31%.
- **One of the three relearned actors did not improve** (1.06 → 1.16 cm). In places its pen sits more than
  3 cm too far from the robot. The reader sees it there, within about 0.5 cm, but the actor does not bring
  it back. Its minute had only 15 of 640 moments near the sheet. The second minute had 117 and drew best
  again, but the third had 10 and did nearly as well.
- The elbow jams were not run again, so the Step 4 elbow numbers are with the first reader.

### How much of the wobble is the robot's eyesight?

The ViT turns each frame into features, and the reader finds the pen in them. The same trained actors were
run again, told where the pen really is instead (`draw.py --told`). They still saw everything else through the camera.

| Mean of three actors, four pictures | Pen from its dot | Wobble |
| --- | ---: | ---: |
| Healthy, reading its pen from the camera | 0.37 cm | 0.12 cm |
| Healthy, told | 0.12 cm | 0.04 cm |
| Shoulder stuck and relearned, reading | 0.87 cm | 0.17 cm |
| Shoulder stuck and relearned, told | 0.69 cm | 0.08 cm |

- **Most of the healthy wobble (69%) and half of the stuck arm's (52%) comes from finding the pen by eye.**
- **After the jam, most of the distance is something else:** 0.69 of the 0.87 cm stays, so it comes from the relearning.
- This does not say a ViT is the wrong eye. No other kind of network was tried. Numbers: `results/told.json`.

`scripts/step2.sh` now trains the sharper reader. Full numbers: `results/sharper.json`. The shoulder
drawings: `results/sharper_shoulder.png`.

### Real emoji and logos

Six pictures picked before seeing any results: Apple's robot, cat, rocket and pizza emoji, and the Chrome and
Spotify app icons. Same actors, stuck shoulder and relearning as above, nothing trained or tuned for them.

| Six real pictures, mean of three actors | Pen from its dot | Ink from the nearest line |
| --- | ---: | ---: |
| Healthy | 0.37 cm | 0.16 cm |
| Shoulder stuck | 3.75 cm | 0.70 cm |
| Updated, then dreamed | 1.40, 0.68, 0.78 → 0.95 cm | 0.25 cm |

- **The accuracy carries over**, and all six can still be recognised with the shoulder stuck.
- **Shading got in the way.** The artist traced every change of shade, so a glossy emoji got lines nobody
  would draw, such as the shine on the cat's forehead. That is fixed below.
- **Small details turn to scribble.** The robot's teeth and the rocket's flame are about as small as the pen's
  error. Ink from the nearest line looks better on these busy pictures because there is always a line nearby.
- **Photos don't work.** One was tried, a parrot. The arm followed the lines as well as ever (0.77 cm off), but the
  lines are patches of colour, and nobody would recognise the bird.

**Outlines only.** The artist now keeps a line only where the colour changes suddenly. It was tuned on these six
and a frog, then tried on 16 other emoji. The heart went from 13 strokes to 1, and the skull and panda got their
eyes back. The stuck, relearned arm drew the same six again, and nine more:

| Stuck shoulder, relearned, mean of three actors | Pen from its dot | Time to draw |
| --- | ---: | ---: |
| Same six, every shade traced | 0.95 cm | 129 s |
| Same six, outlines only | 0.92 cm | 89 s |
| Nine more emoji, outlines only | 0.96 cm | 78 s |

The arm is no more accurate, but the drawings are much easier to recognise. Pictures with many small parts, such as a
party popper or a Christmas tree, are still messy. The parrot photo gets cleaner lines, but still no
bird. The drawings in Steps 3 and 4 were made before this change. It
leaves the lines of 2026, 2027 and the heart as they were, and moves those of the other three by at most 1.4 mm.

The pictures are not ours, so neither they nor the drawings are in the repo. Numbers:
`results/real_pictures.json` (before) and `results/outlines.json` (after).

## Step 5: the videos

`scripts/film.py` poses the arm at the joint angles recorded while it drew, so nothing is acted out: the ink
is where the pen really was, and the small picture is what the robot saw. Both videos show the third of
the three repeats, the middle one by how well it recovered.

- **The stuck shoulder** (43 s): healthy, jammed, the minute of movement, dreams, and the drawing after them,
  next to the control. The dreams are real ones on the same lines: across 400 of them, the imagined pen
  ends 1.4 cm from the line before the practice and 0.3 cm after it.
- **2026 to 2027** (42 s): told as a short story. A healthy arm draws a heart, the stuck arm draws 2026,
  relearns, and draws 2027. The words are a story; every movement and dream shown was recorded. Neither number was used for
  training. In the repeat shown, 2026 is 2.9 cm off and 2027 is 0.8 cm off. Over all three they are 3.7 and
  0.9 cm.

Facts and numbers for the post are in `videos/facts.md`. The videos themselves are not in git.

### Drawing people's replies

```bash
./reply picture.png          # or an emoji: ./reply 🐸
./reply picture.png --plan   # only the lines it would draw, without the Spark
```

The stuck arm draws the picture on a Spark, and about a minute later there is a 15-second clip in `videos/replies/`.
It uses the same relearned actor as the videos. Nothing is posted. It needs a Mac, ffmpeg, the trained models on the
Spark, and a file called `.spark` that holds the Spark's name and your folder on it.

## Run it

```bash
uv venv -p 3.12 && uv pip install -e . pytest
.venv/bin/python -m pytest

# What the artist would draw
.venv/bin/python scripts/draw_preview.py examples/*.png

# Step 1, small enough for a laptop
.venv/bin/python scripts/collect.py --out data/smoke --episodes 40 --steps 50
.venv/bin/python scripts/train_reader.py --data data/smoke --out runs/smoke --sizes 0 --seeds 1

# Step 2 in full: collect 3,000 more episodes, refit the reader, train both world models.
# Needs data/healthy (the full Step 1 collection) and an NVIDIA GPU.
PYTHON=.venv/bin/python scripts/step2.sh

# Step 3 in full: three actors, then the four test pictures.
PYTHON=.venv/bin/python scripts/step3.sh

# Step 4 in full: every jam with its control, then the map of joints and angles.
PYTHON=.venv/bin/python SCAN=1 scripts/step4.sh Elbow:1.68 Elbow:0.74 Pitch:-1.4

# Step 5: draw the years and record the dreams, then make the videos (needs ffmpeg and a Mac's fonts).
PYTHON=.venv/bin/python scripts/step5.sh
.venv/bin/python scripts/film.py story runs runs/film --out videos/stuck_shoulder.mp4
.venv/bin/python scripts/film.py years runs runs/film --out videos/new_year_2027.mp4
```

The full Step 1 collection used `--episodes 400 --steps 100` and took about 6 minutes on a DGX Spark. Set
`MUJOCO_GL=egl` there. `scripts/sync.sh <host>` copies the code over. The training
scripts cap their GPU memory and quit if the machine runs low, because the Sparks are shared.
On our Sparks, `. scripts/spark_env.sh` first: it keeps everything a run writes in the folder that holds `code/`.
`scripts/patiently.sh` starts them again once there is room, and they continue where they
stopped.

## Credits

The SO-100 model in `assets/so100` is derived from The Robot Studio's SO-ARM100 and was copied
from ETH Zurich's Robot Learning homework 4. Its Apache 2.0 licence is in that folder.
