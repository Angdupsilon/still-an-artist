# Post drafts (nothing has been posted)

## 1. The standard video: `stuck_shoulder.mp4` (43 s)

> Show my robot a picture and it draws it. Then I jammed its shoulder.
>
> It moved around for a minute, updated its model of its own body, practiced in its dreams, and drew it again.
>
> Reply with a picture and my broken robot will draw it. (All in simulation.)

First reply:

> How it works: it sees through one camera and a frozen DINOv2. A small world model predicts what each move will do. After the jam, only the part that reads its own actions is updated (2,688 of 7.4M weights). Then it practices inside that model, without moving the arm.

Second reply:

> How far the pen was from where it should be, on average (3 runs, 4 pictures):
> healthy 0.4 cm
> shoulder stuck 3.9 cm
> after dreaming 0.9 cm
> same dreaming, old body model 2.8 cm
>
> The video shows the middle run, not the best one.

Third reply:

> What it isn't: a real robot. The lines come from ordinary image processing, and only the movement is learned. Others got to these ideas first: Full-Body Visual Self-Modeling (2021) and Reward-Free Continual Adaptation for Resilient Space Robots (2026).

## 2. New Year: `new_year_2027.mp4` (28 s)

> 2026 was a bit wobbly: my robot's shoulder got stuck.
>
> So it moved around for a minute, practiced in its dreams, and drew 2027.
>
> The shoulder is still stuck. It adapted. Happy New Year! (Simulation)
