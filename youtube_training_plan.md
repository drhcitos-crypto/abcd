# YouTube Training Plan

These YouTube full-game videos are useful as raw data, but they are not enough by themselves to train foul judgment correctly.

## What We Can Use Them For

1. Mine more player-contact sequences from real broadcasts.
2. Add more no-foul negative examples from legal defense and normal body contact.
3. Build a better travel dataset only after labeling possession, dribble, gather, and footwork.

## Recommended Pipeline

1. Download official FIBA full games with `download_youtube_dataset.py`.
2. Auto-scan each game with the current detector to propose candidate contact windows.
3. Use `annotate.py` to confirm or reject each candidate and label foul type.
4. Save accepted clips into `labels/`.
5. Retrain the sequence classifier in `train_classifier.py`.
6. Keep travel disabled in inference until a dedicated travel dataset exists.

## Why Travel Is Disabled By Default

The current project has enough signal for contact events, but not enough reliable supervision for:

- ball possession
- gather step timing
- dribble release / re-contact timing
- left/right foot sequence

Without those labels, travel detection overfires badly and hurts the whole model.
