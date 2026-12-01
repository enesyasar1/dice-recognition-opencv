# Dice Reader

Reads the values of two dice thrown in front of a webcam and shows the result on the screen. Built with Python and OpenCV for an image processing course.

<!-- Add a screenshot or demo gif here -->

## How it works

1. The webcam captures video.
2. Each frame is processed with OpenCV to find the dice.
3. The dots on each die are counted.
4. The two values (and their sum) are drawn on the video window.

## Setup

```bash
pip install -r requirements.txt
python main.py
```

Press `q` to quit.

## Files

- `main.py` — the program
- `requirements.txt` — Python packages
- `images/` — screenshots and test photos

## Status

In development. Update this section as you test with real dice.
