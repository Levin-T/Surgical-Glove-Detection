# Detector miss analysis (zero-shot, every labeled hand that was evaluated)
bare: 30534 labels, found 99.91%, missed 29
gloved: 36126 labels, found 94.91%, missed 1839

## Why gloved hands are missed (1839)
- right side, conf below 0.3: 1596 (86.8% of misses, 4.42 points of the gloved rate)
- wrong side (other class >=0.3): 203 (11.0% of misses, 0.56 points of the gloved rate)
- wrong side, conf below 0.3: 19 (1.0% of misses, 0.05 points of the gloved rate)
- box too small/shifted (IoU 0.1-0.3): 11 (0.6% of misses, 0.03 points of the gloved rate)
- no box at all (conf>=0.001): 10 (0.5% of misses, 0.03 points of the gloved rate)

confidence of the best same-side box that overlaps the label (when it exists):
  0.2-0.3: 783
  0.1-0.2: 432
  0.05-0.1: 208
  0.01-0.05: 182
  0-0.01: 129

recoverable by lowering the threshold (same-side box with IoU>=0.3 exists):
  conf>=0.2: +2.17 points gloved (783 hands)
  conf>=0.1: +3.36 points gloved (1215 hands)
  conf>=0.05: +3.94 points gloved (1423 hands)
  conf>=0.02: +4.26 points gloved (1538 hands)
  conf>=0.01: +4.44 points gloved (1605 hands)
  wrong-side box >=0.3 present: 203 hands (+0.56 points if left/right were ignored)

## Gloved miss rate by gesture
- instrument: n=6240, miss 6.7%
- open: n=7071, miss 5.7%
- operation: n=3612, miss 7.6%
- pinch: n=6589, miss 3.4%
- tap: n=7367, miss 5.0%
- turn: n=5247, miss 2.9%

## Gloved miss rate by subject
- subjA: n=9841, miss 7.3%  (bare: 0.04%)
- subjB: n=12880, miss 2.9%  (bare: 0.00%)
- subjC: n=13405, miss 5.6%  (bare: 0.31%)

## Gloved miss rate by subject x gesture
- subjA instrument: n=3785, miss 9.6%
- subjA open: n=2254, miss 5.8%
- subjA pinch: n=1509, miss 6.0%
- subjA tap: n=2293, miss 5.7%
- subjB instrument: n=2455, miss 2.2%
- subjB open: n=2589, miss 1.6%
- subjB pinch: n=2664, miss 2.6%
- subjB tap: n=2583, miss 4.9%
- subjB turn: n=2589, miss 3.2%
- subjC open: n=2228, miss 10.4%
- subjC operation: n=3612, miss 7.6%
- subjC pinch: n=2416, miss 2.6%
- subjC tap: n=2491, miss 4.4%
- subjC turn: n=2658, miss 2.6%

## Gloved miss rate by camera / side
- cam0: n=11471, miss 5.4% (bare 0.02%)
- cam1: n=11885, miss 3.6% (bare 0.00%)
- cam2: n=12770, miss 6.2% (bare 0.25%)
- right hand: miss 4.2%
- left hand: miss 6.0%

## Hand size (shorter side of keypoint box, px)
- gloved found: median 81, p10 43, p90 133
- gloved missed: median 65, p10 39, p90 102
- bare all: median 83, p10 44, p90 150
  gloved, size 0-60px: n=10163, miss 7.8%
  gloved, size 60-100px: n=15614, miss 5.4%
  gloved, size 100-150px: n=8615, miss 2.1%
  gloved, size 150-9999px: n=1734, miss 1.3%

## Missed by frame position (bursts?)
- (session,cam,hand) groups with misses: 70; longest run of consecutive missed evaluated frames: max 24, median 5

## Rescue test: WiLoR on weak same-side boxes (sample)
- 395 rescued hands: median 2D error 7.5px, mean 9.1px, <20px 97%
- already found gloved hands: median 7.1px, mean 18.6px, <20px 97%

## Found but with a clearly wrong box? (2D error > 50 px)
- bare: 0.00% of found hands, >100px: 0.00%
- gloved: 2.34% of found hands, >100px: 2.27%
  gloved instrument: >50px 1.92%
  gloved open: >50px 6.29%
  gloved operation: >50px 0.57%
  gloved pinch: >50px 0.71%
  gloved tap: >50px 2.41%
  gloved turn: >50px 0.73%
