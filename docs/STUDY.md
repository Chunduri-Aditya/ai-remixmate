# Does a mix land on the beat, and does the program know when it does not?

A short study of this repository, written on 2026-12-30.

## The result first

**No, it does not land on the beat reliably, not even with simple made up songs.**

- With the two songs of the demo and nine different silences before the second one, four of nine mixes came out about half a beat off. The demo as it ships is one of the five that were right, so its passing check proves one case and no more.
- Two songs can be beat on beat and still not bar on bar. In 595 pairs of made up songs whose speed was heard right, bar 1 met bar 1 in 130. Luck alone would give about one in four.
- Until this work the program said nothing about either fault. It now warns about the first one. The warning is not complete, and it has a price: it misses some pairs and comes for some that are fine. A second new warning, about a speed that may be heard wrong, came for nothing for 17 of 40 songs in triplets. About the wrong bars it still says nothing.
- No real song was measured, and nobody listened to a mix. Whether any of this happens as often with real music is not known.

## The question

The program finds the beats of two songs with a standard tracker (`librosa`), counts every fourth beat as the start of a bar, brings the second song to the speed of the first and lays bar on bar. Two questions follow:

1. How often is the finished mix off the beat when the true beat is known?
2. Can the program notice that itself, without knowing the true beat?

## What was measured, and on what

All songs are computed: tones and drum sounds, 48 bars long. That is why the true time of every beat is known. No recording was used.

**A finished mix against a known beat** (`scripts/demo.py::beat_offsets`). One bar of kick drum is slid over the mix to the place where it fits best. The distance from there to the true beat of the first song is the error, in milliseconds. At 120 beats per minute 250 ms is the worst there is: right between two beats.

**A plan against known beats and bars** (`scripts/benchmarks/beat_slip.py pairs`). Songs are drawn from a seed. Each pair whose speeds, as heard, are at most 8 percent apart is planned as the app would plan it. The two places where the songs meet are compared with the known beats and bars. Nothing is rendered, so this finds a wrong plan and not a fault in the rendering.

In both modes of `beat_slip.py` the key detection is replaced by a fixed answer; `demo.sh` runs it for real. It takes most of the time and has no part in where the beat lands when the overlap is 8 bars.

## Results

### 1. The demo as it ships is on the beat

At worst 25 ms off, typically 9 ms. A plain fade of the same two songs is 249 ms off at worst, typically 107 ms. Record: [`17-demo.txt`](showcase/evidence/17-demo.txt).

```bash
./scripts/demo.sh
```

### 2. Another silence before the second song, and it can be half a beat off

Only one number changes: the silence before the second song's first beat. The error is taken over the eight bars in which the second song plays alone.

| Silence | Typical error | Worst error | Warned before this work | Warned now |
|---|---|---|---|---|
| 1.10 s (the demo) | 10 ms | 20 ms | no | no |
| 0.00 s | **236 ms** | 249 ms | no | yes |
| 0.25 s | 10 ms | 16 ms | no | no |
| 0.48 s | **237 ms** | 243 ms | no | yes |
| 0.75 s | 4 ms | 12 ms | no | no |
| 1.00 s | **233 ms** | 242 ms | no | yes |
| 1.25 s | 4 ms | 12 ms | no | no |
| 1.50 s | **230 ms** | 234 ms | no | yes |
| 1.75 s | 9 ms | 15 ms | no | no |

Record: [`19-silences.txt`](showcase/evidence/19-silences.txt). The check did not exist before this work. One of the four in full, with the demo's own check failing: [`20-demo-silence.txt`](showcase/evidence/20-demo-silence.txt).

```bash
.venv/bin/python -m scripts.benchmarks.beat_slip silences
./scripts/demo.sh --silence 0.48
```

The cause is known. When a bass off the beat and a melody play together, the tracker moves to the place between the beats for a stretch of the song (MX-69 in [`BACKLOG.md`](agents/BACKLOG.md)). A mix is off when one of the two places where the songs meet lies in such a stretch.

### 3. The warning finds most of them, and also warns for nothing

The warning compares where the low drum falls between two beats, at both places where the songs meet. It changes nothing in the sound.

| Pairs of made up songs | Seed 2: pairs | warned | Seed 1: pairs | warned |
|---|---|---|---|---|
| About half a beat apart (more than 0.25 beat) | 136 | 135 | 32 | 29 |
| Between (0.1 to 0.25 beat apart) | 2 | 2 | 29 | 19 |
| On the beat (0.1 beat or less apart) | 457 | 68 | 470 | 87 |
| The speed of a song was heard wrong | 286 | 286 | 108 | 108 |

Seed 2 is the count: it was drawn once, after the last change to the limits of the warnings. Seed 1 is one of the three draws on which the limits were set, so it says less about how well they work. It is shown because it holds misses that seed 2 hardly has: 3 of 32 pairs about half a beat apart, and 10 of 29 pairs that are 0.1 to 0.25 beat apart, got no warning. **So no warning does not mean that the mix is on the beat.** Records: [`21-pairs.txt`](showcase/evidence/21-pairs.txt), [`22-pairs-seed1.txt`](showcase/evidence/22-pairs-seed1.txt).

```bash
.venv/bin/python -m scripts.benchmarks.beat_slip pairs --seed 2
.venv/bin/python -m scripts.benchmarks.beat_slip pairs --seed 1
```

The false alarms are the cost for the user: 68 of 457 good pairs in seed 2, 87 of 470 in seed 1. Some of the songs were made to provoke them, for example with a bass as deep as the kick drum off the beat.

### 4. Bar on bar is not reliable, and with a pickup no better than luck

| Speeds heard right | Seed 2: pairs | bar 1 on bar 1 | Seed 1: pairs | bar 1 on bar 1 |
|---|---|---|---|---|
| No pickup in either song | 134 | 43 | 164 | 71 |
| A pickup in one or both | 461 | 87 | 367 | 65 |

A pickup is one to three beats of music before the first full bar. The program takes the first beat it hears for the first beat of a bar (`scripts/core/beat_tracker.py::LibrosaBeatTracker`), so a pickup moves every bar. Without a pickup it still goes wrong when the first beats are not heard, or when the pair is half a beat apart. The program does not notice, and there is no warning.

### 5. Fast music is heard at the wrong speed

All six drum and bass songs of seed 2, between 168 and 177 beats per minute, were heard as 112 to 118, two thirds of their speed. Such a mix fits nowhere. The program now names such a song, because its drums repeat after a length that is no whole number of the beats that were heard. All six were named, and none of the other 34 songs, five of them in triplets. The speed itself is not corrected.

**Five songs in triplets were too few to show the cost.** In triplets the drums can repeat after the same length although the speed was heard right. So 40 more songs were drawn, all in triplets, with louder and softer hi-hats and four, two or no kick drums a bar. All 40 were heard at the right speed, and 17 were named for nothing:

| Songs in triplets, seed 5 | Songs | Named for nothing |
|---|---|---|
| Four kick drums a bar | 11 | 5 |
| Two kick drums a bar | 13 | 6 |
| No kick drum | 16 | 6 |

Record: [`24-speed-cost.txt`](showcase/evidence/24-speed-cost.txt). The songs were drawn to provoke the warning, so this is a count and not a rate.

```bash
.venv/bin/python -m tests.speed_warning_cost --seed 5
```

## Limits

- **Made up songs only.** The counts are counts, not rates. The shares follow from how the songs were drawn, and the recipe for the songs and the limits of the warnings come from the same author.
- **Nobody listened.** Whether a mix that passes sounds good, or whether 0.2 of a beat disturbs anyone, was not asked.
- **One tracker.** The program can also use the `beat-this` package. It is not installed here and was not tried.
- **A song with no drums gives the check little to hold on to.** It then goes by jumps in the bars that were heard.
- **Singing was not looked at.** The program does not use it to choose where the songs meet, and the made up songs have none.
- **The speed warning is not to be trusted for songs in triplets** (section 5), and it only looks for a speed heard at two thirds of the true one.
- **The preview** of a mix gives no warning.

## What would change the conclusion

- Real recordings whose beats and bars were marked by a person, put through the same comparison. If the mixes were on the beat there, the fault would be one of the made up songs and not of the program.
- Another tracker on the same command and the same seeds. If far fewer than 136 pairs were half a beat apart, the tracker should be replaced and the warning would matter less.
- People who listen to mixes with and without the warning. If they do not mind the pairs that were warned about, the warning is not worth its false alarms.

## What follows

The program stays usable as a small offline tool whose output has to be listened to. It should not be described as mixing on the beat. What may be of use to others is the way of checking: compute songs with a known beat, change one thing at a time, and measure the finished file instead of trusting the plan.
