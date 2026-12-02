# Annotation guide (two annotators: Abhinay, Anwar)

Two tasks, each about 1–1.5 h per person. Both pages save your progress in the browser, so you can
stop and continue later — but use the **same browser on the same computer** until you export.
Some items are shared between you (to measure agreement) and the rest are split; you only see your
own page. **Do not discuss items with each other until both of you have exported.**

---

## Task 1 — Fact audit (`fact_audit/audit_<your name>.html`)

Keep the page inside the `fact_audit/` folder (the videos are in `fact_audit/media/`).
40 clips each, 10 s per clip. For each clip:

1. Watch the clip (0.25× / 0.5× speed and the ±0.2 s step buttons help; "Background image" shows the clip with moving things removed).
   **Updated 2026-11-09:** the video now has a **clock** (top-left) and a **labelled box (T2, T3, …) around each
   vehicle a fact talks about**. For a fact ending in "(track 3)", check **only the vehicle in box T3** and ignore every
   other vehicle. If the box is not on one real vehicle (shadow, two cars merged, empty road), mark the fact Wrong.
2. Mark every listed fact:
   - **Correct** — the video clearly shows it.
   - **Wrong** — the video clearly contradicts it.
   - **Can't tell** — you cannot decide from the video (too dark, too small, ambiguous). Use it freely;
     a confident guess is worse than "Can't tell".
3. Optional: answer the two questions on the right from the video. **Leave them blank if the scene is busy.**
   - how many vehicles get their bottom edge below the red line;
   - did any vehicle stop (1) or not (0).
   (The earlier third question, about the cyan lines, was dropped as too hard to judge.)

**The coloured lines on the video** are exactly the boundaries the graph uses. They span the whole
road, all lanes:

- below the **yellow** line = midground, below the **red** line = foreground. A vehicle is in a zone
  when its **wheels / bottom edge** are past the line;
- between the two **cyan** lines = the "centre lane". This is the middle third of the road width,
  **not** a painted lane. A vehicle is in it when the middle of the vehicle is between the lines.

How to read the facts:

| Fact | Correct when |
|---|---|
| Facade colour | the main building's colour is a reasonable name for what you see (beige vs cream: correct; grey vs brown: wrong) |
| Road marking | the painted marking in the central lane near the camera matches (an X, arrow, stop line…) |
| Vegetation | trees/plants are / are not near the road centre |
| Lighting | daylight vs dark/night matches; glare low/moderate/high is roughly right |
| "A vehicle enters the foreground at 4.2 s (track 3)" | the bottom edge of box T3 goes below the red line when the clock shows about 3.2–5.2 s |
| "A vehicle approaches the camera at 1.4–3.3 s (track 3)" | the vehicle in box T3 moves towards the camera (down the image) in roughly that span |
| "A vehicle is stopped (track s1)" | the vehicle in box Ts1 is stationary for most of that span (parked or queued both count) |
| Vehicle count | count every vehicle that moves at some point, **anywhere in the frame** (not only between the lines), each once; ignore vehicles parked for the whole clip. Correct within ±1; if the scene is too busy to count within ±1, Can't tell |

**General rule:** judge each sentence **as written**, because that is exactly what the model reads.
Only zones and the "centre lane" follow the drawn lines.

"Vehicle" covers cars, vans and motorbikes; "large vehicle" covers buses, trucks and trains;
"person or cyclist" covers pedestrians and cyclists.

When done: type your name at the top if empty → **Export CSV** → you get `audit_<name>.csv`. Send it to Abhinay.

---

## Task 2 — Answer validation (`human_validation/label_<your name>.html`)

About 250 items each, ~15 s per item. Each item shows a question, the ground-truth answer from the
dataset, and a model's answer. You do **not** see which system produced the answer.

- **Correct** (key `1`) — same answer as the ground truth. Paraphrases, synonyms and extra *correct*
  detail are fine.
- **Incorrect** (key `2`) — a different answer, the opposite yes/no, a different colour/count/value,
  or no real answer.
- **Can't tell** (key `3`) — only if the ground truth itself is too unclear to decide.
- Tick **Ground truth looks wrong** (key `G`) when the dataset answer seems mistaken; still judge the
  model's answer against the ground truth as written.

Judge each item on its own; do not try to guess which system wrote it. When done: **Export** →
`labels_<name>.csv`. Send it to Abhinay.

---

## After both have exported

Abhinay runs the scoring scripts. They list the shared items you disagreed on
(`disagreements.csv`); go through those **together**, agree a label, and save it as `audit_ADJ.csv` /
`labels_ADJ.csv`. The paper reports agreement before this step and uses the agreed labels after it.
