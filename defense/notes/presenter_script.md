# Presenter script  ·  30-minute thesis defense

Times are cumulative.  Numbers in **bold** are the exact ones you should be
ready to say out loud without reading.  *Italic* lines are the inner
intentions — what each slide is doing emotionally, not what to say.

> Reserve slides are hyperlinked from the bottom-right corner of the THANK
> YOU slide (S28).  R1–R6 hidden from the linear flow but reachable via
> slide-number jump (e.g. `31 ⏎` for R1).

---

## ACT I — THE QUESTION  (7 min)

### S0 · Cold open · 0:00 → 0:20

*The room goes quiet before you speak.*  Stand still for the full 15-second
fade.  Do not introduce yourself.  Let the audience read the line and the
terrella image.

### S1 · Title · 0:20 → 0:40

> Good morning.  I'm Arnav Singh, and this is my senior thesis on
> machine-learning models of the open–closed boundary, advised by Robyn
> Millan.

### S2 · Hook quote · 0:40 → 1:05

> The magnetosphere is what stands, invisibly, between us and a star.
> Today we're going to spend half an hour finding out where it leaks.

### S3 · Magnetosphere · 1:05 → 1:55

Point to bow shock, magnetopause, magnetotail.  Land on the little green
polar cap.

> The cavity is real.  It is not unlimited.  And it is most consequential
> where it leaks — *right there*, the polar cap.

### S4 · Dungey cycle · 1:55 → 2:50

> Flux opens on the day side, threads down the tail, closes on the night
> side, and returns at low latitudes.  This whole circulation has a name —
> Jim Dungey wrote it down in 1961 — and it sets the entire rhythm of the
> magnetosphere.

The next slide morphs from this one — pause briefly so the Morph reads.

### S5 · OCB definition · 2:50 → 3:40

> The seam between open and closed field lines is called the open–closed
> boundary, the OCB.  It's not a current, not an emission — it's a
> *topological* boundary, and its latitude is the single number that tells
> you how porous the shield is at any given instant.

### S6 · Why it matters · 3:40 → 5:00

Three columns animate in: power grids → GPS → physics.  Bridge:

> A Carrington-class storm today is projected to cost the US one to two
> trillion dollars — and the spatial pattern of the damage tracks the
> latitude of *this boundary*.

### S7 · The question divider · 5:00 → 5:25

*Section break.*  Let the giant marquee text breathe.  Then:

> So: where, exactly, does it leak?  And can we predict it from the solar
> wind alone, in real time, with calibrated uncertainty?

---

## INTERLUDE — AUDIENCE  (1 min)

### S8 · Guess the OCB · 5:25 → 6:30

Show the four drivers.  Hold the QR code visible.

> Here's a real measurement from October 2011.  The Sun is dialed up,
> Newell coupling is around **seven thousand**, Bz is southward at minus
> three nanotesla, AE is **about 500**.  Scan the QR — you have one minute
> to type the latitude where you think the boundary sits.

*Wait through the live histogram filling in.*

Reveal beat:

> The audience median is **___°**.  The model said **76.25°** plus or minus
> two-and-a-half.  Truth was **75.46°**.

Choose ONE of these closes:

- if audience median is inside the band → "your collective intuition lives
  inside the same 80 % band the model reports — which is exactly what
  calibration is supposed to mean."
- if not → "the audience usually overshoots poleward — and so did every
  published baseline I tried.  That gap is the whole reason we calibrated."

---

## ACT II — THE METHOD  (10 min)

### S9 · Data corpus · 6:30 → 7:30

> Three numbers run this entire thesis: **1.2 million** raw DMSP crossings
> from 1983 to 2012; **910 thousand** that survived a five-minute causal
> match against the OMNI solar-wind record; partitioned into **six**
> hemispheric and MLT sectors after a 40-degree magnetic-latitude cut.

### S10 · Sampling biases · 7:30 → 8:30

> The dataset has a shape.  DMSP is sun-synchronous, so it sees the
> magnetic local-time clock as a *mask* — pure bimodal at dawn and dusk.
> The southern hemisphere has 1.8× more nightside coverage than the north,
> and there's an AE-index hole from 1988 through 1992.  Every model I
> train inherits these biases; the SHAP plots in act III tell us which
> ones leaked into the predictions.

### S11 · Three paradigms · 8:30 → 9:15

> Three complementary paradigms.  *Regression* — predict the latitude as a
> real number.  *Classification* — predict a bin of latitudes.
> *Calibrated quantile* — predict a ring, not a point.

### S12 · 3B1B primer · 9:15 → 11:00

Click the placeholder.  YouTube opens at 3:30; play through 5:00.  Stand
still while it plays.

When it ends:

> Everything in the next half of this talk is one of those three things —
> a Newell baseline, an XGBoost, a stacking ensemble, a quantile regressor.
> Same idea: input layer of solar-wind drivers, output layer of magnetic
> latitude.  We just train them slightly differently.

### S13 · The scoreboard · 11:00 → 12:00

Build animation: NewellOnly → Ridge → XGB → Stack.

> On the best sector, dayside_north, the stacking ensemble hits **2.54
> degrees of magnetic latitude**.  That is 21 % below the Newell-only
> baseline and 26 % below pure persistence.

### S14 · The noise floor · 12:00 → 12:45

> But there's a wall.  If I fix the solar-wind state and look at the
> spread of observed OCB latitudes that came back, the median within-bin
> sigma is **3.7 degrees**.  The boundary itself — at five-minute cadence —
> has irreducible variance.  We can't beat it without faster observations.

### S15 · Classification saturates · 12:45 → 14:00

> If you split the data at the median and ask "above or below" — that's a
> coordinate trick.  You get **eighty percent** accuracy because you tuned
> the threshold on the median.  Bin it finer — four bins — and balanced
> accuracy is **0.51**.  Ten bins — **0.24**, basically random.  This is
> hard evidence that the OCB is a *continuous* boundary, not a finite-state
> latitude system.

### S16 · Calibrated ring · 14:00 → 15:00

> So instead of a point, predict a ring.  This is a calibrated 80 %
> coverage interval.  A power-grid operator deciding whether to act
> doesn't want my best guess — they want a band that's *honest* about how
> much it could be wrong.

### S17 · Conformal table · 15:00 → 15:45

> Per-sector epsilon shifts of seventeen-hundredths to eighty-five
> hundredths of a degree restore empirical 80 % coverage to **within ±0.02
> of nominal in every sector**.  Six sectors.  Six honest rings.

### S18 · LIVE DEMO · 15:45 → 17:00

Click the QR (or alt-tab to localhost).  Move three sliders.

> Here is that exact pipeline running right now on this laptop.  *Bz down,
> AE up* — boundary comes equatorward, ring widens.  *Quiet preset* — way
> poleward.  *Storm preset* — way equatorward, with the widest 80 % band
> because rare conditions have the most uncertainty.  The whole loop is
> 150 milliseconds.

Don't dwell — return to the deck before you lose the thread.

---

## ACT III — THE PHYSICS  (7 min)

### S19 · Residual-XGB · 17:00 → 18:30

> Here's where the thesis stops being purely empirical.  Freeze the Newell
> coupling as a linear baseline; let XGBoost learn only what Newell
> *missed*.  This residual-XGB model wins **five of six** sectors outright.
> The largest gain is dayside_south, minus a tenth of a degree of RMSE —
> all from letting the physics go first.

### S20 · Equation discovery · 18:30 → 19:15

> We don't just want the prediction.  We want the equation.  The
> expanding/contracting polar-cap paradigm gives us a flux-balance ODE.
> Rewrite it as a colatitude derivative; turn it into a soft loss inside
> a Keras MLP.  Now the network has to fit the data *and* obey the
> equation.

### S21 · Alpha and beta · 19:15 → 20:30

Highlight the amber alpha block, then the red beta block.

> Two coefficients fall out.  *Alpha* — the source efficiency of Newell
> reconnection — comes out **+1.23 to +1.83** across all six sectors and
> both hemispheres.  Consistently positive, which the textbook demands.
> *Beta* — the AE-driven nightside sink — comes out *zero*, to within
> noise.  At five-minute cadence, the auroral electrojet does **not**
> resolve a clean closure sink.  AE co-peaks with Newell during substorm
> growth instead of tracking unloading.

### S22 · SHAP · 20:30 → 21:30

> What features do the models actually use?  Dayside and northern sectors:
> **86 to 89 percent** solar-wind plus geomagnetic indices.  Southern
> nightside: cyclical UT alone carries **36 to 38 percent**.

### S23 · Dungey fingerprint · 21:30 → 22:30

(Morphs from S22.)

> That dichotomy is the Dungey cycle.  Day side is externally driven —
> Newell, AE, Bz.  Night side is internally clocked — MLT and UT.  The
> models, given no physics priors at all, rediscover this dichotomy from
> the attribution alone.

### S24 · Storms · 22:30 → 23:30

> Storm performance is where the thesis hedges.  Strong-storm minutes are
> **under three percent** of the test set.  The models hold the dayside
> well — the nightside thins out.  Closing this is future work.

---

## ACT IV — THE FUTURE  (5 min)

### S25 · Limitations · 23:30 → 24:30

Build the bullets one at a time.

> Five known floors and one known hole.  DMSP is sun-synchronous; we can't
> manufacture the dawn/dusk coverage we don't have.  The AE network has a
> five-year gap.  No LSTMs yet.  Forty-degree magnetic-latitude cut
> excludes the Carrington-class equatorward excursions.  And strong-storm
> minutes are sample-limited.

### S26 · CINEMA · 24:30 → 25:30

> A constellation could cure all of this.  Nine CubeSats, three orbital
> planes — the MLT and hemispheric gaps close in *hardware* instead of in
> ML.  And yes — this is the same CINEMA my advisor is building.

*Smile.  Let the room get the joke.*

### S27 · Five conclusions · 25:30 → 27:30

Typewriter reveal — wait between each one.

1. Residual-XGB is the overall winner — 5/6 sectors, **2.54°** best RMSE.
2. Binary "accuracy" is a coordinate trick; 10-bin collapses to 0.24.
3. Split-conformal quantiles deliver valid 80 % coverage ±0.02 — the
   operationally honest product.
4. AR-OCB memory confirms the ECPC paradigm.
5. PIML recovers **α ≈ +1.8, β ≈ 0** across all sectors — the textbook
   flux balance, fit from data.

### S28 · Thank you · 27:30 → 28:00

> The repo is up at this link.  Questions?

Hold for committee questions.  Reserve slides on standby.

### S29 · Credits  (auto-advances during Q&A)

If you want a graceful close after Q&A, jump back here and the credits
roll plays out at 15 s/slide.

---

## Reserve cues  (committee bait)

| Reserve | Trigger phrase you might hear | Jump to |
|---------|-------------------------------|---------|
| **R1** Split-conformal math | "How exactly does the ε come out of the calibration set?" | `31 ⏎` |
| **R2** AE gap 1988–92 | "Doesn't that AE hole bias the lagged features?" | `32 ⏎` |
| **R3** AR-OCB leakage | "Are you sure the autoregressive variant isn't peeking?" | `33 ⏎` |
| **R4** Variant-bonus | "Why is the b2i prior helpful for trees but not Ridge?" | `34 ⏎` |
| **R5** PIML architecture | "What's actually inside the PIML network?" | `35 ⏎` |
| **R6** Per-sector table | "Show me the numbers for every sector and predictor." | `36 ⏎` |

Press `Esc` to return to the linear flow.

---

## What to do if something breaks

| What broke              | Do this                                                  |
|-------------------------|----------------------------------------------------------|
| YouTube didn't load     | Skip S12 — pivot: *"That clip explains backprop in 90 s; for the sake of time, just trust me that the model has weights and gradients."*  Carry on. |
| Live demo dead          | Open `demo/reveal/index.html` in another tab; tap through quiet → moderate → storm. |
| Slido timed out         | Hand-count fallback (see `polls/slido_setup.md`). |
| Morph not animating     | The Fade fallback already plays.  No one notices unless you do. |
| You're 5 min over       | Cut S10 (sampling biases), S17 (conformal table), S24 (storms).  Five minutes saved.  Numbers still flow. |
| You're 5 min under      | Linger on S22 (SHAP) and S23 (Dungey fingerprint) — those are where committees want depth. |
