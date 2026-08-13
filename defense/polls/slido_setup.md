# Slide 8  ·  Audience interactive setup

## What slide 8 does

Slide 8 freezes on a real, held-out solar-wind snapshot from the thesis test
set.  The audience sees four big driver numbers (Newell, Bz, AE, MLT) and a
QR code.  They have 60 seconds to submit one number — *where do you think the
boundary sits in magnetic latitude?* — and the live-poll histogram appears
on screen.  Then you reveal:

  1. the audience's median guess,
  2. the model's calibrated 80 % interval,
  3. the DMSP ground truth.

This works because the audience's intuition is correct on average but very
wide; the model nails it; and the truth is inside both.  It earns the rest
of the talk without spending real time.

## Slido (preferred)

Slido has no per-event cost for the basic "Rating" / "Word cloud" /
"Open text" features, and the QR code redirects work without an account on
the audience side.

1. **Create the event.**  https://www.slido.com → New event.  Name it
   `OCB Defense  ·  $(date +%Y-%m-%d)`.
2. **Set the join code.**  Use `OCB-26` (matches the printed code on Slide 8).
3. **Add a single poll question:**

   > *Where do you think the open–closed boundary sits, in magnetic latitude?*
   > Type: **Rating / Number**
   > Range: **40 – 90**

4. **Activate the live-results display** and toggle "show median".
5. **Copy the join URL** (looks like `https://app.sli.do/event/abcdef`) and
   update the `qr_slido.png` URL in
   [`defense/build/qr.py`](../build/qr.py):

   ```python
   URLS = {
       "qr_slido.png":  "https://app.sli.do/event/YOUR-EVENT-ID",
       ...
   }
   ```

   Re-run `python -m build.qr` and rebuild the deck.

## Mentimeter (fallback)

If Slido is unreachable, Mentimeter has a similar "Open ended → Numerical
scale" question type.  Same flow: question text identical, range 40–90,
update `qr_slido.png` URL.

## Hand-count fallback (no network)

If the venue refuses wifi entirely:

  - Hold up four fingers: "show me a number between 40 and 90 with your
    fingers — and shout the value out."
  - Sample 6 audience members at random, write them on the whiteboard.
  - You will still get a usable median.

## Picking the held-out sample

Use [`pick_sample.py`](pick_sample.py) to choose the actual driver values for
slide 8.  It draws one quiet / moderate / storm row from the held-out test
split, then runs the same quantile-XGBoost the live demo uses so you can pre-
calibrate your reveal:

```bash
cd defense/polls
PYTHONPATH=../.. ../.venv/bin/python pick_sample.py --sector dayside_north
```

That prints the drivers and the model prediction.  Update the `drivers=`
list on Slide 8 in
[`build_defense.py`](../build_defense.py) (search for `S8 — INTERACTIVE POLL`)
with the row you like, and re-run the build.

## Memorize three numbers before the talk

So the reveal beat doesn't require you to read the slide:

| Number  | Source              | Where it appears |
|---------|---------------------|------------------|
| _XX.X°_ | model **p50**       | the headline reveal |
| _YY.Y°_ | DMSP **ground truth**| the comparison reveal |
| _ZZ.Z°_ | audience **median** | live from Slido |

If audience median is within the 80 % ring, that is the line:
> "Your collective intuition lives inside the same 80 % band the model
> reports — which is exactly what calibration is *supposed* to mean."

If it isn't:
> "The audience usually overshoots poleward — and so do all of the published
> baselines I tried.  That gap is the whole reason we calibrated."
