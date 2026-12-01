# Airfoil Designer

Designs a wing section (airfoil) for a small fixed-wing drone, using machine learning, and checks the result before showing it.

**Live app:** https://airfoil-designer.streamlit.app

## What it does

You enter the drone's **mass**, **wingspan**, **chord** (wing depth, front to back), the **mission**
(cruise, range or endurance), the **speed** (cruise only) and the **minimum thickness** of the airfoil.

The app returns:

- an **optimized airfoil**, compared with the **best of 1,501 classic airfoil shapes** for the same job,
- a **NeuralFoil check** (the NeuralFoil aerodynamics program re-checks the new shape),
- a **`.dat` file** with the shape's coordinates to download.

If the check fails, the app shows the best classic airfoil instead. This is by design: it never
hands you a shape it could not confirm.

## How to use it in 1 minute

1. Open the live app. On the free server it may need a moment to wake up.
2. In the sidebar, enter your drone and choose a mission.
3. Press **Run design**. Typical run time: cruise about 20 s, range or endurance about 45 s.
4. Read the result, the check table, and download the `.dat` file.

Tips:

- For an instant result, press **Show example result (precomputed)** in the sidebar.
- Only one design runs at a time. If someone else is running one, you wait briefly and yours starts automatically.
- Stay on the first tab ("Design tool") while a design runs.

## Example result

Default drone: 2 kg, 2 m span, 0.2 m chord, 14 m/s, minimum thickness 8 %.
All numbers are **per NeuralFoil**, compared with the best classic airfoil for that mission.

| Mission   | Best classic | Improvement | Largest shape change (0.2 m chord) |
|-----------|--------------|-------------|-------------------------------------|
| cruise    | AG24         | +2.9 %      | 1.0 mm |
| range     | ag53         | +3.1 %      | 1.2 mm |
| endurance | S2048        | +2.3 %      | 3.9 mm |

The cruise design is checked at several speeds; per speed the change is -1.7 %, -5.0 % and +0.2 %.
So the overall gain is a weighted average, not a gain at every speed.

## How it works

```
airfoil shapes
  -> CST shape numbers (each shape described by a short list of numbers)
  -> NeuralFoil labels (lift, drag, pitching moment for many conditions)
  -> neural-network ensemble (a fast "surrogate" that imitates NeuralFoil)
  -> differential-evolution search in an 8-dimensional shape space
  -> NeuralFoil check (the "gate")
  -> result, or fallback to the best classic airfoil
```

## The ML in brief

The dataset has **5,329 airfoils**: 2,829 real airfoil files (only 1,501 distinct shapes; the rest
are near-identical twins) plus 2,500 synthetic shapes. The confidence filter
(NeuralFoil confidence >= 0.5) is applied to each individual result, so low-confidence results are
removed one by one; **5,303 airfoils** kept at least part of their results.

NeuralFoil computed **452,965 results** (5,329 airfoils x 5 Reynolds numbers x 17 angles of attack);
about **424,000** passed the confidence filter and were used for training and testing. With these, an
**ensemble of 5 small neural networks** was trained. Given a shape and a flight
condition, it predicts lift, drag and pitching moment in microseconds, fast enough to try thousands
of shapes during a search.

On airfoil families it never saw during training, it matches NeuralFoil's best lift-to-drag ratio
within **0.294 %** (median error), versus **3.405 %** for an XGBoost comparison model. It also
ranks airfoils almost exactly like NeuralFoil does (Spearman rank correlation 0.9994-0.9995, versus
0.97-0.99 for XGBoost).

**The data leak we caught.** Our first test used a random split of airfoils into training and test
sets. It turned out that 61 % of the test airfoils had a near-identical twin in the training set, so
the test was too easy and the scores looked better than they were. We fixed this by holding out
whole airfoil families, so the test only contains shapes that are genuinely new to the model.

**The optimizer fooling the model.** A search algorithm is very good at finding the model's
mistakes. An early run reported an airfoil "11 % better", but the shape was nonphysical, and
NeuralFoil's own confidence in it was 0.001 (out of 1). We fixed this in three ways: the search may
only move a limited distance from real airfoil shapes, the score averages over several speeds
instead of one, and every result must pass the NeuralFoil gate, otherwise the app falls back to the
best classic airfoil.

**SHAP.** SHAP is a method that shows which inputs drive each prediction. We computed it on the
XGBoost comparison model. Angle of attack drives lift, Reynolds number (a measure of speed and size)
drives drag, and camber near the trailing edge drives pitching moment. All of these match basic
aerodynamics, which is reassuring.

## Honest limitations

- **NeuralFoil is both teacher and verifier.** It produced the training labels and it runs the
  check, so the check is not an independent physics test. "Better" means "better per NeuralFoil".
- **Simplified setting:** 2D airfoil analysis only, rectangular wing, sea-level air, Oswald
  efficiency factor 0.85.
- **Small gains.** Gains of 2-4 % are below the typical error of 2D solvers compared with reality,
  and shape changes of about 1-4 mm may be below what you can build accurately.
- **Pitching moment.** The endurance design pitches more nose-down (CM -0.100 vs -0.063 for the
  classic). The extra drag needed to trim this (trim drag) is not modelled.
- **What the gate does not re-check:** thickness, pitching moment and stall margin at the cruise
  design point.
- **Reynolds number** is limited to 50,000-500,000.
- **Synthetic shapes** were sampled from a distribution fitted on all real shapes, so they carry
  some information about the held-out families.

## Engineering note

On the free server, range and endurance runs first took minutes. Two causes: several runs
overlapping, and math libraries starting too many threads for the few CPUs available. Fixes: one
run at a time, thread limits, stopping runs whose visitor left, and a 5-minute limit per run.
Runs now take about 45 s.

## Repository files

| File | Purpose |
|------|---------|
| `app.py` | Streamlit web app (inputs, results, "The ML behind it" tab) |
| `airfoil_core.py` | Design logic: operating point, search, NeuralFoil gate, fallback |
| `mlp_weights.npz` | Weights of the neural-network ensemble |
| `optimizer_state.pkl` | Shape space, real-shape coordinates, scalers and bounds for the search |
| `example_results.json` | Precomputed example results for the default drone |
| `make_examples.py` | Regenerates `example_results.json` with the real design code |
| `assets/` | SHAP images shown in the app |
| `requirements.txt` | Python packages needed |

### Run locally

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

numpy is pinned to 2.4.6 because `optimizer_state.pkl` was created with that version.

To regenerate the precomputed examples (after changing the code, model files or default drone):

```bash
python make_examples.py
```

## Credits

- [NeuralFoil](https://github.com/peterdsharpe/NeuralFoil) by Peter Sharpe: aerodynamic labels for training and the verification gate.
- Airfoil coordinates and the OpenFOAM cross-check data: K. Agarwal, V. Vijaykrishnan, D. Mohanty and M. Murugaiah, "A Comprehensive Dataset of the Aerodynamic and Geometric Coefficients of Airfoils in the Public Domain", Data 9(5), 64 (2024), https://doi.org/10.3390/data9050064. Dataset (MIT License): https://github.com/kanakaero/Dataset-of-Aerodynamic-and-Geometric-Coefficients-of-Airfoils. According to the dataset authors, the original airfoil files come from the UIUC Airfoil Data Site and Airfoil Tools.
- Lift, drag and moment labels: computed by me with NeuralFoil 0.3.3 (P. Sharpe and R. J. Hansman, "NeuralFoil: An Airfoil Aerodynamics Analysis Tool Using Physics-Informed Machine Learning", arXiv:2503.16323). These labels are not taken from the dataset above.
