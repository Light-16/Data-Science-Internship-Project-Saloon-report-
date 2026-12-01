# Salon experiment and causal analysis
**All data is synthetic. The salon chain, clients and results are fictional.**

| File | What it is |
|---|---|
| `Experiment_Design.docx` | A/B test design for a WhatsApp reminder |
| `analysis.ipynb` | Cleaning, power, A/B analysis, difference-in-differences, segments, CUPED |
| `Decision_Memo.docx` | One-page recommendation |
| `generate_data.py` | Creates `data/` (fixed random seed). The planted effects are in `TRUTH`; the notebook does not import it |

Run: `pip install -r requirements.txt`, then `python generate_data.py` (optional, data is included) and Run All in `analysis.ipynb`.

Because the effects were planted by the generator, recovering them checks the method; it is not evidence about any real salon.
