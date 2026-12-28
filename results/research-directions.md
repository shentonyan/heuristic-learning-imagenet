# Research directions

## What the evidence supports

The continuous-score variant recovered 1,131 net correct answers compared with 6.3 on the ImageNet validation set. Its 2.262-point gain shrank to 1.675 points on the V2 holdout. The fixed rule was stronger on development. Treat the 0.125-point continuous lead on the V2 holdout as uncertain. Keep the development split and the primary rule explicit in future comparisons.

The continuous rule and ResNet-18 made different mistakes. Both were correct for 30,069 images, only the continuous rule was correct for 4,054, only ResNet-18 was correct for 4,811, and both were wrong for 11,066. These counts describe complementarity without using the neural predictions to train the heuristic classifier.

## Where the next improvement might come from

1. **Collect local evidence for ambiguous images.** In 3,629 of the 4,890 cases where ResNet-18 succeeded and the fixed rule missed the first choice, the correct class was already ranked second through fifth. Test a crop chosen from disagreement between regions or views. Compare against a fixed extra crop at the same compute cost.
2. **Fit local discriminants for confused classes.** Build confusion groups and estimate regularized class-conditional statistics on a fresh training split. Measure recovery within the first five candidates, new errors on previously correct images and net Top-1. A generic candidate reranker did not work in the small development study.
3. **Rebuild the feature representation.** With authorized training data, test richer spatial co-occurrence, part geometry, visual vocabulary changes and higher-order residuals. Report refit time, memory and inference cost alongside accuracy.
4. **Restore upstream constraints.** Isolate the incremental value of a single compressed model, aspect-preserving crops and a fixed memory budget. Use a genuinely untouched evaluation collection and compare under equal operating rules.

## Why switching between two first choices is limiting

A hindsight selector that sees the true label could reach 71.528% on ImageNet by always choosing correctly between the first guesses of 6.2 and 6.3 when either is correct. Of 8,866 cases where exactly one is correct, 7,983 must be routed correctly to beat ResNet-18. On the 8,000-image V2 holdout this ceiling drops to 57.475%, and a winning selector must recover at least 1,514 of 1,527 such cases. The ceiling is a diagnostic involving ground truth. No deployable selector achieved it.

The proposals above remain untested. A strict single-image, non-neural Top-1 result above 70% remains an open target for this project.

