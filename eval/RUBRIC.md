# Summary factuality rubric (scored by hand)
2 = correct and only contains facts from the document
1 = mostly correct, missing the key fact OR slightly vague
0 = invents facts (hallucination) or is wrong

## Pass/fail criteria (decided BEFORE the first run)
- valid output schema  >= 90 %
- category accuracy    >= 70 %
- key fact in summary  >= 60 %

## Limitation
15 synthetic documents are far too few to prove real-world accuracy.
This only catches obviously broken releases.