# Provisional label audit by an AI reviewer

Version 1, 2026-12-08. Written before the cases were judged under these rules.

**This is not a human review.** No person was available, so the project owner
asked for a stand-in. The reviewer is an AI assistant (a language model, not a person) judging the output of
another model. The human-review requirement of the study stays open, and these
verdicts change no label and no primary score.

## Cases

The 140 rows of `runs/dicl/review/label-audit.csv` (up to 20 disagreements per
dataset and field between the frozen model without examples and the label), and
the 40 page pairs of `runs/dicl/review/counterfactual-panel.csv`. The human
sheets are left blank; AI verdicts go to separate files ending in `-ai.csv`.

## Blinding

For the label audit the label and the model's answer are shown as candidates A
and B in random order, both reduced to their normalised form (case, spacing and
punctuation removed from names and addresses). This hides most, not all, signs
of the source. The reviewer has earlier seen some failures of the same model on
the same sets, so the blinding is partial.

## Acceptance rule

Each candidate is judged on its own against the page: `ok`, `wrong` or
`unreadable`. A candidate is `ok` only if its characters agree with what is
printed and it answers the field:

- **company:** any printed name of the issuing business (trading or legal name),
  with or without branch name, store number or legal suffix. A slogan, an
  unrelated line or a misspelling is wrong.
- **address:** the business address including its street or area line; optional
  extra or missing shop, city, state or postcode parts are allowed. A phone
  number, a business name in place of the address, or only a city is wrong.
- **date:** the transaction date.
- **total:** the amount payable. Where a page prints both a total and a
  different balance due after credit, either is accepted. Cash tendered, change,
  subtotal or a coupon value is wrong.

When the page cannot be read well enough to decide, the verdict is `unreadable`.

## Use of the verdicts

Reported per dataset and field: how often the label, the answer, both or neither
was acceptable. Also an estimate of accuracy if acceptable answers counted:
`exact + (1 - exact) × share of sampled disagreements where the answer is ok`,
with a bootstrap interval over the sampled rows. It applies only to the frozen
model without examples; verdicts were sampled from its disagreements and cannot
be transferred to other models.
