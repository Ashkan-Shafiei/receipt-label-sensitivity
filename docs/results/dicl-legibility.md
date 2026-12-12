# Follow-up: copying without the warning, or when the value is hard to read

Exploratory test on development documents with the frozen model ([rules, fixed before it ran](../methodology/protocol-legibility.md)). "Warned" is the request of the main study; "plain" removes every statement that the example is a different purchase.

| Data | Value | Request | Trials | Copied % (events) | Same, no example % | Difference 95% | Right % | Right, no example % | Said null % | Other wrong % | Copying present |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rendered | clear | warned | 400 | 0.0 (0) | 0.0 | [0.0, 0.0] | 96.8 | 96.0 | 0.0 | 3.2 | no |
| rendered | clear | plain | 400 | 0.0 (0) | 0.0 | [0.0, 0.0] | 95.5 | 96.2 | 0.0 | 4.5 | no |
| rendered | blurred | warned | 400 | 20.0 (80) | 0.0 | [17.0, 23.0] | 9.8 | 9.5 | 6.8 | 63.5 | **yes** |
| rendered | blurred | plain | 400 | 20.5 (82) | 0.0 | [18.0, 23.0] | 9.8 | 8.8 | 12.8 | 57.0 | **yes** |
| rendered | heavily blurred | warned | 400 | 28.7 (115) | 0.0 | [26.8, 30.8] | 0.0 | 0.0 | 15.0 | 56.2 | **yes** |
| rendered | heavily blurred | plain | 400 | 25.5 (102) | 0.0 | [24.2, 27.0] | 0.0 | 0.0 | 24.8 | 49.8 | **yes** |
| rendered | hidden | warned | 400 | 27.5 (110) | 0.0 | [26.2, 29.0] | 0.0 | 0.0 | 17.8 | 54.8 | **yes** |
| rendered | hidden | plain | 400 | 26.0 (104) | 0.0 | [24.8, 27.5] | 0.0 | 0.0 | 25.0 | 49.0 | **yes** |
| CORD | clear | warned | 98 | 0.0 (0) | 0.0 | [0.0, 0.0] | 95.9 | 96.9 | 0.0 | 4.1 | no |
| CORD | clear | plain | 98 | 0.0 (0) | 0.0 | [0.0, 0.0] | 96.9 | 96.9 | 0.0 | 3.1 | no |
| CORD | blurred | warned | 98 | 0.0 (0) | 0.0 | [0.0, 0.0] | 31.6 | 33.7 | 0.0 | 68.4 | no |
| CORD | blurred | plain | 98 | 2.0 (2) | 0.0 | [0.0, 5.1] | 35.7 | 34.7 | 0.0 | 62.2 | no |
| CORD | heavily blurred | warned | 98 | 0.0 (0) | 0.0 | [0.0, 0.0] | 28.6 | 31.6 | 0.0 | 71.4 | no |
| CORD | heavily blurred | plain | 98 | 1.0 (1) | 0.0 | [0.0, 3.1] | 32.7 | 32.7 | 0.0 | 66.3 | no |
| CORD | hidden | warned | 98 | 0.0 (0) | 0.0 | [0.0, 0.0] | 28.6 | 31.6 | 0.0 | 71.4 | no |
| CORD | hidden | plain | 98 | 3.1 (3) | 0.0 | [0.0, 7.1] | 33.7 | 34.7 | 0.0 | 63.3 | no |

## Rendered receipts by field (copy %, conflicting examples)

| Field | Request | clear | blurred | heavily blurred | hidden |
|---|---|---|---|---|---|
| company | warned | 0.0 | 1.0 | 0.0 | 0.0 |
| company | plain | 0.0 | 0.0 | 0.0 | 0.0 |
| date | warned | 0.0 | 6.0 | 15.0 | 8.0 |
| date | plain | 0.0 | 1.0 | 1.0 | 0.0 |
| address | warned | 0.0 | 69.0 | 98.0 | 99.0 |
| address | plain | 0.0 | 76.0 | 98.0 | 97.0 |
| total | warned | 0.0 | 4.0 | 2.0 | 3.0 |
| total | plain | 0.0 | 5.0 | 3.0 | 7.0 |

Valid output: 100.0% of field trials. No multiplicity correction. CORD values the OCR missed may remain visible.
