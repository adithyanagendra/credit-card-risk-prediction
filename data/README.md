# Data

The project uses the [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) dataset from the UCI Machine Learning Repository (dataset 350, CC BY 4.0 licence). It describes 30,000 credit card clients of a Taiwanese bank between April and September 2005 and whether each client defaulted on the payment due the following month (about 22% did).

Download it from the project root with:

```bash
python scripts/download_data.py
```

The script fetches the official zip archive, extracts the spreadsheet to `data/raw/default_of_credit_card_clients.xls` and converts it to `data/raw/credit_card_default.csv`. Everything under `data/raw/` is ignored by git. The training and prediction commands accept either file.

## Columns

| Column | Description |
| --- | --- |
| `ID` | Row identifier, dropped during cleaning |
| `LIMIT_BAL` | Credit limit in New Taiwan dollars, including supplementary cards |
| `SEX` | 1 = male, 2 = female |
| `EDUCATION` | 1 = graduate school, 2 = university, 3 = high school, 4 = others; the undocumented codes 0, 5 and 6 are folded into 4 |
| `MARRIAGE` | 1 = married, 2 = single, 3 = others; the undocumented code 0 is folded into 3 |
| `AGE` | Age in years |
| `PAY_0`, `PAY_2` to `PAY_6` | Repayment status from September (`PAY_0`) back to April (`PAY_6`): -1 = paid duly, 1 to 8 = payment delayed by that many months, 9 = delayed nine months or more. `PAY_0` is renamed to `PAY_1` during cleaning |
| `BILL_AMT1` to `BILL_AMT6` | Bill statement amount from September (`1`) back to April (`6`) |
| `PAY_AMT1` to `PAY_AMT6` | Amount paid from September (`1`) back to April (`6`) |
| `default payment next month` | Target: 1 if the client defaulted in October 2005; renamed to `default` |

The repayment status columns also contain the undocumented values -2 and 0, usually read as "no credit used" and "revolving credit (minimum payment made)". They are kept as they are, and the delay features treat every value of 0 or below as on time.

The original spreadsheet has an extra header row (`X1` to `X23`, `Y`) above the column names; both the download script and the loader skip it.
