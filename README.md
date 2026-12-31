# SmartCredit AI

Checks how likely a borrower is to miss repaying a loan, and shows the reasons. It learns from 9,545 real past loans and runs on your own computer.

## Run it

1. Open this folder in VS Code.
2. Open `run.py` and press the Run button (the triangle at the top right). Or type `python run.py` in the terminal.
3. Your browser opens http://127.0.0.1:8010. Keep VS Code open while you use the app, and press Ctrl+C in the terminal to stop it.

The first run installs the packages, so it needs internet and takes a few minutes. Python 3.10 or newer is required.

## What it does

- **Check a loan:** approve or decline, the risk as a percentage, the reasons, similar past loans, the largest loan that would pass, and a PDF report.
- **Models:** logistic regression, random forest and gradient boosting compared on the same test loans.
- **Proof:** calibration, ROC curve, right and wrong decisions, and which facts matter.
- **Cut-off:** what a stricter or looser limit costs.
- **Market:** NIFTY 50, S&P 500 and both volatility indexes from Yahoo Finance. This is background only and never changes a decision.
- **History:** your saved checks, with CSV download.

In the 3D scenes, each block is one real loan. Red blocks were not repaid.

## How good is it?

On loans it never trained on, the best model scores an AUC of 0.66, where 0.5 is guessing and 1.0 is perfect. At the 20% cut-off it catches 123 of 306 bad loans and wrongly turns away 332 of 1,603 good ones. Its percentages are close to what really happened, which matters more here than a big accuracy figure. Approving everyone would be 84% accurate and catch nothing.

Models may only push risk in the sensible direction, so a late payment can never lower it. In the best model, late payments, length of credit history and years in the job end up with no effect. The other two models use them slightly.

## Limits

- The loans were made in the United States from 2007 to 2010, all for 36 months.
- Credit scores are on the FICO scale (300 to 850). CIBIL (300 to 900) is not the same.
- Money goes in as shares of income, so rupees work, but Indian borrowers may behave differently.
- This is a student project. Do not use it to decide a real loan.

## Accounts and privacy

Accounts and checks are kept in `private/smartcredit.db` on your computer, which Git ignores. Passwords are stored as salted scrypt hashes.

## Data

`data/loans.csv` comes from LendingClub's public loan records, joined from two public copies. Names, job titles, descriptions and postcodes are not included.

## Built with

Python, FastAPI, scikit-learn, pandas, SQLite, ReportLab and yfinance. The front end is plain HTML, CSS and JavaScript, with a WebGL2 engine written for this app.
