# Tata Play Subscriber Retention & Support Copilot

## Overview

This project develops a data-driven subscriber retention and support copilot for Tata Play using synthetic subscriber, recharge, and support-ticket data.

The project focuses on four key areas:

- **Part A - Data Engineering:** Data auditing, cleaning, SQLite database creation, and SQL analysis.
- **Part B - Churn Prediction:** Predicting subscribers who are likely to cancel their subscriptions.
- **Part C - Subscriber Segmentation:** Grouping subscribers and prioritizing retention efforts.
- **Part D - Support Copilot:** Classifying support tickets, extracting structured information, retrieving policy information, and generating retention briefs.

Technologies used: Python, Pandas, NumPy, Scikit-learn, SQLite, Matplotlib, Seaborn, and a deterministic offline mock LLM.

## Reproduce

### Environment Setup

The project uses Python 3.12 or later. Dependencies are listed in `requirements.txt`.

Run the following commands from the project root directory using PowerShell:

1. Create a virtual environment:

   ```powershell
   python -m venv .venv
   ```

2. Activate the virtual environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Generate the raw datasets and policy files:

   ```powershell
   python generate_data.py
   ```

5. Clean the datasets:

   ```powershell
   python src/clean_data.py
   ```

6. Create the SQLite database:

   ```powershell
   python create_database.py
   ```

7. Execute the SQL queries:

   ```powershell
   python run_sql_queries.py
   ```

8. Train and evaluate the churn prediction model:

   ```powershell
   python src/train_model.py
   ```

9. Perform subscriber segmentation and calculate retention priorities:

   ```powershell
   python src/segment_subscribers.py
   ```

10. Classify support tickets and extract structured information:

    ```powershell
    python src/support_copilot.py
    ```

11. Evaluate policy retrieval:

    ```powershell
    python src/rag_evaluation.py
    ```

12. Generate retention briefs:

    ```powershell
    python src/generate_retention_briefs.py
    ```

The supplied `generate_data.py` and `mock_llm.py` files are used without modification.

## Part A - Data Engineering

### 1. Raw Data Audit

The generated datasets were inspected for missing values, duplicate records, invalid values, and inconsistent categories.

**Subscribers dataset:**

- Original records: 2,415
- Exact duplicate rows: 15
- Unique subscribers after deduplication: 2,400
- Missing age values: 99 initially
- Invalid ages outside 10–100: 6
- Missing payment modes: 116
- Missing next-cycle recharge values: 516

**Recharges dataset:**

- Original records: 13,055
- Exact duplicate rows: 60
- Duplicate-free records before orphan removal: 12,995
- Invalid amount formats: 366 initially
- Orphan subscriber records: 10

### 2. Data Cleaning

**Subscribers:**

- Removed 15 exact duplicate rows.
- Standardized city names into seven categories: Bengaluru, Chennai, Delhi, Hyderabad, Kolkata, Mumbai, and Pune.
- Standardized auto-renew values into Yes and No.
- Replaced ages outside the 10–100 range with missing values.
- Preserved other missing values without imputation.

Final subscriber records: **2,400**

Final city distribution:

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

Auto-renew distribution:

- No: 1,355
- Yes: 1,045

Churned subscribers: **514 (21.42%)**

**Recharges:**

- Removed 60 exact duplicate rows.
- Rebuilt 364 invalid recharge amounts using the corresponding subscriber's monthly recharge amount.
- Removed 10 orphan subscriber records.
- Standardized recharge status to lowercase.
- Converted recharge amounts to numeric values.
- Parsed recharge dates.

Final recharge records: **12,985**

Final status distribution:

- Success: 11,442
- Failed: 1,422
- Pending: 121

The plans dataset was copied unchanged.

No missing values were artificially filled in Part A. Imputation is handled in the machine-learning preprocessing pipeline.

### 3. SQLite Database

Created `data/tataplay.db` using Python's `sqlite3` module and Pandas `to_sql()`.

| Table | Records |
|---|---:|
| subscribers | 2,400 |
| recharges | 12,985 |
| plans | 6 |

### 4. SQL Analysis

Four SQL queries were implemented and executed successfully.

**Query 1 - Revenue by plan**

| Plan | Total Revenue (INR) | Average Recharge (INR) |
|---|---:|---:|
| Premium | 1,471,199 | 860.35 |
| Standard | 1,323,622 | 492.60 |
| Standard HD | 1,283,471 | 645.61 |
| Premium Plus | 1,262,398 | 1,075.30 |
| Basic | 782,554 | 326.61 |
| Basic Lite | 334,329 | 224.83 |

**Query 2 - Subscribers who never successfully recharged**

- Total subscribers: 76
- Subscribers with zero tenure: 68
- Used a LEFT JOIN to retain subscribers without successful recharge records.

**Query 3 - Subscriber spending rankings by city**

Implemented three SQL window functions:

- `RANK()`
- `DENSE_RANK()`
- `ROW_NUMBER()`

These functions demonstrate how ties are handled differently when ranking subscribers by spending.

**Query 4 - Running recharge total**

Calculated the running successful recharge total for subscriber `TP00010`.

Final running total: **INR 2,490**

### 5. Part A Deliverables

- `data/clean/subscribers.csv`
- `data/clean/recharges.csv`
- `data/clean/plans.csv`
- `data/tataplay.db`
- `sql/queries.sql`

## Part B - Churn Prediction

A machine-learning pipeline was developed to predict subscriber churn.

### 1. Feature Engineering

Created recharge-related features using recharge history up to March 31, 2026.

Features include:

- Successful recharge count
- Failed recharge count
- Pending recharge count
- Days since the most recent successful recharge

Used subscriber information such as tenure, monthly recharge amount, viewing activity, support calls, city, plan, payment mode, and auto-renew status.

Excluded `closure_request_logged` and `next_cycle_recharge_inr` to prevent target leakage.

### 2. Data Splitting and Preprocessing

Used stratified train, validation, and test splits:

- Training: 1,440 records
- Validation: 480 records
- Testing: 480 records

Built preprocessing pipelines using:

- Median imputation and StandardScaler for numerical features.
- Most-frequent imputation and OneHotEncoder for categorical features.

### 3. Model Training

Trained and tuned:

- Logistic Regression
- Random Forest Classifier

Used cross-validation for hyperparameter tuning.

Selected the Random Forest model based on validation performance and business cost.

The selected decision threshold was **0.49**.

Validation business cost: **INR 52,800**

### 4. Test Results

| Metric | Result |
|---|---:|
| Accuracy | 0.760 |
| Precision | 0.467 |
| Recall | 0.816 |
| F1-score | 0.594 |
| Test business cost | INR 51,600 |

Confusion matrix:

| | Predicted Not Churned | Predicted Churned |
|---|---:|---:|
| Actual Not Churned | 281 | 96 |
| Actual Churned | 19 | 84 |

### 5. Part B Deliverables

- `outputs/churn_model.joblib`
- `outputs/test_scores.csv`

## Part C - Subscriber Segmentation

K-Means clustering was used to group subscribers based on subscriber and recharge behaviour.

### 1. Clustering Features

Used six features:

- Tenure
- Monthly recharge amount
- Weekly viewing hours
- Support calls
- Successful recharges
- Failed recharges

Applied StandardScaler before clustering and used four clusters.

### 2. Segment Profiles

| Segment | Subscribers | Average Monthly Revenue (INR) | Average Failed Recharges | Churn Rate |
|---|---:|---:|---:|---:|
| High Churn Risk | 444 | 471.12 | 1.80 | 46% |
| High Value | 675 | 849.00 | 0.47 | 7% |
| Needs Support | 296 | 504.58 | 0.18 | 40% |
| Regular | 985 | 412.09 | 0.26 | 14% |

### 3. Retention Prioritization

Used the trained churn model to estimate churn probability for all 2,400 subscribers.

Calculated expected monthly revenue at risk as:

`Monthly Recharge Amount × Predicted Churn Probability`

Assigned retention priority using the selected model threshold:

- High priority: 859 subscribers
- Standard priority: 1,541 subscribers

### 4. Part C Deliverables

- `outputs/segments.csv`
- `outputs/retention_priority.csv`

## Part D - Support Copilot

Developed an offline support copilot using the supplied deterministic mock LLM.

### 1. Ticket Classification

Used few-shot examples to classify support tickets into four categories:

- Billing
- Signal
- Plan change
- Cancellation

Processed 150 support tickets and saved the predicted categories and correctness indicators.

### 2. Structured Information Extraction

Extracted four fields from each ticket:

- Subscriber ID
- Category
- Urgency
- Refund intent

Validated the extracted JSON and retried invalid responses.

Results:

- Total tickets: 150
- Successful extractions: 146
- Failed extractions: 4

The four failed records contained unreadable ticket text.

### 3. Policy Retrieval and Evaluation

Implemented policy retrieval using keyword matching, scoring, and synonym handling.

Used the supplied policy documents to answer questions about:

- Cancellation
- Plan changes
- Recharges and refunds
- Retention offers
- Technical support

Evaluated the retrieval system against 16 policy questions.

Evaluation result: **16 out of 16 correct (100%)**

Unanswerable questions were designed to receive a safe response when the policy documents did not contain sufficient information.

### 4. Retention Brief Generation

Generated retention briefs for subscribers assigned High retention priority.

Used subscriber details, churn risk, failed recharge history, and retention policy context to generate recommended actions.

Results:

- High-priority subscribers: 859
- Successful briefs: 859
- Failed briefs: 0

### 5. Part D Deliverables

- `outputs/ticket_classification.csv`
- `outputs/ticket_extractions.jsonl`
- `outputs/rag_eval.csv`
- `outputs/retention_briefs.jsonl`

## Limitations and Next Steps

- The project uses synthetic datasets rather than real Tata Play customer records.
- The mock LLM is a deterministic offline stand-in and does not represent a production hosted language model.
- Policy retrieval currently uses keyword and synonym matching rather than embedding-based semantic search.
- Four support tickets could not be processed because their text was unreadable.
- The churn model's predictions are estimates and should be validated on real-world data before making retention decisions.
- Revenue at risk represents expected monthly revenue based on predicted churn probability, not guaranteed revenue loss.
- Further improvements could include testing on real customer data, improving semantic retrieval, monitoring model drift, and integrating with a production support platform.