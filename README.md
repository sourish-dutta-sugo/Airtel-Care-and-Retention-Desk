# Airtel Care and Retention Desk

## How to run

Run these commands from the repository root, in order:

```text
python generate_data.py
python -c "from part_a_clean import main; main()"
python build_db.py
python run_queries.py
python -c "from part_b_reconcile import main; main()"
python part_c_stats.py
pytest -q tests/test_charts.py
python part_d_model.py
python part_e_extract.py
python rag.py
python guards.py
python -c "from part_e_queue import main; main()"
pytest -q tests/test_app.py
```

## Answers

A-1. Tenure had 90 missing values, monthly charges had 60 missing values and support calls had 25 missing values. Negative charges, out-of-range tenure and inconsistent billing also needed cleaning because they would create false plan or cost signals. Invalid signup dates were 18, but they affect fewer model features.

A-2. Plan median imputation was used. Its MAE was 50.25 Rupees, compared with 194.38 Rupees for the global mean and 187.15 Rupees for the global median in `outputs/imputation_experiment.csv`. The plan median is therefore 144.13 Rupees cheaper than the global mean per sample. Global median would be better if plan information were absent or plan categories were unreliable.

B-1. I would use DuckDB for the 100 million row nightly analytics job because its columnar engine suits large scans and window queries. On this small dataset SQLite took 0.0063 seconds for q07 and 0.0228 for q08, pandas took 0.0102 and 0.0066, and DuckDB took 0.0084 and 0.0580 (`outputs/engine_comparison.csv`); these timings do not prove scale. UNION ALL returned 1,501 distinct category memberships, while UNION returned 1,261 distinct subscribers and INTERSECT returned 240 (`outputs/sql_q05_set_operations.csv`). Use UNION ALL to count category memberships and UNION to count distinct subscribers.

B-2. The foreign key on plans stopped P99, preventing a subscriber from pointing to an invalid plan. The duplicate primary key stopped S0001 from being inserted twice, preventing ambiguous joins. The unique phone constraint stopped reuse of an existing phone, preventing one identity from merging two subscribers. The not-null name constraint stopped an unnamed subscriber, which would break contact workflows. The subscriber foreign key stopped an orphan ticket, preventing a ticket without a valid account.

C-1. T1 rejected a mean of 24 hours and showed an observed mean of 26.07 hours. T2 failed to reject equal weekday and weekend means. T3 rejected equal agent resolution hours before and after training. T4 rejected equal resolution means across Bengaluru, Delhi, Hyderabad and Mumbai. T5 rejected independence between city and channel mix.

C-2. The measured Type I rates were about 0.0685 for 40 tickets and 0.0555 for 160 tickets. Power at a true mean of 28 hours was about 0.740 for 40 tickets and 0.892 for 160 tickets, based on `outputs/error_rates.csv`. Moving from 40 to 160 tickets adds 120 tickets to review per study.

C-3. The city bar chart gives care operations a single 0.01 to 0.05 hour comparison across the four metros. The histogram gives analysts a distribution view of resolution time, including the long tail. The correlation heatmap gives model reviewers a compact view of numeric feature relationships.

C-4. The 1.5-times IQR rule was used for manual review. It flags 160 slow tickets in `outputs/outliers.csv`. The 1.0-times IQR rule sends 254 tickets but is looser and creates more review work. The 3.0-times IQR rule sends 34 and misses more moderate slow cases.

D-1. `retention_offer_declined` and `cancellation_reason` leak information because both are recorded during or after cancellation. A prediction made earlier would not have those values and would score too optimistically. The production check is to verify every feature timestamp and forbid fields updated after the prediction label.

D-2. The logistic regression was chosen. It had a cross-validated AUC of 0.878 and cross-validated F1 of 0.545, and it is faster and easier to explain than trees. Random forests reached 0.851 AUC or less and 0.98 to 1.00 training accuracy, while unlimited trees overfit with 1.00 training accuracy and lower cross-validation accuracy. The chosen model costs some nonlinear detail.

D-3. The plain logistic model used no imbalance correction. It had accuracy 0.885 but recall 0.348. Class weighting raised recall to 0.758 and reduced accuracy to 0.791. SMOTE reached recall 0.742 and accuracy 0.793. Use class weighting when missed churners cost more than extra calls.

D-4. The threshold 0.30 maximized net value at 27,160 Rupees on the test set. The 0.25 threshold maximized F1 at 0.544 and net value 26,700 Rupees. At an INR 1,000 contact cost, the threshold rose to 0.70 in the test grid, for a net value of 8,880 Rupees. Lower costs favor more outreach.

E-1. The second extraction attempt raised accepted tickets from 230 to 293 and cost 41,563 prompt characters across the run. The third attempt added no accepted tickets and cost 4,100 more characters. Max attempts 2 was shipped. The 7 remaining rejects are JSON parse failures. Prompt cleaning reduced text from 30,747 to 28,469 characters, a 7.41 percent saving.

E-2. Raising the retrieval threshold removed wrong answers but increased over-refusals. Article chunks with k=3 and threshold 0.30 gave 19 correct answers and no wrong answers. Window chunks with k=3 produced more wrong answers because neighboring chunks split article context. The selected article configuration uses 29 correct answers or refusals. The offline embedding matches shared words, not meaning, which limits the 0.70 article hit rate.

E-3. The empty and length guards stop accidental or excessive input. The keyword guard stops common instruction injection phrases. The repeated-character guard stops malformed shouting. The data-not-instruction sentence stopped injected commands. It does not stop adversarial paraphrases or every prompt attack. Ablation measured 16 hallucinations and 4 obeyed injections for bare prompts, and 0 of each for six-rule prompts.

E-4. The risk-aware queue raised the selected-subscriber churn rate from 0.12 to 0.6087 and achieved lift 4.39. It pushed down 17 Low-band tickets that the urgency-only queue included. Use urgency-only when urgent service obligations or regulated response times outweigh the churn gain.

## Trade-off ledger

| alternatives compared | measured numbers and file | choice | what it costs |
|---|---|---|---|
| A-2: global mean, global median, plan median | 194.38, 187.15, 50.25 Rupees MAE in `outputs/imputation_experiment.csv` | Plan median | Less accuracy when plans differ little or plan IDs are wrong |
| B-1: SQLite, pandas, DuckDB; UNION and UNION ALL | q07/q08 timings 0.0063/0.0228, 0.0102/0.0066 and 0.0084/0.0580 seconds in `outputs/engine_comparison.csv`; 1,501 vs 1,261 rows in `outputs/sql_q05_set_operations.csv` | DuckDB and UNION for distinct counts | Small-table timings do not prove 100-million-row speed |
| C-2: 40 and 160 tickets per study | Type I 0.0685 and 0.0555; power 0.740 and 0.892 in `outputs/error_rates.csv` | 160 tickets | 120 more tickets reviewed per study |
| C-4: IQR 1.0, 1.5, 3.0 | 254, 160 and 34 in `outputs/outliers.csv` | IQR 1.5 | Misses 126 tickets compared with 1.0 rule |
| D-2: logistic, decision trees, random forests | Logistic AUC 0.878; forests train 0.98 to 1.00 in `outputs/model_comparison.csv` | Logistic regression | Misses nonlinear interactions |
| D-3: plain, balanced, SMOTE | Recall 0.348, 0.758, 0.742 in `outputs/imbalance_comparison.csv` | Class weight as fallback | Accuracy drops from 0.885 to 0.791 |
| D-4: threshold grid | Maximum net 27,160 Rupees at 0.30 in `outputs/threshold_table.csv` | 0.30 | At 0.25 F1 improves; 0.30 balances value |
| E-1: one, two, three attempts | 230, 293, 293 accepted in `outputs/extraction_tradeoff.csv` | Two attempts | 63 extra accepted calls and 41,563 prompt characters |
| E-2: article/window and k/threshold grid | 0 wrong answers, article k=3 threshold 0.30 in `outputs/retrieval_eval.csv` | Article k=3 threshold 0.30 | Leaves 11 answerable questions over-refused |
| E-4: urgency-only and risk-aware queues | 0.12, 0.6087 churn rate in `outputs/queue_evaluation.json` | Risk-aware | Pushes down 17 Low-band tickets |

## Decision memo

Use a logistic churn model with threshold 0.30 for the first outreach list. The model has 0.8727 out-of-fold AUC, and this threshold produced 27,160 Rupees of test net value. Put urgent extracted tickets first, then use High and Medium churn bands.

Use two extraction attempts and a maximum of 293 parsed tickets. The extraction trade-off is 293 accepted tickets, 7 parse rejects and 1.2333 calls per ticket. Use article retrieval, k=3 and threshold 0.30; it produced no wrong answers in the offline grid.

Three risks are primary. The data is synthetic, so real-world behavior may differ. The language and embedding models are stand-ins; the embedding matches shared words rather than meaning. The churn label and leak-sensitive fields arrive through the cancellation process, so production timestamps must be checked.