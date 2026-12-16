# Eval report: golden v1

- run at: 2026-12-16T16:45:32+00:00 (commit `e8ed4ee`)
- LLM: `offline` / `-` (answerer: ExtractiveAnswerer)
- embeddings: `fastembed:BAAI/bge-small-en-v1.5`, store: `pgvector`, top_k=5
- tesseract available: True

| metric | value |
|---|---|
| retrieval hit@1 | 0.8 |
| retrieval hit@5 | 1.0 |
| retrieval MRR | 0.883 |
| answer accuracy (answerable) | 0.65 |
| fact recall | 0.675 |
| citation accuracy | 0.7 |
| refusal accuracy (unanswerable) | 0.333 |
| invoice field accuracy (rules) | 0.938 (15/16) |
| latency p50 / p95 (s) | 0.029 / 0.061 |

## By tag

| tag | n | accuracy |
|---|---|---|
| lexical | 12 | 0.833 |
| ocr | 1 | 1.0 |
| paraphrase | 6 | 0.333 |
| table | 2 | 0.5 |
| unanswerable | 3 | 0.333 |

## Per question

| id | correct | retrieval rank | cited | answer |
|---|---|---|---|---|
| hb-01 | yes | 1 | halden_employee_handbook.pdf p2 | Paid Time Off Full-time employees receive 22 days of annual leave per calendar year. |
| hb-02 | no | 1 | halden_employee_handbook.pdf p2 | Up to 5 unused days of annual leave may be carried over into the next year. |
| hb-03 | yes | 1 | halden_employee_handbook.pdf p2 | A doctor's note is required after 3 consecutive days of sick leave. |
| hb-04 | yes | 1 | halden_employee_handbook.pdf p3 | Remote Work Employees may work remotely for up to 3 days per week. |
| hb-05 | no | 1 | - | The documents do not appear to answer this. |
| hb-06 | yes | 1 | halden_employee_handbook.pdf p4 | Expenses and Travel Expense claims must be submitted within 30 days of the purchase using the Ledgerly expense tool. |
| hb-07 | no | 1 | - | The documents do not appear to answer this. |
| hb-08 | yes | 1 | halden_employee_handbook.pdf p4 | Any single expense above $1,500 requires prior approval from the employee's manager. |
| hb-09 | no | 1 | - | The documents do not appear to answer this. |
| hb-10 | no | 1 | - | The documents do not appear to answer this. |
| hb-11 | yes | 1 | halden_employee_handbook.pdf p6 | Benefits Halden Robotics matches employee 401(k) contributions up to 4% of base salary. |
| hb-12 | yes | 1 | halden_employee_handbook.pdf p6 | Primary and secondary caregivers receive 16 weeks of fully paid parental leave. |
| hb-13 | yes | 1 | halden_employee_handbook.pdf p1 | Core hours are 10:00 to 15:00 local time, during which all employees are expected to be available for meetings. |
| k2-01 | no | 2 | - | The documents do not appear to answer this. |
| k2-02 | yes | 3 | kestrel_k2_spec_sheet.pdf p2 | Sensors and Environmental Ratings Specification Value Main camera 48 MP, 1/2-inch sensor Thermal camera 640 x 512 resolu |
| k2-03 | no | 3 | - | The documents do not appear to answer this. |
| k2-04 | yes | 1 | kestrel_k2_spec_sheet.pdf p3 | Replace the battery after 300 charge cycles or when the app reports reduced health. |
| k2-05 | yes | 1 | kestrel_k2_spec_sheet.pdf p3 | The K2 is covered by a 24-month limited warranty. |
| inv-01 | yes | 2 | invoice_INV-2041.pdf p1 | INVOICE INV-2041 Vendor: Brightline Office Supply Bill to: Halden Robotics, 12 Fjord Street, Example City Invoice number |
| inv-02 | yes | 1 | invoice_INV-2042_scanned.pdf p1 | INVOICE INV-2042 Vendor: Corvid Cloud Services Bill to: Halden Robotics, 12 Fjord Street; Example City Invoice number: I |
| neg-01 | no | - | halden_employee_handbook.pdf p1 | Halden Robotics Employee Handbook Version 3.2. |
| neg-02 | yes | - | - | The documents do not appear to answer this. |
| neg-03 | no | - | halden_employee_handbook.pdf p2 | Paid Time Off Full-time employees receive 22 days of annual leave per calendar year. |
