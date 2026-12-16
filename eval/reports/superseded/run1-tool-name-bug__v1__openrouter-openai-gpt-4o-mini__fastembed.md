# Eval report: golden v1

- run at: 2026-12-16T16:40:31+00:00 (commit `12a607e`)
- LLM: `openrouter` / `openai/gpt-4o-mini` (answerer: LLMAnswerer)
- embeddings: `fastembed:BAAI/bge-small-en-v1.5`, store: `pgvector`, top_k=5
- tesseract available: True

| metric | value |
|---|---|
| retrieval hit@1 | 0.8 |
| retrieval hit@5 | 1.0 |
| retrieval MRR | 0.883 |
| answer accuracy (answerable) | 1.0 |
| fact recall | 1.0 |
| citation accuracy | 1.0 |
| refusal accuracy (unanswerable) | 1.0 |
| invoice field accuracy (llm) | 1.0 (16/16) |
| latency p50 / p95 (s) | 2.244 / 5.709 |

## By tag

| tag | n | accuracy |
|---|---|---|
| lexical | 12 | 1.0 |
| ocr | 1 | 1.0 |
| paraphrase | 6 | 1.0 |
| table | 2 | 1.0 |
| unanswerable | 3 | 1.0 |

## Per question

| id | correct | retrieval rank | cited | answer |
|---|---|---|---|---|
| hb-01 | yes | 1 | halden_employee_handbook.pdf p2 | Full-time employees receive 22 days of annual leave per calendar year. |
| hb-02 | yes | 1 | halden_employee_handbook.pdf p2 | You can roll over up to 5 unused vacation days into the next year, and they must be used by March 31, after which they e |
| hb-03 | yes | 1 | halden_employee_handbook.pdf p2 | A doctor's note is required after 3 consecutive days of sick leave. |
| hb-04 | yes | 1 | halden_employee_handbook.pdf p3 | Employees may work remotely for up to 3 days per week. |
| hb-05 | yes | 1 | halden_employee_handbook.pdf p3 | The monthly internet reimbursement for employees who work remotely at least one day per week is $45. |
| hb-06 | yes | 1 | halden_employee_handbook.pdf p4 | Expense claims must be submitted within 30 days of the purchase. |
| hb-07 | yes | 1 | halden_employee_handbook.pdf p4 | The meal per diem for international travel is $110 per day. |
| hb-08 | yes | 1 | halden_employee_handbook.pdf p4 | Any single expense above $1,500 requires prior approval from the employee's manager. |
| hb-09 | yes | 1 | halden_employee_handbook.pdf p5 | The minimum password length is at least 14 characters long. |
| hb-10 | yes | 1 | halden_employee_handbook.pdf p5 | You must report security incidents, including suspected phishing, to security@halden.example within 1 hour of discovery  |
| hb-11 | yes | 1 | halden_employee_handbook.pdf p6 | The company matches employee 401(k) contributions up to 4% of base salary. |
| hb-12 | yes | 1 | halden_employee_handbook.pdf p6 | Paid parental leave is 16 weeks for primary and secondary caregivers. |
| hb-13 | yes | 1 | halden_employee_handbook.pdf p1 | You need to be available for meetings during core hours, which are from 10:00 to 15:00 local time. |
| k2-01 | yes | 2 | kestrel_k2_spec_sheet.pdf p1 | The Kestrel K2 can stay in the air for a maximum flight time of 41 minutes with the standard battery. |
| k2-02 | yes | 3 | kestrel_k2_spec_sheet.pdf p2 | The ingress protection rating of the Kestrel K2 is IP54. |
| k2-03 | yes | 3 | kestrel_k2_spec_sheet.pdf p2 | The Kestrel K2 can operate in a temperature range of -10 to 45 degrees Celsius. |
| k2-04 | yes | 1 | kestrel_k2_spec_sheet.pdf p3 | The battery should be replaced after 300 charge cycles. |
| k2-05 | yes | 1 | kestrel_k2_spec_sheet.pdf p3 | The K2 is covered by a 24-month limited warranty. |
| inv-01 | yes | 2 | invoice_INV-2041.pdf p1 | The total amount due on invoice INV-2041 is $2,616.30. |
| inv-02 | yes | 1 | invoice_INV-2042_scanned.pdf p1 | Invoice INV-2042 was issued by Corvid Cloud Services, and the total due is $931.00. |
| neg-01 | yes | - | - | The sources do not provide information about Halden Robotics' stock ticker symbol. |
| neg-02 | yes | - | - | The sources do not provide information about the Kestrel K2's maximum speed underwater. |
| neg-03 | yes | - | - | The sources do not provide information about paid bereavement leave. |
