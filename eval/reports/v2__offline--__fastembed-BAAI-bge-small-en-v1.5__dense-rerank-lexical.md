# Eval report: golden v2

- run at: 2026-12-17T05:39:58+00:00 (commit `b89c009`)
- LLM: `offline` / `-` (answerer: ExtractiveAnswerer)
- embeddings: `fastembed:BAAI/bge-small-en-v1.5`, store: `pgvector`, top_k=5
- retrieval: mode `dense`, reranker `lexical`, query rewrite False
- tesseract available: True

| metric | value |
|---|---|
| retrieval hit@1 | 0.925 |
| retrieval hit@5 | 1.0 |
| retrieval MRR | 0.952 |
| answer accuracy (answerable) | 0.575 |
| fact recall | 0.6 |
| citation accuracy | 0.65 |
| refusal accuracy (unanswerable) | 0.4 |
| invoice field accuracy (rules) | 0.958 (23/24) |
| latency p50 / p95 (s) | 0.074 / 0.331 |

## By tag

| tag | n | accuracy |
|---|---|---|
| filtered | 3 | 1.0 |
| identifier | 6 | 0.833 |
| lexical | 14 | 0.857 |
| multi-page | 2 | 0.0 |
| ocr | 1 | 1.0 |
| paraphrase | 13 | 0.154 |
| table | 2 | 0.5 |
| unanswerable | 5 | 0.4 |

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
| k2-01 | no | 1 | - | The documents do not appear to answer this. |
| k2-02 | yes | 1 | kestrel_k2_spec_sheet.pdf p2 | Sensors and Environmental Ratings Specification Value Main camera 48 MP, 1/2-inch sensor Thermal camera 640 x 512 resolu |
| k2-03 | no | 1 | - | The documents do not appear to answer this. |
| k2-04 | yes | 1 | kestrel_k2_spec_sheet.pdf p3 | Replace the battery after 300 charge cycles or when the app reports reduced health. |
| k2-05 | yes | 1 | kestrel_k2_spec_sheet.pdf p3 | The K2 is covered by a 24-month limited warranty. |
| inv-01 | yes | 1 | invoice_INV-2041.pdf p1 | INVOICE INV-2041 Vendor: Brightline Office Supply Bill to: Halden Robotics, 12 Fjord Street, Example City Invoice number |
| inv-02 | yes | 1 | invoice_INV-2042_scanned.pdf p1 | INVOICE INV-2042 Vendor: Corvid Cloud Services Bill to: Halden Robotics, 12 Fjord Street; Example City Invoice number: I |
| neg-01 | no | - | halden_employee_handbook.pdf p1 | Halden Robotics Employee Handbook Version 3.2. |
| neg-02 | yes | - | - | The documents do not appear to answer this. |
| neg-03 | no | - | halden_employee_handbook.pdf p2 | Paid Time Off Full-time employees receive 22 days of annual leave per calendar year. |
| it-01 | yes | 1 | halden_it_service_guide.pdf p2 | Error VPN-417 means the device certificate has expired; renew it in the account portal under Devices, Renew certificate. |
| it-02 | yes | 1 | halden_it_service_guide.pdf p3 | To get deleted files back, open a ticket in category RESTORE. |
| it-03 | yes | 1 | halden_it_service_guide.pdf p2 | After 5 failed sign-in attempts an account is locked for 30 minutes. |
| it-04 | no | 1 | - | The documents do not appear to answer this. |
| it-05 | no | 4 | - | The documents do not appear to answer this. |
| it-06 | no | 1 | - | The documents do not appear to answer this. |
| it-07 | no | 2 | halden_it_service_guide.pdf p2 | After 5 failed sign-in attempts an account is locked for 30 minutes. |
| it-08 | no | 1 | - | The documents do not appear to answer this. |
| it-09 | yes | 1 | halden_it_service_guide.pdf p2 | Error VPN-502 means the gateway is overloaded; connect to the secondary gateway gw2.halden.example instead. |
| rn-01 | yes | 1 | kestrel_field_app_release_notes.pdf p2 | Version 4.2.1 (2026-05-12) Fixes a crash when the battery health screen was opened during a firmware update (issue KF-11 |
| rn-02 | no | 1 | kestrel_field_app_release_notes.pdf p3 | Known issue: on iOS 17 the live stream may stop after 20 minutes (issue KF-1150). |
| rn-03 | no | 1 | - | The documents do not appear to answer this. |
| rn-04 | no | 3 | - | The documents do not appear to answer this. |
| inv-03 | yes | 1 | invoice_INV-2043.pdf p1 | INVOICE INV-2043 Vendor: Ledgerly Software Bill to: Halden Robotics, 12 Fjord Street, Example City Invoice number: INV-2 |
| inv-04 | yes | 1 | invoice_INV-2043.pdf p1 | INVOICE INV-2043 Vendor: Ledgerly Software Bill to: Halden Robotics, 12 Fjord Street, Example City Invoice number: INV-2 |
| k2-06 | no | 1 | kestrel_k2_spec_sheet.pdf p1 | Maximum flight time is 41 minutes with the standard battery, and maximum horizontal speed is 72 km/h. |
| hb-14 | no | 1 | - | The documents do not appear to answer this. |
| flt-01 | yes | 1 | invoice_INV-2043.pdf p1 | INVOICE INV-2043 Vendor: Ledgerly Software Bill to: Halden Robotics, 12 Fjord Street, Example City Invoice number: INV-2 |
| flt-02 | yes | 1 | invoice_INV-2041.pdf p1 | INVOICE INV-2041 Vendor: Brightline Office Supply Bill to: Halden Robotics, 12 Fjord Street, Example City Invoice number |
| flt-03 | yes | 1 | halden_it_service_guide.pdf p1 | P3 (a single user is affected): first response within 1 business day. |
| neg-04 | yes | - | - | The documents do not appear to answer this. |
| neg-05 | no | - | kestrel_field_app_release_notes.pdf p1 | Kestrel Field App - Release Notes The Kestrel Field app is fictional and is used to fly the Kestrel K2 drone. |
