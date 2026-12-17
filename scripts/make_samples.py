"""Generate the synthetic sample PDFs used by tests, demos and the eval golden set.

Every company, product, person and number in these documents is invented.
Run:  uv run python scripts/make_samples.py

Outputs (in data/samples/):
  halden_employee_handbook.pdf         6 pages, text layer
  kestrel_k2_spec_sheet.pdf            3 pages, text layer, includes a table
  invoice_INV-2041.pdf                 1 page, text layer
  invoice_INV-2042_scanned.pdf         1 page, image only (simulated scan, needs OCR)
  added for golden set v2 (retrieval eval):
  halden_it_service_guide.pdf          4 pages, text layer; shares vocabulary with the handbook
  kestrel_field_app_release_notes.pdf  3 pages, text layer; version numbers and issue ids
  invoice_INV-2043.pdf                 1 page, text layer

Existing files are left untouched, so document ids (content hashes) stay stable: the text PDFs
are byte-for-byte reproducible, but the simulated scan is not. Delete a file to regenerate it.
"""

from __future__ import annotations

import io
import random
from pathlib import Path

import pypdfium2 as pdfium
from PIL import ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parents[1] / "data" / "samples"
styles = getSampleStyleSheet()
H1, H2, BODY = styles["Title"], styles["Heading2"], styles["BodyText"]


def _build(path: Path, pages: list[list]) -> None:
    story: list = []
    for i, page in enumerate(pages):
        story.extend(page)
        if i < len(pages) - 1:
            story.append(PageBreak())
    # invariant=1 makes the output byte-for-byte reproducible (no timestamps / random ids)
    SimpleDocTemplate(str(path), pagesize=A4, title=path.stem, invariant=1).build(story)


def p(text: str) -> Paragraph:
    return Paragraph(text, BODY)


def handbook() -> None:
    pages = [
        [
            Paragraph("Halden Robotics Employee Handbook", H1),
            p("Version 3.2. Halden Robotics is a fictional company used for demonstration purposes."),
            Paragraph("1. Introduction", H2),
            p(
                "This handbook summarises the policies that apply to all employees of Halden Robotics. "
                "Where a local employment contract differs from this handbook, the contract takes precedence."
            ),
            Paragraph("2. Working Hours", H2),
            p(
                "The standard working week is 40 hours. Core hours are 10:00 to 15:00 local time, "
                "during which all employees are expected to be available for meetings. "
                "Outside core hours, employees may arrange their schedule with their manager."
            ),
        ],
        [
            Paragraph("3. Paid Time Off", H2),
            p(
                "Full-time employees receive 22 days of annual leave per calendar year. "
                "Annual leave accrues at 1.83 days per month of service."
            ),
            p(
                "Up to 5 unused days of annual leave may be carried over into the next year. "
                "Carried-over days must be used by March 31, after which they expire."
            ),
            Paragraph("4. Sick Leave", H2),
            p(
                "Employees receive 10 days of paid sick leave per year. "
                "A doctor's note is required after 3 consecutive days of sick leave."
            ),
        ],
        [
            Paragraph("5. Remote Work", H2),
            p(
                "Employees may work remotely for up to 3 days per week. "
                "A fully remote arrangement requires written approval from a Vice President."
            ),
            p(
                "New employees receive a one-time home office stipend of $600. "
                "Internet costs are reimbursed at $45 per month for employees who work remotely at least one day per week."
            ),
        ],
        [
            Paragraph("6. Expenses and Travel", H2),
            p(
                "Expense claims must be submitted within 30 days of the purchase using the Ledgerly expense tool. "
                "Receipts are required for any single expense above $25."
            ),
            p(
                "Flights under 6 hours are booked in economy class. "
                "The meal per diem is $75 for domestic travel and $110 for international travel."
            ),
            p("Any single expense above $1,500 requires prior approval from the employee's manager."),
        ],
        [
            Paragraph("7. Information Security", H2),
            p(
                "Passwords must be at least 14 characters long, and multi-factor authentication is mandatory "
                "for all company systems. Company laptops use full-disk encryption."
            ),
            p(
                "Security incidents, including lost devices and suspected phishing, must be reported to "
                "security@halden.example within 1 hour of discovery."
            ),
            p("Data is classified into four levels: Public, Internal, Confidential and Restricted."),
        ],
        [
            Paragraph("8. Benefits", H2),
            p("Halden Robotics matches employee 401(k) contributions up to 4% of base salary."),
            p("Primary and secondary caregivers receive 16 weeks of fully paid parental leave."),
            p(
                "Each employee has a learning and development budget of $1,200 per year for courses, "
                "books and conferences."
            ),
        ],
    ]
    _build(OUT / "halden_employee_handbook.pdf", pages)


def spec_sheet() -> None:
    table = Table(
        [
            ["Specification", "Value"],
            ["Main camera", "48 MP, 1/2-inch sensor"],
            ["Thermal camera", "640 x 512 resolution"],
            ["Ingress protection", "IP54"],
            ["Operating temperature", "-10 to 45 degrees Celsius"],
            ["Maximum wind resistance", "12 m/s"],
        ],
        colWidths=[200, 220],
    )
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ]
        )
    )
    pages = [
        [
            Paragraph("Kestrel K2 Inspection Drone - Specification Sheet", H1),
            p("The Kestrel K2 is a fictional quadcopter designed for infrastructure inspection."),
            Paragraph("Overview", H2),
            p(
                "Takeoff weight is 1.9 kg. Maximum flight time is 41 minutes with the standard battery, "
                "and maximum horizontal speed is 72 km/h."
            ),
            p("The K2 is controlled with the Kestrel Field app on Android and iOS."),
        ],
        [Paragraph("Sensors and Environmental Ratings", H2), table],
        [
            Paragraph("Battery and Maintenance", H2),
            p("The intelligent flight battery has a capacity of 6,200 mAh and charges fully in 75 minutes."),
            p("Replace the battery after 300 charge cycles or when the app reports reduced health."),
            p("Firmware updates are released quarterly. The K2 is covered by a 24-month limited warranty."),
        ],
    ]
    _build(OUT / "kestrel_k2_spec_sheet.pdf", pages)


def invoice(
    path: Path,
    *,
    vendor: str,
    number: str,
    date: str,
    due: str,
    items: list[tuple[str, int, float]],
    tax_rate: float,
) -> None:
    subtotal = sum(q * price for _, q, price in items)
    tax = round(subtotal * tax_rate, 2)
    total = round(subtotal + tax, 2)
    rows = [["Description", "Qty", "Unit price", "Amount"]]
    rows += [[d, str(q), f"${u:,.2f}", f"${q * u:,.2f}"] for d, q, u in items]
    table = Table(rows, colWidths=[220, 50, 90, 90])
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey)]))
    page = [
        Paragraph(f"INVOICE {number}", H1),
        p(f"Vendor: {vendor}"),
        p("Bill to: Halden Robotics, 12 Fjord Street, Example City"),
        p(f"Invoice number: {number}"),
        p(f"Invoice date: {date}"),
        p(f"Due date: {due}"),
        Spacer(1, 12),
        table,
        Spacer(1, 12),
        p(f"Subtotal: ${subtotal:,.2f}"),
        p(f"Tax ({tax_rate:.0%}): ${tax:,.2f}"),
        p(f"Total due: ${total:,.2f}"),
    ]
    _build(path, [page])


def it_service_guide() -> None:
    pages = [
        [
            Paragraph("Halden Robotics IT Service Desk Guide", H1),
            p("Version 1.4, published 2026-05-20. Halden Robotics is a fictional company."),
            Paragraph("1. Contacting the Service Desk", H2),
            p(
                "The IT service desk is reachable at helpdesk@halden.example or on extension 4400. "
                "It is staffed from 08:00 to 18:00 on weekdays. Outside those hours, urgent outages are "
                "handled by the on-call engineer, who is paged through the emergency line +00 555 0199."
            ),
            Paragraph("2. Ticket Priorities", H2),
            p(
                "P1 (company-wide outage): first response within 15 minutes, resolution target 4 hours. "
                "P2 (a whole team is blocked): first response within 1 hour. "
                "P3 (a single user is affected): first response within 1 business day. "
                "P4 (requests and questions): first response within 3 business days."
            ),
        ],
        [
            Paragraph("3. Accounts and Sign-in", H2),
            p(
                "Password resets are self-service in the account portal at id.halden.example. "
                "After 5 failed sign-in attempts an account is locked for 30 minutes. "
                "Hardware security keys are issued to all engineers."
            ),
            Paragraph("4. VPN", H2),
            p(
                "The VPN client is Tunnelbird. Error VPN-417 means the device certificate has expired; "
                "renew it in the account portal under Devices, Renew certificate. "
                "Error VPN-502 means the gateway is overloaded; connect to the secondary gateway "
                "gw2.halden.example instead."
            ),
        ],
        [
            Paragraph("5. Laptops", H2),
            p(
                "The standard engineering laptop is the Corvane X14 with 32 GB of RAM. "
                "Laptops are refreshed every 36 months. A damaged laptop is replaced from the spare pool "
                "within 2 business days. Installing software that is not in the catalogue requires a "
                "ticket in category SW-REQ."
            ),
            Paragraph("6. Backups", H2),
            p(
                "Home folders on company laptops are backed up nightly at 02:00. Backups are kept for "
                "90 days. To get deleted files back, open a ticket in category RESTORE."
            ),
        ],
        [
            Paragraph("7. Leaving the Company", H2),
            p(
                "Accounts are disabled at 17:00 on the employee's last working day. "
                "Company laptops must be returned within 5 working days; an unreturned laptop is charged "
                "to the departing employee at its residual value."
            ),
        ],
    ]
    _build(OUT / "halden_it_service_guide.pdf", pages)


def release_notes() -> None:
    pages = [
        [
            Paragraph("Kestrel Field App - Release Notes", H1),
            p("The Kestrel Field app is fictional and is used to fly the Kestrel K2 drone."),
            Paragraph("Version 4.3.0 (2026-07-01)", H2),
            p(
                "Adds automatic waypoint missions for bridge inspection. Adds export of thermal images "
                "in radiometric JPEG (R-JPEG) format. The minimum supported Android version is now "
                "Android 12."
            ),
        ],
        [
            Paragraph("Version 4.2.1 (2026-05-12)", H2),
            p(
                "Fixes a crash when the battery health screen was opened during a firmware update "
                "(issue KF-1187). Fixes the thermal colour palette not being kept between sessions "
                "(issue KF-1203). Improves map tile caching for offline use: up to 2 GB of map tiles "
                "can now be stored on the device."
            ),
        ],
        [
            Paragraph("Version 4.2.0 (2026-04-08)", H2),
            p(
                "Introduces geofencing: no-fly zones can be imported from KML files. Adds live "
                "streaming to RTMP servers at up to 1080p."
            ),
            p(
                "Known issue: on iOS 17 the live stream may stop after 20 minutes (issue KF-1150). "
                "Workaround: restart the stream from the camera menu."
            ),
        ],
    ]
    _build(OUT / "kestrel_field_app_release_notes.pdf", pages)


def simulate_scan(src: Path, dst: Path, seed: int = 7) -> None:
    """Render a PDF page to an image, degrade it like a scanner would, save as image-only PDF."""
    rng = random.Random(seed)
    page = pdfium.PdfDocument(str(src))[0]
    img = page.render(scale=200 / 72).to_pil().convert("L")
    img = img.rotate(0.7, expand=True, fillcolor=255).filter(ImageFilter.GaussianBlur(0.6))
    px = img.load()
    w, h = img.size
    for _ in range(w * h // 400):  # light salt-and-pepper noise
        px[rng.randrange(w), rng.randrange(h)] = rng.choice((0, 255))
    buf = io.BytesIO()
    img.save(buf, format="PDF", resolution=200.0)
    dst.write_bytes(buf.getvalue())
    src.unlink()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    def missing(name: str) -> bool:
        if (OUT / name).exists():
            print(f"kept  data/samples/{name} (delete it to regenerate)")
            return False
        return True

    if missing("halden_employee_handbook.pdf"):
        handbook()
    if missing("kestrel_k2_spec_sheet.pdf"):
        spec_sheet()
    if missing("invoice_INV-2041.pdf"):
        invoice(
            OUT / "invoice_INV-2041.pdf",
            vendor="Brightline Office Supply",
            number="INV-2041",
            date="2026-03-14",
            due="2026-04-13",
            tax_rate=0.08,
            items=[
                ("Ergonomic office chair", 4, 289.00),
                ("Standing desk frame", 2, 410.50),
                ("Monitor arm", 6, 74.25),
            ],
        )
    if missing("invoice_INV-2042_scanned.pdf"):
        tmp = OUT / "_tmp_inv_2042.pdf"
        invoice(
            tmp,
            vendor="Corvid Cloud Services",
            number="INV-2042",
            date="2026-04-02",
            due="2026-05-02",
            tax_rate=0.0,
            items=[
                ("Managed Postgres instance (April)", 1, 640.00),
                ("Object storage, 2 TB", 2, 46.00),
                ("Support plan", 1, 199.00),
            ],
        )
        simulate_scan(tmp, OUT / "invoice_INV-2042_scanned.pdf")
    if missing("halden_it_service_guide.pdf"):
        it_service_guide()
    if missing("kestrel_field_app_release_notes.pdf"):
        release_notes()
    if missing("invoice_INV-2043.pdf"):
        invoice(
            OUT / "invoice_INV-2043.pdf",
            vendor="Ledgerly Software",
            number="INV-2043",
            date="2026-06-18",
            due="2026-07-18",
            tax_rate=0.08,
            items=[
                ("Ledgerly Expense annual licence (per seat)", 85, 48.00),
                ("Onboarding workshop", 1, 650.00),
            ],
        )
    for f in sorted(OUT.glob("*.pdf")):
        print(f"have  {f.relative_to(OUT.parents[1])}")


if __name__ == "__main__":
    main()
