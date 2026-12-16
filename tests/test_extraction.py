from decimal import Decimal

from docagent.extraction.invoice import (
    Invoice,
    LineItem,
    RuleInvoiceExtractor,
    consistency_warnings,
    extract_invoice,
)


def test_rule_extractor_reads_text_invoice(service):
    doc = next(d for d in service.list_documents() if d.filename == "invoice_INV-2041.pdf")
    result = extract_invoice(service.document_text(doc.id), RuleInvoiceExtractor())
    inv = result.invoice
    assert inv.vendor == "Brightline Office Supply"
    assert inv.invoice_number == "INV-2041"
    assert str(inv.invoice_date) == "2026-03-14"
    assert inv.total == Decimal("2616.30") and inv.subtotal == Decimal("2422.50")
    assert len(inv.line_items) == 3
    assert result.warnings == []


def test_consistency_check_catches_wrong_totals():
    inv = Invoice(
        subtotal="100.00",
        tax="10.00",
        total="100.00",
        line_items=[LineItem(description="a", quantity=1, unit_price=90, amount=90)],
    )
    warnings = consistency_warnings(inv)
    assert any("line items sum" in w for w in warnings)
    assert any("!= total" in w for w in warnings)


def test_money_strings_are_parsed():
    assert Invoice(total="$1,234.50").total == Decimal("1234.50")
