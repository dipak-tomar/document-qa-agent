"""Structured data extraction: invoice PDF -> validated `Invoice` object.

Two extractors, one schema:
  LLMInvoiceExtractor   chat model with structured output; handles any layout.
  RuleInvoiceExtractor  regular expressions for labelled fields ("Invoice number: ...").
                        No LLM; brittle to layout changes but deterministic. Used offline and
                        as a baseline in the eval.

Both outputs go through the same Pydantic model, which also checks the arithmetic
(line items vs subtotal, subtotal + tax vs total) and reports mismatches as warnings
instead of silently trusting the extractor.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, field_validator


class LineItem(BaseModel):
    description: str
    quantity: Decimal
    unit_price: Decimal
    amount: Decimal


class Invoice(BaseModel):
    vendor: str | None = Field(None, description="Company that issued the invoice.")
    invoice_number: str | None = None
    invoice_date: date | None = Field(None, description="ISO date, YYYY-MM-DD.")
    due_date: date | None = Field(None, description="ISO date, YYYY-MM-DD.")
    currency: str = "USD"
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: Decimal | None = None
    tax: Decimal | None = None
    total: Decimal | None = Field(None, description="Total amount due.")

    @field_validator("subtotal", "tax", "total", mode="before")
    @classmethod
    def _parse_money(cls, value):
        return _money(value) if isinstance(value, str) else value


class InvoiceExtraction(BaseModel):
    invoice: Invoice
    method: str
    warnings: list[str] = Field(default_factory=list)


def _money(text: str) -> Decimal | None:
    cleaned = re.sub(r"[^0-9.\-]", "", text or "")
    try:
        return Decimal(cleaned) if cleaned else None
    except InvalidOperation:
        return None


def consistency_warnings(inv: Invoice) -> list[str]:
    warnings = []
    cent = Decimal("0.01")
    if inv.line_items and inv.subtotal is not None:
        items_sum = sum((li.amount for li in inv.line_items), Decimal(0))
        if abs(items_sum - inv.subtotal) > cent:
            warnings.append(f"line items sum to {items_sum} but subtotal is {inv.subtotal}")
    if None not in (inv.subtotal, inv.tax, inv.total):
        if abs(inv.subtotal + inv.tax - inv.total) > cent:
            warnings.append(f"subtotal {inv.subtotal} + tax {inv.tax} != total {inv.total}")
    if inv.total is None:
        warnings.append("total not found")
    return warnings


class RuleInvoiceExtractor:
    method = "rules"
    _FIELDS = {
        "vendor": r"Vendor:\s*(.+)",
        "invoice_number": r"Invoice (?:number|no\.?|#):?\s*([A-Z0-9-]+)",
        "invoice_date": r"Invoice date:\s*(\d{4}-\d{2}-\d{2})",
        "due_date": r"Due date:\s*(\d{4}-\d{2}-\d{2})",
        "subtotal": r"Subtotal:\s*\$?([\d,]+\.\d{2})",
        "tax": r"Tax[^:\n]*:\s*\$?([\d,]+\.\d{2})",
        "total": r"\bTotal(?: due)?:\s*\$?([\d,]+\.\d{2})",
    }
    # "Ergonomic office chair 4 $289.00 $1,156.00"
    _LINE = re.compile(
        r"^(?P<desc>[A-Za-z][^$\n]*?)\s+(?P<qty>\d+)\s+"
        r"\$(?P<unit>[\d,]+\.\d{2})\s+\$(?P<amt>[\d,]+\.\d{2})\s*$",
        re.MULTILINE,
    )

    def extract(self, text: str) -> Invoice:
        values: dict = {}
        for field, pattern in self._FIELDS.items():
            if m := re.search(pattern, text, re.IGNORECASE):
                values[field] = m.group(1).strip()
        items = [
            LineItem(
                description=m["desc"].strip(),
                quantity=Decimal(m["qty"]),
                unit_price=_money(m["unit"]),
                amount=_money(m["amt"]),
            )
            for m in self._LINE.finditer(text)
        ]
        return Invoice(**values, line_items=items)


class LLMInvoiceExtractor:
    method = "llm"
    SYSTEM = (
        "Extract the invoice fields from the document text. Use null for anything not present; "
        "never guess. Dates as YYYY-MM-DD. Amounts as plain numbers without currency symbols."
    )

    def __init__(self, model: BaseChatModel):
        self._structured = model.with_structured_output(Invoice)

    def extract(self, text: str) -> Invoice:
        result = self._structured.invoke([SystemMessage(self.SYSTEM), HumanMessage(text)])
        return Invoice.model_validate(result) if isinstance(result, dict) else result


def extract_invoice(text: str, extractor) -> InvoiceExtraction:
    invoice = extractor.extract(text)
    return InvoiceExtraction(invoice=invoice, method=extractor.method, warnings=consistency_warnings(invoice))
