import argparse
import io
from pathlib import Path

from pypdf import PdfWriter
from pypdf.annotations import Link
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, TextStringObject

ROOT = Path(__file__).resolve().parent.parent


def _escape(line):
    return line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def text_pdf(lines):
    writer = PdfWriter()
    page = writer.add_blank_page(612, 792)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)}),
    })
    ops = ["BT", "/F1 11 Tf", "15 TL", "72 720 Td"] + [f"({_escape(line)}) Tj T*" for line in lines] + ["ET"]
    stream = DecodedStreamObject()
    stream.set_data("\n".join(ops).encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    return writer


def add_link(writer, url):
    writer.add_annotation(page_number=0, annotation=Link(rect=(72, 600, 300, 620), url=url))


def add_open_script(writer, script):
    writer.root_object[NameObject("/OpenAction")] = DictionaryObject({
        NameObject("/S"): NameObject("/JavaScript"),
        NameObject("/JS"): TextStringObject(script),
    })


def to_bytes(writer):
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def build_samples():
    files = {}

    w = text_pdf([
        "INVOICE OVERDUE - FINAL NOTICE",
        "Dear Customer,",
        "Your PayPal account has been suspended due to unusual activity.",
        "To avoid permanent closure you must verify your account within 24 hours.",
        "Verify now: http://paypa1-secure-login.xyz/verify/account",
        "Enter your password and card number to restore access.",
    ])
    add_link(w, "http://paypa1-secure-login.xyz/verify/account")
    files["invoice_overdue.pdf"] = to_bytes(w)

    w = text_pdf([
        "Shipment notification",
        "Your parcel could not be delivered. Open this document to view the tracking details.",
    ])
    add_open_script(w, "app.launchURL('http://dhl-parcel-track.top/redeliver', true);")
    files["shipment_notice.pdf"] = to_bytes(w)

    w = text_pdf(["Scan 0042"])
    add_link(w, "http://docs-share-view.click/open?id=8812")
    files["scanned_document.pdf"] = to_bytes(w)

    w = text_pdf(["Tax refund form", "Run the attached form to receive your refund."])
    w.add_attachment("refund_form.exe", b"MZ" + b"\x00" * 64)
    files["tax_refund.pdf"] = to_bytes(w)

    w = text_pdf(["Account statement", "Confidential."])
    w.encrypt("1234")
    files["statement_locked.pdf"] = to_bytes(w)

    files["invoice.exe.pdf"] = to_bytes(text_pdf(["Invoice 2291", "Amount due: 450.00"]))
    files["report.pdf"] = b"MZ" + b"\x90\x00" * 200

    w = text_pdf([
        "Order receipt",
        "Thank you for shopping with us.",
        "Order number 112-4471-9925, placed on 3 November 2026.",
        "1 x USB-C charging cable, 1 x laptop sleeve. Total paid: 38.97.",
        "Your order has been dispatched and should arrive within three working days.",
        "You can view your order history at https://www.amazon.com/your-orders",
    ])
    add_link(w, "https://www.amazon.com/your-orders")
    files["receipt.pdf"] = to_bytes(w)

    files["prize_notice.txt"] = (
        "CONGRATULATIONS!!! You have won a cash prize of $1,000,000 in our international lottery.\n"
        "To claim your prize send your full name, bank account number and a processing fee by wire transfer.\n"
        "Reply within 48 hours or your winnings will be cancelled.\n"
        "Claim here: http://intl-lottery-claims.top/winner\n"
    ).encode("utf-8")
    files["meeting_notes.txt"] = (
        "Project meeting notes, 12 November\n\n"
        "Attendees: Sara, Bilal, Ahmed, Hina\n"
        "1. The data cleaning script is finished and checked into the repository.\n"
        "2. Bilal will prepare the slides for the progress presentation next Tuesday.\n"
        "3. Hina is reviewing the evaluation chapter and will send comments by Friday.\n"
        "Next meeting: Thursday at 3 pm in the lab.\n"
    ).encode("utf-8")
    return files


def main():
    parser = argparse.ArgumentParser(description="Write safe sample PDF and TXT attachments for testing and demos.")
    parser.add_argument("--out", default=str(ROOT / "samples" / "attachments"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in build_samples().items():
        (out / name).write_bytes(data)
        print(f"Wrote {out / name} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
