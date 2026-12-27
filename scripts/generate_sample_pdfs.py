"""Generate 4 realistic Miami Condo/HOA & Property Management PDF documents.

Includes structured fee/fine/amenity tables, section/clause markers (§), and
cross-clause exceptions (ESA waivers, intra-building transfer exemptions,
SCRA military termination, HOA vs. Lease late-fee differences, hurricane rules).
"""

from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "DocTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            textColor=colors.HexColor("#0F2C59"),
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "DocSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#475569"),
            spaceAfter=12,
        ),
        "heading": ParagraphStyle(
            "ClauseHeading",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#0F2C59"),
            spaceBefore=10,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "ClauseBody",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=6,
        ),
        "cell": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11.5,
            textColor=colors.HexColor("#1E293B"),
        ),
        "cell_hdr": ParagraphStyle(
            "TableHeader",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11.5,
            textColor=colors.white,
        ),
    }


def _make_table(rows: list[list[str]], col_widths: list[float], styles: dict[str, ParagraphStyle]) -> Table:
    formatted = []
    for idx, row in enumerate(rows):
        style = styles["cell_hdr"] if idx == 0 else styles["cell"]
        formatted.append([Paragraph(cell, style) for cell in row])
    tbl = Table(formatted, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F2C59")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def _footer(doc_label: str):
    def _draw(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(0.75 * inch, 0.45 * inch, f"{doc_label} | Bayshore Palms Condo & Atlantic Coast PM (Miami, FL)")
        canvas.drawRightString(letter[0] - 0.75 * inch, 0.45 * inch, f"Page {doc.page}")
        canvas.restoreState()

    return _draw


def _render_pdf(path: Path, title: str, subtitle: str, doc_label: str, blocks: list[tuple]) -> None:
    styles = _build_styles()
    doc = SimpleDocTemplate(
        str(path),
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.75 * inch,
        title=title,
    )
    story = [Paragraph(title, styles["title"]), Paragraph(subtitle, styles["subtitle"])]
    for kind, content in blocks:
        if kind == "h":
            story.append(Paragraph(content, styles["heading"]))
        elif kind == "p":
            story.append(Paragraph(content, styles["body"]))
        elif kind == "t":
            rows, widths = content
            story.append(Spacer(1, 3))
            story.append(_make_table(rows, [w * inch for w in widths], styles))
            story.append(Spacer(1, 8))
    doc.build(story, onFirstPage=_footer(doc_label), onLaterPages=_footer(doc_label))


def generate_all_pdfs(output_dir: Path) -> list[Path]:
    """Generate the 4 sample Miami Condo/HOA & Lease PDFs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # 1. Bayshore Palms Condominium Rules & Bylaws
    p1 = output_dir / "01_Bayshore_Palms_Condo_Rules_and_Bylaws.pdf"
    _render_pdf(
        p1,
        title="Bayshore Palms Condominium Association, Inc. — House Rules & Bylaws Summary",
        subtitle="1450 Brickell Bay Drive, Miami, FL 33131 | Effective January 1, 2026 | Official Resident Policy Manual",
        doc_label="Bayshore Palms Condo Rules (2026)",
        blocks=[
            ("h", "§1.1 Quiet Hours & Noise Compliance"),
            (
                "p",
                "Community quiet hours are strictly enforced from 10:00 PM to 8:00 AM Sunday through Thursday, and "
                "from 11:00 PM to 9:00 AM Friday and Saturday. During quiet hours, amplified music, balcony gatherings, "
                "hard-sole footsteps, and interior hammering or drilling are prohibited. Interior contractor work is "
                "permitted only Monday through Friday from 8:30 AM to 4:30 PM with prior Management approval. "
                "Exception: Building-approved emergency plumbing, electrical, or HVAC repairs and City of Miami "
                "permitted structural restoration work are exempt from weekday daytime noise restrictions.",
            ),
            ("h", "§2.1 Pet Policy, Weight Limits & Annual Registration"),
            (
                "p",
                "Residents may keep a maximum of two (2) domestic pets (dogs or cats) per residential unit with a "
                "combined weight not exceeding 45 pounds at maturity. All pets must be registered annually with the "
                "Management Office, pay the annual pet registration fee ($125 per pet per §F.1), and maintain a "
                "current Miami-Dade County rabies vaccination certificate on file. Pets must be leashed (maximum "
                "6-foot non-retractable leash) in all common areas and must use the designated West Service Corridor "
                "or Service Elevator when entering from the pet relief lawn. Owners must immediately clean up waste.",
            ),
            ("h", "§2.2 Service Animals & Emotional Support Animals (ESA) Exception"),
            (
                "p",
                "Pursuant to the Federal Fair Housing Act (FHA) and Florida Statute §760.27, qualified Service "
                "Animals and verified Emotional Support Animals (ESAs) are EXEMPT from the 45-pound weight limit, "
                "the two-pet maximum, breed restrictions, the $125 annual pet registration fee, and any monthly pet "
                "rent. When a disability-related need is not readily apparent, residents must submit Form BP-ESA-1 "
                "accompanied by reliable documentation from a licensed healthcare practitioner with personal knowledge "
                "of the resident. Exemption from pet fees does not waive owner liability for physical damage caused "
                "to common elements or nuisance barking.",
            ),
            ("h", "§3.1 Leasing Minimums & Short-Term Rental Prohibition"),
            (
                "p",
                "Residential units may only be leased for a minimum term of six (6) consecutive months (180 calendar "
                "days) and may be leased no more than twice (2 times) per calendar year. Subleasing and short-term "
                "transient rentals — including listings on Airbnb, Vrbo, Booking.com, or any stay under 180 days — "
                "are strictly prohibited. Violating unit owners are subject to a fine of $1,000 per occurrence (up "
                "to $10,000 aggregate per Florida Statute §718.303) and immediate deactivation of unauthorized guest "
                "access fobs. Exception: Immediate family members (parents, adult children, or siblings of the unit "
                "owner) may occupy a unit rent-free for up to 30 days without a lease, provided the owner submits "
                "Guest Authorization Form BP-G2 at least 48 hours before arrival.",
            ),
            ("h", "§3.2 Association Tenant Screening & Approval Timeline"),
            (
                "p",
                "Every prospective tenant or adult occupant (18 years or older) must submit a complete Association "
                "screening packet, background authorization, signed Condo Rules acknowledgment, and statutory "
                "application fee at least 15 business days prior to the intended move-in date. The Association Board "
                "will issue a written approval or denial within 10 business days of receiving a complete application. "
                "Move-in elevator reservations cannot be confirmed until written Board approval is issued.",
            ),
            ("h", "§4.1 Move-In, Move-Out & Service Elevator Scheduling"),
            (
                "p",
                "All furniture deliveries, move-ins, and move-outs must use the padded Service Elevator and Loading "
                "Dock on Brickell Bay Drive. Permitted moving hours are Monday through Friday 9:00 AM to 4:30 PM "
                "and Saturday 10:00 AM to 2:00 PM. Moves are strictly prohibited on Sundays and federal holidays. "
                "Residents must reserve the Service Elevator at least 72 hours in advance, submit a $500 refundable "
                "elevator damage deposit, pay the $350 non-refundable move-in administrative fee, and provide a "
                "Certificate of Insurance (COI) showing $1,000,000 general liability naming Bayshore Palms Condominium "
                "Association, Inc. as additional insured for any commercial moving company.",
            ),
            ("h", "§4.2 Intra-Building Unit Transfer Exception"),
            (
                "p",
                "Current Bayshore Palms residents who are relocating directly from one unit to another within the "
                "same building (intra-building transfer) are EXEMPT from the $350 non-refundable move-in "
                "administrative fee. However, transferring residents must still submit the 72-hour Service Elevator "
                "reservation, provide the $500 refundable elevator damage deposit, and follow all moving-hour rules.",
            ),
            ("h", "§5.1 Parking, Guest Passes, Towing & EV Charging"),
            (
                "p",
                "One-bedroom units are assigned one (1) garage parking space; two-bedroom and three-bedroom units "
                "are assigned two (2) spaces. Commercial vehicles with exposed ladders, equipment racks, or exterior "
                "signage exceeding 4 inches in height are prohibited from overnight garage parking. Each unit receives "
                "up to four (4) complimentary visitor parking passes per calendar month, valid for a maximum of 72 "
                "consecutive hours per pass. Unauthorized vehicles parked in reserved spaces or without a displayed "
                "pass will be towed at the vehicle owner's expense ($185 base tow fee plus $35/day storage via "
                "Brickell Bay Towing). Level-2 EV charging stations on Garage Level P2 require ChargePass enrollment "
                "($45/month flat rate up to 200 kWh; $0.24/kWh thereafter).",
            ),
            ("h", "§6.1 Balcony Grills, Satellite Dishes & Acoustic Flooring"),
            (
                "p",
                "In accordance with the Miami-Dade County Fire Prevention Code, charcoal grills, propane tanks, "
                "open-flame smokers, and fire pits are strictly prohibited on all balconies and terraces. UL-listed "
                "electric countertop grills are permitted only if positioned at least 3 feet from glass balcony "
                "railings and never left unattended. Installing tile, hardwood, or luxury vinyl plank flooring in "
                "any unit above the first floor requires written Architectural Review approval and documented "
                "acoustic underlayment rated at a minimum of IIC 72 and STC 68.",
            ),
        ],
    )
    created.append(p1)

    # 2. 2026 HOA Fee, Deposit & Fine Schedule
    p2 = output_dir / "02_2026_HOA_Fee_Deposit_and_Fine_Schedule.pdf"
    _render_pdf(
        p2,
        title="Bayshore Palms Condominium — 2026 Official Fee, Deposit & Fine Schedule",
        subtitle="Approved by the Board of Directors | Aligned with Florida Condominium Act (Chapter 718, F.S.)",
        doc_label="2026 HOA Fee & Fine Schedule",
        blocks=[
            ("h", "§F.1 Master Schedule of Administrative Fees, Deposits & Assessments"),
            (
                "p",
                "The table below lists all official Bayshore Palms Association fees, refundable deposits, and "
                "exceptions effective January 1, 2026. All fees are payable to Bayshore Palms Condominium "
                "Association, Inc.",
            ),
            (
                "t",
                (
                    [
                        ["Fee / Deposit Item", "2026 Amount", "Refundable?", "Key Rules & Exceptions"],
                        [
                            "Tenant / Lease Screening Fee",
                            "$150 per adult applicant",
                            "No",
                            "Married couples count as 1 applicant ($150 total). Exception: Lease renewal with same tenant = $0.",
                        ],
                        [
                            "Move-In Administrative Fee",
                            "$350 per move",
                            "No",
                            "Exception: Intra-building unit transfers pay $0 per §4.2.",
                        ],
                        [
                            "Service Elevator Damage Deposit",
                            "$500 per move",
                            "Yes",
                            "Refunded within 10 business days if post-move inspection shows no damage.",
                        ],
                        [
                            "Annual Pet Registration Fee",
                            "$125 per pet / year",
                            "No",
                            "Exception: Verified FHA Service Animals & ESAs = $0 per §2.2.",
                        ],
                        [
                            "Replacement Access Fob / Garage Transponder",
                            "$75 fob / $100 transponder",
                            "No",
                            "Lost fobs are immediately deactivated in lobby security system.",
                        ],
                        [
                            "Estoppel Certificate (FL Stat. §718.116)",
                            "$299 standard (10 bus. days)",
                            "No",
                            "Expedited (3 bus. days): +$119 ($418 total). Delinquent account add-on: +$179.",
                        ],
                        [
                            "Bayview Clubhouse Private Rental",
                            "$250 fee + $500 deposit",
                            "Deposit only",
                            "4-hour block, max 40 guests; unit account must be current on HOA dues.",
                        ],
                        [
                            "Late HOA Maintenance Assessment",
                            "Greater of $25 or 5% + 18% APR",
                            "No",
                            "Due on the 1st; 10-day grace period (late on the 11th of the month).",
                        ],
                    ],
                    [1.65, 1.35, 0.85, 3.15],
                ),
            ),
            ("h", "§F.2 Violation Fine Matrix (Florida Statute §718.303)"),
            (
                "p",
                "Violations of the Declaration or House Rules are enforced according to the fine matrix below, "
                "subject to statutory notice and Fining Committee hearing rights.",
            ),
            (
                "t",
                (
                    [
                        ["Violation Category", "First Offense", "Repeat / Continuing Offense", "Operational Action"],
                        [
                            "Unauthorized Short-Term Rental (<180 days)",
                            "$1,000 per occurrence",
                            "$1,000/occurrence (cap $10,000)",
                            "Immediate Fining Committee notice + guest fob deactivation.",
                        ],
                        [
                            "Unscheduled Move or Unpadded Elevator",
                            "$250",
                            "$500 per repeat offense",
                            "Move halted until COI and $500 deposit received.",
                        ],
                        [
                            "Quiet Hours / Noise Violation",
                            "Written warning",
                            "$100 (2nd) / $250 (3rd+)",
                            "Security log entry; tenant fines billed to unit owner.",
                        ],
                        [
                            "Unregistered Pet or Unscooped Waste",
                            "$100",
                            "$250 + $150 DNA test fee",
                            "Mandatory registration within 5 business days.",
                        ],
                        [
                            "Prohibited Balcony Grill / Unapproved Flooring",
                            "$100 per day",
                            "$100/day up to $1,000 cap",
                            "Written cure notice; immediate removal of propane/charcoal.",
                        ],
                    ],
                    [1.75, 1.15, 1.6, 2.5],
                ),
            ),
            ("h", "§F.3 Mandatory Statutory Hearing & Notice Exception"),
            (
                "p",
                "Under Florida Statute §718.303(3), NO fine or common-element amenity suspension may be imposed "
                "without giving the unit owner (and occupant/tenant, if applicable) at least 14 calendar days' "
                "written notice and an opportunity for a hearing before an independent Fining Committee consisting "
                "of at least three (3) unit owners who are not officers, directors, or employees of the Association, "
                "nor the spouse, parent, child, brother, or sister of an officer, director, or employee. If the "
                "Fining Committee does not approve the proposed fine by majority vote, the fine may not be levied.",
            ),
            ("h", "§F.4 HOA Payment Methods & Temporary Hardship Plan"),
            (
                "p",
                "Monthly HOA assessments are due on the 1st of each month with a 10-day grace period (assessments "
                "become delinquent on the 11th). Payment methods: ACH Autopay via the Bayshore Resident Portal "
                "($0 processing fee), physical check or money order dropped at Lobby Suite 102 ($0 fee), or "
                "credit/debit card (+2.95% third-party convenience surcharge). Unit owners experiencing documented "
                "temporary financial hardship may request a Board-approved 6-month payment plan prior to Day 45 of "
                "delinquency to pause referral to Association collection counsel.",
            ),
        ],
    )
    created.append(p2)

    # 3. Miami Residential Lease & Condo Addendum
    p3 = output_dir / "03_Miami_Residential_Lease_and_Condo_Addendum.pdf"
    _render_pdf(
        p3,
        title="Florida Residential Lease Agreement & Condominium Rider (Miami-Dade)",
        subtitle="Atlantic Coast Property Management LLC | Standard Managed Condo Lease Template (Rev. 2026)",
        doc_label="Miami Residential Lease & Condo Rider",
        blocks=[
            ("h", "§L.1 Monthly Rent, Grace Period, Late Fees & NSF Checks"),
            (
                "p",
                "Monthly Rent is due in advance on the 1st day of each calendar month. Tenant receives a five (5) "
                "calendar day grace period ending at 5:00 PM on the 5th of the month. Rent payments received on or "
                "after the 6th incur a flat late fee of $100 plus $15 per day for each additional day late, capped "
                "at $250 per month. (Note: Lease rent has a 5-day grace period, which is separate from the "
                "Condominium Association's 10-day grace period for HOA owner assessments.) Dishonored or NSF checks "
                "incur a $45 administrative fee or 5% of the face amount under Florida Statute §68.065, whichever "
                "is greater.",
            ),
            ("h", "§L.2 Security Deposit Holding & Return Deadlines (FL Stat. §83.49)"),
            (
                "p",
                "Tenant's security deposit is held in a separate non-interest-bearing Florida escrow account at First "
                "Horizon Bank (Brickell Branch, Miami, FL). Upon vacating the premises and surrendering all keys and "
                "access fobs: (a) If Landlord does NOT intend to impose a claim on the security deposit, Landlord "
                "shall return the full deposit within 15 calendar days; (b) If Landlord DOES intend to impose a "
                "claim for damages or unpaid charges, Landlord shall send written notice by certified mail within "
                "30 calendar days stating the specific reasons and amounts, and Tenant has 15 calendar days from "
                "receipt to object in writing.",
            ),
            ("h", "§L.3 Maintenance Responsibility & Emergency Dispatch Matrix"),
            (
                "p",
                "Maintenance requests must be submitted through the Atlantic Coast Resident Portal except for "
                "24/7 emergencies, which must be called into the Emergency Hotline at (305) 555-0199.",
            ),
            (
                "t",
                (
                    [
                        ["Category", "Responsible Party", "Scope / Examples", "Target SLA"],
                        [
                            "24/7 Emergency Maintenance",
                            "Landlord / PM Dispatch",
                            "Active water leak/flooding, AC failure when indoor temp exceeds 82°F (May 1 – Oct 31), no running water, electrical sparks/burning smell, broken exterior entry lock.",
                            "Dispatch under 2 hours via (305) 555-0199",
                        ],
                        [
                            "Major Systems & Appliances",
                            "Landlord / PM",
                            "HVAC compressor/handler repairs, refrigerator, dishwasher, range, washer/dryer, water heater, supply-line plumbing, electrical panel.",
                            "2–3 business days via Resident Portal",
                        ],
                        [
                            "Routine Tenant Upkeep",
                            "Tenant",
                            "Monthly HVAC filter replacement (MERV-8 minimum), interior light bulbs, smoke detector batteries, minor sink/tub hair clogs after Day 30 of tenancy.",
                            "Ongoing; damage from neglected AC filter billed to Tenant",
                        ],
                        [
                            "Building Common Elements",
                            "Condo Association (HOA)",
                            "Elevators, roof, exterior windows/stucco, main vertical plumbing risers, garage gates, common hallway AC.",
                            "Coordinated by PM with HOA LCAM",
                        ],
                    ],
                    [1.4, 1.2, 2.95, 1.45],
                ),
            ),
            ("h", "§L.4 Early Lease Termination & Military (SCRA) Exception"),
            (
                "p",
                "Under Florida Statute §83.595, Tenant may elect early lease termination by delivering at least "
                "60 calendar days' advance written notice to Atlantic Coast Property Management and paying liquidated "
                "damages equal to two (2) months' base rent at the time notice is given. Military Exception (SCRA & "
                "Florida Statute §83.682): Active-duty U.S. servicemembers who receive Permanent Change of Station "
                "(PCS) orders 35 miles or more from the property, or deployment orders exceeding 90 days, may terminate "
                "this Lease with 30 days' written notice and a copy of official orders with $0 early termination fee "
                "or liquidated damages.",
            ),
            ("h", "§L.5 Condominium Rider & Chargeback of HOA Fines"),
            (
                "p",
                "This Lease is expressly subject to the Declaration and House Rules of Bayshore Palms Condominium "
                "Association, Inc. Any Association fine, elevator damage charge, or towing/security fee resulting "
                "from the conduct of Tenant, Tenant's guests, or Tenant's pets shall be billed back to Tenant as "
                "Additional Rent payable within 10 calendar days of written invoice.",
            ),
            ("h", "§L.6 Miami Humidity & Mold Prevention Addendum"),
            (
                "p",
                "Because Miami-Dade County experiences high year-round humidity, Tenant must keep the HVAC system "
                "operational and set between 70°F and 78°F at all times — including during vacations or absences "
                "exceeding 48 hours. Tenant must run bathroom exhaust fans during showers and for 15 minutes "
                "afterward, keep balcony doors tightly closed while AC is running, and report any water intrusion, "
                "condensation drip, or visible mildew to Management within 24 hours via the Resident Portal.",
            ),
        ],
    )
    created.append(p3)

    # 4. Hurricane, Amenity & Operations SOP
    p4 = output_dir / "04_Hurricane_Amenity_and_Operations_SOP.pdf"
    _render_pdf(
        p4,
        title="Bayshore Palms & Atlantic Coast PM — 2026 Hurricane, Amenity & Operations SOP",
        subtitle="Standard Operating Procedures for Front Desk, Bilingual Resident Ops & Escalation Governance",
        doc_label="2026 Hurricane & Ops SOP",
        blocks=[
            ("h", "§O.1 Management Office Hours & Bilingual Resident Support"),
            (
                "p",
                "The on-site Management Office (Lobby Suite 102) is open Monday through Friday from 8:30 AM to "
                "5:30 PM, and Saturday from 9:00 AM to 1:00 PM for administrative drop-offs, visitor parking passes, "
                "and access fob pickup. Bilingual English/Spanish staff are available during all posted business "
                "hours. After-hours building or unit emergencies route to the 24/7 Dispatch Hotline at (305) 555-0199. "
                "Non-urgent resident emails and tickets receive a written response within 1 business day.",
            ),
            ("h", "§O.2 Community Amenities, Hours & Package Locker Rules"),
            (
                "t",
                (
                    [
                        ["Amenity / Service", "Operating Hours", "Access & Guest Limits", "Key Rules & Fees"],
                        [
                            "Pool Deck & Spa (Level 7)",
                            "7:00 AM – 10:00 PM daily",
                            "Max 2 guests per resident (must be accompanied)",
                            "No glass containers; children under 14 require adult supervision.",
                        ],
                        [
                            "Fitness Center (Level 7)",
                            "5:30 AM – 11:00 PM daily",
                            "Residents only (16+ years)",
                            "Outside personal trainers prohibited unless $1M COI approved by Management.",
                        ],
                        [
                            "ParcelPending Package Lockers (Lobby)",
                            "24/7 Resident Access",
                            "Registered residents only",
                            "Free storage for 5 calendar days; $3/day fee starting Day 6. Oversized items (>50 lbs) must be picked up at Front Desk within 72 hours.",
                        ],
                        [
                            "EV Charging Stations (Garage P2)",
                            "24/7 ChargePass Members",
                            "4-hour max active session",
                            "$45/mo up to 200 kWh ($0.24/kWh over); $10/hr idle fee after 30-min grace period post-charge.",
                        ],
                    ],
                    [1.55, 1.35, 1.6, 2.5],
                ),
            ),
            ("h", "§O.3 Miami-Dade Hurricane Preparedness & Shutter Policy (June 1 – Nov 30)"),
            (
                "p",
                "Atlantic Hurricane Season runs June 1 through November 30. Residents must follow this three-stage "
                "storm protocol whenever the National Hurricane Center issues advisories for Miami-Dade County: "
                "(1) Hurricane Watch (48 hours before arrival): Residents must remove ALL loose items from balconies "
                "— including chairs, tables, potted plants, rugs, and bicycles — within 24 hours of Watch issuance. "
                "Accordion storm shutters may be closed once a Tropical Storm Warning or Hurricane Watch is issued. "
                "(2) Hurricane Warning (36 hours before arrival): Pool deck, fitness center, and valet close 12 hours "
                "prior to projected tropical-storm-force winds; trash chutes lock 6 hours prior; passenger elevators "
                "are parked on Level 8 or higher once sustained winds reach 45 mph. "
                "(3) Post-Storm Shutter Removal: Storm shutters must be reopened within 72 hours after the National "
                "Hurricane Center lifts the warning for Miami-Dade County. Exception: Seasonal or absentee owners "
                "who file Absence Shutter Form BP-HUR-3 prior to departure may leave shutters closed for up to "
                "14 calendar days post-storm, provided Management holds an emergency unit key.",
            ),
            ("h", "§O.4 Escalation Governance & Strict Scope Boundaries"),
            (
                "p",
                "Front-desk staff and automated draft replies must ONLY cite ratified 2026 policies and fee schedules. "
                "Staff and copilot tools must NEVER: (a) provide legal advice or interpret disputed deeds/titles; "
                "(b) promise fee waivers, fine reductions, or hardship payment terms without written Board approval; "
                "(c) quote unratified future special assessments or pending Florida SB 4-D Milestone Structural "
                "Inspection reserve figures not yet adopted by Board vote; or (d) disclose personal account balances, "
                "delinquency ledgers, or other residents' PII. Any inquiry touching those topics — or any topic not "
                "explicitly covered in the official building documents — must be escalated to the Licensed Community "
                "Association Manager (LCAM) at manager@bayshorepalms.example or Association Counsel.",
            ),
        ],
    )
    created.append(p4)
    return created


if __name__ == "__main__":
    settings = get_settings()
    files = generate_all_pdfs(settings.raw_pdf_dir)
    print(f"Generated {len(files)} Miami Condo/HOA & Lease PDFs in {settings.raw_pdf_dir}:")
    for f in files:
        print(f"  - {f.name} ({f.stat().st_size:,} bytes)")
