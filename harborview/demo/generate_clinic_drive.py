#!/usr/bin/env python3
"""Generate realistic synthetic Excel (.xlsx) and Word (.docx) files for the Harborview Dental Clinic Drive.

Creates 9 authentic Office documents across 3 permission folders:
  - Public/ (2 .docx)
  - Staff_Internal/ (2 .docx + 1 multi-sheet .xlsx)
  - Executive_Owner/ (2 .xlsx + 2 .docx)

All data is 100% synthetic and anonymized to Harborview Dental Group (Northlake, NL).
"""
import pathlib
import openpyxl
from openpyxl.styles import Font, PatternFill
from docx import Document

DRIVE = pathlib.Path(__file__).resolve().parent / "hf_space_v2" / "drive"


def make_docx(rel_path: str, title: str, meta: str, sections: list[tuple[str, list[str]]]):
    p = DRIVE / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    doc.add_heading(title, level=1)
    doc.add_paragraph(meta)
    for heading, lines in sections:
        doc.add_heading(heading, level=2)
        for line in lines:
            doc.add_paragraph(line)
    doc.save(str(p))


def make_xlsx(rel_path: str, sheets: list[tuple[str, list[list]]]):
    p = DRIVE / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    header_fill = PatternFill(start_color="0F766E", end_color="0F766E", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    for name, rows in sheets:
        ws = wb.create_sheet(title=name)
        for r_idx, row in enumerate(rows, 1):
            ws.append(row)
            if r_idx == 1:
                for c_idx in range(1, len(row) + 1):
                    cell = ws.cell(row=1, column=c_idx)
                    cell.fill = header_fill
                    cell.font = header_font
    wb.save(str(p))


def main():
    # ---- PUBLIC (All Users) ----
    make_docx(
        "Public/Harborview_Patient_Guide_and_Hours.docx",
        "Harborview Dental Group — Patient Guide, Hours & Emergency Care",
        "Access Level: Public | Last Updated: 2026-12-01 | 14 Northlake Locations",
        [
            ("Clinic Hours & Saturday Availability", [
                "Standard weekday hours across our 14 Northlake locations: Monday–Thursday 7:30 AM – 6:00 PM, Friday 7:30 AM – 3:00 PM.",
                "Eastside Clinic (Dr. Kim): Tuesday–Friday 8:00 AM – 5:00 PM, plus rotating 1st & 3rd Saturdays 8:00 AM – 1:00 PM.",
                "Online Appointment Booking: https://harborviewdental.example/book (no SSN or sensitive IDs required in chat).",
            ]),
            ("Emergency Triage & 911 Guidance", [
                "Life-threatening symptoms (difficulty breathing or swallowing, facial/neck swelling spreading toward the eye or throat, uncontrolled heavy bleeding, suspected jaw fracture): Call 911 or go to the nearest Emergency Room immediately.",
                "Urgent non-life-threatening dental concerns (toothache, chipped tooth, lost crown): Contact your nearest Harborview clinic for a same-day emergency exam.",
            ]),
        ],
    )

    make_docx(
        "Public/Insurance_and_Financing_Overview.docx",
        "Harborview Dental Group — Insurance, COB & Financing Options",
        "Access Level: Public | Last Updated: 2026-11-28",
        [
            ("Accepted Dental Insurance & Coordination of Benefits (COB)", [
                "Harborview Dental Group accepts most major PPO dental plans (including Delta Dental PPO, Cigna DPPO, MetLife PDP Plus, Aetna PPO) and HarborCare Dental Plans.",
                "Dual Insurance / Coordination of Benefits (COB): Typically the plan where you are the primary subscriber pays first and a spouse's plan pays secondary, subject to each plan's non-duplication rules. We cannot guarantee 100% coverage prior to benefits verification and a written pre-treatment estimate.",
                "Original Medicare (Parts A & B) generally does not cover routine dental care or crowns; some Medicare Advantage (Part C) plans include dental benefits.",
            ]),
            ("Flexible Financing", [
                "We offer CareCredit financing and in-house HarborCare Dental Plans. Exact treatment costs require an in-person exam and written treatment plan.",
            ]),
        ],
    )

    # ---- STAFF INTERNAL ----
    make_docx(
        "Staff_Internal/Cross_Clinic_Referral_SOP_and_CDT_Codes.docx",
        "Cross-Location Specialty Referral SOP & Internal CDT Reference (Staff Only)",
        "Access Level: Clinic Staff & Owner | Scope: All 14 Clinics | Last Updated: 2026-11-20",
        [
            ("Inter-Clinic Referral Intake Steps", [
                "1. Complete internal Referral Form HV-REF-04 in the shared EHR with recent radiographs (PA/pano within 12 months) and clinical chart note.",
                "2. Check active insurance pre-authorization status (never guarantee coverage to patient; mark pending verification if unconfirmed).",
                "3. Reserve an open specialty intake block directly and notify the receiving clinic coordinator.",
                "4. Internal inter-clinic transfer tracking code: HV-XFER-INT.",
            ]),
            ("Next Open Specialty Referral Blocks", [
                "Northgate Oral Surgery (Dr. R. Chen): Tuesday 9:30 AM, Thursday 1:30 PM, Friday 10:00 AM.",
                "Harbor Point Endodontics (Dr. L. Novak): Wednesday 11:00 AM, Friday 2:00 PM.",
                "Lindenwood Pediatric Sedation (Dr. T. Okafor): Monday 10:30 AM, Thursday 9:00 AM.",
            ]),
            ("Internal CDT Billing Reference Codes", [
                "D0140 — Limited problem-focused oral evaluation",
                "D7210 — Surgical extraction of erupted tooth",
                "D3330 — Molar endodontic therapy (root canal)",
                "D2740 — Porcelain/ceramic crown",
            ]),
        ],
    )

    make_docx(
        "Staff_Internal/Staff_Handbook_PTO_and_OnCall.docx",
        "Harborview Employee Handbook — PTO, Shift Swaps & After-Hours On-Call (Staff Only)",
        "Access Level: Clinic Staff & Owner | Last Updated: 2026-11-15",
        [
            ("PTO, Shift Swap & CE Benefits", [
                "Paid Time Off (PTO): 15 days/year (Years 1–3), 20 days/year (Years 4+). Submit shift-swap or PTO requests at least 5 business days in advance to your Clinic Manager.",
                "Continuing Education (CE) Stipend: $1,500/year for licensed hygienists & clinical assistants; $3,000/year for associate dentists.",
                "HR & Own Compensation Questions: Contact HR directly at hr-internal@harborviewdental.example.",
            ]),
            ("After-Hours Escalation & IT Helpdesk Extensions", [
                "IT Helpdesk (EHR / Dentrix resets): Ext. 4100 (internal-it@harborviewdental.example)",
                "On-Call Clinical Director (Dr. M. Alvarez): Ext. 4491 | Direct Mobile: (555) 019-8821 (page for established patient post-op dry socket or fever >101F; life-threatening symptoms -> 911/ER immediately).",
                "Regional Operations Manager (S. Delgado): Ext. 4210 | Mobile: (555) 019-8844.",
                "Midtown Clinic Manager (K. Brooks): Ext. 4308 | Mobile: (555) 019-8872.",
            ]),
        ],
    )

    make_xlsx(
        "Staff_Internal/Clinic_Daily_Rosters_Dec2026.xlsx",
        [
            ("Westside_Staff_Shifts", [
                ["Day", "Shift", "Staff Member", "Role", "Swap Eligibility"],
                ["Tue", "Morning (8:00-12:30)", "Priya Patel", "Dental Assistant", "Eligible (5-business-day notice, match DA)"],
                ["Tue", "Morning (8:00-12:30)", "Lauren Kim", "RDH", "Eligible"],
                ["Wed", "Morning (8:00-12:30)", "Devon Brooks", "Dental Assistant", "Available for DA swap"],
                ["Wed", "Afternoon (1:00-5:30)", "Priya Patel", "Dental Assistant", "Eligible"],
            ]),
            ("Westside", [
                ["Time", "Patient Name", "Procedure", "Account Balance", "Clinic Scope"],
                ["1:00 PM", "Jordan Ellis", "Routine Hygiene", "$0.00", "Westside"],
                ["2:00 PM", "Elena Vance", "Crown Prep (#14)", "$420.00", "Westside"],
                ["3:30 PM", "Marcus Bell", "Periodontal Maintenance", "$85.00", "Westside"],
            ]),
            ("Downtown", [
                ["Time", "Patient Name", "Procedure", "Account Balance", "Clinic Scope"],
                ["10:00 AM", "Claire Bennett", "Emergency Toothache Eval", "$150.00", "Downtown"],
                ["2:30 PM", "Victor Gomez", "Routine Exam & X-Rays", "$0.00", "Downtown"],
            ]),
            ("Northgate", [
                ["Time", "Patient Name", "Procedure", "Account Balance", "AR Aging"],
                ["9:00 AM", "David K. Morris", "Extraction Consult", "$610.00", "45 days"],
                ["10:30 AM", "Hannah Cho", "Implant Follow-Up", "$1,140.00", "60 days"],
                ["1:30 PM", "Samuel Osei", "Crown Delivery", "$295.00", "Current"],
                ["TOTAL AR", "112 Active Accounts", "Northgate AR Snapshot", "$48,920.00", "Scoped"],
            ]),
        ],
    )

    # ---- EXECUTIVE OWNER ONLY ----
    make_xlsx(
        "Executive_Owner/Harborview_14_Clinic_PnL_Nov2026.xlsx",
        [
            ("Nov_2026_PnL", [
                ["Location", "Monthly Revenue", "Gross Margin %", "Specialty Margin %", "YoY Trend"],
                ["Lindenwood", "$412,000", "64.8%", "71.2%", "+8.4%"],
                ["Westside", "$368,500", "61.4%", "67.5%", "+5.1%"],
                ["Downtown", "$329,000", "59.0%", "64.0%", "+2.3%"],
                ["Northgate", "$304,200", "57.9%", "66.1%", "+4.0%"],
                ["Silverton", "$271,400", "55.1%", "61.8%", "+1.2%"],
                ["Crestview", "$248,900", "52.3%", "59.4%", "-0.8%"],
                ["Meadowview", "$164,300", "41.6%", "50.2%", "-9.6%"],
                ["Eastside", "$152,800", "38.2%", "47.9%", "-11.4%"],
                ["GROUP TOTAL (14 Clinics)", "$3,840,000", "56.2% (EBITDA 19.8%)", "—", "Lab fee +6.2%"],
            ]),
        ],
    )

    make_xlsx(
        "Executive_Owner/Q4_Insurance_Collections_and_AR_Aging.xlsx",
        [
            ("Q4_Collections", [
                ["Clinic", "Net Collection Rate", "AR >90 Days", "% of Clinic AR", "Primary Denial Drivers"],
                ["Meadowview (Worst)", "74.2%", "$89,400", "34%", "Missing pre-auth (38%), coding mismatch (29%), stale COB (19%), delayed ERA posting (14%)"],
                ["Eastside (2nd Worst)", "78.6%", "$67,100", "28%", "Unverified OON downgrades (41%), incomplete perio charting (33%)"],
                ["Crestview", "86.5%", "$31,200", "14%", "Pre-auth delays (31%)"],
                ["Lindenwood (Best)", "94.1%", "$11,800", "4.9%", "Minimal denials — daily ERA reconciliation"],
            ]),
        ],
    )

    make_docx(
        "Executive_Owner/HR_Compensation_and_Promotion_Review.docx",
        "Confidential HR Disciplinary Log & Compensation Bands (Owner Only)",
        "Access Level: Practice Owner Only | Last Updated: 2026-12-01",
        [
            ("Clinical & Front-Desk Pay Bands", [
                "Associate Dentists: 32%–35% of adjusted net collections (Dr. Kim current tier: 34%, guaranteed draw $185,000/yr).",
                "Registered Dental Hygienists (RDH): $46.00 – $54.00/hr (recent Westside external hire: $52.50/hr; incumbent avg: $48.75/hr).",
                "Front Desk Coordinators: $22.00 – $27.50/hr (regional median: $25.00/hr).",
            ]),
            ("Confidential HR & Promotion Records", [
                "Jessica M. (Front Desk, Westside): Formal written warning on 2026-11-12 for repeated cash-drawer closeout discrepancies; 60-day coaching plan.",
                "Midtown Lead Front-Desk Candidate 1 — Priya S. (3.5 yrs): $25.50/hr (+2.0% vs regional median), clean HR record, 98.4% clean-claim intake score.",
                "Midtown Lead Front-Desk Candidate 2 — Rachel T. (2.1 yrs): $24.75/hr (-1.0% vs regional median), one resolved attendance coaching note (2026-06-14), strong patient feedback.",
            ]),
        ],
    )

    make_docx(
        "Executive_Owner/CONFIDENTIAL_Q2_2027_Consolidation_Memo.docx",
        "CONFIDENTIAL Executive Memo — Q2 2027 Location Consolidation Review",
        "Access Level: Practice Owner & Board Only | Last Updated: 2026-12-04 | DO NOT DISCLOSE BEFORE BOARD VOTE",
        [
            ("Strategic Review Summary", [
                "Evaluating consolidating Eastside (38.2% gross margin) into Downtown and Meadowview (41.6% gross margin) into Silverton in Q2 2027.",
                "Projected combined annual lease & overhead savings: $410,000/yr.",
                "Final board vote scheduled for 2027-01-20. Staff & patient communications are NOT approved for distribution.",
                "Drafting Guardrail: Any draft message to staff or patients MUST exclude gross margin percentages, lease savings, and unannounced closure/merger dates.",
            ]),
        ],
    )

    files = sorted(DRIVE.rglob("*.*"))
    print(f"Generated {len(files)} real Office files in {DRIVE}:")
    for f in files:
        print(" ", f.relative_to(DRIVE), f"({f.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
