"""
Generate a synthetic patient health record PDF for pipeline testing.

Includes realistic PHI (names, dates, MRN, phone) so the redactor can be verified,
and realistic medical content so the agents have something meaningful to extract.

Run:  python tests/data/generate_sample_pdf.py
Output: tests/data/sample_patient_record.pdf
"""

from fpdf import FPDF
from pathlib import Path

OUTPUT_PATH = Path(__file__).parent / "sample_patient_record.pdf"

# ── Synthetic record content ──────────────────────────────────────────────────
# PHI fields are intentional - the redactor must mask all of these
RECORD = {
    "patient_name": "John Mitchell",
    "dob": "03/15/1968",
    "mrn": "MRN: 789456123",
    "phone": "555-234-5678",
    "email": "john.mitchell@email.com",
    "provider": "Dr. Sarah Johnson, M.D.",
    "hospital": "City General Hospital",
    "secondary_hospital": "Westside Endocrinology Clinic",
    "admit_date": "2024-11-12",
    "condition": "Type 2 Diabetes Mellitus",
    "hba1c": "8.4%",
    "fasting_glucose": "187 mg/dL",
}

SECTIONS = [
    (
        "PATIENT INFORMATION",
        f"""Patient Name: {RECORD['patient_name']}
Date of Birth: {RECORD['dob']}
{RECORD['mrn']}
Phone: {RECORD['phone']}
Email: {RECORD['email']}
Admission Date: {RECORD['admit_date']}
Primary Provider: {RECORD['provider']}
Facility: {RECORD['hospital']}"""
    ),
    (
        "CHIEF COMPLAINT & DIAGNOSIS",
        f"""The patient presents with persistent fatigue, increased thirst, and frequent urination
over the past three months. Lab results confirm elevated fasting glucose of {RECORD['fasting_glucose']}
and HbA1c of {RECORD['hba1c']}, consistent with poorly controlled {RECORD['condition']}.

Primary Diagnosis: {RECORD['condition']} (ICD-10: E11.9)
Secondary Diagnosis: Hypertension (ICD-10: I10)

The patient was referred by {RECORD['provider']} at {RECORD['hospital']} following a routine
annual physical. A follow-up appointment is scheduled at {RECORD['secondary_hospital']}
for specialist consultation."""
    ),
    (
        "CURRENT STANDARD OF CARE",
        f"""The current management plan for {RECORD['condition']} follows established clinical guidelines:

1. Pharmacological Treatment:
   - Metformin 500mg twice daily with meals (first-line therapy)
   - Blood pressure management: Lisinopril 10mg once daily
   - Aspirin 81mg daily for cardiovascular risk reduction

2. Monitoring Protocol:
   - HbA1c testing every 3 months until target (<7.0%) is achieved
   - Fasting blood glucose self-monitoring twice daily
   - Annual kidney function panel and urine microalbumin
   - Annual dilated eye examination

3. Lifestyle Modifications:
   - Low glycemic index diet with caloric restriction (1800 kcal/day)
   - Minimum 150 minutes of moderate aerobic exercise per week
   - Smoking cessation counseling (patient is a current smoker)
   - Weight loss target: 7-10% of current body weight

Current HbA1c of {RECORD['hba1c']} indicates suboptimal control. Dose titration of
Metformin to 1000mg twice daily is recommended at the next review."""
    ),
    (
        "HEALTHCARE PROVIDERS & INSTITUTIONS",
        f"""Primary Care Physician:
{RECORD['provider']}
{RECORD['hospital']}
Department of Internal Medicine
DOB: {RECORD['dob']} - Patient admitted under Dr. Johnson's care since January 2024-01-08

Specialist Referral:
Dr. Michael Torres, M.D. - Endocrinologist
{RECORD['secondary_hospital']}
Appointment scheduled: 2024-12-03

Care Coordination:
The patient is currently receiving care across two institutions:
- {RECORD['hospital']}: primary care and annual monitoring
- {RECORD['secondary_hospital']}: specialist endocrinology management

Insurance provider has authorized referral. All records to be shared between
{RECORD['hospital']} and {RECORD['secondary_hospital']} under the patient's consent."""
    ),
    (
        "CLINICAL NOTES",
        f"""November 12, 2024 - Attending note by {RECORD['provider']}:

Patient {RECORD['patient_name']} (DOB: {RECORD['dob']}) presents today for a diabetes
management review. Patient reports difficulty adhering to dietary restrictions and has
not been exercising regularly. Current Metformin dose is not achieving glycemic targets.

Physical Examination:
- Weight: 94 kg, BMI: 31.2 (obese)
- Blood Pressure: 142/88 mmHg (elevated)
- No evidence of peripheral neuropathy on examination
- Fundoscopic exam deferred to ophthalmology

Assessment:
Poorly controlled Type 2 Diabetes Mellitus with comorbid hypertension. Patient requires
intensification of pharmacological therapy and stronger support for lifestyle intervention.

Plan:
1. Increase Metformin to 1000mg twice daily
2. Initiate referral to certified diabetes educator
3. Discuss addition of SGLT2 inhibitor (Empagliflozin) at next visit if HbA1c remains
   above 8.0% - evidence supports cardiovascular benefit in high-risk patients
4. Refer to {RECORD['secondary_hospital']} for specialist evaluation
5. Follow up in 3 months or sooner if symptoms worsen

Contact: {RECORD['phone']} | {RECORD['email']}"""
    ),
]


# ── PDF generator ─────────────────────────────────────────────────────────────

def generate_pdf() -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Title
    pdf.set_font("Helvetica", style="B", size=16)
    pdf.cell(0, 10, "PATIENT HEALTH RECORD - CONFIDENTIAL", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)
    pdf.cell(0, 6, "This document contains Protected Health Information (PHI). Handle per HIPAA guidelines.",
             align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)

    for heading, body in SECTIONS:
        # Section heading
        pdf.set_font("Helvetica", style="B", size=12)
        pdf.set_fill_color(220, 220, 220)
        pdf.cell(0, 8, heading, fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

        # Section body
        pdf.set_font("Helvetica", size=10)
        pdf.multi_cell(0, 6, body)
        pdf.ln(6)

    pdf.output(str(OUTPUT_PATH))
    print(f"Sample PDF generated: {OUTPUT_PATH}")
    print(f"PHI fields included for redaction testing:")
    print(f"  - Name:  {RECORD['patient_name']}")
    print(f"  - DOB:   {RECORD['dob']}")
    print(f"  - MRN:   {RECORD['mrn']}")
    print(f"  - Phone: {RECORD['phone']}")
    print(f"  - Email: {RECORD['email']}")
    print(f"Medical content included:")
    print(f"  - Condition:  {RECORD['condition']}")
    print(f"  - Treatment:  Metformin + Lisinopril + lifestyle plan")
    print(f"  - Hospitals:  {RECORD['hospital']}, {RECORD['secondary_hospital']}")


if __name__ == "__main__":
    generate_pdf()
