
from flask import (
    Flask,
    render_template,
    request,
    send_from_directory,
    url_for,
    send_file
)

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak
)
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.piecharts import Pie
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch

from datetime import datetime

import pandas as pd
import joblib
import os
import uuid


# ==========================================
# 1. FLASK APPLICATION SETUP
# ==========================================

app = Flask(
    __name__,
    template_folder=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "templates"
    )
)

app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "final_model_bundle.pkl"
)

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
preprocessor = bundle["preprocessor"]
target_labels = bundle["target_labels"]
feature_columns = bundle["feature_columns"]


# ==========================================
# 3. HOME PAGE
# ==========================================

@app.route("/")
def home():
    return render_template("index.html")


# ==========================================
# 4. SINGLE PATIENT PREDICTION PAGE
# ==========================================

@app.route("/single-prediction")
def single_prediction():
    return render_template("predict.html")


# ==========================================
# 5. SINGLE PATIENT PREDICTION
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    try:
        form = request.form

        insulin_raw = form.get("insulin", "No")

        engineered_cols = [
            "medication_risk",
            "diagnosis_risk",
            "combined_risk_index",
            "total_visits",
            "visit_frequency",
            "has_insulin"
        ]

        patient_data = {
            col: form.get(col, "")
            for col in feature_columns
            if col not in engineered_cols
        }

        # Encode race
        patient_data["race"] = {
            "Caucasian": 0,
            "AfricanAmerican": 1,
            "Hispanic": 2,
            "Asian": 3,
            "Other": 4
        }[patient_data["race"]]

        # Encode gender
        patient_data["gender"] = {
            "Male": 0,
            "Female": 1,
            "Unknown/Invalid": 2
        }[patient_data["gender"]]

        # Encode insulin
        patient_data["insulin"] = {
            "No": 0,
            "Steady": 1,
            "Up": 2,
            "Down": 3
        }[insulin_raw]

        # Encode change
        patient_data["change"] = {
            "No": 0,
            "Ch": 1
        }[patient_data["change"]]

        # Encode diabetes medication
        patient_data["diabetesMed"] = {
            "No": 0,
            "Yes": 1
        }[patient_data["diabetesMed"]]

        # Convert numeric features
        numeric_columns = [
            "admission_type_id",
            "discharge_disposition_id",
            "admission_source_id",
            "time_in_hospital",
            "num_lab_procedures",
            "num_procedures",
            "num_medications",
            "number_outpatient",
            "number_emergency",
            "number_inpatient",
            "number_diagnoses"
        ]

        for col in numeric_columns:
            patient_data[col] = int(patient_data[col])

        # Feature engineering: medication risk
        num_medications = patient_data["num_medications"]

        if num_medications < 10:
            medication_risk = 0
        elif num_medications < 15:
            medication_risk = 1
        elif num_medications < 20:
            medication_risk = 2
        else:
            medication_risk = 3

        # Feature engineering: diagnosis risk
        number_diagnoses = patient_data["number_diagnoses"]

        if number_diagnoses < 4:
            diagnosis_risk = 0
        elif number_diagnoses <= 5:
            diagnosis_risk = 1
        elif number_diagnoses <= 7:
            diagnosis_risk = 2
        else:
            diagnosis_risk = 3

        # Total visits
        total_visits = (
            patient_data["number_outpatient"]
            + patient_data["number_emergency"]
            + patient_data["number_inpatient"]
        )

        # Visit frequency
        if total_visits == 0:
            visit_frequency = 0
        elif total_visits <= 2:
            visit_frequency = 1
        elif total_visits <= 4:
            visit_frequency = 2
        else:
            visit_frequency = 3

        # Add engineered features
        patient_data["medication_risk"] = medication_risk
        patient_data["diagnosis_risk"] = diagnosis_risk

        patient_data["combined_risk_index"] = (
            medication_risk + diagnosis_risk
        )

        patient_data["total_visits"] = total_visits
        patient_data["visit_frequency"] = visit_frequency

        patient_data["has_insulin"] = (
            1 if insulin_raw in ["Up", "Down", "Steady"] else 0
        )

        # Arrange features in training order
        input_df = pd.DataFrame(
            [patient_data],
            columns=feature_columns
        )

        # Preprocessing
        processed_data = preprocessor.transform(input_df)

        # Prediction
        prediction = int(model.predict(processed_data)[0])

        predicted_label = target_labels[prediction]

        # ======================================
        # GET ALL THREE CLASS PROBABILITIES
        # ======================================

        probabilities = model.predict_proba(processed_data)[0]

        # Match each probability to its actual model class ID.
        # target_labels maps class IDs: 0 -> NO, 1 -> >30, 2 -> <30.
        class_probabilities = {
            target_labels[int(class_id)]: round(float(prob) * 100, 2)
            for class_id, prob in zip(model.classes_, probabilities)
        }

        # Keep the existing >30 probability display.
        readmission_probability = round(
            float(class_probabilities[">30"]),
            2
        )

        chart_labels = [
            "NO Readmission",
            "Readmitted >30 Days",
            "Readmitted <30 Days"
        ]

        chart_values = [
            round(float(class_probabilities["NO"]), 2),
            round(float(class_probabilities[">30"]), 2),
            round(float(class_probabilities["<30"]), 2)
        ]

        # Project-defined probability band
        if readmission_probability < 30:
            risk_level = "Low"
        elif readmission_probability < 60:
            risk_level = "Medium"
        else:
            risk_level = "High"

        return render_template(
            "result.html",
            prediction=predicted_label,
            probability=readmission_probability,
            risk_level=risk_level,
            chart_labels=chart_labels,
            chart_values=chart_values
        )

    except Exception as e:
        return f"Prediction Error: {str(e)}", 400


# ==========================================
# 6. BATCH CSV UPLOAD PAGE
# ==========================================

@app.route("/batch-upload")
def batch_upload():
    return render_template("batch.html")


# ==========================================
# 7. PREDICTION REPORTS PAGE
# ==========================================

@app.route("/reports")
def reports():

    csv_files = [
        file for file in os.listdir(OUTPUT_FOLDER)
        if file.endswith(".csv")
    ]

    if not csv_files:
        return render_template(
            "reports.html",
            total=0,
            no_count=0,
            gt30_count=0,
            lt30_count=0
        )

    latest_file = max(
        csv_files,
        key=lambda file: os.path.getmtime(
            os.path.join(OUTPUT_FOLDER, file)
        )
    )

    df = pd.read_csv(
        os.path.join(OUTPUT_FOLDER, latest_file)
    )

    predictions = df["Predicted_Readmission"]

    total = len(df)
    no_count = int((predictions == "NO").sum())
    gt30_count = int((predictions == ">30").sum())
    lt30_count = int((predictions == "<30").sum())

    return render_template(
        "reports.html",
        total=total,
        no_count=no_count,
        gt30_count=gt30_count,
        lt30_count=lt30_count
    )


# ==========================================
# 8. BATCH CSV PREDICTION
# ==========================================

@app.route("/batch-prediction", methods=["POST"])
def batch_prediction():

    try:

        # Check uploaded file
        if "file" not in request.files:
            return "No file uploaded"

        file = request.files["file"]

        if file.filename == "":
            return "Please select a CSV file"

        if not file.filename.lower().endswith(".csv"):
            return "Please upload a CSV file"

        # Read CSV
        df = pd.read_csv(file)

        if df.empty:
            return "The uploaded CSV file is empty"

        # Remove target column if present
        if "readmitted" in df.columns:
            df = df.drop(columns=["readmitted"])

        # Engineered columns
        engineered_cols = [
            "medication_risk",
            "diagnosis_risk",
            "combined_risk_index",
            "total_visits",
            "visit_frequency",
            "has_insulin"
        ]

        # Required original input columns
        required_columns = [
            col for col in feature_columns
            if col not in engineered_cols
        ]

        # Check missing columns
        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            return (
                "Missing columns: " + ", ".join(missing_columns),
                400
            )

        df = df[required_columns].copy()

        # Encode categorical values
        df["race"] = df["race"].map({
            "Caucasian": 0,
            "AfricanAmerican": 1,
            "Hispanic": 2,
            "Asian": 3,
            "Other": 4
        })

        df["gender"] = df["gender"].map({
            "Male": 0,
            "Female": 1,
            "Unknown/Invalid": 2
        })

        df["insulin"] = df["insulin"].map({
            "No": 0,
            "Steady": 1,
            "Up": 2,
            "Down": 3
        })

        df["change"] = df["change"].map({
            "No": 0,
            "Ch": 1
        })

        df["diabetesMed"] = df["diabetesMed"].map({
            "No": 0,
            "Yes": 1
        })

        # Convert numeric columns
        numeric_columns = [
            "admission_type_id",
            "discharge_disposition_id",
            "admission_source_id",
            "time_in_hospital",
            "num_lab_procedures",
            "num_procedures",
            "num_medications",
            "number_outpatient",
            "number_emergency",
            "number_inpatient",
            "number_diagnoses"
        ]

        for col in numeric_columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

        # ======================================
        # FEATURE ENGINEERING
        # ======================================

        df["medication_risk"] = pd.cut(
            df["num_medications"].fillna(0),
            bins=[-1, 9, 14, 19, float("inf")],
            labels=[0, 1, 2, 3]
        ).astype(int)

        df["diagnosis_risk"] = pd.cut(
            df["number_diagnoses"].fillna(0),
            bins=[-1, 3, 5, 7, float("inf")],
            labels=[0, 1, 2, 3]
        ).astype(int)

        df["combined_risk_index"] = (
            df["medication_risk"] + df["diagnosis_risk"]
        )

        df["total_visits"] = (
            df["number_outpatient"].fillna(0)
            + df["number_emergency"].fillna(0)
            + df["number_inpatient"].fillna(0)
        )

        df["visit_frequency"] = pd.cut(
            df["total_visits"],
            bins=[-1, 0, 2, 4, float("inf")],
            labels=[0, 1, 2, 3]
        ).astype(int)

        df["has_insulin"] = (
            df["insulin"].isin([1, 2, 3])
        ).astype(int)

        # Arrange features in training order
        input_df = df[feature_columns].copy()

        # Apply saved preprocessing
        processed_data = preprocessor.transform(input_df)

        # ======================================
        # GENERATE PREDICTIONS AND PROBABILITIES
        # ======================================

        predictions = model.predict(processed_data)

        probabilities = model.predict_proba(processed_data)

        # Add class probabilities to DataFrame
        df["Probability_NO"] = (
            probabilities[:, 0] * 100
        ).round(2)

        df["Probability_GT30"] = (
            probabilities[:, 1] * 100
        ).round(2)

        df["Probability_LT30"] = (
            probabilities[:, 2] * 100
        ).round(2)

        # Add predicted class
        df["Predicted_Readmission"] = [
            target_labels[int(p)] for p in predictions
        ]

        # ======================================
        # SAVE PREDICTION RESULTS AS CSV
        # ======================================

        output_filename = (
            f"batch_predictions_{uuid.uuid4().hex[:8]}.csv"
        )

        output_path = os.path.join(
            OUTPUT_FOLDER,
            output_filename
        )

        df.to_csv(output_path, index=False)

        # ======================================
        # DISPLAY BATCH RESULTS
        # ======================================

        display_columns = [
            "Predicted_Readmission",
            "Probability_NO",
            "Probability_GT30",
            "Probability_LT30"
        ]

        return render_template(
            "batch_result.html",
            tables=df[display_columns].to_html(
                classes="table",
                index=False,
                float_format=lambda x: f"{x:.2f}%"
            ),
            total=len(df),
            download_url=url_for(
                "download_file",
                filename=output_filename
            )
        )

    except Exception as e:
        return f"Batch Prediction Error: {str(e)}", 400


# ==========================================
# 9. DOWNLOAD BATCH PREDICTION CSV
# ==========================================

@app.route("/download/<filename>")
def download_file(filename):

    return send_from_directory(
        OUTPUT_FOLDER,
        filename,
        as_attachment=True
    )

# ==========================================
# 10. GENERATE PDF PREDICTION REPORT
# ==========================================


# ==========================================
# PROFESSIONAL PDF PREDICTION REPORT
# ==========================================

@app.route("/download-report")
def download_report():

    try:

        # --------------------------------------
        # 1. FIND LATEST PREDICTION CSV
        # --------------------------------------

        csv_files = [
            file for file in os.listdir(OUTPUT_FOLDER)
            if file.endswith(".csv")
        ]

        if not csv_files:
            return "Please upload a CSV and generate predictions first."

        latest_file = max(
            csv_files,
            key=lambda file: os.path.getmtime(
                os.path.join(OUTPUT_FOLDER, file)
            )
        )

        df = pd.read_csv(
            os.path.join(OUTPUT_FOLDER, latest_file)
        )

        if "Predicted_Readmission" not in df.columns:
            return "Prediction results are missing from the CSV."

        # --------------------------------------
        # 2. CALCULATE SUMMARY
        # --------------------------------------

        predictions = df["Predicted_Readmission"]

        total = len(df)

        no_count = int((predictions == "NO").sum())
        gt30_count = int((predictions == ">30").sum())
        lt30_count = int((predictions == "<30").sum())

        report_date = datetime.now().strftime(
            "%d-%m-%Y %H:%M:%S"
        )

        # --------------------------------------
        # 3. CREATE PDF DOCUMENT
        # --------------------------------------

        pdf_path = os.path.join(
            OUTPUT_FOLDER,
            "hospital_readmission_report.pdf"
        )

        document = SimpleDocTemplate(
            pdf_path,
            pagesize=A4,
            rightMargin=40,
            leftMargin=40,
            topMargin=50,
            bottomMargin=50
        )

        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            fontSize=23,
            leading=30,
            textColor=colors.HexColor("#17365D"),
            alignment=TA_CENTER,
            spaceAfter=20
        )

        subtitle_style = ParagraphStyle(
            "Subtitle",
            parent=styles["Normal"],
            fontSize=12,
            leading=20,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#475569")
        )

        heading_style = ParagraphStyle(
            "SectionHeading",
            parent=styles["Heading2"],
            fontSize=15,
            textColor=colors.HexColor("#17365D"),
            spaceBefore=12,
            spaceAfter=12
        )

        story = []

        # ======================================
        # 4. COVER PAGE
        # ======================================

        story.append(Spacer(1, 1.4 * inch))

        story.append(
            Paragraph(
                "HOSPITAL READMISSION<br/>"
                "PREDICTION SYSTEM",
                title_style
            )
        )

        story.append(
            Paragraph(
                "Machine Learning Project Report",
                subtitle_style
            )
        )

        story.append(Spacer(1, 0.7 * inch))

        cover_data = [
            ["Project", "Hospital Readmission Prediction"],
            ["Technology", "Python, Flask, Machine Learning"],
            ["Model", "XGBoost"],
            ["Report Date", report_date]
        ]

        cover_table = Table(
            cover_data,
            colWidths=[120, 300]
        )

        cover_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (0, -1),
                 colors.HexColor("#DBEAFE")),
                ("TEXTCOLOR", (0, 0), (-1, -1),
                 colors.HexColor("#1E293B")),
                ("GRID", (0, 0), (-1, -1), 0.7,
                 colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 12),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
            ])
        )

        story.append(cover_table)

        story.append(Spacer(1, 1 * inch))

        story.append(
            Paragraph(
                "Generated by the Hospital Readmission "
                "Prediction application",
                subtitle_style
            )
        )

        story.append(PageBreak())

        # ======================================
        # 5. REPORT OVERVIEW
        # ======================================

        story.append(
            Paragraph(
                "1. Prediction Summary",
                heading_style
            )
        )

        story.append(
            Paragraph(
                f"Report generated: {report_date}",
                styles["Normal"]
            )
        )

        story.append(Spacer(1, 15))

        summary_data = [
            ["Prediction Category", "Number of Patients"],
            ["Total Patients", str(total)],
            ["NO", str(no_count)],
            [">30", str(gt30_count)],
            ["<30", str(lt30_count)]
        ]

        summary_table = Table(
            summary_data,
            colWidths=[240, 180],
            repeatRows=1
        )

        summary_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0),
                 colors.HexColor("#17365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0),
                 colors.white),
                ("GRID", (0, 0), (-1, -1), 0.7,
                 colors.HexColor("#CBD5E1")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("PADDING", (0, 0), (-1, -1), 10),
                ("BACKGROUND", (0, 1), (-1, -1),
                 colors.HexColor("#F1F5F9"))
            ])
        )

        story.append(summary_table)

        story.append(Spacer(1, 25))

        # ======================================
        # 6. PREDICTION DISTRIBUTION PIE CHART
        # ======================================

        story.append(
            Paragraph(
                "2. Prediction Distribution",
                heading_style
            )
        )

        chart = Drawing(400, 230)

        pie = Pie()
        pie.x = 105
        pie.y = 20
        pie.width = 190
        pie.height = 190

        pie.data = [
            no_count,
            gt30_count,
            lt30_count
        ]

        pie.labels = [
            "NO",
            ">30",
            "<30"
        ]

        pie.slices.strokeWidth = 1
        pie.slices[0].fillColor = colors.HexColor("#3498DB")
        pie.slices[1].fillColor = colors.HexColor("#FF6384")
        pie.slices[2].fillColor = colors.HexColor("#FF9F40")

        chart.add(pie)

        story.append(chart)

        story.append(Spacer(1, 15))

        # ======================================
        # 7. AVERAGE CLASS PROBABILITIES
        # ======================================

        story.append(
            Paragraph(
                "3. Average Model Class Probabilities",
                heading_style
            )
        )

        probability_columns = [
            "Probability_NO",
            "Probability_GT30",
            "Probability_LT30"
        ]

        if all(
            col in df.columns
            for col in probability_columns
        ):

            probability_data = [
                ["Class", "Average Probability"]
            ]

            probability_labels = [
                ("NO", "Probability_NO"),
                (">30", "Probability_GT30"),
                ("<30", "Probability_LT30")
            ]

            for label, column in probability_labels:

                average = pd.to_numeric(
                    df[column],
                    errors="coerce"
                ).mean()

                if pd.isna(average):
                    average_text = "Not available"
                else:
                    average_text = f"{average:.2f}%"

                probability_data.append(
                    [label, average_text]
                )

            probability_table = Table(
                probability_data,
                colWidths=[240, 180]
            )

            probability_table.setStyle(
                TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0),
                     colors.HexColor("#17365D")),
                    ("TEXTCOLOR", (0, 0), (-1, 0),
                     colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.7,
                     colors.HexColor("#CBD5E1")),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("PADDING", (0, 0), (-1, -1), 9)
                ])
            )

            story.append(probability_table)

        else:

            story.append(
                Paragraph(
                    "Class probability columns are unavailable. "
                    "Generate a new batch prediction to include them.",
                    styles["Normal"]
                )
            )

        story.append(Spacer(1, 20))

        # ======================================
        # 8. PATIENT-WISE PREDICTION DETAILS
        # ======================================

        story.append(PageBreak())

        story.append(
            Paragraph(
                "4. Patient-wise Prediction Details",
                heading_style
            )
        )

        story.append(
            Paragraph(
                "The following table displays up to the first "
                "25 patient predictions from the uploaded dataset.",
                styles["Normal"]
            )
        )

        story.append(Spacer(1, 12))

        patient_data = [[
            "Patient",
            "Prediction",
            "NO %",
            ">30 %",
            "<30 %"
        ]]

        for index, row in df.head(25).iterrows():

            no_probability = (
                f"{row['Probability_NO']:.2f}"
                if "Probability_NO" in df.columns
                and pd.notna(row["Probability_NO"])
                else "N/A"
            )

            gt30_probability = (
                f"{row['Probability_GT30']:.2f}"
                if "Probability_GT30" in df.columns
                and pd.notna(row["Probability_GT30"])
                else "N/A"
            )

            lt30_probability = (
                f"{row['Probability_LT30']:.2f}"
                if "Probability_LT30" in df.columns
                and pd.notna(row["Probability_LT30"])
                else "N/A"
            )

            patient_data.append([
                str(index + 1),
                str(row["Predicted_Readmission"]),
                no_probability,
                gt30_probability,
                lt30_probability
            ])

        patient_table = Table(
            patient_data,
            colWidths=[55, 90, 80, 80, 80],
            repeatRows=1
        )

        patient_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0),
                 colors.HexColor("#17365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0),
                 colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5,
                 colors.HexColor("#CBD5E1")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("PADDING", (0, 0), (-1, -1), 8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [
                     colors.white,
                     colors.HexColor("#F1F5F9")
                 ])
            ])
        )

        story.append(patient_table)

        # ======================================
        # 9. DISCLAIMER
        # ======================================

        story.append(Spacer(1, 25))

        story.append(
            Paragraph(
                "5. Disclaimer",
                heading_style
            )
        )

        story.append(
            Paragraph(
                "This project is an educational machine learning "
                "application based on historical hospital data. "
                "Its predictions and estimated class probabilities "
                "are not clinically validated and must not be used "
                "as a substitute for professional medical judgement "
                "or treatment decisions.",
                styles["Normal"]
            )
        )

        # ======================================
        # 10. PAGE NUMBERS
        # ======================================

        def add_page_number(canvas, doc):

            canvas.saveState()

            canvas.setFont("Helvetica", 9)
            canvas.setFillColor(
                colors.HexColor("#64748B")
            )

            page_number = canvas.getPageNumber()

            canvas.drawCentredString(
                A4[0] / 2,
                25,
                f"Page {page_number}"
            )

            canvas.restoreState()

        # ======================================
        # 11. BUILD PDF
        # ======================================

        document.build(
            story,
            onFirstPage=add_page_number,
            onLaterPages=add_page_number
        )

        return send_file(
            pdf_path,
            as_attachment=True,
            download_name="Hospital_Readmission_Report.pdf"
        )

    except Exception as e:

        return f"PDF Report Error: {str(e)}", 500



# ==========================================
# 10. RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    print("Registered Flask routes:")
    print(app.url_map)

    app.run(debug=True)
