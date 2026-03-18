import json
import re
import io
from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
import requests
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph,
    Spacer, HRFlowable, KeepTogether
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

app = Flask(__name__)
CORS(app)

OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME = "granite3.3:2b"


# ──────────────────────────────────────────────────────────
#  Health check
# ──────────────────────────────────────────────────────────
@app.route("/health")
def health():
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        if r.status_code == 200:
            models = [m["name"] for m in r.json().get("models", [])]
            granite_available = any(MODEL_NAME in m for m in models)
            return jsonify({
                "status": "ok",
                "ollama": "running",
                "granite_available": granite_available,
                "available_models": models
            })
    except Exception as e:
        pass
    return jsonify({"status": "error", "ollama": "not running", "message": "Start Ollama first"}), 503


# ──────────────────────────────────────────────────────────
#  Curriculum Generation
# ──────────────────────────────────────────────────────────
def build_prompt(skill, level, semesters, weekly_hours, industry):
    return f"""You are a curriculum designer. Output ONLY valid JSON, no extra text.

Create a curriculum:
- Skill: {skill}
- Level: {level}
- Semesters: {semesters}
- Weekly Hours: {weekly_hours}
- Industry: {industry}

JSON structure (follow exactly):
{{"program_title":"string","total_credits":number,"duration":"{semesters} semesters","overview":"string","semesters":[{{"semester_number":1,"title":"string","courses":[{{"course_code":"string","course_name":"string","credits":3,"description":"string","topics":["t1","t2","t3"],"learning_outcomes":["o1","o2"]}}]}}],"capstone":{{"title":"string","description":"string","credits":6}}}}

Rules:
- Exactly {semesters} semesters
- 3 courses per semester
- Make content specific to {skill} at {level} level
- Output ONLY the JSON object, nothing else"""


def call_ollama(prompt):
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.3,
            "num_predict": 3000,
            "num_ctx": 2048,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
        }
    }
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json=payload,
        timeout=300
    )
    response.raise_for_status()
    return response.json().get("response", "")


def extract_json(raw_text):
    """Try multiple strategies to extract valid JSON from the model response."""
    # 1. Direct parse
    try:
        return json.loads(raw_text.strip())
    except Exception:
        pass

    # 2. Extract JSON block between first { and last }
    match = re.search(r'\{.*\}', raw_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass

    # 3. Try to find a JSON code block
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', raw_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            pass

    return None


def build_fallback_curriculum(skill, level, semesters, weekly_hours, industry):
    """Generate a deterministic fallback if the model fails."""
    sem_list = []
    titles = [
        "Foundations", "Core Concepts", "Advanced Topics",
        "Specialization", "Applied Practice", "Capstone Preparation",
        "Research & Innovation", "Professional Mastery"
    ]
    for i in range(1, int(semesters) + 1):
        courses = []
        for j in range(1, 5):
            courses.append({
                "course_code": f"C{i}0{j}",
                "course_name": f"{skill} {titles[min(i-1, len(titles)-1)]} Course {j}",
                "credits": 3,
                "description": f"A foundational course in {skill} covering semester {i} topics.",
                "topics": ["Theory", "Practice", "Case Studies", "Assessments"],
                "learning_outcomes": ["Understand core concepts", "Apply knowledge practically"]
            })
        sem_list.append({
            "semester_number": i,
            "title": titles[min(i-1, len(titles)-1)],
            "courses": courses
        })

    return {
        "program_title": f"{level} in {skill}",
        "total_credits": int(semesters) * 12,
        "duration": f"{semesters} semesters",
        "overview": f"A comprehensive {level} program in {skill} with {industry} industry focus.",
        "semesters": sem_list,
        "capstone": {
            "title": f"{skill} Capstone Project",
            "description": f"An industry-focused capstone project applying {skill} skills in the {industry} domain.",
            "credits": 6
        }
    }


@app.route("/api/generate-curriculum", methods=["POST"])
def generate_curriculum():
    data = request.get_json()
    skill = data.get("skill", "").strip()
    level = data.get("level", "Bachelor's")
    semesters = data.get("semesters", 4)
    weekly_hours = data.get("weekly_hours", "15-20")
    industry = data.get("industry", "General")

    if not skill:
        return jsonify({"error": "Skill field is required"}), 400

    try:
        prompt = build_prompt(skill, level, semesters, weekly_hours, industry)
        raw = call_ollama(prompt)
        curriculum = extract_json(raw)

        if not curriculum:
            print(f"[WARN] Could not parse model response. Using fallback.\nRaw: {raw[:500]}")
            curriculum = build_fallback_curriculum(skill, level, semesters, weekly_hours, industry)
            curriculum["_warning"] = "AI response could not be parsed; fallback curriculum used."
        
        return jsonify({"success": True, "curriculum": curriculum})

    except requests.exceptions.ConnectionError:
        return jsonify({"error": "Cannot connect to Ollama. Please start Ollama first."}), 503
    except requests.exceptions.Timeout:
        return jsonify({"error": "Model timed out. Try again or reduce semesters count."}), 504
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ──────────────────────────────────────────────────────────
#  PDF Export
# ──────────────────────────────────────────────────────────
def generate_pdf(curriculum):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=0.75*inch, leftMargin=0.75*inch,
        topMargin=0.75*inch, bottomMargin=0.75*inch
    )

    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'Title', parent=styles['Title'],
        fontSize=20, spaceAfter=6, textColor=colors.HexColor('#1a1a2e'),
        alignment=TA_CENTER
    )
    subtitle_style = ParagraphStyle(
        'Subtitle', parent=styles['Normal'],
        fontSize=11, spaceAfter=12, textColor=colors.HexColor('#4a4a8a'),
        alignment=TA_CENTER
    )
    sem_header_style = ParagraphStyle(
        'SemHeader', parent=styles['Heading2'],
        fontSize=13, spaceBefore=14, spaceAfter=6,
        textColor=colors.HexColor('#1a1a2e'),
        backColor=colors.HexColor('#e8e8f8'),
        leftIndent=4, rightIndent=4
    )
    course_name_style = ParagraphStyle(
        'CourseName', parent=styles['Normal'],
        fontSize=10, textColor=colors.HexColor('#1a1a2e'), leading=14
    )
    body_style = ParagraphStyle(
        'Body', parent=styles['Normal'],
        fontSize=9, textColor=colors.HexColor('#333333'), leading=13
    )
    tag_style = ParagraphStyle(
        'Tag', parent=styles['Normal'],
        fontSize=8, textColor=colors.HexColor('#4a4a8a'), leading=12
    )

    story = []

    # Header
    story.append(Paragraph(curriculum.get("program_title", "Curriculum"), title_style))
    story.append(Paragraph(curriculum.get("overview", ""), subtitle_style))

    # Summary table
    total_credits = curriculum.get("total_credits", "N/A")
    duration = curriculum.get("duration", "N/A")
    sem_count = len(curriculum.get("semesters", []))
    total_courses = sum(len(s.get("courses", [])) for s in curriculum.get("semesters", []))
    
    summary_data = [
        ["Total Credits", "Duration", "Semesters", "Total Courses"],
        [str(total_credits), str(duration), str(sem_count), str(total_courses)]
    ]
    summary_table = Table(summary_data, colWidths=[1.5*inch]*4)
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1a1a2e')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,0), 10),
        ('BACKGROUND', (0,1), (-1,1), colors.HexColor('#e8e8f8')),
        ('FONTSIZE', (0,1), (-1,1), 11),
        ('FONTNAME', (0,1), (-1,1), 'Helvetica-Bold'),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#e8e8f8')]),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(Spacer(1, 8))
    story.append(summary_table)
    story.append(Spacer(1, 14))

    # Semesters
    for sem in curriculum.get("semesters", []):
        sem_title = f"Semester {sem.get('semester_number','?')}: {sem.get('title','')}"
        story.append(Paragraph(sem_title, sem_header_style))

        for course in sem.get("courses", []):
            # Course header row
            code = course.get("course_code", "")
            name = course.get("course_name", "")
            credits = course.get("credits", 3)
            desc = course.get("description", "")
            topics = course.get("topics", [])
            outcomes = course.get("learning_outcomes", [])

            course_header = Table(
                [[Paragraph(f"<b>{code}</b> — {name}", course_name_style),
                  Paragraph(f"<b>{credits} Credits</b>", course_name_style)]],
                colWidths=[5.5*inch, 1.0*inch]
            )
            course_header.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f0f0ff')),
                ('TOPPADDING', (0,0), (-1,-1), 6),
                ('BOTTOMPADDING', (0,0), (-1,-1), 6),
                ('LEFTPADDING', (0,0), (0,0), 8),
                ('ALIGN', (1,0), (1,0), 'RIGHT'),
                ('RIGHTPADDING', (1,0), (1,0), 8),
                ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#bbbbdd')),
            ]))

            course_desc = Paragraph(desc, body_style)
            topics_str = "  ·  ".join(topics)
            course_topics = Paragraph(f"<i>Topics:</i> {topics_str}", tag_style)
            outcomes_str = " | ".join(outcomes)
            course_outcomes = Paragraph(f"<i>Outcomes:</i> {outcomes_str}", tag_style)

            keep = KeepTogether([
                course_header,
                Spacer(1, 2),
                course_desc,
                course_topics,
                course_outcomes,
                Spacer(1, 6),
            ])
            story.append(keep)

        story.append(Spacer(1, 8))

    # Capstone
    capstone = curriculum.get("capstone", {})
    if capstone:
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#1a1a2e')))
        story.append(Spacer(1, 6))
        cap_title = f"Capstone Project: {capstone.get('title', '')}  ({capstone.get('credits', 6)} Credits)"
        story.append(Paragraph(cap_title, sem_header_style))
        story.append(Paragraph(capstone.get("description", ""), body_style))

    doc.build(story)
    buffer.seek(0)
    return buffer


@app.route("/api/download-pdf", methods=["POST"])
def download_pdf():
    data = request.get_json()
    curriculum = data.get("curriculum")
    if not curriculum:
        return jsonify({"error": "No curriculum data provided"}), 400
    try:
        pdf_buffer = generate_pdf(curriculum)
        title_slug = re.sub(r'[^a-z0-9]+', '_', curriculum.get("program_title", "curriculum").lower())
        filename = f"{title_slug}_curriculum.pdf"
        return send_file(
            pdf_buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=filename
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ──────────────────────────────────────────────────────────
#  Serve Frontend
# ──────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


if __name__ == "__main__":
    print("=" * 50)
    print("  CurricuForge — GenAI Curriculum Generator")
    print("=" * 50)
    print(f"  Model: {MODEL_NAME} via Ollama")
    print(f"  URL:   http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, host="0.0.0.0", port=5000)
