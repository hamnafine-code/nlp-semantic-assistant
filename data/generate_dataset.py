"""
Task 1 data: builds a domain-specific corpus (university policies).
Creates:
  data/raw/documents.jsonl        -> 500 policy documents
  data/processed/train.jsonl      -> instruction-response pairs for fine-tuning
  data/processed/test.jsonl       -> held-out questions for evaluation
Replace the templates with real policy text if you collect real documents.
"""
import json, random, os

random.seed(42)
DEPTS = ["Registrar's Office", "Student Affairs", "Finance Office", "Library",
         "Examinations Office", "Hostel Administration", "Academic Affairs",
         "IT Services", "Admissions Office", "Career Services"]

POLICIES = {
    "attendance": {
        "title": "Attendance Policy",
        "facts": [
            "Students must attend at least {p} percent of scheduled lectures to be eligible for the final examination.",
            "Attendance below {p} percent results in a debarment notice issued by the {dept}.",
            "Medical absences require a certificate submitted within {d} working days of returning to campus.",
            "Students arriving more than {m} minutes late are recorded as absent for that session.",
        ],
        "qa": [
            ("What is the minimum attendance required for the final exam?",
             "Students must attend at least {p} percent of scheduled lectures to be eligible for the final examination."),
            ("How many days do I have to submit a medical certificate for an absence?",
             "A medical certificate must be submitted within {d} working days of returning to campus."),
        ],
    },
    "fees": {
        "title": "Fee Payment Policy",
        "facts": [
            "The semester tuition fee of {fee} dollars must be paid before the registration deadline.",
            "Late fee payments incur a penalty of {fee2} dollars per week of delay.",
            "Refund requests for withdrawals are processed by the {dept} within {d} working days.",
            "Students with unpaid dues cannot receive transcripts or graduation clearance.",
        ],
        "qa": [
            ("What happens if I pay my fees late?",
             "Late fee payments incur a penalty of {fee2} dollars per week of delay."),
            ("How long does a tuition refund take?",
             "Refund requests are processed within {d} working days by the Finance Office."),
        ],
    },
    "library": {
        "title": "Library Usage Policy",
        "facts": [
            "Undergraduate students may borrow up to {b} books at a time for a period of {days} days.",
            "Overdue books attract a fine of {fine} cents per day.",
            "Reference materials are for in-library use only and cannot be borrowed.",
            "Students can renew a book online up to {r} times if no reservation exists.",
        ],
        "qa": [
            ("How many books can an undergraduate borrow?",
             "Undergraduate students may borrow up to {b} books at a time."),
            ("What is the fine for returning a book late?",
             "Overdue books attract a fine of {fine} cents per day."),
        ],
    },
    "hostel": {
        "title": "Hostel Residence Policy",
        "facts": [
            "Hostel residents must check in before {t} pm on the first day of each semester.",
            "Visitors are permitted in common areas only until {t2} pm.",
            "Room damage must be reported to the Hostel Administration within {d} days of occupancy.",
            "Residents who leave the hostel for more than {days} days must notify the warden in writing.",
        ],
        "qa": [
            ("What time must hostel residents check in?",
             "Hostel residents must check in before {t} pm on the first day of each semester."),
            ("Who should I notify if I will be away from the hostel for a long time?",
             "Residents must notify the warden in writing if they will be away for more than {days} days."),
        ],
    },
    "exams": {
        "title": "Examination Regulations",
        "facts": [
            "Students must bring a valid student identity card to every examination.",
            "Re-evaluation requests must be filed with the Examinations Office within {d} days of result publication.",
            "A grade of less than {p} percent in the final exam constitutes a failing grade in most courses.",
            "Use of mobile phones during examinations results in immediate disqualification.",
        ],
        "qa": [
            ("What do I need to bring to an exam?",
             "Students must bring a valid student identity card to every examination."),
            ("How soon can I ask for re-evaluation of my result?",
             "Re-evaluation requests must be filed within {d} days of result publication."),
        ],
    },
    "scholarship": {
        "title": "Scholarship Eligibility",
        "facts": [
            "Merit scholarships require a cumulative grade point average of at least {gpa} out of 4.0.",
            "Scholarship recipients must maintain full-time enrollment throughout the academic year.",
            "Applications for need-based aid open on {t2} of each year and close after {d} weeks.",
            "Scholarship funds are credited directly to the student's fee account by the Finance Office.",
        ],
        "qa": [
            ("What GPA do I need for a merit scholarship?",
             "Merit scholarships require a cumulative GPA of at least {gpa} out of 4.0."),
            ("When do need-based aid applications open?",
             "Applications for need-based aid open on {t2} of each year."),
        ],
    },
    "leave": {
        "title": "Staff Leave Policy",
        "facts": [
            "Full-time staff are entitled to {days} days of annual leave per calendar year.",
            "Sick leave requests exceeding {d} consecutive days require a medical report.",
            "Leave applications must be approved by the head of department at least {d} days in advance.",
            "Unused annual leave may be carried forward for a maximum of {b} days.",
        ],
        "qa": [
            ("How many annual leave days do full-time staff get?",
             "Full-time staff are entitled to {days} days of annual leave per calendar year."),
            ("Do I need a medical report for sick leave?",
             "Sick leave exceeding {d} consecutive days requires a medical report."),
        ],
    },
    "it": {
        "title": "IT and Network Usage Policy",
        "facts": [
            "Students receive a university email account that must be used for all official communication.",
            "Passwords must be changed every {d} months and contain at least {p} characters.",
            "Network access is restricted to registered devices, and each student may register up to {b} devices.",
            "Lost devices or suspected account breaches must be reported to IT Services immediately.",
        ],
        "qa": [
            ("How often do I have to change my password?",
             "Passwords must be changed every {d} months."),
            ("How many devices can I register on the campus network?",
             "Each student may register up to {b} devices on the network."),
        ],
    },
    "admissions": {
        "title": "Admissions Requirements",
        "facts": [
            "Applicants must hold a secondary school certificate with at least {p} percent aggregate marks.",
            "Application forms are available from the Admissions Office from {t2} until {d} weeks later.",
            "International applicants must submit an English proficiency score before the offer is issued.",
            "Admission offers must be accepted within {d} days or the seat is released.",
        ],
        "qa": [
            ("What marks do I need to apply for admission?",
             "Applicants must hold a secondary school certificate with at least {p} percent aggregate marks."),
            ("How long do I have to accept an admission offer?",
             "Admission offers must be accepted within {d} days."),
        ],
    },
    "career": {
        "title": "Career Services Policy",
        "facts": [
            "Students may book one-to-one career counselling sessions of {m} minutes each.",
            "Internship placement records must be submitted to Career Services within {d} days of completion.",
            "Career fairs are held twice a year and registration is free for enrolled students.",
            "Resume reviews are available on a walk-in basis between {t} am and {t2} pm on weekdays.",
        ],
        "qa": [
            ("How long is each career counselling session?",
             "Career counselling sessions are {m} minutes each."),
            ("When can I get my resume reviewed?",
             "Resume reviews are available on a walk-in basis on weekdays."),
        ],
    },
}


def params():
    return {
        "p": random.randint(65, 85), "d": random.randint(3, 10),
        "m": random.randint(10, 20), "fee": random.choice([500, 750, 1000, 1500, 2000]),
        "fee2": random.choice([5, 10, 15, 20]), "b": random.randint(3, 8),
        "days": random.randint(7, 30), "fine": random.choice([10, 25, 50]),
        "r": random.randint(1, 3), "t": random.randint(4, 9), "t2": random.randint(5, 11),
        "gpa": random.choice([3.0, 3.25, 3.5, 3.75]),
    }


def build_documents(n=500):
    docs = []
    keys = list(POLICIES)
    for i in range(n):
        key = keys[i % len(keys)]
        pol = POLICIES[key]
        pr = params()
        dept = random.choice(DEPTS)
        sentences = random.sample(pol["facts"], k=3)
        text = " ".join(s.format(dept=dept, **pr) for s in sentences)
        docs.append({"id": i, "policy": key, "title": pol["title"],
                     "department": dept, "text": text})
    return docs


def build_qa(n=300):
    pairs = []
    keys = list(POLICIES)
    for i in range(n):
        pol = POLICIES[keys[i % len(keys)]]
        q, a = random.choice(pol["qa"])
        pr = params()
        pairs.append({"instruction": q, "response": a.format(**pr)})
    return pairs


if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    docs = build_documents(500)
    with open("data/raw/documents.jsonl", "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")

    qa = build_qa(300)
    random.shuffle(qa)
    split = 250
    with open("data/processed/train.jsonl", "w") as f:
        for ex in qa[:split]:
            f.write(json.dumps(ex) + "\n")
    with open("data/processed/test.jsonl", "w") as f:
        for ex in qa[split:]:
            f.write(json.dumps(ex) + "\n")
    print(f"Documents: {len(docs)} | Train: {split} | Test: {len(qa) - split}")
