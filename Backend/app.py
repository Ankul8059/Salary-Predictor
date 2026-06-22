from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load Trained Model
model = pickle.load(open("salary_model.pkl", "rb"))

# Encoding Maps

gender_map = {
    "Male": 1,
    "Female": 0
}

degree_map = {
    "BCA": 0,
    "BE": 1,
    "BSc": 2,
    "BTech": 3
}

branch_map = {
    "AI": 0,
    "CS": 1,
    "DS": 2,
    "Electrical": 3,
    "IT": 4,
    "Mechanical": 5
}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        gender = gender_map[
            request.form["gender"]
        ]

        age = int(
            request.form["age"]
        )

        degree = degree_map[
            request.form["degree"]
        ]

        branch = branch_map[
            request.form["branch"]
        ]

        cgpa = float(
            request.form["cgpa"]
        )

        backlogs = int(
            request.form["backlogs"]
        )

        internships = int(
            request.form["internships"]
        )

        certifications = int(
            request.form["certifications"]
        )

        coding_skills = int(
            request.form["coding_skills"]
        )

        communication_skills = int(
            request.form["communication_skills"]
        )

        aptitude_score = int(
            request.form["aptitude_score"]
        )

        projects = int(
            request.form["projects"]
        )

        data = pd.DataFrame([[
            gender,
            age,
            degree,
            branch,
            cgpa,
            backlogs,
            internships,
            certifications,
            coding_skills,
            communication_skills,
            aptitude_score,
            projects
        ]], columns=[

            "gender",
            "age",
            "degree",
            "branch",
            "cgpa",
            "backlogs",
            "internships",
            "certifications",
            "coding_skills",
            "communication_skills",
            "aptitude_score",
            "projects"

        ])

        prediction = model.predict(data)[0]

        return render_template(
            "index.html",
            prediction=round(prediction, 2)
        )

    except Exception as e:

        return render_template(
            "index.html",
            prediction=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(
        debug=True
    )