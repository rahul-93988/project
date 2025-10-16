from flask import Flask, render_template, request, jsonify
import os
import fitz  # PyMuPDF for PDF processing
import cv2
import torch.nn as nn
import pytesseract
import torch
from transformers import BertTokenizer, BertModel
from sklearn.metrics.pairwise import cosine_similarity
from difflib import SequenceMatcher
import numpy as np

app = Flask(__name__)

# Load BERT model & tokenizer
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
bert_model = BertModel.from_pretrained("bert-base-uncased")
class CRNN(nn.Module):
    def __init__(self, embedding_dim=768, hidden_dim=256, output_dim=128):
        super(CRNN, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=embedding_dim, out_channels=256, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(input_size=256, hidden_size=hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = x.unsqueeze(2)  # Add extra dimension
        x = self.relu(self.conv1(x))
        x, _ = self.lstm(x)
        x = self.fc(x[:, -1, :])  # Take last LSTM output
        return x

# Initialize CRNN model (not used for similarity calculation)
crnn_model = CRNN()

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


def extract_text_from_pdf(pdf_path):
    text = ""
    doc = fitz.open(pdf_path)
    for page in doc:
        text += page.get_text("text")
    return text


def extract_text_from_image(image_path):
    image = cv2.imread(image_path)
    text = pytesseract.image_to_string(image)
    return text

def crnn_model(pdf_path):
    text = ""
    doc = fitz.open(pdf_path)
    for page in doc:
        text += page.get_text("text")
    return text

def get_bert_embedding(text):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = bert_model(**inputs)
    return outputs.last_hidden_state[:, 0, :].numpy()


def compare_texts(student_text, teacher_text):
    if not student_text or not teacher_text:
        return 0

    # Get BERT embeddings
    student_embedding = get_bert_embedding(student_text)
    teacher_embedding = get_bert_embedding(teacher_text)

    # Compute Cosine Similarity
    similarity = cosine_similarity(student_embedding, teacher_embedding)[0][0]

    # Compute Levenshtein Ratio for word similarity
    sequence_matcher = SequenceMatcher(None, student_text, teacher_text)
    levenshtein_ratio = sequence_matcher.ratio()

    # Final score (70% Cosine Similarity, 30% Levenshtein Distance)
    final_score = (similarity * 70) + (levenshtein_ratio * 30)
    
    return round(final_score, 2)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/text", methods=["GET", "POST"])
def text_upload():
    if request.method == "POST":
        teacher_text = request.form["teacher_text"]
        student_text = request.form["student_text"]
        score = compare_texts(student_text, teacher_text)
        return jsonify({"score": score})
    return render_template("text_upload.html")


@app.route("/pdf", methods=["GET", "POST"])
def pdf_upload():
    if request.method == "POST":
        teacher_file = request.files["teacher_pdf"]
        student_file = request.files["student_pdf"]

        teacher_path = os.path.join(app.config["UPLOAD_FOLDER"], teacher_file.filename)
        student_path = os.path.join(app.config["UPLOAD_FOLDER"], student_file.filename)

        teacher_file.save(teacher_path)
        student_file.save(student_path)

        teacher_text = extract_text_from_pdf(teacher_path)
        student_text = extract_text_from_pdf(student_path)

        score = compare_texts(student_text, teacher_text)
        return jsonify({"score": score})
    
    return render_template("pdf_upload.html")


@app.route("/image", methods=["GET", "POST"])
def image_upload():
    if request.method == "POST":
        teacher_file = request.files["teacher_image"]
        student_file = request.files["student_image"]

        teacher_path = os.path.join(app.config["UPLOAD_FOLDER"], teacher_file.filename)
        student_path = os.path.join(app.config["UPLOAD_FOLDER"], student_file.filename)

        teacher_file.save(teacher_path)
        student_file.save(student_path)

        teacher_text = extract_text_from_image(teacher_path)
        student_text = extract_text_from_image(student_path)

        score = compare_texts(student_text, teacher_text)
        return jsonify({"score": score})
    
    return render_template("image_upload.html")


if __name__ == "__main__":
    app.run(debug=True)
