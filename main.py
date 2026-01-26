import os
from flask import Flask, render_template, request
from src.analyzer import analyze_sentiment, generate_summary, check_spam

app = Flask(__name__, 
            template_folder='src/templates',
            static_folder='src/static')

def process_text(text, analysis_type='analyze'):
    if analysis_type == 'analyze':
        return analyze_sentiment(text)
    elif analysis_type == 'summarize':
        return generate_summary(text)
    elif analysis_type == 'Email_Fraud_Analyzer':
        return check_spam(text)
    else:
        return "Invalid analysis type"

@app.route('/', methods=['GET', 'POST'])
def process_input_analyze():
    text_input = None
    result = None
    if request.method == 'POST':
        try:
            text_input = request.form['textInput']
            result = process_text(text_input, analysis_type='analyze')
        except Exception as e:
            result = f"Error: {str(e)}"
    return render_template('index.html', text_input=text_input, result=result)

@app.route('/summarize', methods=['GET', 'POST'])
def process_input_summarize():
    text_input = None
    result = None
    if request.method == 'POST':
        try:
            text_input = request.form['textInput']
            result = process_text(text_input, analysis_type='summarize')
        except Exception as e:
            result = f"Error: {str(e)}"
    return render_template('index1.html', text_input=text_input, result=result)

@app.route('/Email_Fraud_Analyzer', methods=['GET', 'POST'])
def process_input_Email_analyzer():
    text_input = None
    result = None
    if request.method == 'POST':
        try:
            text_input = request.form['textInput']
            result = process_text(text_input, analysis_type='Email_Fraud_Analyzer')
        except Exception as e:
            result = f"Error: {str(e)}"
    return render_template('index2.html', text_input=text_input, result=result)

if __name__ == "__main__":
    app.run(debug=True, port=8000)
