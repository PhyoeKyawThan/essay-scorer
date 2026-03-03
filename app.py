import gradio as gr
import pandas as pd
import numpy as np
import joblib
import nltk
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import io
from PIL import Image
from nltk.tokenize import word_tokenize
from nltk import pos_tag
from nltk.stem import WordNetLemmatizer
from scipy.sparse import hstack, csr_matrix
import time
import plotly.graph_objects as go
import plotly.express as px
from wordcloud import WordCloud

# Download NLTK data if needed
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    nltk.download('averaged_perceptron_tagger')
    nltk.download('wordnet')
    nltk.download('punkt_tab')
    nltk.download('averaged_perceptron_tagger_eng')

# Define the same cleaning function used during training
def nltk_with_pos_tagging(text):
    """Advanced cleaning: Keep only certain parts of speech"""
    if not isinstance(text, str) or not text.strip():
        return ""
    
    try:
        # Tokenize
        tokens = word_tokenize(text.lower())
        
        # Get POS tags
        pos_tags = pos_tag(tokens)
        
        # Keep only nouns, verbs, adjectives, and adverbs (content words)
        content_words = []
        for word, tag in pos_tags:
            if tag.startswith(('NN', 'VB', 'JJ', 'RB')) and word.isalpha():
                # Lemmatize
                lemmatizer = WordNetLemmatizer()
                if tag.startswith('NN'):
                    word = lemmatizer.lemmatize(word, pos='n')
                elif tag.startswith('VB'):
                    word = lemmatizer.lemmatize(word, pos='v')
                elif tag.startswith('JJ'):
                    word = lemmatizer.lemmatize(word, pos='a')
                else:
                    word = lemmatizer.lemmatize(word)
                content_words.append(word)
        
        return ' '.join(content_words)
    except Exception as e:
        return ""

def extract_statistics(text):
    """Extract text statistics"""
    if not isinstance(text, str) or not text.strip():
        return 0, 0, 0
    
    try:
        tokens = word_tokenize(str(text))
        sentences = nltk.sent_tokenize(str(text))
        
        word_count = len(tokens)
        sentence_count = len(sentences)
        avg_word_length = np.mean([len(w) for w in tokens]) if tokens else 0
        
        return word_count, sentence_count, avg_word_length
    except Exception as e:
        return 0, 0, 0

# Load all saved components
print("🔄 Loading model and components...")
try:
    model = joblib.load('models/essay_scorer_model.pkl')
    tfidf = joblib.load('models/tfidf_vectorizer.pkl')
    scaler = joblib.load('models/feature_scaler.pkl')
    config = joblib.load('models/config.pkl')
    print("✅ Model loaded successfully!")
except FileNotFoundError:
    print("❌ Model files not found! Please train the model first.")
    exit(1)

def predict_essay_score(essay_text):
    """
    Predict score for a single essay with detailed analysis
    """
    if not essay_text or len(essay_text.strip()) < 10:
        return 0, {
            "word_count": 0,
            "sentence_count": 0,
            "avg_word_length": 0,
            "unique_words": 0,
            "reading_time": 0,
            "lexical_diversity": 0,
            "confidence": 0
        }
    
    # Step 1: Clean the text
    cleaned_text = nltk_with_pos_tagging(essay_text)
    
    # Step 2: Extract statistics
    word_count, sentence_count, avg_word_length = extract_statistics(essay_text)
    
    # Additional statistics for analysis
    unique_words = len(set(word_tokenize(str(essay_text).lower())))
    reading_time = word_count / 200  # Average reading speed: 200 words per minute
    
    # Step 3: Transform text using TF-IDF
    X_tfidf = tfidf.transform([cleaned_text])
    
    # Step 4: Scale statistics
    stats_array = np.array([[word_count, sentence_count, avg_word_length]])
    stats_scaled = scaler.transform(stats_array)
    
    # Step 5: Combine features
    X_combined = hstack([X_tfidf, csr_matrix(stats_scaled)])
    
    # Step 6: Predict
    score = model.predict(X_combined)[0]
    score_rounded = int(np.round(score).clip(1, 6))
    
    # Get prediction confidence (based on tree variance)
    try:
        tree_predictions = np.array([tree.predict(X_combined)[0] for tree in model.estimators_])
        confidence = 1 - (np.std(tree_predictions) / 2)  # Normalized confidence
        confidence = max(0, min(1, confidence))  # Clamp between 0 and 1
    except:
        confidence = 0.5  # Default confidence if calculation fails
    
    stats_dict = {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_word_length": round(avg_word_length, 2),
        "unique_words": unique_words,
        "reading_time": round(reading_time, 1),
        "lexical_diversity": round(unique_words / word_count, 3) if word_count > 0 else 0,
        "confidence": round(confidence, 3)
    }
    
    return score_rounded, stats_dict

def create_gauge_chart(score):
    """Create a gauge chart for the score"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Essay Score", 'font': {'size': 24}},
        gauge={
            'axis': {'range': [1, 6], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [1, 2], 'color': '#ffcccc'},
                {'range': [2, 3], 'color': '#ffb3b3'},
                {'range': [3, 4], 'color': '#ffffcc'},
                {'range': [4, 5], 'color': '#ccffcc'},
                {'range': [5, 6], 'color': '#99ff99'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': score
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={'color': "darkblue", 'family': "Arial"}
    )
    
    return fig

def create_wordcloud(essay_text):
    """Create a wordcloud from the essay text"""
    if not essay_text or len(essay_text.strip()) < 10:
        return None
    
    try:
        wordcloud = WordCloud(
            width=800, 
            height=400, 
            background_color='white',
            max_words=100,
            colormap='viridis'
        ).generate(essay_text)
        
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.tight_layout(pad=0)
        
        # Convert to PIL Image
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
        buf.seek(0)
        img = Image.open(buf)
        plt.close()
        
        return img
    except Exception as e:
        print(f"Wordcloud error: {e}")
        return None

def analyze_essay(essay_text):
    """Main function for Gradio interface"""
    if not essay_text or len(essay_text.strip()) < 10:
        return (
            "⚠️ Please enter a longer essay (minimum 10 characters)",
            None,
            1,
            "No statistics available",
            None
        )
    
    # Get prediction
    score, stats = predict_essay_score(essay_text)
    
    # Create gauge chart
    gauge = create_gauge_chart(score)
    
    # Create wordcloud
    wordcloud_img = create_wordcloud(essay_text)
    
    # Generate feedback based on score
    if score <= 2:
        feedback = "🔴 **Low Score**: This essay needs significant improvement. Focus on developing your ideas, improving structure, and using more sophisticated vocabulary."
    elif score <= 3:
        feedback = "🟡 **Below Average**: Your essay has some good points but needs work on organization and depth of analysis."
    elif score <= 4:
        feedback = "🟢 **Average**: Solid essay with good structure. Work on adding more specific examples and complex sentence structures."
    elif score <= 5:
        feedback = "💚 **Good**: Well-written essay! Consider refining your arguments and adding more nuanced analysis."
    else:
        feedback = "🌟 **Excellent**: Outstanding essay! Great structure, vocabulary, and analysis."
    
    # Format statistics as a string (not a dictionary)
    stats_text = f"""
### 📊 Essay Statistics
- **Words**: {stats['word_count']}
- **Sentences**: {stats['sentence_count']}
- **Unique Words**: {stats['unique_words']}
- **Lexical Diversity**: {stats['lexical_diversity']}
- **Avg Word Length**: {stats['avg_word_length']} characters
- **Reading Time**: ~{stats['reading_time']} minutes
- **Prediction Confidence**: {stats['confidence']*100:.1f}%
    """
    
    # Add tips based on statistics
    if stats['word_count'] < 100:
        stats_text += "\n\n⚠️ **Tip**: Your essay is quite short. Consider developing your ideas more fully."
    if stats['lexical_diversity'] < 0.5:
        stats_text += "\n\n💡 **Tip**: Try using more varied vocabulary to improve your score."
    
    return feedback, gauge, score, stats_text, wordcloud_img

def batch_analyze(file):
    """Analyze multiple essays from a file with Title,Essay_Text columns"""
    if file is None:
        return pd.DataFrame(), None
    
    try:
        # Read the file
        if file.name.endswith('.csv'):
            df = pd.read_csv(file.name)
            
            # Check if required columns exist
            if 'Title' not in df.columns or 'Essay_Text' not in df.columns:
                return pd.DataFrame({"Error": ["CSV file must contain 'Title' and 'Essay_Text' columns"]}), None
            
            # Extract titles and essays
            titles = df['Title'].tolist()
            essays = df['Essay_Text'].tolist()
        elif file.name.endswith('.txt'):
            return pd.DataFrame({"Error": ["TXT format not supported for batch analysis. Please use CSV with 'Title,Essay_Text' columns."]}), None
        else:
            return pd.DataFrame({"Error": ["Unsupported file format. Please upload CSV file with 'Title,Essay_Text' columns."]}), None
        
        # Analyze each essay
        results = []
        for i, (title, essay) in enumerate(zip(titles[:10], essays[:10])):  # Limit to first 10 for performance
            if isinstance(essay, str) and essay.strip():
                score, stats = predict_essay_score(essay)
                results.append({
                    'Title': title if isinstance(title, str) and title.strip() else f"Essay {i+1}",
                    'Score': score,
                    'Words': stats['word_count'],
                    'Confidence': f"{stats['confidence']*100:.1f}%",
                    'Preview': essay[:100] + "..." if len(essay) > 100 else essay
                })
        
        if not results:
            return pd.DataFrame({"Error": ["No valid essays found in file"]}), None
        
        # Create results dataframe
        results_df = pd.DataFrame(results)
        
        # Create distribution chart
        fig = px.histogram(results_df, x='Score', nbins=6, 
                          title='Score Distribution by Essay',
                          color_discrete_sequence=['darkblue'])
        fig.update_layout(
            xaxis=dict(tickmode='linear', tick0=1, dtick=1, range=[0.5, 6.5]),
            showlegend=False,
            height=400
        )
        
        # Add hover data showing titles
        fig.update_traces(
            hovertemplate='<b>Score: %{x}</b><br>Count: %{y}<br>Hover for details<extra></extra>'
        )
        
        return results_df, fig
        
    except Exception as e:
        return pd.DataFrame({"Error": [f"Error processing file: {str(e)}"]}), None

# Create the Gradio interface
with gr.Blocks(title="📝 Essay Scoring System", theme=gr.themes.Soft()) as app:
    gr.Markdown("""
    # 📝 AI-Powered Essay Scoring System
    
    This system uses a Random Forest model trained on the ASAP dataset to evaluate essays and predict scores on a scale of 1-6.
    
    ### How it works:
    1. Enter your essay in the text box below
    2. Click "Analyze Essay" to get a predicted score
    3. Review detailed statistics and feedback
    """)
    
    with gr.Tab("Single Essay Analysis"):
        with gr.Row():
            with gr.Column(scale=2):
                essay_input = gr.Textbox(
                    lines=10,
                    placeholder="Paste your essay here...",
                    label="📄 Enter Your Essay",
                    info="Minimum 10 characters required"
                )
                analyze_btn = gr.Button("🔍 Analyze Essay", variant="primary", size="lg")
                
                with gr.Row():
                    clear_btn = gr.Button("🗑️ Clear", variant="secondary")
                    sample_btn = gr.Button("📋 Load Sample Essay", variant="secondary")
        
        with gr.Row():
            with gr.Column(scale=1):
                feedback_output = gr.Markdown(label="📊 Feedback")
                gauge_output = gr.Plot(label="Score Gauge")
            
            with gr.Column(scale=1):
                score_display = gr.Number(label="Predicted Score (1-6)", value=1, minimum=1, maximum=6)
                stats_output = gr.Markdown(label="📈 Statistics")
        
        with gr.Row():
            wordcloud_output = gr.Image(label="☁️ Word Cloud", type="pil")
    
    with gr.Tab("Batch Analysis"):
        gr.Markdown("""
        ### 📁 Batch Analysis
        Upload a CSV file containing multiple essays with the following columns:
        
        - **Title**: Essay title (will be displayed in results)
        - **Essay_Text**: The full essay content
        
        #### CSV Format Example:
        ```
        Title,Essay_Text
        "Climate Change Essay","Global warming is one of the most urgent..."
        "Technology Essay","Technology has revolutionized how we..."
        ```
        
        **Note**: Only the first 10 essays will be processed for performance.
        """)
        
        with gr.Row():
            file_input = gr.File(label="Upload CSV File", file_types=[".csv"])
            batch_btn = gr.Button("📊 Analyze Batch", variant="primary")
        
        with gr.Row():
            batch_results = gr.Dataframe(
                label="Batch Results (with Titles)",
                row_count=300,
                interactive=False
            )
        
        with gr.Row():
            batch_chart = gr.Plot(label="Score Distribution")
    
    with gr.Tab("Model Information"):
        gr.Markdown(f"""
        ### 🤖 Model Details
        
        - **Model Type**: {config.get('model_type', 'Random Forest')}
        - **Number of Trees**: {config.get('n_estimators', 100)}
        - **Features**: {config.get('max_features', 3000)} TF-IDF features + 3 statistical features
        - **Score Range**: 1-6 points
        
        ### 🔍 How Scores Are Calculated
        
        1. **Text Cleaning**: POS tagging keeps only nouns, verbs, adjectives, and adverbs
        2. **Feature Extraction**: 
           - TF-IDF vectors from cleaned text
           - Statistical features (word count, sentence count, avg word length)
        3. **Prediction**: Random Forest regression with rounding to nearest integer
        
        ### 📊 Feature Importance
        
        The model considers:
        - Content words (nouns, verbs, adjectives, adverbs)
        - Essay length and structure
        - Vocabulary sophistication
        
        ### 🎯 Score Interpretation
        
        - **1-2**: Needs significant improvement
        - **3**: Below average
        - **4**: Average
        - **5**: Good
        - **6**: Excellent
        """)
    
    # Set up event handlers
    def clear_all():
        return "", None, 1, "No statistics available", None
    
    def load_sample():
        sample = """Global warming is one of the most urgent and complex issues facing humanity today. It refers to the long-term increase in the Earth's average surface temperature due to human activities, particularly the release of greenhouse gases into the atmosphere. 

The primary cause of global warming is the increase in greenhouse gases such as carbon dioxide, methane, and nitrous oxide. Since the Industrial Revolution, countries have relied heavily on coal, oil, and natural gas to power factories and generate electricity. 

Global warming has far-reaching environmental consequences. One of the most visible impacts is the melting of polar ice caps and glaciers, which contributes to rising sea levels. Extreme weather events are becoming more frequent and intense, disrupting communities and threatening food security.

Combating global warming requires both mitigation and adaptation strategies. Mitigation involves reducing greenhouse gas emissions by transitioning to renewable energy sources such as solar, wind, and hydropower. Adaptation measures help communities prepare for the impacts that are already unavoidable.

In conclusion, global warming is a global challenge that demands immediate and sustained action. By embracing sustainable practices and strengthening international cooperation, humanity can reduce the impacts of climate change and protect the planet for future generations."""
        return sample
    
    analyze_btn.click(
        fn=analyze_essay,
        inputs=essay_input,
        outputs=[feedback_output, gauge_output, score_display, stats_output, wordcloud_output]
    )
    
    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[essay_input, gauge_output, score_display, stats_output, wordcloud_output]
    )
    
    sample_btn.click(
        fn=load_sample,
        inputs=[],
        outputs=essay_input
    )
    
    batch_btn.click(
        fn=batch_analyze,
        inputs=file_input,
        outputs=[batch_results, batch_chart]
    )

if __name__ == "__main__":
    print("\n" + "="*50)
    print("🚀 Starting Gradio Essay Scoring Interface")
    print("="*50)
    print("\n📝 The interface will be available at:")
    print("   - Local URL: http://127.0.0.1:7860")
    print("   - Share URL: Will be provided after launch (for sharing)")
    print("\n💡 Press Ctrl+C to stop the server")
    print("="*50 + "\n")
    
    app.queue()
    app.launch(share=False, debug=True)  # Set share=False for local use