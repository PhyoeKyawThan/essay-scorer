# save this as 'predict_essay.py'

import pandas as pd
import numpy as np
import joblib
import nltk
from nltk.tokenize import word_tokenize
from nltk import pos_tag
from nltk.stem import WordNetLemmatizer
from scipy.sparse import hstack, csr_matrix

# Download NLTK data if needed
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('wordnet')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger_eng')

# Define the same cleaning function used during training
def nltk_with_pos_tagging(text):
    """Advanced cleaning: Keep only certain parts of speech"""
    if not isinstance(text, str):
        return ""
    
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

def extract_statistics(text):
    """Extract text statistics"""
    tokens = word_tokenize(str(text))
    sentences = nltk.sent_tokenize(str(text))
    
    word_count = len(tokens)
    sentence_count = len(sentences)
    avg_word_length = np.mean([len(w) for w in tokens]) if tokens else 0
    
    return word_count, sentence_count, avg_word_length

# Load all saved components
print("Loading model and components...")
model = joblib.load('models/essay_scorer_model.pkl')
tfidf = joblib.load('models/tfidf_vectorizer.pkl')
scaler = joblib.load('models/feature_scaler.pkl')
config = joblib.load('models/config.pkl')
print("✅ Model loaded successfully!")

def predict_essay_score(essay_text):
    """
    Predict score for a single essay
    """
    # Step 1: Clean the text
    cleaned_text = nltk_with_pos_tagging(essay_text)
    
    # Step 2: Extract statistics
    word_count, sentence_count, avg_word_length = extract_statistics(essay_text)
    
    # Step 3: Transform text using TF-IDF
    X_tfidf = tfidf.transform([cleaned_text])
    
    # Step 4: Scale statistics
    stats_array = np.array([[word_count, sentence_count, avg_word_length]])
    stats_scaled = scaler.transform(stats_array)
    
    # Step 5: Combine features
    X_combined = hstack([X_tfidf, csr_matrix(stats_scaled)])
    
    # Step 6: Predict
    score = model.predict(X_combined)[0]
    score_rounded = np.round(score).clip(1, 6)
    
    return score_rounded

def predict_batch(essay_list):
    """
    Predict scores for multiple essays
    """
    predictions = []
    for essay in essay_list:
        score = predict_essay_score(essay)
        predictions.append(score)
    return predictions

if __name__ == "__main__":
    sample_essay = """Global warming is one of the most urgent and complex issues facing humanity today. It refers to the long-term increase in the Earth’s average surface temperature due to human activities, particularly the release of greenhouse gases into the atmosphere. While the Earth’s climate has changed naturally over millions of years, the current rate of warming is unprecedented in modern history and is largely driven by industrialization, deforestation, and the burning of fossil fuels.

Causes of Global Warming

The primary cause of global warming is the increase in greenhouse gases such as carbon dioxide (CO₂), methane (CH₄), and nitrous oxide (N₂O). Since the Industrial Revolution, countries have relied heavily on coal, oil, and natural gas to power factories, generate electricity, and fuel transportation. The widespread use of these fossil fuels releases large amounts of CO₂ into the atmosphere.

Organizations like the Intergovernmental Panel on Climate Change have provided strong scientific evidence that human activities are the dominant cause of recent global warming. Deforestation also plays a significant role, as trees that absorb CO₂ are cut down for agriculture, urban expansion, and logging. Additionally, industrial farming releases methane from livestock and fertilizers, further contributing to the problem.

Effects on the Environment

Global warming has far-reaching environmental consequences. One of the most visible impacts is the melting of polar ice caps and glaciers, which contributes to rising sea levels. Low-lying coastal areas and island nations are especially vulnerable to flooding and erosion.

Extreme weather events are becoming more frequent and intense. Heatwaves, droughts, hurricanes, and heavy rainfall disrupt communities, destroy infrastructure, and threaten food security. For example, regions around the Arctic are warming at nearly twice the global average rate, causing significant ecological changes.

Furthermore, rising ocean temperatures lead to coral bleaching and the destruction of marine ecosystems. The loss of biodiversity weakens natural systems and reduces their ability to adapt to environmental changes.

Impacts on Human Society

Global warming does not only affect the environment; it also has serious social and economic consequences. Agriculture is particularly vulnerable, as changes in rainfall patterns and temperature can reduce crop yields. This threatens food supplies and increases prices, especially in developing countries.

Human health is also at risk. Increased temperatures can cause heat-related illnesses, while the spread of diseases carried by insects, such as mosquitoes, may expand into new regions. Vulnerable populations—including children, the elderly, and low-income communities—are often the most affected.

International efforts have been made to address climate change. Agreements like the Paris Agreement aim to limit global temperature rise by reducing greenhouse gas emissions. Although progress has been made, stronger cooperation and commitment are still needed from governments, industries, and individuals.

Solutions and the Way Forward

Combating global warming requires both mitigation and adaptation strategies. Mitigation involves reducing greenhouse gas emissions by transitioning to renewable energy sources such as solar, wind, and hydropower. Improving energy efficiency, promoting public transportation, and encouraging sustainable agriculture are also essential steps.

Adaptation measures help communities prepare for the impacts that are already unavoidable. This includes building resilient infrastructure, protecting natural ecosystems, and developing early warning systems for extreme weather events.

Individuals can also contribute by conserving energy, reducing waste, using public transportation, and supporting environmentally responsible policies. Education and awareness play a crucial role in inspiring collective action.

Conclusion

Global warming is a global challenge that demands immediate and sustained action. Its causes are deeply rooted in modern lifestyles and economic systems, but solutions are within reach if societies are willing to change. By embracing sustainable practices, strengthening international cooperation, and fostering innovation, humanity can reduce the impacts of climate change and protect the planet for future generations."""
    
    predicted_score = predict_essay_score(sample_essay)
    print(f"\n Sample Essay:")
    print(sample_essay)
    print(f"\n Predicted Score: {predicted_score}/6")
    
    test_essays = [
       """I can’t sleep without them!” my face scrunched up, clutching piles of cushions in an uncharacteristic moment of seven-year-old stubbornness. An overnight trip without my Stitch face pillow? My dolphin pillow pets?  This was absolutely unacceptable, robbing me of the comfort and structure that was my nightly routine. Today, ten-years later, I still relish flopping backwards onto my bed, cushioned by my carefully curated collection of pillows, each encasing a different side of myself:

Smiling beside me is my chibi avocado pillow, a celebratory gift from my parents for finally trying guacamole. Green, mushy, yucky! I once wrinkled my nose in disgust at the outward appearance of this vegetable (fruit?): before tasting the tableside guac at our favorite Mexican joint. Today, I laugh at the “avocado anecdote” looking at this pillow, but simultaneously remember the message my parents sent me; a reminder to never dismiss new opportunities at first glance. 

Near the avocado, a ruffled teal pillow from Target sits atop its matching ruffled duvet. Struck with inspiration to redesign my room, I bought this pillow in middle school, after viewing an artsy article in American Girl Magazine’s spring spread. Design continues to fuel my burning creative spark, whether through computing or character art. From the “Coding Projects in Scratch” book, I took inspiration to tinker with block-based programming, designing my own graphics-based puzzles & platformers that provided me the fundamentals to pursue higher-level CS in Python & Java. In the pages of Christopher Hart’s “Master Guide to Drawing Anime”, I study dynamic character composition and the intricacies of cell shading, applying these illustrative techniques to my own digital art.

Propped against the headboard, a My Melody pillow cushions my head, a nod to my former aversion to all things “cute.” At age thirteen, the mere thought of being seen sleeping with a pink, fluffy, bunny pillow (Hello Kitty-branded, no less!) horrified me. Now, through My Melody, I embrace my whimsical side, unapologetically jamming out to bubbly idol music or squealing over the turquoise, twin-tailed virtual popstar Hatsune Miku. While tuning synthesized singing vocals for my VOCALOID cover channel on YouTube, my inner geek shines through my usually studious and composed exterior.

Lounging lazily beside my bed sits the master pillow, Slothogus, the 3 foot tall, jumbo stuffed sloth, doubling as my go-to living room throw pillow. As my brain rapidly flips between subjects, whether cramming fundamental forces in AP Physics 1, rapidly typing an 11-page research report for AP Seminar, or frantically debugging Java assignments for my Columbia U class, I often find myself overwhelmed by my academic “overachiever" habits. To quiet this mental clamor, I spare a moment of rest on Slothogus’ plush shoulder. From his stitched smile, I learn to take advantage of what little downtime I have. Be like Slothogus, I inhale, letting my academic-addled anxieties dissipate as I binge a few episodes of Gilmore Girls or Great British Bake Off with my family. 

Maybe by next year, I will have broken 1:00 in the 100 fly, finished my Girl Scout Gold Award Project, and developed the next cutting-edge software to synthesize singing. Maybe, I’ll turn in my first capstone project for Intro to Computational Linguistics. And maybe, I’ll have added another pillow to the collection, so I can take the day off and have a lie in.

I’ll sleep on it.""",
        "This is a well-structured essay with complex arguments and good vocabulary usage throughout the text.",
    ]
    
    batch_predictions = predict_batch(test_essays)
    print(f"\n📊 Batch Predictions:")
    for i, (essay, score) in enumerate(zip(test_essays, batch_predictions)):
        print(f"Essay {i+1}: {essay[:50]}... → Score: {score}/6")