"""
Flask web interface for Forest RAG System
"""
import os
import sys
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
import base64

# Add src to path
sys.path.append(str(Path(__file__).parent))
from src.rag_system import ForestRAGSystem

# Load environment
load_dotenv()

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Create uploads folder
Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True)

# Initialize RAG system
print("Initializing Forest RAG System...")
rag_system = ForestRAGSystem(openai_api_key=os.getenv('OPENAI_API_KEY'))
print("RAG System ready!")


@app.route('/')
def index():
    """Render main page."""
    return render_template('index.html')


@app.route('/query', methods=['POST'])
def query():
    """Handle query requests."""
    try:
        # Get parameters
        query_text = request.form.get('query', '').strip()
        use_kg = request.form.get('use_kg', 'true').lower() == 'true'
        use_rerank = request.form.get('use_rerank', 'true').lower() == 'true'
        top_k = int(request.form.get('top_k', 5))
        
        # Handle image upload
        image_path = None
        if 'image' in request.files:
            file = request.files['image']
            if file and file.filename:
                filename = secure_filename(file.filename)
                image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(image_path)
        
        # Validate
        if not query_text and not image_path:
            return jsonify({'error': 'Please provide a query text or image'}), 400
        
        # Perform query
        results = rag_system.query(
            query_text=query_text if query_text else "What is this species?",
            query_image_path=image_path,
            use_kg=use_kg,
            top_k=top_k,
            rerank=use_rerank
        )
        
        # Format results for frontend
        formatted_results = []
        for species in results['final_results']:
            # Convert image to base64 if exists
            image_base64 = None
            if species.get('image_path') and os.path.exists(species['image_path']):
                try:
                    with open(species['image_path'], 'rb') as img_file:
                        image_base64 = base64.b64encode(img_file.read()).decode('utf-8')
                except Exception as e:
                    print(f"Error loading image: {e}")
            
            formatted_results.append({
                'scientific_name': species.get('scientific_name', 'Unknown'),
                'common_name': species.get('common_name', ''),
                'kingdom': species.get('kingdom', ''),
                'family': species.get('family', ''),
                'genus': species.get('genus', ''),
                'description': species.get('description', ''),
                'wikipedia_summary': species.get('wikipedia_summary', ''),
                'image_base64': image_base64,
                'rerank_score': round(species.get('rerank_score', 0), 3) if species.get('rerank_score') else None,
                'search_type': species.get('search_type', 'unknown'),
                'kg_relation': species.get('kg_relation', ''),
                'conservation_status': species.get('conservation_status', '')
            })
        
        # Clean up uploaded image
        if image_path and os.path.exists(image_path):
            try:
                os.remove(image_path)
            except:
                pass
        
        return jsonify({
            'success': True,
            'query': results['query'],
            'answer': results['answer'],
            'results': formatted_results,
            'total_results': len(formatted_results)
        })
        
    except Exception as e:
        print(f"Error processing query: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/stats')
def stats():
    """Get system statistics."""
    try:
        stats = rag_system.kg.get_statistics()
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "="*60)
    print("Forest RAG System - Web Interface")
    print("="*60)
    print("\nStarting server at http://localhost:5000")
    print("Press Ctrl+C to stop\n")
    app.run(debug=True, host='0.0.0.0', port=5000)