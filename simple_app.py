import os
import json
import logging
from flask import Flask, render_template, request, jsonify
from werkzeug.middleware.proxy_fix import ProxyFix
from datetime import datetime # Import datetime

# Import the shared database instance
from app import db

# Create the app
app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "dev-secret-key-change-in-production")
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)

# Configure the database
app.config["SQLALCHEMY_DATABASE_URI"] = os.environ.get("DATABASE_URL", "sqlite:///chatbot.db")
app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
    "pool_recycle": 300,
    "pool_pre_ping": True,
}

# Initialize extensions
db.init_app(app)

# Set up logging
logging.basicConfig(level=logging.INFO)

with app.app_context():
    import models
    db.create_all()
    
    # Auto-ingest RAG data if not already present
    def auto_ingest_rag_data():
        """Automatically ingest RAG data on server startup if not already present"""
        try:
            from models import VectorEmbedding
            from rag_system import RAGSystem
            
            # Check if we already have embeddings
            existing_count = VectorEmbedding.query.count()
            
            if existing_count == 0:
                logging.info("[STARTUP] No embeddings found. Starting automatic RAG data ingestion...")
                rag = RAGSystem()
                
                # Initialize with basic financial knowledge first
                rag.initialize_financial_knowledge()
                
                # Then ingest PDF and JSONL data if directories exist
                import os
                pdf_dir = "./data/pdfs"
                jsonl_dir = "./data/jsonl"
                
                if os.path.exists(pdf_dir):
                    logging.info(f"[STARTUP] Ingesting PDFs from {pdf_dir}")
                    rag.ingest_pdfs_from_dir(pdf_dir)
                else:
                    logging.warning(f"[STARTUP] PDF directory not found: {pdf_dir}")
                
                if os.path.exists(jsonl_dir):
                    logging.info(f"[STARTUP] Ingesting JSONL files from {jsonl_dir}")
                    import glob
                    jsonl_files = glob.glob(os.path.join(jsonl_dir, "*.jsonl"))
                    for jf in jsonl_files:
                        rag.ingest_jsonl_evidence_file(jf)
                else:
                    logging.warning(f"[STARTUP] JSONL directory not found: {jsonl_dir}")
                
                # Final count
                final_count = VectorEmbedding.query.count()
                logging.info(f"[STARTUP] RAG data ingestion completed. Total embeddings: {final_count}")
            else:
                logging.info(f"[STARTUP] RAG data already present ({existing_count} embeddings). Skipping ingestion.")
                
        except Exception as e:
            logging.error(f"[STARTUP] Error during automatic RAG ingestion: {str(e)}")
    
    # Run auto-ingestion
    auto_ingest_rag_data()

from chatbot import ChatBot

# Initialize chatbot
chatbot = ChatBot()

@app.route('/')
def index():
    """Main chat interface"""
    return render_template('index_en.html')

@app.route('/api/chat', methods=['POST'])
def handle_chat():
    """Handle chat API requests"""
    try:
        data = request.get_json()
        user_message = data.get('message', '')

        if not user_message:
            return jsonify({'error': 'No message provided'}), 400

        logging.info(f'Received message: {user_message}')

        # Initialize RAG system with financial knowledge if needed
        from models import VectorEmbedding
        if VectorEmbedding.query.count() == 0:
            try:
                chatbot.rag_system.initialize_financial_knowledge()
                logging.info("RAG system initialized from chat endpoint")
            except Exception as e:
                logging.error(f"Error initializing RAG in chat endpoint: {str(e)}")

        # Process message through chatbot
        response = chatbot.process_message(user_message)

        return jsonify(response)

    except Exception as e:
        logging.error(f'Error processing message: {str(e)}')
        return jsonify({
            'error': True,
            'message': f'Error processing your request: {str(e)}'
        }), 500

@app.route('/api/status')
def status():
    """Health check endpoint"""
    return jsonify({'status': 'ok', 'message': 'Financial Chatbot is running'})

@app.route('/health')
def health_check():
    return jsonify({'status': 'healthy', 'timestamp': datetime.utcnow().isoformat()})

@app.route('/ingest-data', methods=['POST'])
def ingest_data():
    """Ingest PDF and JSONL data into the RAG system"""
    try:
        from rag_system import RAGSystem
        rag = RAGSystem()

        # Ingest all local FinanceBench data
        logging.info("Starting data ingestion process...")
        rag.ingest_all_local_financebench(
            pdf_dir="./data/pdfs", 
            jsonl_dir="./data/jsonl"
        )

        # Count total embeddings after ingestion
        from models import VectorEmbedding
        total_embeddings = VectorEmbedding.query.count()

        logging.info(f"Data ingestion completed. Total embeddings: {total_embeddings}")

        return jsonify({
            'status': 'success',
            'message': 'Data ingestion completed successfully',
            'total_embeddings': total_embeddings,
            'timestamp': datetime.utcnow().isoformat()
        })

    except Exception as e:
        logging.error(f"Error during data ingestion: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'Data ingestion failed: {str(e)}',
            'timestamp': datetime.utcnow().isoformat()
        }), 500

@app.route('/force-ingest', methods=['POST'])
def force_ingest():
    """Force ingestion of PDF and JSONL data even if embeddings exist - lightweight version"""
    try:
        from rag_system import RAGSystem
        rag = RAGSystem()

        # Get initial count
        from models import VectorEmbedding
        initial_count = VectorEmbedding.query.count()

        # Force ingest with very small limits to avoid timeout
        logging.info("[FORCE-INGEST] Starting lightweight forced ingestion...")
        
        import os
        import glob
        
        pdf_dir = "./data/pdfs"
        jsonl_dir = "./data/jsonl"
        
        processed_files = []
        
        # Process only 1 PDF for quick testing
        if os.path.exists(pdf_dir):
            pdf_files = sorted(glob.glob(os.path.join(pdf_dir, "*.pdf")))[:1]  # Only 1 PDF
            logging.info(f"[FORCE-INGEST] Processing {len(pdf_files)} PDF(s)")
            for pdf_file in pdf_files:
                try:
                    # Process only first 2 pages to avoid timeout
                    rag.ingest_pdf_file_limited(pdf_file, max_pages=2)
                    processed_files.append(os.path.basename(pdf_file))
                    logging.info(f"[FORCE-INGEST] Successfully processed: {os.path.basename(pdf_file)}")
                except Exception as pdf_error:
                    logging.error(f"[FORCE-INGEST] Failed to process {pdf_file}: {pdf_error}")
            
        # Process JSONL files (they're smaller)
        if os.path.exists(jsonl_dir):
            logging.info(f"[FORCE-INGEST] Processing JSONL files from {jsonl_dir}")
            jsonl_files = glob.glob(os.path.join(jsonl_dir, "*.jsonl"))
            for jf in jsonl_files[:1]:  # Only 1 JSONL file
                try:
                    rag.ingest_jsonl_evidence_file_limited(jf, max_records=10)  # Limit records
                    processed_files.append(os.path.basename(jf))
                except Exception as jsonl_error:
                    logging.error(f"[FORCE-INGEST] Failed to process {jf}: {jsonl_error}")

        # Commit changes
        db.session.commit()

        # Final count
        final_count = VectorEmbedding.query.count()
        processed_count = final_count - initial_count

        logging.info(f"[FORCE-INGEST] Completed. Processed {processed_count} new embeddings")

        return jsonify({
            'status': 'success',
            'message': f'Lightweight ingestion completed. Processed {processed_count} new embeddings from {len(processed_files)} files.',
            'initial_embeddings': initial_count,
            'final_embeddings': final_count,
            'new_embeddings': processed_count,
            'processed_files': processed_files,
            'timestamp': datetime.utcnow().isoformat()
        })

    except Exception as e:
        logging.error(f"Error during force ingestion: {str(e)}")
        db.session.rollback()
        return jsonify({
            'status': 'error',
            'message': f'Force ingestion failed: {str(e)}',
            'timestamp': datetime.utcnow().isoformat()
        }), 500

@app.route('/verify-rag', methods=['GET'])
def verify_rag():
    """Verify RAG data ingestion with detailed statistics"""
    try:
        from models import VectorEmbedding
        import json

        # Get all embeddings
        embeddings = VectorEmbedding.query.all()

        # Statistics
        stats = {
            'total_embeddings': len(embeddings),
            'content_types': {},
            'companies': {},
            'sample_content': [],
            'pdf_documents': set(),
            'jsonl_evidence_count': 0,
            'financial_knowledge_count': 0
        }

        for embedding in embeddings[:100]:  # Limit to first 100 for performance
            # Count by content type
            content_type = embedding.content_type or 'unknown'
            stats['content_types'][content_type] = stats['content_types'].get(content_type, 0) + 1

            # Parse metadata if available
            if embedding.doc_metadata:
                try:
                    metadata = json.loads(embedding.doc_metadata)

                    # Count companies
                    company = metadata.get('company')
                    if company:
                        stats['companies'][company] = stats['companies'].get(company, 0) + 1

                    # Track PDF documents
                    doc_name = metadata.get('doc_name')
                    if doc_name and doc_name.endswith('.pdf'):
                        stats['pdf_documents'].add(doc_name)

                except json.JSONDecodeError:
                    pass

            # Count specific content types
            if content_type == 'jsonl_evidence':
                stats['jsonl_evidence_count'] += 1
            elif content_type == 'financial_knowledge':
                stats['financial_knowledge_count'] += 1

            # Add sample content for verification
            if len(stats['sample_content']) < 5:
                stats['sample_content'].append({
                    'content_type': content_type,
                    'content_preview': embedding.content[:200] + "..." if len(embedding.content) > 200 else embedding.content,
                    'metadata': json.loads(embedding.doc_metadata) if embedding.doc_metadata else None
                })

        # Convert set to list for JSON serialization
        stats['pdf_documents'] = list(stats['pdf_documents'])
        stats['total_pdf_documents'] = len(stats['pdf_documents'])

        return jsonify({
            'status': 'success',
            'message': 'RAG verification completed',
            'statistics': stats,
            'timestamp': datetime.utcnow().isoformat()
        })

    except Exception as e:
        logging.error(f"Error verifying RAG data: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'RAG verification failed: {str(e)}',
            'timestamp': datetime.utcnow().isoformat()
        }), 500

@app.route('/clear-rag', methods=['POST'])
def clear_rag():
    """Clear all RAG data to test fresh ingestion"""
    try:
        from models import VectorEmbedding
        
        # Count existing embeddings
        existing_count = VectorEmbedding.query.count()
        logging.info(f"[CLEAR] Found {existing_count} embeddings to clear")
        
        # Delete all embeddings
        VectorEmbedding.query.delete()
        db.session.commit()
        
        logging.info("[CLEAR] All RAG data cleared successfully")
        
        return jsonify({
            'status': 'success',
            'message': f'Successfully cleared {existing_count} embeddings from RAG system',
            'embeddings_cleared': existing_count,
            'timestamp': datetime.utcnow().isoformat()
        })
        
    except Exception as e:
        logging.error(f"Error clearing RAG data: {str(e)}")
        db.session.rollback()
        return jsonify({
            'status': 'error',
            'message': f'Failed to clear RAG data: {str(e)}',
            'timestamp': datetime.utcnow().isoformat()
        }), 500

@app.errorhandler(404)
def not_found(error):
    return render_template('index_en.html'), 404

@app.errorhandler(500)
def internal_error(error):
    logging.error(f'Internal error: {str(error)}')
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Initialize RAG system with financial knowledge
    try:
        from rag_system import RAGSystem
        rag = RAGSystem()
        rag.initialize_financial_knowledge()
        logging.info("RAG system initialized with financial knowledge")
    except Exception as e:
        logging.error(f"Error initializing RAG system: {str(e)}")

    app.run(host='0.0.0.0', port=5000, debug=False)