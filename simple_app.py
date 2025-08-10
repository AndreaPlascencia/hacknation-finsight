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

    # Auto-ingest RAG data with comprehensive preloading
    def auto_ingest_rag_data():
        """Automatically ingest all RAG data on server startup for optimal performance"""
        try:
            from rag_system import RAGSystem

            rag = RAGSystem()

            # Check if we already have a substantial amount of data
            existing_count = rag.index.ntotal if rag.index else 0

            # Set threshold for "comprehensive" data - adjust based on your PDF collection size
            comprehensive_threshold = 500  # Assuming ~500+ embeddings means most PDFs are processed

            if existing_count < comprehensive_threshold:
                logging.info(f"[STARTUP] Found {existing_count} embeddings, but threshold is {comprehensive_threshold}. Starting comprehensive ingestion...")

                # Initialize with basic financial knowledge first
                if existing_count == 0:
                    rag.initialize_financial_knowledge()

                # Comprehensive PDF ingestion
                import os
                import glob

                pdf_dir = "./data/pdfs"
                jsonl_dir = "./data/jsonl"

                if os.path.exists(pdf_dir):
                    pdf_files = glob.glob(os.path.join(pdf_dir, "*.pdf"))
                    total_pdfs = len(pdf_files)
                    logging.info(f"[STARTUP] Starting comprehensive ingestion of {total_pdfs} PDFs...")

                    # Process all PDFs in batches to avoid memory issues
                    batch_size = 10
                    for i in range(0, len(pdf_files), batch_size):
                        batch = pdf_files[i:i+batch_size]
                        logging.info(f"[STARTUP] Processing batch {i//batch_size + 1}/{(total_pdfs + batch_size - 1)//batch_size}")

                        for pdf_file in batch:
                            try:
                                rag.ingest_pdf_file_limited(pdf_file, max_pages=5)
                                logging.info(f"[STARTUP] ✓ Processed: {os.path.basename(pdf_file)}")
                            except Exception as e:
                                logging.error(f"[STARTUP] ✗ Failed: {os.path.basename(pdf_file)} - {e}")
                else:
                    logging.warning(f"[STARTUP] PDF directory not found: {pdf_dir}")

                if os.path.exists(jsonl_dir):
                    logging.info(f"[STARTUP] Processing JSONL files from {jsonl_dir}")
                    jsonl_files = glob.glob(os.path.join(jsonl_dir, "*.jsonl"))
                    for jf in jsonl_files:
                        try:
                            rag.ingest_jsonl_evidence_file_limited(jf, max_records=50)
                            logging.info(f"[STARTUP] ✓ Processed: {os.path.basename(jf)}")
                        except Exception as e:
                            logging.error(f"[STARTUP] ✗ Failed: {os.path.basename(jf)} - {e}")
                else:
                    logging.warning(f"[STARTUP] JSONL directory not found: {jsonl_dir}")

                # Save the comprehensive index
                rag._save_index()

                final_count = rag.index.ntotal if rag.index else 0
                logging.info(f"[STARTUP] Comprehensive RAG ingestion completed. Total embeddings: {final_count}")
            else:
                logging.info(f"[STARTUP] Comprehensive FAISS data already present ({existing_count} embeddings). Skipping ingestion.")

        except Exception as e:
            logging.error(f"[STARTUP] Error during comprehensive RAG ingestion: {str(e)}")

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
        if chatbot.rag_system.index.ntotal == 0:
            try:
                chatbot.rag_system.initialize_financial_knowledge()
                logging.info("FAISS RAG system initialized from chat endpoint")
            except Exception as e:
                logging.error(f"Error initializing FAISS RAG in chat endpoint: {str(e)}")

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
        total_embeddings = rag.index.ntotal if rag.index else 0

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
        initial_count = rag.index.ntotal if rag.index else 0

        # Force ingest limited data for testing
        logging.info("[FORCE-INGEST] Starting lightweight forced ingestion...")

        import os
        import glob

        pdf_dir = "./data/pdfs"
        jsonl_dir = "./data/jsonl"
        processed_files = []

        if os.path.exists(pdf_dir):
            logging.info("[FORCE-INGEST] Processing 1 PDF(s)")
            pdf_files = glob.glob(os.path.join(pdf_dir, "*.pdf"))
            # Process only first PDF for testing
            if pdf_files:
                rag.ingest_pdf_file_limited(pdf_files[0], max_pages=2)
                processed_files.append(os.path.basename(pdf_files[0]))
                logging.info(f"[FORCE-INGEST] Successfully processed: {os.path.basename(pdf_files[0])}")

        if os.path.exists(jsonl_dir):
            logging.info(f"[FORCE-INGEST] Processing JSONL files from {jsonl_dir}")
            jsonl_files = glob.glob(os.path.join(jsonl_dir, "*.jsonl"))
            for jf in jsonl_files[:1]:  # Process only first JSONL
                rag.ingest_jsonl_evidence_file_limited(jf, max_records=10)
                processed_files.append(os.path.basename(jf))

        # Save FAISS index
        rag._save_index()

        # Final count
        final_count = rag.index.ntotal if rag.index else 0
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
        return jsonify({
            'status': 'error',
            'message': f'Force ingestion failed: {str(e)}',
            'timestamp': datetime.utcnow().isoformat()
        }), 500

@app.route('/ingest-relevant-pdfs', methods=['POST'])
def ingest_relevant_pdfs():
    """Process only the most relevant PDFs based on a query"""
    try:
        from rag_system import RAGSystem

        data = request.get_json() or {}
        query = data.get('query', '')
        max_pdfs = data.get('max_pdfs', 5)

        if not query:
            return jsonify({
                'status': 'error',
                'message': 'Query is required to select relevant PDFs',
                'timestamp': datetime.utcnow().isoformat()
            }), 400

        rag = RAGSystem()
        initial_count = rag.index.ntotal if rag.index else 0

        logging.info(f"[SMART-INGEST] Processing relevant PDFs for query: {query[:100]}...")

        # Ingest relevant PDFs based on query
        result = rag.ingest_relevant_pdfs_for_query(query, max_pdfs=max_pdfs)

        if 'error' in result:
            return jsonify({
                'status': 'error',
                'message': f'Smart ingestion failed: {result["error"]}',
                'timestamp': datetime.utcnow().isoformat()
            }), 500

        final_count = rag.index.ntotal if rag.index else 0
        new_embeddings = final_count - initial_count

        return jsonify({
            'status': 'success',
            'message': f'Smart ingestion completed! Processed {result["processed_pdfs"]} relevant PDFs.',
            'query': query,
            'selection_info': {
                'processed_pdfs': result['processed_pdfs'],
                'selected_files': result['selected_files'],
                'max_pdfs_requested': max_pdfs
            },
            'embeddings': {
                'initial': initial_count,
                'final': final_count,
                'new_added': new_embeddings
            },
            'timestamp': datetime.utcnow().isoformat()
        })

    except Exception as e:
        logging.error(f"[SMART-INGEST] Error during smart processing: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'Smart ingestion failed: {str(e)}',
            'timestamp': datetime.utcnow().isoformat()
        }), 500

@app.route('/ingest-all-pdfs', methods=['POST'])
def ingest_all_pdfs():
    """Process ALL PDFs in the directory - complete vectorization (reduced batch size)"""
    try:
        from rag_system import RAGSystem
        import os
        import glob

        data = request.get_json() or {}
        batch_size = data.get('batch_size', 5)  # Reduced batch size to prevent timeouts
        max_pages_per_pdf = data.get('max_pages', 3)  # Reduced pages per PDF

        rag = RAGSystem()
        initial_count = rag.index.ntotal if rag.index else 0

        pdf_dir = "./data/pdfs"
        if not os.path.exists(pdf_dir):
            return jsonify({
                'status': 'error',
                'message': f'PDF directory not found: {pdf_dir}',
                'timestamp': datetime.utcnow().isoformat()
            }), 404

        # Get all PDF files
        pdf_files = sorted(glob.glob(os.path.join(pdf_dir, "*.pdf")))
        total_pdfs = len(pdf_files)

        logging.info(f"[INGEST-ALL] Found {total_pdfs} PDF files to process (batch size: {batch_size})")

        processed_files = []
        failed_files = []

        # Process in smaller batches to avoid timeouts
        for i, pdf_file in enumerate(pdf_files[:batch_size], 1):
            try:
                filename = os.path.basename(pdf_file)
                logging.info(f"[INGEST-ALL] Processing {i}/{min(batch_size, total_pdfs)}: {filename}")

                # Use limited processing to avoid timeouts
                rag.ingest_pdf_file_limited(pdf_file, max_pages=max_pages_per_pdf)
                processed_files.append(filename)

            except Exception as e:
                logging.error(f"[INGEST-ALL] Failed to process {pdf_file}: {e}")
                failed_files.append(os.path.basename(pdf_file))

        # Process fewer JSONL records
        jsonl_dir = "./data/jsonl"
        if os.path.exists(jsonl_dir):
            jsonl_files = glob.glob(os.path.join(jsonl_dir, "*.jsonl"))
            for jsonl_file in jsonl_files:
                try:
                    rag.ingest_jsonl_evidence_file_limited(jsonl_file, max_records=20)  # Reduced records
                    processed_files.append(os.path.basename(jsonl_file))
                except Exception as e:
                    logging.error(f"[INGEST-ALL] Failed to process JSONL {jsonl_file}: {e}")
                    failed_files.append(os.path.basename(jsonl_file))

        # Save index
        rag._save_index()

        final_count = rag.index.ntotal if rag.index else 0
        new_embeddings = final_count - initial_count

        logging.info(f"[INGEST-ALL] Completed batch processing. Added {new_embeddings} new embeddings")

        return jsonify({
            'status': 'success',
            'message': f'Batch processing completed! Processed {len(processed_files)} files in this batch.',
            'batch_info': {
                'processed_in_batch': len(processed_files),
                'failed_in_batch': len(failed_files),
                'total_pdfs_available': total_pdfs,
                'batch_size': batch_size,
                'max_pages_per_pdf': max_pages_per_pdf
            },
            'embeddings': {
                'initial': initial_count,
                'final': final_count,
                'new_added': new_embeddings
            },
            'files': {
                'processed': processed_files,
                'failed': failed_files
            },
            'next_steps': f'Run again to process more files. Remaining: {max(0, total_pdfs - batch_size)} PDFs',
            'timestamp': datetime.utcnow().isoformat()
        })

    except Exception as e:
        logging.error(f"[INGEST-ALL] Error during batch processing: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'Batch processing failed: {str(e)}',
            'timestamp': datetime.utcnow().isoformat()
        }), 500

@app.route('/process-complete-pdf', methods=['POST'])
def process_complete_pdf():
    """Process a single PDF completely with batching"""
    try:
        from rag_system import RAGSystem

        data = request.get_json() or {}
        filename = data.get('filename', '')
        pages_per_batch = data.get('pages_per_batch', 8)

        if not filename:
            return jsonify({
                'status': 'error',
                'message': 'Filename is required',
                'timestamp': datetime.utcnow().isoformat()
            }), 400

        pdf_path = f"./data/pdfs/{filename}"
        if not os.path.exists(pdf_path):
            return jsonify({
                'status': 'error',
                'message': f'PDF file not found: {filename}',
                'timestamp': datetime.utcnow().isoformat()
            }), 404

        rag = RAGSystem()
        result = rag.ingest_pdf_complete_with_batching(pdf_path, pages_per_batch)

        return jsonify({
            **result,
            'timestamp': datetime.utcnow().isoformat()
        })

    except Exception as e:
        logging.error(f"Error processing complete PDF: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'PDF processing failed: {str(e)}',
            'timestamp': datetime.utcnow().isoformat()
        }), 500

@app.route('/process-all-pdfs-completely', methods=['POST'])
def process_all_pdfs_completely():
    """Process all PDFs completely with intelligent batching"""
    try:
        from rag_system import RAGSystem

        data = request.get_json() or {}
        pages_per_batch = data.get('pages_per_batch', 8)

        rag = RAGSystem()
        result = rag.process_all_pdfs_completely(pages_per_batch=pages_per_batch)

        if "error" in result:
            return jsonify({
                **result,
                'timestamp': datetime.utcnow().isoformat()
            }), 404

        return jsonify({
            **result,
            'timestamp': datetime.utcnow().isoformat()
        })

    except Exception as e:
        logging.error(f"Error processing all PDFs completely: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'Complete PDF processing failed: {str(e)}',
            'timestamp': datetime.utcnow().isoformat()
        }), 500

@app.route('/get-processing-status', methods=['GET'])
def get_processing_status():
    """Get processing status of all documents"""
    try:
        from rag_system import RAGSystem

        rag = RAGSystem()
        status = rag.get_processing_status()
        completed = rag.get_completed_documents()
        incomplete = rag.get_incomplete_documents()

        return jsonify({
            'status': 'success',
            'processing_status': status,
            'completed_documents': completed,
            'incomplete_documents': incomplete,
            'summary': {
                'total_documents': len(status),
                'completed_count': len(completed),
                'incomplete_count': len(incomplete)
            },
            'timestamp': datetime.utcnow().isoformat()
        })

    except Exception as e:
        logging.error(f"Error getting processing status: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'Failed to get processing status: {str(e)}',
            'timestamp': datetime.utcnow().isoformat()
        }), 500

@app.route('/verify-rag', methods=['GET'])
def verify_rag():
    """Verify RAG system status and get statistics"""
    try:
        from rag_system import RAGSystem
        rag = RAGSystem()

        stats = rag.get_stats()

        return jsonify({
            'status': 'success',
            'statistics': stats,
            'timestamp': datetime.utcnow().isoformat()
        })

    except Exception as e:
        logging.error(f"Error verifying RAG: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'RAG verification failed: {str(e)}',
            'timestamp': datetime.utcnow().isoformat()
        }), 500

@app.route('/get-processing-status', methods=['GET'])
def get_processing_status():
    """Get processing status of all documents"""
    try:
        from rag_system import RAGSystem

        rag = RAGSystem()
        status = rag.get_processing_status()
        completed = rag.get_completed_documents()
        incomplete = rag.get_incomplete_documents()

        return jsonify({
            'status': 'success',
            'processing_status': status,
            'completed_documents': completed,
            'incomplete_documents': incomplete,
            'summary': {
                'total_documents': len(status),
                'completed_count': len(completed),
                'incomplete_count': len(incomplete)
            },
            'timestamp': datetime.utcnow().isoformat()
        })

    except Exception as e:
        logging.error(f"Error getting processing status: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'Failed to get processing status: {str(e)}',
            'timestamp': datetime.utcnow().isoformat()
        }), 500

@app.route('/clear-rag', methods=['POST'])
def clear_rag():
    """Clear all RAG data from FAISS to test fresh ingestion"""
    try:
        from rag_system import RAGSystem
        rag = RAGSystem()

        # Count existing embeddings
        existing_count = rag.index.ntotal if rag.index else 0
        logging.info(f"[CLEAR] Found {existing_count} embeddings to clear from FAISS")

        # Clear FAISS data
        success = rag.clear_all_data()

        if success:
            logging.info("[CLEAR] All FAISS RAG data cleared successfully")
            return jsonify({
                'status': 'success',
                'message': f'Successfully cleared {existing_count} embeddings from FAISS vector store',
                'embeddings_cleared': existing_count,
                'timestamp': datetime.utcnow().isoformat()
            })
        else:
            return jsonify({
                'status': 'error',
                'message': 'Failed to clear FAISS data',
                'timestamp': datetime.utcnow().isoformat()
            }), 500

    except Exception as e:
        logging.error(f"Error clearing FAISS RAG data: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'Failed to clear FAISS RAG data: {str(e)}',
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