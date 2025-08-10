import os
import json
import logging
from datetime import datetime
from openai import OpenAI
from kpi_extractor import KPIExtractor
from rag_system import RAGSystem
from forecasting import FinancialForecaster
from financebench_client import FinanceBenchClient

class ChatBot:
    def __init__(self):
        """Initialize the financial chatbot"""
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.kpi_extractor = KPIExtractor()
        self.rag_system = RAGSystem()
        self.forecaster = FinancialForecaster()
        self.financebench_client = FinanceBenchClient()
        
        # RAG system will be initialized when first used
        
    def process_message(self, user_message):
        """Process user message and generate comprehensive response"""
        try:
            # Analyze user intent
            intent = self._analyze_intent(user_message)
            
            # Extract KPIs from the message
            extracted_kpis = self.kpi_extractor.extract_kpis(user_message)
            
            # Dynamic PDF embedding based on user query
            logging.info(f"[DYNAMIC-RAG] Processing query for relevant PDF content: {user_message[:100]}...")
            self._process_relevant_pdfs_for_query(user_message)
            
            # Get relevant context using RAG (now with potentially new embeddings)
            rag_context = self.rag_system.get_relevant_context(user_message)

            # Bandera para el cliente / logs
            if rag_context:
                rag_used = bool(rag_context and rag_context.strip())
                logging.info(f"RAG used={rag_used} query='{user_message[:80]}'")
            else:
                logging.info(f"RAG not used")
            
            # Generate main response
            main_response = self._generate_response(user_message, intent, rag_context)
            
            # Add financial data if requested
            financial_data = None
            if intent.get('needs_financial_data', False):
                financial_data = self._get_financial_data(user_message, extracted_kpis)
            
            # Add forecasting if requested
            forecast_data = None
            if intent.get('needs_forecasting', False):
                forecast_data = self._generate_forecast(user_message, extracted_kpis)
            
            # Compile response
            response = {
                'message': main_response,
                'kpis': extracted_kpis,
                'financial_data': financial_data,
                'forecast': forecast_data,
                'timestamp': datetime.utcnow().isoformat(),
                'has_charts': bool(financial_data or forecast_data)
            }
            
            return response
            
        except Exception as e:
            logging.error(f"Error in process_message: {str(e)}")
            return {
                'message': f"I apologize, but I encountered an error while processing your request: {str(e)}",
                'error': True,
                'timestamp': datetime.utcnow().isoformat()
            }
    
    def _analyze_intent(self, message):
        """Analyze user intent to determine response strategy"""
        try:
            # the newest OpenAI model is "gpt-4o" which was released May 13, 2024.
            # do not change this unless explicitly requested by the user
            response = self.openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "system",
                        "content": """You are a financial intent analyzer. Analyze the user's message and determine:
                        1. Whether they need financial data from FinanceBench
                        2. Whether they need forecasting/prediction
                        3. The main topic or company they're asking about
                        4. The type of financial information requested
                        
                        Respond with JSON in this format:
                        {
                            "needs_financial_data": boolean,
                            "needs_forecasting": boolean,
                            "company": "string or null",
                            "topic": "string",
                            "query_type": "kpi|comparison|analysis|forecast|general"
                        }"""
                    },
                    {"role": "user", "content": message}
                ],
                response_format={"type": "json_object"}
            )
            
            content = response.choices[0].message.content
            if content:
                return json.loads(content)
            else:
                raise ValueError("Empty response from OpenAI")
            
        except Exception as e:
            logging.error(f"Error analyzing intent: {str(e)}")
            return {
                "needs_financial_data": False,
                "needs_forecasting": False,
                "company": None,
                "topic": "general",
                "query_type": "general"
            }
    
    def _generate_response(self, user_message, intent, rag_context):
        """Generate main chatbot response"""
        try:
            system_prompt = """You are a helpful financial assistant with access to FinanceBench data, 
            KPI extraction capabilities, and forecasting tools. Provide clear, accurate, and helpful responses 
            to financial queries. Use the provided context to enhance your responses, but clearly indicate 
            when information comes from external sources."""
            
            context_info = ""
            if rag_context:
                context_info = f"\n\nRelevant context:\n{rag_context}"
            
            # the newest OpenAI model is "gpt-4o" which was released May 13, 2024.
            # do not change this unless explicitly requested by the user
            response = self.openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"{user_message}{context_info}"}
                ],
                max_tokens=1000,
                temperature=0.7
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logging.error(f"Error generating response: {str(e)}")
            return "I apologize, but I'm having trouble generating a response right now. Please try again."
    
    def _get_financial_data(self, message, kpis):
        """Get financial data based on user query and extracted KPIs"""
        try:
            return self.financebench_client.query_financial_data(message, kpis)
        except Exception as e:
            logging.error(f"Error getting financial data: {str(e)}")
            return None
    
    def _generate_forecast(self, message, kpis):
        """Generate financial forecast based on user query"""
        try:
            return self.forecaster.generate_forecast(message, kpis)
        except Exception as e:
            logging.error(f"Error generating forecast: {str(e)}")
            return None
    
    def _process_relevant_pdfs_for_query(self, query):
        """Process relevant PDFs dynamically based on user query"""
        try:
            import os
            import glob
            
            # Check if we need to add more content for this specific query
            current_embeddings = self.rag_system.index.ntotal if self.rag_system.index else 0
            
            # Select most relevant PDFs for this query
            pdf_dir = "./data/pdfs"
            if not os.path.exists(pdf_dir):
                logging.warning(f"[DYNAMIC-RAG] PDF directory not found: {pdf_dir}")
                return
            
            # Get relevant PDFs based on query
            relevant_pdfs = self.rag_system.select_relevant_pdfs(query, pdf_dir, max_pdfs=3)
            
            if not relevant_pdfs:
                logging.info(f"[DYNAMIC-RAG] No relevant PDFs found for query")
                return
            
            # Check if we already have content from these PDFs
            existing_docs = set()
            for doc_meta in self.rag_system.metadata:
                if doc_meta.get('metadata', {}).get('doc_name'):
                    existing_docs.add(doc_meta['metadata']['doc_name'])
            
            # Process only new PDFs
            new_pdfs = []
            for pdf_path in relevant_pdfs:
                pdf_name = os.path.basename(pdf_path)
                if pdf_name not in existing_docs:
                    new_pdfs.append(pdf_path)
            
            if new_pdfs:
                logging.info(f"[DYNAMIC-RAG] Processing {len(new_pdfs)} new relevant PDFs...")
                for pdf_path in new_pdfs:
                    try:
                        logging.info(f"[DYNAMIC-RAG] Processing: {os.path.basename(pdf_path)}")
                        # Use limited processing for faster response
                        self.rag_system.ingest_pdf_file_limited(pdf_path, max_pages=3)
                    except Exception as e:
                        logging.error(f"[DYNAMIC-RAG] Failed to process {pdf_path}: {e}")
                
                # Save the updated index
                self.rag_system._save_index()
                
                new_embeddings = self.rag_system.index.ntotal if self.rag_system.index else 0
                added_embeddings = new_embeddings - current_embeddings
                logging.info(f"[DYNAMIC-RAG] Added {added_embeddings} new embeddings. Total: {new_embeddings}")
            else:
                logging.info(f"[DYNAMIC-RAG] All relevant PDFs already processed")
            
        except Exception as e:
            logging.error(f"[DYNAMIC-RAG] Error processing relevant PDFs: {str(e)}")
