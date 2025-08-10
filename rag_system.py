
import os
import re
import json
import glob
import logging
import pickle
import numpy as np
from typing import List, Dict, Any, Optional
from pypdf import PdfReader
from openai import OpenAI
import faiss
from models import VectorEmbedding
# Import the shared database instance
from app import db

def _guess_company_from_filename(name: str) -> Optional[str]:
    m = re.match(r"([A-Z]{1,6})[_\-].*", name)
    return m.group(1) if m else None


class RAGSystem:
    def __init__(self):
        logging.info("[RAG] Inicializando sistema RAG con FAISS")
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.embedding_model = "text-embedding-3-small"
        self.chunk_size = 500  # en palabras
        self.overlap = 50
        
        # FAISS configuration
        self.embedding_dim = 1536  # text-embedding-3-small dimension
        self.faiss_index_path = "./data/faiss_index.pkl"
        self.metadata_path = "./data/faiss_metadata.json"
        
        # Initialize FAISS index
        self.index = None
        self.metadata = []
        self._load_or_create_index()

    def _load_or_create_index(self):
        """Load existing FAISS index or create a new one"""
        try:
            if os.path.exists(self.faiss_index_path) and os.path.exists(self.metadata_path):
                # Load existing index
                with open(self.faiss_index_path, 'rb') as f:
                    self.index = pickle.load(f)
                with open(self.metadata_path, 'r') as f:
                    self.metadata = json.load(f)
                logging.info(f"[RAG] Loaded FAISS index with {self.index.ntotal} vectors")
            else:
                # Create new index
                self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product for cosine similarity
                self.metadata = []
                logging.info("[RAG] Created new FAISS index")
                
                # Create data directory if it doesn't exist
                os.makedirs("./data", exist_ok=True)
                
        except Exception as e:
            logging.error(f"[RAG] Error loading FAISS index: {e}")
            # Fallback to new index
            self.index = faiss.IndexFlatIP(self.embedding_dim)
            self.metadata = []

    def _save_index(self):
        """Save FAISS index and metadata to disk"""
        try:
            os.makedirs("./data", exist_ok=True)
            with open(self.faiss_index_path, 'wb') as f:
                pickle.dump(self.index, f)
            with open(self.metadata_path, 'w') as f:
                json.dump(self.metadata, f, indent=2)
            logging.info(f"[RAG] Saved FAISS index with {self.index.ntotal} vectors")
        except Exception as e:
            logging.error(f"[RAG] Error saving FAISS index: {e}")

    # ====== Embeddings y almacenamiento ======

    def _get_embedding(self, text: str) -> Optional[np.ndarray]:
        """Genera embeddings usando OpenAI"""
        try:
            resp = self.openai_client.embeddings.create(
                model=self.embedding_model,
                input=text.replace("\n", " ")
            )
            embedding = np.array(resp.data[0].embedding, dtype=np.float32)
            # Normalize for cosine similarity with inner product
            embedding = embedding / np.linalg.norm(embedding)
            return embedding
        except Exception as e:
            logging.error(f"[RAG] Error creando embedding: {e}")
            return None

    def _save_embedding(self, text: str, embedding: np.ndarray, metadata: Dict[str, Any], content_type: str = "document"):
        """Guarda chunk + embedding en FAISS"""
        try:
            # Add to FAISS index
            self.index.add(embedding.reshape(1, -1))
            
            # Save metadata
            chunk_metadata = {
                'content': text,
                'content_type': content_type,
                'metadata': metadata,
                'id': len(self.metadata)
            }
            self.metadata.append(chunk_metadata)
            
        except Exception as e:
            logging.error(f"[RAG] Error saving embedding to FAISS: {e}")

    # ====== Chunking ======

    def _chunk_text(self, text: str, max_chars: int = 4000, overlap: int = 300) -> List[str]:
        if len(text) <= max_chars:
            return [text]
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            chunks.append(text[start:end])
            if end == len(text):
                break
            start = end - overlap
            if start < 0:
                start = 0
        return chunks

    def _split_text(self, text: str) -> List[str]:
        """Chunk por palabras (para textos cortos tipo notas)"""
        words = text.split()
        chunks = []
        for i in range(0, len(words), self.chunk_size - self.overlap):
            chunk_words = words[i:i + self.chunk_size]
            chunk = ' '.join(chunk_words)
            chunks.append(chunk)
            if len(chunk_words) < self.chunk_size:
                break
        return chunks

    # ====== Ingesta de PDFs ======

    def ingest_pdf_file(self, filepath: str):
        if not os.path.isfile(filepath):
            return
        reader = PdfReader(filepath)
        doc_name = os.path.basename(filepath)
        company = _guess_company_from_filename(doc_name)

        for page_idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            chunks = self._chunk_text(text, max_chars=4000, overlap=300)
            for i, ch in enumerate(chunks, start=1):
                metadata = {
                    "doc_name": doc_name,
                    "company": company,
                    "page_num": page_idx,
                    "chunk": i,
                    "source_path": os.path.abspath(filepath),
                }
                emb = self._get_embedding(ch)
                if emb is not None:
                    self._save_embedding(ch, emb, metadata, content_type="pdf_page")

    def ingest_pdfs_from_dir(self, dirpath: str, pattern: str = "*.pdf", limit: Optional[int] = None):
        files = sorted(glob.glob(os.path.join(dirpath, pattern)))
        if limit:
            files = files[:limit]
        for f in files:
            try:
                self.ingest_pdf_file(f)
            except Exception as e:
                logging.error(f"[RAG] Falló PDF {f}: {e}")
        self._save_index()

    def ingest_pdf_file_limited(self, filepath: str, max_pages: int = 3):
        """Ingest PDF with page limit to prevent timeouts"""
        if not os.path.isfile(filepath):
            return
        reader = PdfReader(filepath)
        doc_name = os.path.basename(filepath)
        company = _guess_company_from_filename(doc_name)
        
        # Limit pages processed
        total_pages = min(len(reader.pages), max_pages)
        logging.info(f"[RAG] Processing {total_pages} pages from {doc_name}")

        for page_idx in range(1, total_pages + 1):
            page = reader.pages[page_idx - 1]
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            
            # Smaller chunks for faster processing
            chunks = self._chunk_text(text, max_chars=2000, overlap=150)
            for i, ch in enumerate(chunks[:3], start=1):  # Limit chunks per page
                metadata = {
                    "doc_name": doc_name,
                    "company": company,
                    "page_num": page_idx,
                    "chunk": i,
                    "source_path": os.path.abspath(filepath),
                }
                emb = self._get_embedding(ch)
                if emb is not None:
                    self._save_embedding(ch, emb, metadata, content_type="pdf_page")

    def ingest_jsonl_evidence_file_limited(self, jsonl_path: str, max_records: int = 20):
        """Ingest JSONL with record limit to prevent timeouts"""
        if not os.path.isfile(jsonl_path):
            return
        
        record_count = 0
        with open(jsonl_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if record_count >= max_records:
                    break
                    
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    record_count += 1
                except Exception:
                    continue
                    
                evidence = (
                    rec.get("evidence_text_full_page")
                    or rec.get("evidence_text")
                    or ""
                ).strip()
                if not evidence:
                    continue
                    
                meta = {
                    "doc_name": rec.get("document_name") or rec.get("doc_name"),
                    "company": rec.get("company_symbol") or rec.get("company"),
                    "page_num": rec.get("page_num") or rec.get("page"),
                    "source_path": rec.get("document_local_path"),
                    "source_url": rec.get("document_url"),
                    "q_id": rec.get("id") or rec.get("question_id"),
                }
                
                # Smaller chunks for faster processing
                chunks = self._chunk_text(evidence, max_chars=2000, overlap=150)
                for i, ch in enumerate(chunks[:2], start=1):  # Limit chunks per record
                    meta_i = dict(meta)
                    meta_i["chunk"] = i
                    emb = self._get_embedding(ch)
                    if emb is not None:
                        self._save_embedding(ch, emb, meta_i, content_type="jsonl_evidence")
        
        logging.info(f"[RAG] Processed {record_count} records from {os.path.basename(jsonl_path)}")
        self._save_index()

    # ====== Ingesta de evidencias JSONL ======

    def ingest_jsonl_evidence_file(self, jsonl_path: str):
        if not os.path.isfile(jsonl_path):
            return
        with open(jsonl_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                evidence = (
                    rec.get("evidence_text_full_page")
                    or rec.get("evidence_text")
                    or ""
                ).strip()
                if not evidence:
                    continue
                meta = {
                    "doc_name": rec.get("document_name") or rec.get("doc_name"),
                    "company": rec.get("company_symbol") or rec.get("company"),
                    "page_num": rec.get("page_num") or rec.get("page"),
                    "source_path": rec.get("document_local_path"),
                    "source_url": rec.get("document_url"),
                    "q_id": rec.get("id") or rec.get("question_id"),
                }
                chunks = self._chunk_text(evidence, max_chars=4000, overlap=300)
                for i, ch in enumerate(chunks, start=1):
                    meta_i = dict(meta)
                    meta_i["chunk"] = i
                    emb = self._get_embedding(ch)
                    if emb is not None:
                        self._save_embedding(ch, emb, meta_i, content_type="jsonl_evidence")
        self._save_index()

    # ====== Carga completa de FinanceBench local ======

    def select_relevant_pdfs(self, query: str, pdf_dir: str = "./data/pdfs", max_pdfs: int = 3) -> List[str]:
        """Select most relevant PDFs based on user query"""
        try:
            import os
            import glob
            
            # Get all PDF files
            all_pdfs = glob.glob(os.path.join(pdf_dir, "*.pdf"))
            
            # Extract company symbols and keywords from query
            query_lower = query.lower()
            
            # Common company mappings
            company_mappings = {
                'apple': ['APPLE'], 'aapl': ['APPLE'],
                'microsoft': ['MICROSOFT'], 'msft': ['MICROSOFT'],
                'amazon': ['AMAZON'], 'amzn': ['AMAZON'],
                'google': ['GOOGLE', 'ALPHABET'], 'googl': ['GOOGLE', 'ALPHABET'], 'alphabet': ['ALPHABET'],
                'tesla': ['TESLA'], 'tsla': ['TESLA'],
                '3m': ['3M'], 'mmm': ['3M'],
                'adobe': ['ADOBE'], 'adbe': ['ADOBE'],
                'amd': ['AMD'],
                'activision': ['ACTIVISION'], 'atvi': ['ACTIVISION'],
                'best buy': ['BESTBUY'], 'bby': ['BESTBUY'],
                'american express': ['AMERICANEXPRESS'], 'axp': ['AMERICANEXPRESS'],
                'american water': ['AMERICANWATER'], 'awk': ['AMERICANWATER'],
                'aes': ['AES'],
                'amcor': ['AMCOR'],
                'block': ['BLOCK'], 'sq': ['BLOCK']
            }
            
            # Find relevant companies mentioned in query
            relevant_companies = set()
            for keyword, companies in company_mappings.items():
                if keyword in query_lower:
                    relevant_companies.update(companies)
            
            # If no specific companies mentioned, look for year/time period
            current_year = 2024
            relevant_years = []
            
            # Extract years from query
            import re
            year_matches = re.findall(r'\b(20\d{2})\b', query)
            if year_matches:
                relevant_years = [int(year) for year in year_matches]
            else:
                # Look for relative time indicators
                if any(term in query_lower for term in ['recent', 'latest', 'current', 'new']):
                    relevant_years = [2022, 2023, 2024]
                elif any(term in query_lower for term in ['old', 'historical', 'past']):
                    relevant_years = [2015, 2016, 2017, 2018]
            
            # Score PDFs based on relevance
            pdf_scores = []
            for pdf_path in all_pdfs:
                filename = os.path.basename(pdf_path).upper()
                score = 0
                
                # Company relevance
                if relevant_companies:
                    for company in relevant_companies:
                        if company in filename:
                            score += 10
                else:
                    # If no specific company, give some points to major companies
                    major_companies = ['APPLE', 'MICROSOFT', 'AMAZON', 'GOOGLE', 'TESLA', '3M']
                    for company in major_companies:
                        if company in filename:
                            score += 3
                
                # Year relevance
                if relevant_years:
                    for year in relevant_years:
                        if str(year) in filename:
                            score += 5
                else:
                    # Prefer recent years if no specific year mentioned
                    for year in [2022, 2023, 2024]:
                        if str(year) in filename:
                            score += 2
                
                # Document type preference (10K > 10Q > others)
                if '10K' in filename:
                    score += 3
                elif '10Q' in filename:
                    score += 2
                elif 'EARNINGS' in filename:
                    score += 1
                
                pdf_scores.append((pdf_path, score))
            
            # Sort by score and select top PDFs
            pdf_scores.sort(key=lambda x: x[1], reverse=True)
            selected_pdfs = [pdf_path for pdf_path, score in pdf_scores[:max_pdfs] if score > 0]
            
            # If no relevant PDFs found, select some recent major company PDFs (fewer for real-time)
            if not selected_pdfs:
                fallback_patterns = ['APPLE_202', 'MICROSOFT_202', 'AMAZON_202']
                for pattern in fallback_patterns:
                    matches = [pdf for pdf in all_pdfs if pattern in os.path.basename(pdf).upper()]
                    if matches:
                        selected_pdfs.extend(matches[:1])  # Only 1 per company for faster processing
                        if len(selected_pdfs) >= max_pdfs:
                            break
                selected_pdfs = selected_pdfs[:max_pdfs]
            
            logging.info(f"[RAG] Selected {len(selected_pdfs)} relevant PDFs for real-time query: {query[:50]}...")
            for pdf in selected_pdfs:
                logging.info(f"[RAG] - {os.path.basename(pdf)}")
            
            return selected_pdfs
            
        except Exception as e:
            logging.error(f"[RAG] Error selecting relevant PDFs: {e}")
            # Fallback to first few PDFs
            all_pdfs = glob.glob(os.path.join(pdf_dir, "*.pdf"))
            return all_pdfs[:max_pdfs]

    def ingest_relevant_pdfs_for_query(self, query: str, pdf_dir: str = "./data/pdfs", max_pdfs: int = 5):
        """Ingest only the most relevant PDFs for a specific query"""
        try:
            selected_pdfs = self.select_relevant_pdfs(query, pdf_dir, max_pdfs)
            
            logging.info(f"[RAG] Starting intelligent PDF ingestion for query-relevant documents")
            
            processed_count = 0
            for pdf_path in selected_pdfs:
                try:
                    logging.info(f"[RAG] Processing relevant PDF: {os.path.basename(pdf_path)}")
                    self.ingest_pdf_file_limited(pdf_path, max_pages=5)
                    processed_count += 1
                except Exception as e:
                    logging.error(f"[RAG] Failed to process {pdf_path}: {e}")
            
            # Also process JSONL files
            jsonl_dir = "./data/jsonl"
            if os.path.exists(jsonl_dir):
                jsonl_files = glob.glob(os.path.join(jsonl_dir, "*.jsonl"))
                for jsonl_file in jsonl_files:
                    try:
                        self.ingest_jsonl_evidence_file_limited(jsonl_file, max_records=30)
                    except Exception as e:
                        logging.error(f"[RAG] Failed to process JSONL {jsonl_file}: {e}")
            
            self._save_index()
            
            total_embeddings = self.index.ntotal if self.index else 0
            logging.info(f"[RAG] Intelligent ingestion completed. Processed {processed_count} PDFs. Total embeddings: {total_embeddings}")
            
            return {
                'processed_pdfs': processed_count,
                'selected_files': [os.path.basename(pdf) for pdf in selected_pdfs],
                'total_embeddings': total_embeddings
            }
            
        except Exception as e:
            logging.error(f"[RAG] Error in intelligent PDF ingestion: {e}")
            return {'error': str(e)}

    def ingest_all_local_financebench(self, pdf_dir: str = "./data/pdfs", jsonl_dir: str = "./data/jsonl"):
        """Carga todos los PDFs y JSONL de las rutas dadas"""
        logging.info(f"[RAG] Iniciando ingesta de PDFs desde {pdf_dir}")
        self.ingest_pdfs_from_dir(pdf_dir)
        logging.info(f"[RAG] Iniciando ingesta de evidencias JSONL desde {jsonl_dir}")
        jsonl_files = glob.glob(os.path.join(jsonl_dir, "*.jsonl"))
        for jf in jsonl_files:
            self.ingest_jsonl_evidence_file(jf)

    # ====== Recuperación de contexto ======

    def get_relevant_context(self, query: str, top_k: int = 3) -> str:
        # Initialize financial knowledge if not already done
        try:
            if self.index.ntotal == 0:
                self.initialize_financial_knowledge()
        except Exception as e:
            logging.error(f"[RAG] Error initializing knowledge: {str(e)}")
        
        query_embedding = self._get_embedding(query)
        if query_embedding is None:
            return ""
        similar_docs = self._find_similar_documents(query_embedding, top_k)
        return self._combine_context(similar_docs)

    def _find_similar_documents(self, query_embedding: np.ndarray, top_k: int) -> List[Dict]:
        if self.index.ntotal == 0:
            return []
        
        try:
            # Search in FAISS index
            scores, indices = self.index.search(query_embedding.reshape(1, -1), min(top_k, self.index.ntotal))
            
            similar_docs = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.metadata):
                    doc_data = self.metadata[idx].copy()
                    doc_data['similarity'] = float(score)
                    similar_docs.append(doc_data)
            
            return similar_docs
            
        except Exception as e:
            logging.error(f"[RAG] Error searching FAISS index: {e}")
            return []

    def _combine_context(self, similar_docs: List[Dict]) -> str:
        context_parts = []
        for doc in similar_docs:
            context_part = f"[{doc['content_type']}] {doc['content']}"
            if doc['metadata']:
                metadata_str = ", ".join(f"{k}: {v}" for k, v in doc['metadata'].items())
                context_part += f" ({metadata_str})"
            context_parts.append(context_part)
        return "\n\n".join(context_parts)

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the FAISS vector store"""
        stats = {
            'total_embeddings': self.index.ntotal if self.index else 0,
            'content_types': {},
            'companies': {},
            'sample_content': [],
            'pdf_documents': set(),
            'jsonl_evidence_count': 0,
            'financial_knowledge_count': 0
        }
        
        for doc in self.metadata[:100]:  # Limit to first 100 for performance
            content_type = doc.get('content_type', 'unknown')
            stats['content_types'][content_type] = stats['content_types'].get(content_type, 0) + 1
            
            metadata = doc.get('metadata', {})
            company = metadata.get('company')
            if company:
                stats['companies'][company] = stats['companies'].get(company, 0) + 1
            
            doc_name = metadata.get('doc_name')
            if doc_name and doc_name.endswith('.pdf'):
                stats['pdf_documents'].add(doc_name)
            
            if content_type == 'jsonl_evidence':
                stats['jsonl_evidence_count'] += 1
            elif content_type == 'financial_knowledge':
                stats['financial_knowledge_count'] += 1
            
            if len(stats['sample_content']) < 5:
                content = doc.get('content', '')
                stats['sample_content'].append({
                    'content_type': content_type,
                    'content_preview': content[:200] + "..." if len(content) > 200 else content,
                    'metadata': metadata
                })
        
        stats['pdf_documents'] = list(stats['pdf_documents'])
        stats['total_pdf_documents'] = len(stats['pdf_documents'])
        
        return stats

    def clear_all_data(self):
        """Clear all data from FAISS index"""
        try:
            # Reset FAISS index
            self.index = faiss.IndexFlatIP(self.embedding_dim)
            self.metadata = []
            
            # Remove saved files
            if os.path.exists(self.faiss_index_path):
                os.remove(self.faiss_index_path)
            if os.path.exists(self.metadata_path):
                os.remove(self.metadata_path)
                
            logging.info("[RAG] Cleared all FAISS data")
            return True
            
        except Exception as e:
            logging.error(f"[RAG] Error clearing FAISS data: {e}")
            return False
    
    def initialize_financial_knowledge(self):
        """Initialize the RAG system with basic financial knowledge"""
        try:
            # Check if we already have embeddings
            if self.index.ntotal > 0:
                logging.info(f"[RAG] Already initialized with {self.index.ntotal} embeddings")
                return
            
            logging.info("[RAG] Initializing with financial knowledge base")
            
            # Add fundamental financial knowledge
            financial_knowledge = [
                {
                    "content": "Apple Inc. (AAPL) is a technology company that designs, manufactures, and markets smartphones, personal computers, tablets, wearables, and accessories. Key financial metrics include iPhone revenue (typically 50-60% of total revenue), Services revenue (growing segment including App Store, iCloud, Apple Music), and gross margins typically around 37-42%. Apple reports quarterly earnings showing revenue, net income, earnings per share (EPS), and guidance.",
                    "metadata": {"company": "AAPL", "category": "overview", "sector": "technology"}
                },
                {
                    "content": "Microsoft Corporation (MSFT) revenue streams include Productivity and Business Processes (Office 365, Microsoft Teams, LinkedIn), Intelligent Cloud (Azure, Windows Server, SQL Server), and More Personal Computing (Windows, Xbox, Surface). Azure cloud revenue has been growing 40-50% year-over-year. Operating margins are typically 35-42%.",
                    "metadata": {"company": "MSFT", "category": "overview", "sector": "technology"}
                },
                {
                    "content": "Amazon.com Inc. (AMZN) operates in multiple segments: North America retail, International retail, and Amazon Web Services (AWS). AWS is the most profitable segment with operating margins around 30%, while retail has lower margins around 1-5%. Key metrics include net sales, operating income, free cash flow, and Prime membership growth.",
                    "metadata": {"company": "AMZN", "category": "overview", "sector": "e-commerce"}
                },
                {
                    "content": "Alphabet Inc. (GOOGL) revenue primarily comes from Google Search advertising, YouTube advertising, Google Cloud, and Other Bets (including Waymo). Search advertising typically represents 50-60% of total revenue. Operating margins are usually 20-25%. Key metrics include revenue per search, traffic acquisition costs (TAC), and cloud revenue growth.",
                    "metadata": {"company": "GOOGL", "category": "overview", "sector": "technology"}
                },
                {
                    "content": "Tesla Inc. (TSLA) revenue comes from Automotive sales (Model S, 3, X, Y), Energy generation and storage (solar panels, Powerwall), and Services. Automotive gross margins are typically 18-25%. Key metrics include vehicle deliveries, production numbers, average selling price, and energy deployment.",
                    "metadata": {"company": "TSLA", "category": "overview", "sector": "automotive"}
                },
                {
                    "content": "3M Company (MMM) operates in four business segments: Safety and Industrial, Transportation and Electronics, Health Care, and Consumer. Key financial metrics include organic growth rates, operating margins (typically 18-22%), free cash flow conversion, and return on invested capital (ROIC). 3M is known for consistent dividend payments and R&D spending around 6% of sales.",
                    "metadata": {"company": "MMM", "category": "overview", "sector": "industrial"}
                },
                {
                    "content": "Key Performance Indicators (KPIs) in financial analysis include: Revenue (total sales), Gross Profit Margin (gross profit/revenue), Operating Margin (operating income/revenue), Net Profit Margin (net income/revenue), Earnings Per Share (EPS), Price-to-Earnings Ratio (P/E), Return on Equity (ROE), Return on Assets (ROA), Debt-to-Equity Ratio, Current Ratio, and Free Cash Flow.",
                    "metadata": {"category": "kpis", "topic": "financial_metrics"}
                },
                {
                    "content": "Financial statement analysis involves three main statements: Income Statement (shows revenue, expenses, and profit over a period), Balance Sheet (shows assets, liabilities, and equity at a point in time), and Cash Flow Statement (shows cash inflows and outflows from operating, investing, and financing activities). Key ratios include liquidity ratios, profitability ratios, and leverage ratios.",
                    "metadata": {"category": "analysis", "topic": "financial_statements"}
                },
                {
                    "content": "Quarterly earnings reports typically include: Revenue (year-over-year and quarter-over-quarter growth), Earnings Per Share (EPS), Operating margin, Net income, Cash flow from operations, and Forward guidance. Companies also discuss segment performance, market conditions, and strategic initiatives during earnings calls.",
                    "metadata": {"category": "earnings", "topic": "quarterly_reports"}
                },
                {
                    "content": "Common financial forecasting methods include: Time series analysis (using historical trends), Regression analysis (correlating with economic indicators), Scenario analysis (best/worst/expected case), Monte Carlo simulation (probabilistic modeling), and Discounted Cash Flow (DCF) models for valuation.",
                    "metadata": {"category": "forecasting", "topic": "methods"}
                }
            ]
            
            # Process and store each piece of knowledge
            for knowledge in financial_knowledge:
                embedding = self._get_embedding(knowledge["content"])
                if embedding is not None:
                    self._save_embedding(
                        text=knowledge["content"],
                        embedding=embedding,
                        metadata=knowledge["metadata"],
                        content_type="financial_knowledge"
                    )
            
            self._save_index()
            logging.info(f"[RAG] Initialized with {len(financial_knowledge)} financial knowledge entries")
            
        except Exception as e:
            logging.error(f"[RAG] Error initializing financial knowledge: {str(e)}")
