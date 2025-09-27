from pathlib import Path
from typing import List, Dict, Any
import json
import argparse
import logging
from docling.document_converter import DocumentConverter, PdfFormatOption, WordFormatOption
from docling.chunking import HybridChunker
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.pipeline.simple_pipeline import SimplePipeline
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline
from urllib.parse import urlparse
import warnings
import transformers
import uuid

# Suppress the token length warning
warnings.filterwarnings('ignore', category=UserWarning, module='transformers.generation.utils')

def is_url(string: str) -> bool:
    """Check if a string is a valid URL"""
    try:
        result = urlparse(string)
        return all([result.scheme, result.netloc])
    except:
        return False

class DocumentProcessor:
    def __init__(self, tokenizer: str = "BAAI/bge-small-en-v1.5", allowed_formats: List[InputFormat] = None):
        """Initialize document processor with Docling components for multiple formats"""
        # Suppress CUDA compilation warnings
        warnings.filterwarnings('ignore', category=UserWarning, module='torch.utils.cpp_extension')
        # Suppress token length warnings
        warnings.filterwarnings('ignore', category=UserWarning, module='transformers.generation.utils')
        warnings.filterwarnings('ignore', category=UserWarning, module='transformers.modeling_utils')
        
        # Set default allowed formats if none provided
        if allowed_formats is None:
            allowed_formats = [
                InputFormat.PDF,
                InputFormat.DOCX,
                InputFormat.PPTX,
                InputFormat.HTML,
                InputFormat.IMAGE,
                InputFormat.MD,
                InputFormat.ASCIIDOC,
                InputFormat.CSV,
            ]
        
        # Configure document converter with format-specific options
        self.converter = DocumentConverter(
            allowed_formats=allowed_formats,
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_cls=StandardPdfPipeline,
                    backend=PyPdfiumDocumentBackend
                ),
                InputFormat.DOCX: WordFormatOption(
                    pipeline_cls=SimplePipeline
                ),
            }
        )
        self.tokenizer = tokenizer
        self.allowed_formats = allowed_formats
    
    def _extract_metadata(self, meta: Any) -> Dict[str, Any]:
        """Safely extract metadata from various object types"""
        try:
            if hasattr(meta, '__dict__'):
                # If it's an object with attributes
                return {
                    "headings": getattr(meta, "headings", []),
                    "page_numbers": self._extract_page_numbers(meta)
                }
            elif isinstance(meta, dict):
                # If it's a dictionary
                return {
                    "headings": meta.get("headings", []),
                    "page_numbers": self._extract_page_numbers(meta)
                }
            else:
                # Default empty metadata
                return {
                    "headings": [],
                    "page_numbers": []
                }
        except Exception as e:
            print(f"Warning: Error extracting metadata: {str(e)}")
            return {
                "headings": [],
                "page_numbers": []
            }
    
    def _try_chunk_with_size(self, document: Any, chunk_size: int) -> List[Any]:
        """Try chunking with a specific size, return None if it fails"""
        try:
            # Create a new chunker with the specified size
            chunker = HybridChunker(
                tokenizer=self.tokenizer,
                chunk_size=chunk_size,
                chunk_overlap=0.1
            )
            return list(chunker.chunk(document))
        except Exception as e:
            print(f"Warning: Chunking failed with size {chunk_size}: {str(e)}")
            return None

    def process_document(self, file_path: str | Path) -> List[Dict[str, Any]]:
        """Process a document file and return chunks of text with metadata"""
        try:
            # Generate a unique document ID
            document_id = str(uuid.uuid4())
            
            # Convert document using Docling
            conv_result = self.converter.convert(file_path)
            if not conv_result or not conv_result.document:
                raise ValueError(f"Failed to convert document: {file_path}")
            
            # Try chunking with progressively smaller sizes
            chunks = None
            for chunk_size in [200, 150, 100, 75]:
                chunks = self._try_chunk_with_size(conv_result.document, chunk_size)
                if chunks:
                    print(f"Successfully chunked with size {chunk_size}")
                    break
            
            if not chunks:
                raise ValueError("Failed to chunk document with any chunk size")
            
            # Process chunks into a standardized format
            processed_chunks = []
            for chunk in chunks:
                # Handle both dictionary and DocChunk objects
                text = chunk.text if hasattr(chunk, 'text') else chunk.get('text', '')
                meta = chunk.meta if hasattr(chunk, 'meta') else chunk.get('meta', {})
                
                metadata = self._extract_metadata(meta)
                metadata["source"] = str(file_path)
                metadata["document_id"] = document_id  # Add document_id to metadata
                
                processed_chunk = {
                    "text": text,
                    "metadata": metadata
                }
                processed_chunks.append(processed_chunk)
            
            return processed_chunks, document_id  # Return both chunks and document_id
        
        except Exception as e:
            raise Exception(f"Error processing document {file_path}: {str(e)}")

    def process_document_url(self, url: str) -> List[Dict[str, Any]]:
        """Process a document file from a URL and return chunks of text with metadata"""
        try:
            # Convert document using Docling's built-in URL support
            conv_result = self.converter.convert(url)
            if not conv_result or not conv_result.document:
                raise ValueError(f"Failed to convert document from URL: {url}")
            
            # Generate a unique document ID
            document_id = str(uuid.uuid4())
            
            # Try chunking with progressively smaller sizes
            chunks = None
            for chunk_size in [200, 150, 100, 75]:
                chunks = self._try_chunk_with_size(conv_result.document, chunk_size)
                if chunks:
                    print(f"Successfully chunked with size {chunk_size}")
                    break
            
            if not chunks:
                raise ValueError("Failed to chunk document with any chunk size")
            
            # Process chunks into a standardized format
            processed_chunks = []
            for chunk in chunks:
                # Handle both dictionary and DocChunk objects
                text = chunk.text if hasattr(chunk, 'text') else chunk.get('text', '')
                meta = chunk.meta if hasattr(chunk, 'meta') else chunk.get('meta', {})
                
                metadata = self._extract_metadata(meta)
                metadata["source"] = url
                metadata["document_id"] = document_id
                
                processed_chunk = {
                    "text": text,
                    "metadata": metadata
                }
                processed_chunks.append(processed_chunk)
            
            return processed_chunks, document_id
        
        except Exception as e:
            raise Exception(f"Error processing document from URL {url}: {str(e)}")
    
    def get_supported_extensions(self) -> List[str]:
        """Get list of supported file extensions based on allowed formats"""
        format_extensions = {
            InputFormat.PDF: ['.pdf'],
            InputFormat.DOCX: ['.docx'],
            InputFormat.PPTX: ['.pptx'],
            InputFormat.HTML: ['.html', '.htm'],
            InputFormat.IMAGE: ['.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff', '.webp'],
            InputFormat.MD: ['.md', '.markdown'],
            InputFormat.ASCIIDOC: ['.asciidoc', '.adoc'],
            InputFormat.CSV: ['.csv'],
        }
        
        extensions = []
        for format_type in self.allowed_formats:
            extensions.extend(format_extensions.get(format_type, []))
        return extensions
    
    def get_format_info(self) -> Dict[str, List[str]]:
        """Get detailed format information"""
        format_info = {
            'PDF Documents': ['.pdf'],
            'Microsoft Office': ['.docx', '.pptx'],
            'Web Documents': ['.html', '.htm'],
            'Images': ['.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff', '.webp'],
            'Markdown': ['.md', '.markdown'],
            'AsciiDoc': ['.asciidoc', '.adoc'],
            'Data Files': ['.csv'],
        }
        
        supported_info = {}
        supported_extensions = self.get_supported_extensions()
        
        for category, extensions in format_info.items():
            category_extensions = [ext for ext in extensions if ext in supported_extensions]
            if category_extensions:
                supported_info[category] = category_extensions
        
        return supported_info
    
    def process_multiple_files(self, file_paths: List[str | Path]) -> List[Dict[str, Any]]:
        """Process multiple document files and return combined chunks"""
        all_chunks = []
        document_ids = []
        
        for file_path in file_paths:
            try:
                chunks, doc_id = self.process_document(file_path)
                all_chunks.extend(chunks)
                document_ids.append(doc_id)
                print(f"✓ Processed {file_path} (ID: {doc_id})")
            except Exception as e:
                print(f"✗ Failed to process {file_path}: {str(e)}")
        
        return all_chunks, document_ids
    
    def process_directory(self, directory: str | Path) -> List[Dict[str, Any]]:
        """Process all supported document files in a directory"""
        directory = Path(directory)
        all_chunks = []
        document_ids = []
        
        # Get supported extensions
        supported_extensions = self.get_supported_extensions()
        
        # Process all files with supported extensions
        for ext in supported_extensions:
            for doc_file in directory.glob(f"**/*{ext}"):
                try:
                    chunks, doc_id = self.process_document(doc_file)
                    all_chunks.extend(chunks)
                    document_ids.append(doc_id)
                    print(f"✓ Processed {doc_file} (ID: {doc_id})")
                except Exception as e:
                    print(f"✗ Failed to process {doc_file}: {str(e)}")
        
        return all_chunks, document_ids
    
    def _extract_page_numbers(self, meta: Any) -> List[int]:
        """Extract page numbers from chunk metadata"""
        page_numbers = set()
        try:
            if hasattr(meta, 'doc_items'):
                items = meta.doc_items
            elif isinstance(meta, dict) and 'doc_items' in meta:
                items = meta['doc_items']
            else:
                return []
            
            for item in items:
                if hasattr(item, 'prov'):
                    provs = item.prov
                elif isinstance(item, dict) and 'prov' in item:
                    provs = item['prov']
                else:
                    continue
                
                for prov in provs:
                    if hasattr(prov, 'page_no'):
                        page_numbers.add(prov.page_no)
                    elif isinstance(prov, dict) and 'page_no' in prov:
                        page_numbers.add(prov['page_no'])
            
            return sorted(list(page_numbers))
        except Exception as e:
            print(f"Warning: Error extracting page numbers: {str(e)}")
            return []

def main():
    parser = argparse.ArgumentParser(description="Process document files (PDF, DOCX, PPTX, HTML, images, etc.) and extract text chunks")
    parser.add_argument("--input", required=True, 
                       help="Input document file, directory, or URL (supports PDF, DOCX, PPTX, HTML, images, MD, etc.)")
    parser.add_argument("--output", required=True, help="Output JSON file for chunks")
    parser.add_argument("--tokenizer", default="BAAI/bge-small-en-v1.5", help="Tokenizer to use for chunking")
    parser.add_argument("--formats", nargs="*", help="Specific formats to allow (pdf, docx, pptx, html, image, md, asciidoc, csv)")
    
    args = parser.parse_args()
    
    # Parse allowed formats if specified
    allowed_formats = None
    if args.formats:
        format_mapping = {
            'pdf': InputFormat.PDF,
            'docx': InputFormat.DOCX,
            'pptx': InputFormat.PPTX,
            'html': InputFormat.HTML,
            'image': InputFormat.IMAGE,
            'md': InputFormat.MD,
            'asciidoc': InputFormat.ASCIIDOC,
            'csv': InputFormat.CSV,
        }
        allowed_formats = [format_mapping[fmt.lower()] for fmt in args.formats if fmt.lower() in format_mapping]
    
    processor = DocumentProcessor(tokenizer=args.tokenizer, allowed_formats=allowed_formats)
    
    try:
        # Create output directory if it doesn't exist
        output_dir = Path(args.output).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Show supported formats
        format_info = processor.get_format_info()
        print("\nSupported document formats:")
        for category, extensions in format_info.items():
            print(f"  {category}: {', '.join(extensions)}")
        print()
        
        if is_url(args.input):
            print(f"\nProcessing document from URL: {args.input}")
            print("=" * 50)
            chunks, doc_id = processor.process_document_url(args.input)
            print(f"Document ID: {doc_id}")
        elif Path(args.input).is_dir():
            print(f"\nProcessing directory: {args.input}")
            print("=" * 50)
            chunks, doc_ids = processor.process_directory(args.input)
            print(f"Document IDs: {', '.join(doc_ids)}")
        else:
            print(f"\nProcessing file: {args.input}")
            print("=" * 50)
            chunks, doc_id = processor.process_document(args.input)
            print(f"Document ID: {doc_id}")
        
        # Save chunks to JSON
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        
        print("\nSummary:")
        print(f"✓ Processed {len(chunks)} chunks")
        print(f"✓ Saved to {args.output}")
        
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        exit(1)

if __name__ == "__main__":
    main() 